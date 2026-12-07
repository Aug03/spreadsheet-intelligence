"""Motor analítico determinístico guiado por esquema semântico.

Princípios:
- Zero heurísticas de palavras-chave ou adivinhação de IDs sequenciais.
- Toda classificação de tipo, papel e localidade (BR vs. US, DMY vs. MDY) vem
  explicitamente do ``SheetSchema`` validado pelo usuário.
- O DataFrame original nunca é alterado. A análise roda numa cópia limpa,
  exposta em ``report.dataframe``.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from data_processor import FORMULA_ERROR_PATTERN, DataFileError, diagnose_dataframe
from schema_inference import ColumnSchema, DateFormat, NumberFormat, SheetSchema

__all__ = ["AnalysisReport", "ColumnProfile", "analyze_dataframe", "parse_number"]

MIN_ROWS_FOR_OUTLIERS = 8
IQR_FACTOR = 1.5
EXTREME_IQR_FACTOR = 3.0
TOP_N = 5
MAX_CATEGORY_COLUMNS = 5
MAX_PERIODS = 36
MISSING_RATIO_ALERT = 0.2
MIN_VALID_YEAR, MAX_VALID_YEAR = 1900, 2100

_BR_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3})+(?:,\d+)?$")
_US_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_COMMA_DECIMAL = re.compile(r"^\d+,\d+$")
_PLAIN_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")

SEVERITY_ORDER = {"alta": 0, "media": 1, "baixa": 2}


@dataclass
class ColumnProfile:
    coluna: str
    tipo: str
    papel: str | None
    preenchidos: int
    ausentes: int
    distintos: int
    percentual_ausente: float


@dataclass
class AnalysisReport:
    resumo: dict[str, Any]
    colunas: list[ColumnProfile]
    conversoes: list[dict[str, Any]]
    indicadores: dict[str, Any]
    anomalias: list[dict[str, Any]]
    avisos_qualidade: list[str]
    dataframe: pd.DataFrame = field(repr=False, compare=False)
    original: pd.DataFrame = field(repr=False, compare=False)

    def registros_afetados(self, anomalia: dict[str, Any]) -> pd.DataFrame | None:
        """Linhas da planilha original afetadas por uma anomalia."""
        positions = anomalia.get("_registros")
        if not positions:
            return None
        frame = self.original.reset_index(drop=True).iloc[positions].copy()
        frame.columns = self.dataframe.columns
        column = anomalia.get("coluna")
        if column in frame.columns:
            frame = frame[[column] + [c for c in frame.columns if c != column]]
        label = "registro"
        while label in frame.columns:
            label = "_" + label
        frame.insert(0, label, [position + 1 for position in positions])
        return frame.reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        """Resumo serializável em JSON (sem o DataFrame bruto)."""
        return _clean(
            {
                "resumo": self.resumo,
                "colunas": [asdict(column) for column in self.colunas],
                "conversoes": self.conversoes,
                "indicadores": self.indicadores,
                "anomalias": self.anomalias,
                "avisos_qualidade": self.avisos_qualidade,
            }
        )

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(key): _clean(value)
            for key, value in obj.items()
            if not str(key).startswith("_")
        }
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        number = float(obj)
        if math.isnan(number) or math.isinf(number):
            return None
        if number.is_integer() and abs(number) < 1e15:
            return int(number)
        return round(number, 2 if abs(number) >= 1 else 4)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    if obj is pd.NaT or obj is pd.NA:
        return None
    return obj


def _object_series(values: list[Any], index: pd.Index) -> pd.Series:
    return pd.Series(values, index=index, dtype=object)


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float) and math.isnan(value)


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else np.nan
    return np.nan if _is_missing(value) else value


def _format_text_or_id(value: Any) -> Any:
    if _is_missing(value):
        return np.nan
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _unique_names(columns: pd.Index) -> tuple[list[str], list[dict[str, Any]]]:
    used: set[str] = set()
    names: list[str] = []
    notes: list[dict[str, Any]] = []
    for column in columns:
        base = str(column)
        name, counter = base, 1
        while name in used:
            counter += 1
            name = f"{base}_{counter}"
        used.add(name)
        names.append(name)
        if name != base:
            notes.append(_note(name, "nome_duplicado_renomeado", detalhe=f"nome original: {base}"))
    return names, notes


def _note(column: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {"coluna": column, "conversao": kind, **extra}


# ---------------------------------------------------------------------------
# Parsing objetivo guiado pelo esquema
# ---------------------------------------------------------------------------
def parse_number(value: Any, locale: NumberFormat = "BR") -> float | None:
    """Converte número conforme a localidade definida no esquema ('BR', 'US' ou 'neutro')."""
    if isinstance(value, (bool, np.bool_)) or _is_missing(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if not isinstance(value, str):
        return None

    text = value.strip()
    sign = 1.0
    if text.startswith("(") and text.endswith(")"):
        sign, text = -1.0, text[1:-1]
    text = re.sub(r"R\$|\$|\s", "", text, flags=re.IGNORECASE)
    if text.endswith("%"):
        text = text[:-1]
    if text.startswith("-"):
        sign, text = -sign, text[1:]
    elif text.startswith("+"):
        text = text[1:]

    if locale == "US":
        if _US_THOUSANDS.fullmatch(text):
            text = text.replace(",", "")
        elif not _PLAIN_NUMBER.fullmatch(text):
            return None
    else:
        if _BR_THOUSANDS.fullmatch(text):
            text = text.replace(".", "").replace(",", ".")
        elif _COMMA_DECIMAL.fullmatch(text):
            text = text.replace(",", ".")
        elif not _PLAIN_NUMBER.fullmatch(text):
            return None

    return sign * float(text)


def _convert_numeric_series(
    series: pd.Series, locale: NumberFormat
) -> tuple[pd.Series, dict[str, Any]]:
    values = series.dropna()
    if values.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64"), {
            "convertidos": 0,
            "nao_convertidos": 0,
            "exemplos_nao_convertidos": [],
            "_registros": [],
        }

    parsed = pd.to_numeric(
        values.map(lambda v: parse_number(v, locale=locale)), errors="coerce"
    )
    ok = parsed.notna()
    converted = pd.Series(np.nan, index=series.index, dtype="float64")
    converted.loc[parsed.index] = parsed.astype("float64")

    from_text = int(values[ok].map(lambda v: isinstance(v, str)).sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
        "_registros": values[~ok].index.tolist(),
    }
    return converted, info


def _convert_date_series(
    series: pd.Series, date_format: DateFormat
) -> tuple[pd.Series, dict[str, Any]]:
    values = series.dropna()
    if values.empty:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]"), {
            "convertidos": 0,
            "nao_convertidos": 0,
            "exemplos_nao_convertidos": [],
            "_registros": [],
        }

    is_date_obj = values.map(lambda v: isinstance(v, (datetime, date, pd.Timestamp)))
    is_text = values.map(lambda v: isinstance(v, str))

    parts: list[pd.Series] = []
    if is_date_obj.any():
        parts.append(pd.to_datetime(values[is_date_obj], errors="coerce"))

    text = values[is_text].map(str.strip)
    if not text.empty:
        iso = text[text.map(lambda v: bool(_ISO_DATE_RE.match(v)))]
        if not iso.empty:
            normalized_iso = iso.str.replace(r"[/.]", "-", regex=True)
            parts.append(pd.to_datetime(normalized_iso, format="mixed", errors="coerce"))

        non_iso = text.drop(iso.index)
        if not non_iso.empty:
            normalized = non_iso.str.replace(r"[-.]", "/", regex=True)
            dayfirst = date_format != "MDY"
            parts.append(
                pd.to_datetime(normalized, format="mixed", dayfirst=dayfirst, errors="coerce")
            )

    if parts:
        parsed = pd.concat(parts).reindex(series.index)
    else:
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    parsed = parsed.where(parsed.dt.year.between(MIN_VALID_YEAR, MAX_VALID_YEAR))
    ok = parsed.loc[values.index].notna()
    from_text = int(is_text[ok].sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
        "_registros": values[~ok].index.tolist(),
    }
    return parsed, info


def _apply_column_schema(
    name: str,
    raw: pd.Series,
    col_schema: ColumnSchema,
) -> tuple[pd.Series, str, str | None, list[dict[str, Any]]]:
    """Aplica estritamente o esquema validado a uma coluna."""
    notes: list[dict[str, Any]] = []
    cells = _object_series([_normalize_cell(v) for v in raw.tolist()], raw.index)

    is_error = cells.map(
        lambda v: isinstance(v, str) and bool(FORMULA_ERROR_PATTERN.fullmatch(v))
    )
    if is_error.any():
        notes.append(
            _note(
                name,
                "erros_formula_removidos",
                convertidos=int(is_error.sum()),
                detalhe="células com #REF!, #DIV/0! etc. tratadas como ausentes na análise",
                _registros=is_error[is_error].index.tolist(),
            )
        )
        cells = cells.mask(is_error, np.nan)

    if col_schema.tipo == "vazio" or cells.dropna().empty:
        return cells, "vazio", None, notes

    if col_schema.tipo == "identificador":
        return cells.map(_format_text_or_id).astype(object), "identificador", None, notes

    if col_schema.tipo == "booleano":
        return cells, "booleano", None, notes

    if col_schema.tipo == "data":
        parsed, info = _convert_date_series(cells, col_schema.formato_data)
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_data", **info))
        return parsed, "data", None, notes

    if col_schema.tipo == "numerico":
        converted, info = _convert_numeric_series(cells, col_schema.formato_numero)
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_numero", **info))
        role = col_schema.papel or "metrica"
        return converted, "numerico", role, notes

    if col_schema.tipo == "categorico":
        role = "periodo" if col_schema.papel == "periodo" else None
        return cells.map(_format_text_or_id).astype(object), "categorico", role, notes

    # tipo == "texto"
    return cells.map(_format_text_or_id).astype(object), "texto", None, notes


def prepare_analysis_frame(
    dataframe: pd.DataFrame,
    schema: SheetSchema,
) -> tuple[pd.DataFrame, list[ColumnProfile], list[dict[str, Any]]]:
    """Gera a cópia limpa, os perfis de coluna e o registro de conversões."""
    source = dataframe.reset_index(drop=True)
    names, conversions = _unique_names(source.columns)
    schema_by_col = {c.coluna: c for c in schema.colunas}

    cleaned: dict[str, pd.Series] = {}
    profiles: list[ColumnProfile] = []

    for position, name in enumerate(names):
        base_name = str(source.columns[position])
        col_schema = schema_by_col.get(base_name) or schema_by_col.get(name)
        if col_schema is None:
            col_schema = ColumnSchema(
                coluna=name,
                tipo="texto",
                confianca="incerta",
                justificativa="Coluna ausente no esquema.",
            )

        series, kind, role, notes = _apply_column_schema(
            name, source.iloc[:, position], col_schema
        )
        conversions.extend(notes)
        cleaned[name] = series
        filled = int(series.notna().sum())
        profiles.append(
            ColumnProfile(
                coluna=name,
                tipo=kind,
                papel=role,
                preenchidos=filled,
                ausentes=len(series) - filled,
                distintos=int(series.nunique(dropna=True)),
                percentual_ausente=round((len(series) - filled) / len(series) * 100, 2),
            )
        )
    return pd.DataFrame(cleaned, index=source.index), profiles, conversions


# ---------------------------------------------------------------------------
# Indicadores
# ---------------------------------------------------------------------------
def _pick_primary_metric(profiles: list[ColumnProfile], schema: SheetSchema) -> str | None:
    numeric = [p for p in profiles if p.tipo == "numerico" and p.preenchidos > 0]
    if not numeric:
        return None
    if schema.metrica_principal:
        for p in numeric:
            if p.coluna == schema.metrica_principal:
                return p.coluna
    for preferred_role in ("valor", "quantidade", "metrica"):
        candidates = [p for p in numeric if p.papel == preferred_role]
        if candidates:
            return candidates[0].coluna
    return None


def _metric_indicators(df: pd.DataFrame, profiles: list[ColumnProfile]) -> list[dict[str, Any]]:
    indicators = []
    for profile in profiles:
        if profile.tipo != "numerico" or profile.preenchidos == 0:
            continue
        values = df[profile.coluna].dropna()
        item: dict[str, Any] = {"coluna": profile.coluna, "papel": profile.papel}
        if profile.papel in ("valor", "quantidade"):
            item["total"] = values.sum()
        item.update(
            media=values.mean(),
            desvio_padrao=values.std() if len(values) > 1 else None,
            minimo=values.min(),
            quartil_1=values.quantile(0.25),
            mediana=values.median(),
            quartil_3=values.quantile(0.75),
            maximo=values.max(),
            preenchidos=len(values),
        )
        indicators.append(item)
    return indicators


def _category_rankings(
    df: pd.DataFrame, profiles: list[ColumnProfile], primary: str | None
) -> list[dict[str, Any]]:
    candidates = [p for p in profiles if p.tipo == "categorico" and p.distintos >= 2]
    candidates = sorted(candidates, key=lambda p: p.distintos)[:MAX_CATEGORY_COLUMNS]

    rankings = []
    for profile in candidates:
        column = profile.coluna
        if primary:
            grouped = df.groupby(column)[primary].agg(["sum", "count"])
            grouped = grouped.sort_values("sum", ascending=False)
            totals, counts = grouped["sum"], grouped["count"]
            operation = "soma"
        else:
            counts = df[column].value_counts()
            totals, operation = counts.astype(float), "contagem"

        grand_total = float(totals.sum())
        top = totals.head(TOP_N)
        entries = [
            {
                "categoria": category,
                "valor": value,
                "registros": int(counts[category]),
                "participacao_percentual": value / grand_total * 100 if grand_total > 0 else None,
            }
            for category, value in top.items()
        ]
        rest = totals.iloc[TOP_N:]
        rankings.append(
            {
                "coluna": column,
                "metrica": primary or "registros",
                "operacao": operation,
                "total_categorias": int(len(totals)),
                "principais": entries,
                "demais": {
                    "categorias": int(len(rest)),
                    "participacao_percentual": (
                        float(rest.sum()) / grand_total * 100
                        if len(rest) and grand_total > 0
                        else None
                    ),
                },
            }
        )
    return rankings


def _time_series(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    primary: str | None,
    schema: SheetSchema,
) -> dict[str, Any] | None:
    date_profiles = [p for p in profiles if p.tipo == "data" and p.preenchidos > 0]
    if not date_profiles:
        return None

    date_column = None
    if schema.coluna_data_principal:
        for p in date_profiles:
            if p.coluna == schema.coluna_data_principal:
                date_column = p.coluna
                break
    if date_column is None:
        date_column = max(date_profiles, key=lambda p: p.preenchidos).coluna

    dates = df[date_column]
    valid = dates.notna()
    periods = dates[valid].dt.to_period("M")
    if primary:
        monthly = df.loc[valid, primary].groupby(periods).sum()
        operation = "soma"
    else:
        monthly = pd.Series(1.0, index=periods.index).groupby(periods).sum()
        operation = "contagem"
    full_range = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(full_range, fill_value=0.0)

    last_date = dates[valid].max()
    last_month_end = (last_date + pd.offsets.MonthEnd(0)).normalize()
    previous_change = None
    if len(monthly) >= 2 and monthly.iloc[-2] != 0:
        previous_change = (monthly.iloc[-1] - monthly.iloc[-2]) / abs(monthly.iloc[-2]) * 100

    shown = monthly.tail(MAX_PERIODS)
    return {
        "coluna_data": date_column,
        "metrica": primary or "registros",
        "operacao": operation,
        "granularidade": "mensal",
        "inicio": dates[valid].min(),
        "fim": last_date,
        "registros_sem_data": int((~valid).sum()),
        "periodos": [{"periodo": str(p), "valor": v} for p, v in shown.items()],
        "melhor_periodo": str(monthly.idxmax()),
        "pior_periodo": str(monthly.idxmin()),
        "variacao_ultimo_periodo_percentual": previous_change,
        "ultimo_periodo_pode_estar_incompleto": bool(last_date.normalize() < last_month_end),
        "observacao": "Meses sem registros aparecem com valor zero.",
    }


# ---------------------------------------------------------------------------
# Anomalias
# ---------------------------------------------------------------------------
def _outlier_anomalies(df: pd.DataFrame, profiles: list[ColumnProfile]) -> list[dict[str, Any]]:
    found = []
    for profile in profiles:
        if profile.tipo != "numerico":
            continue
        values = df[profile.coluna].dropna()
        if len(values) < MIN_ROWS_FOR_OUTLIERS:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low, high = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
        outliers = values[(values < low) | (values > high)]
        if outliers.empty:
            continue
        distance = np.maximum(low - outliers, outliers - high)
        extreme = int((distance > (EXTREME_IQR_FACTOR - IQR_FACTOR) * iqr).sum())
        worst_first = distance.sort_values(ascending=False).index
        found.append(
            {
                "tipo": "outlier_iqr",
                "coluna": profile.coluna,
                "gravidade": "media" if extreme else "baixa",
                "quantidade": int(len(outliers)),
                "percentual_registros": len(outliers) / len(df) * 100,
                "limite_inferior": low,
                "limite_superior": high,
                "descricao": (
                    f"{len(outliers)} valor(es) fora do intervalo esperado "
                    f"(método IQR) em '{profile.coluna}'."
                ),
                "exemplos": [
                    {"registro": int(i) + 1, "valor": float(outliers[i])}
                    for i in worst_first[:TOP_N]
                ],
                "_registros": worst_first.tolist(),
            }
        )
    return found


def _quality_anomalies(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    conversions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    for item in conversions:
        if item["conversao"] == "erros_formula_removidos":
            found.append(
                {
                    "tipo": "erro_formula",
                    "coluna": item["coluna"],
                    "gravidade": "alta",
                    "quantidade": item["convertidos"],
                    "descricao": f"{item['convertidos']} célula(s) com erro de fórmula em '{item['coluna']}'.",
                    "_registros": item["_registros"],
                }
            )
        elif item["conversao"] in ("texto_para_numero", "texto_para_data") and item["nao_convertidos"]:
            found.append(
                {
                    "tipo": "valores_nao_convertidos",
                    "coluna": item["coluna"],
                    "gravidade": "media",
                    "quantidade": item["nao_convertidos"],
                    "descricao": (
                        f"{item['nao_convertidos']} valor(es) de '{item['coluna']}' não puderam "
                        "ser interpretados e foram ignorados nos cálculos."
                    ),
                    "exemplos": item["exemplos_nao_convertidos"],
                    "_registros": item["_registros"],
                }
            )

    for profile in profiles:
        if profile.tipo == "vazio":
            found.append(
                {
                    "tipo": "coluna_vazia",
                    "coluna": profile.coluna,
                    "gravidade": "baixa",
                    "quantidade": profile.ausentes,
                    "descricao": f"A coluna '{profile.coluna}' não possui valores utilizáveis.",
                }
            )
            continue
        if profile.percentual_ausente / 100 > MISSING_RATIO_ALERT:
            found.append(
                {
                    "tipo": "muitos_ausentes",
                    "coluna": profile.coluna,
                    "gravidade": "alta" if profile.percentual_ausente > 50 else "media",
                    "quantidade": profile.ausentes,
                    "percentual_registros": profile.percentual_ausente,
                    "descricao": (
                        f"{profile.percentual_ausente:.1f}% dos registros de "
                        f"'{profile.coluna}' estão ausentes."
                    ),
                    "_registros": df.index[df[profile.coluna].isna()].tolist(),
                }
            )
        if profile.tipo == "numerico" and profile.papel in ("quantidade", "preco"):
            negative_rows = df.index[df[profile.coluna] < 0].tolist()
            negatives = len(negative_rows)
            if negatives:
                found.append(
                    {
                        "tipo": "valores_negativos",
                        "coluna": profile.coluna,
                        "gravidade": "media",
                        "quantidade": negatives,
                        "descricao": (
                            f"{negatives} valor(es) negativo(s) em '{profile.coluna}', "
                            "coluna em que negativos normalmente não são esperados."
                        ),
                        "_registros": negative_rows,
                    }
                )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        members = df[df.duplicated(keep=False)]
        group = members.groupby(list(members.columns), sort=False, dropna=False).ngroup()
        duplicate_rows = group.sort_values(kind="stable").index.tolist()
        found.append(
            {
                "tipo": "linhas_duplicadas",
                "coluna": None,
                "gravidade": "media",
                "quantidade": duplicates,
                "percentual_registros": duplicates / len(df) * 100,
                "descricao": f"{duplicates} registro(s) completamente duplicado(s).",
                "_registros": duplicate_rows,
            }
        )
    return found


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def analyze_dataframe(
    dataframe: pd.DataFrame,
    schema: SheetSchema,
    extra_warnings: list[str] | None = None,
) -> AnalysisReport:
    """Executa o motor analítico completo guiado pelo esquema semântico validado."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("analyze_dataframe espera um pandas.DataFrame.")
    if not isinstance(schema, SheetSchema):
        raise TypeError("analyze_dataframe requer um SheetSchema validado.")
    if dataframe.empty:
        raise DataFileError("Não há dados para analisar.")

    clean, profiles, conversions = prepare_analysis_frame(dataframe, schema)
    primary = _pick_primary_metric(profiles, schema)
    series = _time_series(clean, profiles, primary, schema)

    anomalies = _outlier_anomalies(clean, profiles) + _quality_anomalies(
        clean, profiles, conversions
    )
    anomalies.sort(key=lambda a: SEVERITY_ORDER[a["gravidade"]])

    type_counts: dict[str, int] = {}
    for profile in profiles:
        type_counts[profile.tipo] = type_counts.get(profile.tipo, 0) + 1

    summary = {
        "registros": len(clean),
        "colunas": len(profiles),
        "colunas_por_tipo": type_counts,
        "metrica_principal": primary,
        "coluna_data_principal": series["coluna_data"] if series else None,
        "periodo_inicio": series["inicio"] if series else None,
        "periodo_fim": series["fim"] if series else None,
    }
    indicators = {
        "metricas": _metric_indicators(clean, profiles),
        "por_categoria": _category_rankings(clean, profiles, primary),
        "serie_temporal": series,
    }
    warnings = diagnose_dataframe(dataframe).warnings + list(extra_warnings or [])

    return AnalysisReport(
        resumo=summary,
        colunas=profiles,
        conversoes=conversions,
        indicadores=indicators,
        anomalias=anomalies,
        avisos_qualidade=warnings,
        dataframe=clean,
        original=dataframe,
    )