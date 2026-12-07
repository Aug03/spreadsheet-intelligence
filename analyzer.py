"""Motor analítico (Etapa 2).

Recebe o DataFrame lido por ``data_processor.load_file`` e produz um
``AnalysisReport``: tipos e papéis das colunas, conversões aplicadas,
indicadores de negócio e anomalias.

Princípios:
- O DataFrame original nunca é alterado. A análise roda numa cópia limpa,
  exposta em ``report.dataframe`` (útil para o dashboard da Etapa 4).
- Toda conversão feita na cópia é registrada em ``report.conversoes``.
- ``report.to_dict()`` / ``report.to_json()`` geram um resumo compacto e
  serializável, que é a entrada prevista para a IA na Etapa 3 (a IA nunca
  precisa receber a planilha crua).

Convenções assumidas (contexto brasileiro):
- Texto numérico: ``1.250,50`` e ``R$ 2.300,00`` usam ponto de milhar e vírgula
  decimal; ``12.5`` é lido como decimal com ponto; ``1,250`` é lido como 1,25.
- Datas em texto: ``15/03/2026`` é dia/mês/ano; ``2026-03-15`` é ISO.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from data_processor import FORMULA_ERROR_PATTERN, DataFileError, diagnose_dataframe

__all__ = ["AnalysisReport", "ColumnProfile", "analyze_dataframe", "parse_number"]

# ---------------------------------------------------------------------------
# Parâmetros
# ---------------------------------------------------------------------------
CONVERSION_THRESHOLD = 0.8      # fração mínima de valores que precisam converter
MIN_ROWS_FOR_OUTLIERS = 8
IQR_FACTOR = 1.5
EXTREME_IQR_FACTOR = 3.0
TOP_N = 5
MAX_CATEGORY_COLUMNS = 5
MAX_PERIODS = 36
MISSING_RATIO_ALERT = 0.2
MIN_ROWS_FOR_ID_BY_UNIQUENESS = 20
MAX_CATEGORY_TEXT_LENGTH = 60
MIN_VALID_YEAR, MAX_VALID_YEAR = 1900, 2100

ID_TOKENS = {
    "id", "codigo", "cod", "cpf", "cnpj", "sku", "ean", "nf", "nfe",
    "matricula", "protocolo",
}
ID_NUMBER_TOKENS = {"numero", "num", "nr"}
ID_DOCUMENT_TOKENS = {"pedido", "nota", "fatura", "contrato", "documento"}

PERIOD_TOKENS = {"ano", "mes", "trimestre", "semestre", "semana", "year", "month"}
PERCENT_TOKENS = {"percentual", "pct", "taxa", "margem", "percent", "porcentagem", "rate"}
PRICE_TOKENS = {"preco", "unitario", "unitaria", "unit", "ticket", "price", "tarifa"}
QUANTITY_TOKENS = {
    "quantidade", "qtd", "qtde", "qtda", "unidades", "itens", "volume",
    "estoque", "pedidos", "quantity", "qty",
}
# A ordem define a prioridade na escolha da métrica principal.
VALUE_TOKENS = (
    "faturamento", "receita", "revenue", "valor", "total", "amount", "lucro",
    "profit", "custo", "cost", "despesa", "saldo", "montante", "salario",
    "desconto", "imposto", "comissao",
)

DATE_REGEX = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"
)
YEAR_FIRST_REGEX = re.compile(r"^\d{4}[-/.]")
LEADING_ZERO_REGEX = re.compile(r"^0\d+$")
_BR_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3})+(?:,\d+)?$")
_COMMA_DECIMAL = re.compile(r"^\d+,\d+$")
_PLAIN_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")

SEVERITY_ORDER = {"alta": 0, "media": 1, "baixa": 2}


# ---------------------------------------------------------------------------
# Estruturas de resultado
# ---------------------------------------------------------------------------
@dataclass
class ColumnProfile:
    coluna: str
    tipo: str            # numerico, data, categorico, identificador, texto, booleano, vazio
    papel: str | None    # valor, preco, quantidade, percentual, metrica, periodo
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

    def to_dict(self) -> dict[str, Any]:
        """Resumo serializável em JSON (sem o DataFrame)."""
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


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _clean(obj: Any) -> Any:
    """Converte tipos numpy/pandas em tipos JSON puros (NaN vira None)."""
    if isinstance(obj, dict):
        return {str(key): _clean(value) for key, value in obj.items()}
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


def _tokens(name: Any) -> list[str]:
    """Quebra um nome de coluna em palavras minúsculas e sem acento."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)  # ValorTotal -> Valor Total
    return [token for token in re.split(r"[^a-zA-Z0-9]+", text.lower()) if token]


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


def _format_category(value: Any) -> Any:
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
# Conversões
# ---------------------------------------------------------------------------
def parse_number(value: Any) -> float | None:
    """Converte número (ou texto numérico brasileiro) em float; None se inválido."""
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
    text = re.sub(r"R\$|\s", "", text, flags=re.IGNORECASE)
    if text.endswith("%"):
        text = text[:-1]
    if text.startswith("-"):
        sign, text = -sign, text[1:]
    elif text.startswith("+"):
        text = text[1:]

    if _BR_THOUSANDS.fullmatch(text):
        text = text.replace(".", "").replace(",", ".")
    elif _COMMA_DECIMAL.fullmatch(text):
        text = text.replace(",", ".")
    elif not _PLAIN_NUMBER.fullmatch(text):
        return None
    return sign * float(text)


def _try_numeric(series: pd.Series) -> tuple[pd.Series, dict[str, Any]] | None:
    values = series.dropna()
    if values.empty:
        return None
    if any(isinstance(v, str) and LEADING_ZERO_REGEX.fullmatch(v) for v in values):
        return None  # códigos como "00123" não são quantidades

    parsed = pd.to_numeric(values.map(parse_number), errors="coerce")
    ok = parsed.notna()
    if ok.mean() < CONVERSION_THRESHOLD:
        return None

    converted = pd.Series(np.nan, index=series.index, dtype="float64")
    converted.loc[parsed.index] = parsed.astype("float64")
    from_text = int(values[ok].map(lambda v: isinstance(v, str)).sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
    }
    return converted, info


def _try_date(series: pd.Series) -> tuple[pd.Series, dict[str, Any]] | None:
    values = series.dropna()
    if values.empty:
        return None

    is_date_obj = values.map(lambda v: isinstance(v, (datetime, date, pd.Timestamp)))
    is_text = values.map(lambda v: isinstance(v, str))
    text = values[is_text].map(str.strip)
    text = text[text.map(lambda v: bool(DATE_REGEX.fullmatch(v)))]
    if (len(text) + int(is_date_obj.sum())) / len(values) < CONVERSION_THRESHOLD:
        return None

    parts: list[pd.Series] = []
    if is_date_obj.any():
        parts.append(pd.to_datetime(values[is_date_obj], errors="coerce"))
    iso = text[text.map(lambda v: bool(YEAR_FIRST_REGEX.match(v)))]
    if not iso.empty:
        normalized = iso.str.replace(r"[/.]", "-", regex=True)
        parts.append(pd.to_datetime(normalized, format="mixed", errors="coerce"))
    day_first = text.drop(iso.index)
    if not day_first.empty:
        normalized = day_first.str.replace(r"[-.]", "/", regex=True)
        parts.append(pd.to_datetime(normalized, format="mixed", dayfirst=True, errors="coerce"))

    parsed = pd.concat(parts).reindex(series.index)
    parsed = parsed.where(parsed.dt.year.between(MIN_VALID_YEAR, MAX_VALID_YEAR))
    ok = parsed.loc[values.index].notna()
    if ok.mean() < CONVERSION_THRESHOLD:
        return None

    from_text = int(is_text[ok].sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
    }
    return parsed, info


# ---------------------------------------------------------------------------
# Classificação de colunas
# ---------------------------------------------------------------------------
def _is_id_name(tokens: list[str]) -> bool:
    token_set = set(tokens)
    if token_set & ID_TOKENS:
        return True
    return bool(token_set & ID_NUMBER_TOKENS and token_set & ID_DOCUMENT_TOKENS)


def _numeric_role(tokens: list[str]) -> str:
    token_set = set(tokens)
    if token_set & PERCENT_TOKENS:
        return "percentual"
    if token_set & PRICE_TOKENS and "total" not in token_set:
        return "preco"
    if token_set & set(VALUE_TOKENS):
        return "valor"
    if token_set & QUANTITY_TOKENS:
        return "quantidade"
    return "metrica"


def _value_priority(column: str) -> int:
    token_set = set(_tokens(column))
    positions = [i for i, token in enumerate(VALUE_TOKENS) if token in token_set]
    return min(positions) if positions else len(VALUE_TOKENS)


def _is_index_like(series: pd.Series) -> bool:
    values = series.dropna()
    if len(values) < 5 or len(values) != len(series):
        return False
    if not (values % 1 == 0).all() or values.iloc[0] not in (0, 1):
        return False
    return bool((values.diff().dropna() == 1).all())  # 1, 2, 3... ou 0, 1, 2...


def _classify_text(series: pd.Series) -> str:
    values = series.dropna()
    count, distinct = len(values), values.nunique()
    average_length = values.map(len).mean()
    if count >= MIN_ROWS_FOR_ID_BY_UNIQUENESS and distinct / count >= 0.9:
        return "texto" if average_length > MAX_CATEGORY_TEXT_LENGTH else "identificador"
    if average_length > MAX_CATEGORY_TEXT_LENGTH:
        return "texto"
    return "categorico"


def _infer_column(
    name: str, raw: pd.Series
) -> tuple[pd.Series, str, str | None, list[dict[str, Any]]]:
    """Limpa e classifica uma coluna. Retorna (série limpa, tipo, papel, notas)."""
    tokens = _tokens(name)
    notes: list[dict[str, Any]] = []
    dtype = raw.dtype

    if pd.api.types.is_bool_dtype(dtype):
        return raw, "booleano", None, notes
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return raw, ("data" if raw.notna().any() else "vazio"), None, notes
    if pd.api.types.is_numeric_dtype(dtype):
        if not raw.notna().any():
            return raw, "vazio", None, notes
        if _is_id_name(tokens) or _is_index_like(raw):
            return raw, "identificador", None, notes
        if set(tokens) & PERIOD_TOKENS and (raw.dropna() % 1 == 0).all():
            return raw.map(_format_category).astype(object), "categorico", "periodo", notes
        return raw, "numerico", _numeric_role(tokens), notes

    # Colunas de texto/objeto: normaliza células, remove erros de fórmula.
    cells = _object_series([_normalize_cell(v) for v in raw.tolist()], raw.index)
    is_error = cells.map(
        lambda v: isinstance(v, str) and bool(FORMULA_ERROR_PATTERN.fullmatch(v))
    )
    if is_error.any():
        notes.append(
            _note(name, "erros_formula_removidos", convertidos=int(is_error.sum()),
                  detalhe="células com #REF!, #DIV/0! etc. tratadas como ausentes na análise")
        )
        cells = cells.mask(is_error, np.nan)

    if cells.dropna().empty:
        return cells, "vazio", None, notes

    if _is_id_name(tokens):
        return cells.map(_format_category).astype(object), "identificador", None, notes

    date_result = _try_date(cells)
    if date_result is not None:
        parsed, info = date_result
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_data", **info))
        return parsed, "data", None, notes

    numeric_result = _try_numeric(cells)
    if numeric_result is not None:
        converted, info = numeric_result
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_numero", **info))
        role = _numeric_role(tokens)
        return converted, "numerico", role, notes

    text_cells = cells.map(_format_category).astype(object)
    return text_cells, _classify_text(text_cells), None, notes


def prepare_analysis_frame(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, list[ColumnProfile], list[dict[str, Any]]]:
    """Gera a cópia limpa, os perfis de coluna e o registro de conversões."""
    source = dataframe.reset_index(drop=True)
    names, conversions = _unique_names(source.columns)

    cleaned: dict[str, pd.Series] = {}
    profiles: list[ColumnProfile] = []
    for position, name in enumerate(names):
        series, kind, role, notes = _infer_column(name, source.iloc[:, position])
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
def _pick_primary_metric(profiles: list[ColumnProfile]) -> str | None:
    numeric = [p for p in profiles if p.tipo == "numerico" and p.preenchidos > 0]
    values = [p for p in numeric if p.papel == "valor"]
    if values:
        return min(values, key=lambda p: _value_priority(p.coluna)).coluna
    quantities = [p for p in numeric if p.papel == "quantidade"]
    return quantities[0].coluna if quantities else None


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
            mediana=values.median(),
            minimo=values.min(),
            maximo=values.max(),
            desvio_padrao=values.std() if len(values) > 1 else None,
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
    df: pd.DataFrame, profiles: list[ColumnProfile], primary: str | None
) -> dict[str, Any] | None:
    date_profiles = [p for p in profiles if p.tipo == "data" and p.preenchidos > 0]
    if not date_profiles:
        return None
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
        worst = distance.sort_values(ascending=False).head(TOP_N).index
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
                    {"registro": int(i) + 1, "valor": float(outliers[i])} for i in worst
                ],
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
                }
            )
        if profile.tipo == "numerico" and profile.papel in ("quantidade", "preco"):
            negatives = int((df[profile.coluna] < 0).sum())
            if negatives:
                found.append(
                    {
                        "tipo": "valores_negativos",
                        "coluna": profile.coluna,
                        "gravidade": "media",
                        "quantidade": negatives,
                        "descricao": f"{negatives} valor(es) negativo(s) em '{profile.coluna}', "
                                     "coluna em que negativos normalmente não são esperados.",
                    }
                )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        found.append(
            {
                "tipo": "linhas_duplicadas",
                "coluna": None,
                "gravidade": "media",
                "quantidade": duplicates,
                "percentual_registros": duplicates / len(df) * 100,
                "descricao": f"{duplicates} registro(s) completamente duplicado(s).",
            }
        )
    return found


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def analyze_dataframe(dataframe: pd.DataFrame) -> AnalysisReport:
    """Executa o motor analítico completo sobre um DataFrame carregado."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("analyze_dataframe espera um pandas.DataFrame.")
    if dataframe.empty:
        raise DataFileError("Não há dados para analisar.")

    clean, profiles, conversions = prepare_analysis_frame(dataframe)
    primary = _pick_primary_metric(profiles)
    series = _time_series(clean, profiles, primary)

    anomalies = _outlier_anomalies(clean, profiles) + _quality_anomalies(clean, profiles, conversions)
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
    return AnalysisReport(
        resumo=summary,
        colunas=profiles,
        conversoes=conversions,
        indicadores=indicators,
        anomalias=anomalies,
        avisos_qualidade=diagnose_dataframe(dataframe).warnings,
        dataframe=clean,
    )
