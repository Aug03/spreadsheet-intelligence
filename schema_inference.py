"""Inferência semântica de esquema com OpenAI (gpt-5.4-mini + Pydantic) e validação matemática.

Responsabilidades:
1. Amostragem leve (Python): extrai metadados das colunas, até 5 exemplos aleatórios,
   até 3 exemplos fora do padrão majoritário e as primeiras/últimas linhas brutas da aba.
2. Classificação semântica (IA): infere tipo, papel de negócio, localidade, linha de
   cabeçalho e possíveis linhas de totalizador no rodapé (store=False).
3. Validação matemática (Python): prova ambiguidade de datas (<= 12), formato numérico
   (BR vs. US), confirma se a soma do rodapé bate com os dados e detecta unidades mistas.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from data_processor import FORMULA_ERROR_PATTERN, extract_table_with_header

load_dotenv()

ColumnType = Literal[
    "numerico",
    "data",
    "categorico",
    "identificador",
    "texto",
    "booleano",
    "vazio",
]
ColumnRole = Literal[
    "valor",
    "preco",
    "quantidade",
    "percentual",
    "metrica",
    "periodo",
]
NumberFormat = Literal["BR", "US", "neutro"]
DateFormat = Literal["DMY", "MDY", "ISO", "neutro"]
ConfidenceLevel = Literal["alta", "media", "baixa", "incerta"]


class SchemaInferenceError(Exception):
    """Erro ao inferir ou validar o esquema da planilha."""


class ColumnSchema(BaseModel):
    coluna: str = Field(description="Nome exato da coluna na planilha.")
    tipo: ColumnType = Field(
        description=(
            "Tipo semântico real: 'numerico' (métricas calculáveis), 'data', "
            "'categorico' (dimensões de agrupamento), 'identificador' (IDs, CPFs, CEPs, "
            "códigos de pedido/documento que NÃO devem ser somados), 'texto' (descrições "
            "longas), 'booleano' ou 'vazio'."
        )
    )
    papel: ColumnRole | None = Field(
        default=None,
        description=(
            "Papel de negócio quando tipo='numerico' ('valor', 'preco', 'quantidade', "
            "'percentual', 'metrica') ou 'periodo' se for ano/mês categórico. Caso contrário, null."
        ),
    )
    formato_numero: NumberFormat = Field(
        default="neutro",
        description=(
            "'BR' se usar ponto para milhar e vírgula decimal (ex: 1.250,50 ou 50,00); "
            "'US' se usar vírgula para milhar e ponto decimal (ex: 1,250.50); "
            "'neutro' para números puros ou colunas não numéricas."
        ),
    )
    formato_data: DateFormat = Field(
        default="neutro",
        description=(
            "'DMY' para dia/mês/ano (ex: 25/03/2026), 'MDY' para mês/dia/ano (ex: 03/25/2026), "
            "'ISO' para ano-mês-dia (2026-03-25), 'neutro' para datas nativas ou não-datas."
        ),
    )
    confianca: ConfidenceLevel = Field(
        description="Nível de certeza da classificação: 'alta', 'media', 'baixa' ou 'incerta'."
    )
    justificativa: str = Field(
        description="Explicação curta (1 frase) do motivo da classificação."
    )


class SheetSchema(BaseModel):
    linha_cabecalho: int = Field(
        default=0,
        description="Índice 0-based na grade bruta onde está o cabeçalho real da tabela.",
    )
    linhas_ignorar: list[int] = Field(
        default_factory=list,
        description=(
            "Índices 0-based na grade bruta de linhas que NÃO são registros de dados "
            "(ex.: linhas de título acima do cabeçalho ou linhas de 'TOTAL GERAL' no rodapé)."
        ),
    )
    metrica_principal: str | None = Field(
        default=None,
        description="Nome da coluna numérica mais relevante para totalizar no negócio (ex.: faturamento, receita, valor líquido), ou null.",
    )
    coluna_data_principal: str | None = Field(
        default=None,
        description="Nome da coluna de data principal para evolução temporal, ou null.",
    )
    colunas: list[ColumnSchema]


class SchemaValidationResult(BaseModel):
    schema_validado: SheetSchema
    alertas_validacao: list[str]
    colunas_incertas: list[str]
    avisos_unidades_mistas: list[str]


SYSTEM_PROMPT = """Você é um especialista em estruturação de dados corporativos e BI.
Analise a amostra de uma planilha empresarial e infira seu esquema semântico exato.

Regras estritas:
1. Identifique se há linhas de título deslocadas no topo: `linha_cabecalho` deve apontar para o índice 0-based da linha que contém os nomes reais das colunas.
2. Identifique linhas de totalizador no rodapé (ex.: 'TOTAL', 'TOTAL GERAL', 'SUBTOTAL') ou notas de rodapé e inclua seus índices 0-based em `linhas_ignorar`.
3. Classifique cada coluna pelo seu significado empresarial real (mesmo com siglas como VL_LIQ, QTD_EMB, NR_DOC, DT_EMISS, CEP, IBGE):
   - Códigos, matrículas, CEPs, NFs, IDs e números de documento são `identificador` (NUNCA `numerico`, pois não faz sentido somá-los).
   - Preços unitários e tarifas têm `papel='preco'` (não devem ser somados como receita total).
   - Receitas, custos, saldos, faturamento, descontos têm `papel='valor'`.
   - Quantidades físicas, volumes, estoque têm `papel='quantidade'`.
   - Taxas e margens têm `papel='percentual'`.
   - Colunas numéricas que têm textos ocasionais como 'Grátis' ou 'A combinar' ainda são `tipo='numerico'`.
4. Se houver ambiguidade real (ex.: datas onde todos os exemplos têm dia e mês <= 12, ou números como '1,250' sem contexto claro entre BR e US), marque `confianca='incerta'`."""


def _serialize_cell_preview(value: Any, max_len: int = 60) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (int, float, bool)):
        return value
    text = str(value).strip()
    return text[:max_len] + "…" if len(text) > max_len else text


def _shape_signature(value: Any) -> str:
    """Assinatura estrutural neutra (sem palavras-chave) para achar valores fora do padrão."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return "date"
    text = str(value).strip()
    if FORMULA_ERROR_PATTERN.fullmatch(text):
        return "formula_error"
    if re.fullmatch(r"[+-]?(?:R\$\s*)?[\d.,]+%?", text, re.IGNORECASE):
        return "num_text"
    if re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?", text):
        return "date_text"
    return "text"


def build_schema_sample(
    raw_grid: pd.DataFrame,
    header_row: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Constrói o payload mínimo e transparente para envio à API."""
    rng = random.Random(seed)
    top_rows = [
        {"linha": int(idx), "valores": [_serialize_cell_preview(v) for v in raw_grid.iloc[idx].tolist()]}
        for idx in range(min(8, len(raw_grid)))
    ]
    bottom_start = max(0, len(raw_grid) - 4)
    bottom_rows = [
        {"linha": int(idx), "valores": [_serialize_cell_preview(v) for v in raw_grid.iloc[idx].tolist()]}
        for idx in range(bottom_start, len(raw_grid))
    ]

    table = extract_table_with_header(raw_grid, header_row=header_row)
    columns_sample = []
    for position in range(table.shape[1]):
        col_name = str(table.columns[position])
        series = table.iloc[:, position]
        non_null = [
            v for v in series.tolist()
            if v is not None and not (isinstance(v, float) and math.isnan(v)) and str(v).strip() != ""
        ]
        total = len(series)
        null_pct = round((total - len(non_null)) / total * 100, 1) if total else 100.0
        distinct = int(pd.Series(non_null, dtype=object).nunique()) if non_null else 0

        # Até 5 exemplos aleatórios
        if len(non_null) <= 5:
            random_examples = [_serialize_cell_preview(v) for v in non_null]
        else:
            sampled = rng.sample(non_null, 5)
            random_examples = [_serialize_cell_preview(v) for v in sampled]

        # Até 3 exemplos fora do padrão estrutural majoritário (ex.: "Grátis" numa coluna numérica)
        outliers: list[Any] = []
        if non_null:
            signatures = [_shape_signature(v) for v in non_null]
            majority_sig, _ = Counter(signatures).most_common(1)[0]
            seen_outliers: set[str] = set()
            for val, sig in zip(non_null, signatures):
                if sig != majority_sig:
                    preview = _serialize_cell_preview(val)
                    key = str(preview)
                    if key not in seen_outliers:
                        seen_outliers.add(key)
                        outliers.append(preview)
                    if len(outliers) >= 3:
                        break

        columns_sample.append(
            {
                "coluna": col_name,
                "percentual_nulos": null_pct,
                "distintos": distinct,
                "exemplos_aleatorios": random_examples,
                "exemplos_fora_do_padrao": outliers,
            }
        )

    return {
        "total_linhas_brutas": len(raw_grid),
        "linha_cabecalho_analisada": header_row,
        "primeiras_linhas_brutas": top_rows,
        "ultimas_linhas_brutas": bottom_rows,
        "colunas": columns_sample,
    }


def _call_openai_schema(
    sample_payload: dict[str, Any],
    client: Any,
    model: str,
) -> SheetSchema:
    user_prompt = (
        "Analise esta amostra estrutural de planilha e retorne o esquema semântico completo:\n"
        + json.dumps(sample_payload, ensure_ascii=False, indent=2)
    )
    try:
        response = client.responses.parse(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=user_prompt,
            text_format=SheetSchema,
            store=False,
        )
    except AuthenticationError as exc:
        raise SchemaInferenceError(
            "Chave da API OpenAI inválida ou expirada. Verifique OPENAI_API_KEY no .env."
        ) from exc
    except RateLimitError as exc:
        raise SchemaInferenceError(
            "Limite de requisições ou créditos da OpenAI atingido. Verifique seu saldo em Billing."
        ) from exc
    except APIConnectionError as exc:
        raise SchemaInferenceError(
            "Não foi possível conectar à API da OpenAI. Verifique sua conexão com a internet."
        ) from exc
    except APIError as exc:
        raise SchemaInferenceError(f"Erro na API da OpenAI: {exc}") from exc

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise SchemaInferenceError(
            "A IA não retornou um esquema estruturado válido (possível recusa ou resposta incompleta)."
        )
    return parsed


def infer_sheet_schema(
    raw_grid: pd.DataFrame,
    client: Any | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> tuple[SheetSchema, dict[str, Any]]:
    """Executa a inferência semântica via OpenAI. Re-amostra se detectar cabeçalho deslocado."""
    resolved_model = (model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")).strip()
    if client is None:
        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "cole_sua_chave_localmente":
            raise SchemaInferenceError(
                "OPENAI_API_KEY não configurada. Adicione sua chave no .env ou na barra lateral."
            )
        client = OpenAI(api_key=resolved_key)

    sample = build_schema_sample(raw_grid, header_row=0)
    schema = _call_openai_schema(sample, client=client, model=resolved_model)

    # Se a IA detectou cabeçalho deslocado (ex.: linha 3), re-extrai as colunas reais e classifica.
    if 0 < schema.linha_cabecalho < len(raw_grid):
        detected_header = schema.linha_cabecalho
        detected_ignored = list(schema.linhas_ignorar)
        sample = build_schema_sample(raw_grid, header_row=detected_header)
        schema = _call_openai_schema(sample, client=client, model=resolved_model)
        schema.linha_cabecalho = detected_header
        if not schema.linhas_ignorar and detected_ignored:
            schema.linhas_ignorar = detected_ignored

    # Garante que os nomes de colunas do esquema correspondam exatamente aos da tabela extraída.
    table = extract_table_with_header(
        raw_grid,
        header_row=schema.linha_cabecalho,
        ignore_rows=schema.linhas_ignorar,
    )
    actual_cols = [str(c) for c in table.columns]
    inferred_by_name = {c.coluna: c for c in schema.colunas}

    aligned_columns: list[ColumnSchema] = []
    for idx, col_name in enumerate(actual_cols):
        if col_name in inferred_by_name:
            aligned_columns.append(inferred_by_name[col_name])
        elif idx < len(schema.colunas):
            fallback = schema.colunas[idx].model_copy(update={"coluna": col_name})
            aligned_columns.append(fallback)
        else:
            aligned_columns.append(
                ColumnSchema(
                    coluna=col_name,
                    tipo="texto",
                    confianca="incerta",
                    justificativa="Coluna não retornada pela IA; revise manualmente.",
                )
            )
    schema.colunas = aligned_columns
    return schema, sample


# ---------------------------------------------------------------------------
# Validação Matemática (Python prova o que é verificável)
# ---------------------------------------------------------------------------
_SLASH_DATE_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?:\s+.*)?$")
_BR_THOUSANDS_RE = re.compile(r"^[+-]?(?:R\$\s*)?\d{1,3}(?:\.\d{3})+(?:,\d+)?$", re.IGNORECASE)
_US_THOUSANDS_RE = re.compile(r"^[+-]?(?:\$\s*)?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_AMBIGUOUS_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}[.,]\d{3}$")
_MIXED_UNIT_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?\s*([a-zA-ZÀ-ÿ]+)$")


def _validate_date_column(series: pd.Series, col_schema: ColumnSchema) -> str | None:
    """Checa se datas com barra/traço são matematicamente ambíguas (todas <= 12)."""
    if col_schema.formato_data == "ISO":
        return None

    first_parts: list[int] = []
    second_parts: list[int] = []
    for val in series.dropna():
        if isinstance(val, str):
            m = _SLASH_DATE_RE.match(val.strip())
            if m:
                first_parts.append(int(m.group(1)))
                second_parts.append(int(m.group(2)))

    if not first_parts:
        return None

    has_first_gt_12 = any(p > 12 for p in first_parts)
    has_second_gt_12 = any(p > 12 for p in second_parts)

    if has_first_gt_12 and not has_second_gt_12:
        if col_schema.formato_data == "MDY":
            col_schema.formato_data = "DMY"
            return (
                f"Coluna '{col_schema.coluna}': corrigida automaticamente para DMY "
                "(encontrados valores > 12 no primeiro campo)."
            )
        return None

    if has_second_gt_12 and not has_first_gt_12:
        if col_schema.formato_data == "DMY":
            col_schema.formato_data = "MDY"
            return (
                f"Coluna '{col_schema.coluna}': corrigida automaticamente para MDY "
                "(encontrados valores > 12 no segundo campo)."
            )
        return None

    if not has_first_gt_12 and not has_second_gt_12:
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': todas as datas possuem dia e mês ≤ 12. "
            f"Confirme se o formato é {col_schema.formato_data} (DMY = dia/mês, MDY = mês/dia)."
        )
    return None


def _validate_numeric_column(series: pd.Series, col_schema: ColumnSchema) -> str | None:
    """Verifica evidência objetiva de localidade BR vs. US nos textos numéricos."""
    texts = [v.strip() for v in series.dropna() if isinstance(v, str) and v.strip()]
    if not texts:
        return None

    has_br_thousands = any(_BR_THOUSANDS_RE.fullmatch(t) for t in texts)
    has_us_thousands = any(_US_THOUSANDS_RE.fullmatch(t) for t in texts)
    has_comma_decimal = any(re.fullmatch(r"[+-]?(?:R\$\s*)?\d+,\d{1,2}%?", t, re.I) for t in texts)
    has_dot_decimal = any(re.fullmatch(r"[+-]?\d+\.\d{1,2}%?", t) for t in texts)

    if has_br_thousands or (has_comma_decimal and not has_us_thousands):
        if col_schema.formato_numero == "US":
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu formato US, mas os valores "
                "seguem o padrão brasileiro (vírgula decimal). Confirme antes de calcular."
            )
        col_schema.formato_numero = "BR"
        return None

    if has_us_thousands or (has_dot_decimal and not has_comma_decimal and not has_br_thousands):
        if col_schema.formato_numero == "BR" and has_us_thousands:
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu formato BR, mas os valores "
                "seguem o padrão americano (1,250.50). Confirme antes de calcular."
            )
        if col_schema.formato_numero == "neutro":
            col_schema.formato_numero = "US"
        return None

    if any(_AMBIGUOUS_THOUSANDS_RE.fullmatch(t) for t in texts):
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': valores como '1,250' ou '1.250' sem casas "
            "decimais explícitas são ambíguos entre milhar e decimal. Confirme BR ou US."
        )
    return None


def _detect_mixed_units(series: pd.Series, column_name: str) -> str | None:
    """Detecta colunas com unidades mistas anexadas aos números (ex.: '500g' e '1.2kg')."""
    units: set[str] = set()
    matched = 0
    non_null = [v.strip() for v in series.dropna() if isinstance(v, str) and v.strip()]
    if len(non_null) < 2:
        return None
    for text in non_null:
        m = _MIXED_UNIT_RE.fullmatch(text)
        if m:
            matched += 1
            units.add(m.group(1).lower())
    if matched >= 2 and len(units) > 1:
        ordered = ", ".join(sorted(units))
        return (
            f"Coluna '{column_name}' contém unidades mistas ({ordered}). "
            "O sistema não converte unidades automaticamente para evitar suposições."
        )
    return None


def _verify_footer_totals(
    raw_grid: pd.DataFrame,
    schema: SheetSchema,
) -> list[str]:
    """Confirma matematicamente se linhas ignoradas no rodapé batem com a soma acima."""
    messages: list[str] = []
    if not schema.linhas_ignorar:
        return messages

    data_rows = [
        idx for idx in range(schema.linha_cabecalho + 1, len(raw_grid))
        if idx not in set(schema.linhas_ignorar)
    ]
    if not data_rows:
        return messages

    for footer_idx in sorted(schema.linhas_ignorar):
        if footer_idx <= schema.linha_cabecalho or footer_idx >= len(raw_grid):
            continue
        footer_vals = raw_grid.iloc[footer_idx].tolist()
        matched_cols = 0
        for col_idx, f_val in enumerate(footer_vals):
            if not isinstance(f_val, (int, float)) or pd.isna(f_val):
                continue
            col_series = pd.to_numeric(raw_grid.iloc[data_rows, col_idx], errors="coerce")
            if col_series.notna().sum() >= 2:
                expected_sum = float(col_series.sum())
                if math.isclose(float(f_val), expected_sum, rel_tol=0.01, abs_tol=0.01):
                    matched_cols += 1
        if matched_cols > 0:
            messages.append(
                f"Linha {footer_idx + 1} da planilha confirmada matematicamente como "
                f"totalizador ({matched_cols} coluna(s) batem com a soma) e será ignorada."
            )
    return messages


def validate_schema_against_data(
    raw_grid: pd.DataFrame,
    schema: SheetSchema,
) -> SchemaValidationResult:
    """Valida o esquema inferido contra 100% dos dados reais da planilha."""
    validated = schema.model_copy(deep=True)
    alerts: list[str] = []
    mixed_units: list[str] = []

    alerts.extend(_verify_footer_totals(raw_grid, validated))

    table = extract_table_with_header(
        raw_grid,
        header_row=validated.linha_cabecalho,
        ignore_rows=validated.linhas_ignorar,
    )

    for col_schema in validated.colunas:
        if col_schema.coluna not in table.columns:
            continue
        series = table[col_schema.coluna]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]

        if col_schema.tipo != "numerico" and col_schema.papel != "periodo":
            col_schema.papel = None
        elif col_schema.tipo == "numerico" and col_schema.papel is None:
            col_schema.papel = "metrica"

        if col_schema.tipo == "data":
            msg = _validate_date_column(series, col_schema)
            if msg:
                alerts.append(msg)
        elif col_schema.tipo == "numerico":
            msg = _validate_numeric_column(series, col_schema)
            if msg:
                alerts.append(msg)

        unit_warning = _detect_mixed_units(series, col_schema.coluna)
        if unit_warning:
            mixed_units.append(unit_warning)

    uncertain = [
        c.coluna for c in validated.colunas if c.confianca in ("baixa", "incerta")
    ]
    return SchemaValidationResult(
        schema_validado=validated,
        alertas_validacao=alerts,
        colunas_incertas=uncertain,
        avisos_unidades_mistas=mixed_units,
    )