"""Interface completa do Spreadsheet Intelligence (Arquitetura Híbrida)."""
from __future__ import annotations

import hashlib
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analyzer import analyze_dataframe
from data_processor import (
    DataFileError,
    diagnose_dataframe,
    extract_table_with_header,
    list_excel_sheets,
    load_raw_grid,
    prepare_dataframe_for_display,
)
from executive_report import (
    ExecutiveReportError,
    format_executive_report_markdown,
    generate_executive_report,
    generate_executive_report_pdf,
)
from schema_inference import (
    ColumnSchema,
    SchemaInferenceError,
    SheetSchema,
    build_schema_sample,
    infer_sheet_schema,
    validate_schema_against_data,
)

load_dotenv()

SEVERITY_LABEL = {"alta": "🔴 Alta", "media": "🟡 Média", "baixa": "🔵 Baixa"}
MAX_ROWS_SHOWN = 200

TIPO_OPTIONS = [
    "numerico",
    "data",
    "categorico",
    "identificador",
    "texto",
    "booleano",
    "vazio",
]
PAPEL_OPTIONS = ["(nenhum)", "valor", "preco", "quantidade", "percentual", "metrica", "periodo"]
FORMATO_NUM_OPTIONS = ["BR", "US", "neutro"]
FORMATO_DATA_OPTIONS = ["DMY", "MDY", "ISO", "neutro"]


def format_number(value: float) -> str:
    number = float(value)
    text = f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def _file_signature(file_bytes: bytes, sheet_name: str | None) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"{digest}:{sheet_name or 'csv'}"


st.set_page_config(
    page_title="Spreadsheet Intelligence",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Barra lateral — Configuração da API
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuração da IA")
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    has_env_key = bool(env_key and env_key != "cole_sua_chave_localmente")

    if has_env_key:
        st.success("OPENAI_API_KEY carregada do .env")
        api_key_input = env_key
    else:
        api_key_input = st.text_input(
            "OPENAI_API_KEY",
            type="password",
            placeholder="sk-proj-...",
            help="Você também pode salvar no arquivo .env na raiz do projeto.",
        ).strip()

    model_input = st.text_input(
        "Modelo OpenAI",
        value=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
    ).strip()

    st.caption(
        "Privacidade: todas as chamadas usam `store=False` e enviam apenas "
        "uma amostra mínima na etapa de esquema e o JSON agregado no relatório."
    )

st.title("Spreadsheet Intelligence")
st.caption(
    "Arquitetura híbrida: inferência semântica com IA, validação humana/matemática, "
    "cálculo determinístico em Python e relatório executivo auditado."
)

uploaded_file = st.file_uploader(
    "1. Selecione uma planilha (.xlsx ou .csv)",
    type=["xlsx", "csv"],
)

if uploaded_file is None:
    st.info("Envie uma planilha para iniciar o fluxo de análise.")
    st.stop()

file_bytes = uploaded_file.getvalue()
selected_sheet = None

if uploaded_file.name.lower().endswith(".xlsx"):
    try:
        sheets = list_excel_sheets(file_bytes)
        selected_sheet = (
            st.selectbox("Selecione a aba", options=sheets)
            if len(sheets) > 1
            else sheets[0]
        )
    except DataFileError as error:
        st.error(str(error))
        st.stop()

try:
    raw_grid = load_raw_grid(
        file_bytes, filename=uploaded_file.name, sheet_name=selected_sheet
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

sig = _file_signature(file_bytes, selected_sheet)

with st.expander("Pré-visualização da grade bruta do arquivo (primeiras 15 linhas)", expanded=False):
    st.dataframe(
        prepare_dataframe_for_display(raw_grid.head(15)),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Etapa 2 — Inferência Semântica via IA + Confirmação do Usuário
# ---------------------------------------------------------------------------
st.divider()
st.header("2. Interpretação Semântica e Validação do Esquema")

preview_payload = build_schema_sample(raw_grid, header_row=0)
with st.expander("Transparência: ver amostra exata enviada à OpenAI (store=False)"):
    st.caption(
        "Apenas estes metadados e exemplos reduzidos saem da sua máquina para classificar as colunas."
    )
    st.json(preview_payload, expanded=False)

schema_cache_key = f"schema_result:{sig}"
col_btn1, col_btn2 = st.columns([2, 1])

with col_btn1:
    run_ai_schema = st.button(
        "Classificar colunas com IA (gpt-5.4-mini)",
        type="primary",
        disabled=not bool(api_key_input),
    )
with col_btn2:
    if schema_cache_key in st.session_state and st.button("Reclassificar com IA"):
        del st.session_state[schema_cache_key]
        run_ai_schema = True

if not api_key_input:
    st.warning(
        "Configure `OPENAI_API_KEY` no arquivo `.env` ou na barra lateral para inferir o esquema automaticamente."
    )

if run_ai_schema:
    with st.spinner("Consultando OpenAI e validando regras matemáticas..."):
        try:
            inferred, _ = infer_sheet_schema(
                raw_grid, model=model_input, api_key=api_key_input
            )
            validation = validate_schema_against_data(raw_grid, inferred)
            st.session_state[schema_cache_key] = validation
        except (SchemaInferenceError, DataFileError) as error:
            st.error(str(error))

if schema_cache_key not in st.session_state:
    st.info("Clique em **Classificar colunas com IA** para identificar os tipos e papéis das colunas.")
    st.stop()

validation = st.session_state[schema_cache_key]
current_schema: SheetSchema = validation.schema_validado

for alert in validation.alertas_validacao:
    st.warning(f"Validação matemática: {alert}")
for unit_warn in validation.avisos_unidades_mistas:
    st.info(unit_warn)

st.subheader("Revise e confirme o esquema antes dos cálculos")
if validation.colunas_incertas:
    st.warning(
        "Colunas marcadas como **incerta** ou **baixa** confiança exigem sua confirmação: "
        + ", ".join(validation.colunas_incertas)
    )

cfg_c1, cfg_c2 = st.columns(2)
with cfg_c1:
    edited_header_row = st.number_input(
        "Linha do cabeçalho (0 = primeira linha)",
        min_value=0,
        max_value=max(0, len(raw_grid) - 2),
        value=int(current_schema.linha_cabecalho),
        step=1,
    )
with cfg_c2:
    ignored_str_default = ", ".join(str(i) for i in current_schema.linhas_ignorar)
    edited_ignored_str = st.text_input(
        "Índices de linhas a ignorar (ex.: rodapé de total, separados por vírgula)",
        value=ignored_str_default,
    )

parsed_ignored: list[int] = []
for token in edited_ignored_str.split(","):
    token = token.strip()
    if token.isdigit():
        parsed_ignored.append(int(token))

try:
    working_table = extract_table_with_header(
        raw_grid, header_row=int(edited_header_row), ignore_rows=parsed_ignored
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

existing_map = {c.coluna: c for c in current_schema.colunas}
editor_rows = []
for col in working_table.columns:
    col_str = str(col)
    c_obj = existing_map.get(col_str)
    editor_rows.append(
        {
            "coluna": col_str,
            "confianca": c_obj.confianca if c_obj else "incerta",
            "tipo": c_obj.tipo if c_obj else "texto",
            "papel": (c_obj.papel or "(nenhum)") if c_obj else "(nenhum)",
            "formato_numero": c_obj.formato_numero if c_obj else "neutro",
            "formato_data": c_obj.formato_data if c_obj else "neutro",
            "justificativa": c_obj.justificativa if c_obj else "Revise manualmente.",
        }
    )

edited_df = st.data_editor(
    pd.DataFrame(editor_rows),
    use_container_width=True,
    hide_index=True,
    disabled=["coluna", "confianca", "justificativa"],
    column_config={
        "tipo": st.column_config.SelectboxColumn("Tipo", options=TIPO_OPTIONS, required=True),
        "papel": st.column_config.SelectboxColumn("Papel de Negócio", options=PAPEL_OPTIONS, required=True),
        "formato_numero": st.column_config.SelectboxColumn("Formato Número", options=FORMATO_NUM_OPTIONS, required=True),
        "formato_data": st.column_config.SelectboxColumn("Formato Data", options=FORMATO_DATA_OPTIONS, required=True),
    },
)

# Reconstrói SheetSchema a partir da tabela editada pelo usuário
confirmed_columns: list[ColumnSchema] = []
for _, row in edited_df.iterrows():
    papel_val = None if row["papel"] == "(nenhum)" else row["papel"]
    if row["tipo"] != "numerico" and papel_val != "periodo":
        papel_val = None
    confirmed_columns.append(
        ColumnSchema(
            coluna=row["coluna"],
            tipo=row["tipo"],
            papel=papel_val,
            formato_numero=row["formato_numero"],
            formato_data=row["formato_data"],
            confianca="alta",
            justificativa=row["justificativa"],
        )
    )

numeric_choices = [c.coluna for c in confirmed_columns if c.tipo == "numerico"]
date_choices = [c.coluna for c in confirmed_columns if c.tipo == "data"]

m_col1, m_col2 = st.columns(2)
with m_col1:
    default_metric_idx = (
        numeric_choices.index(current_schema.metrica_principal)
        if current_schema.metrica_principal in numeric_choices
        else 0
    )
    selected_primary_metric = (
        st.selectbox("Métrica principal para indicadores e gráficos", options=numeric_choices, index=default_metric_idx)
        if numeric_choices
        else None
    )
with m_col2:
    default_date_idx = (
        date_choices.index(current_schema.coluna_data_principal)
        if current_schema.coluna_data_principal in date_choices
        else 0
    )
    selected_primary_date = (
        st.selectbox("Coluna de data principal (série temporal)", options=date_choices, index=default_date_idx)
        if date_choices
        else None
    )

confirmed_schema = SheetSchema(
    linha_cabecalho=int(edited_header_row),
    linhas_ignorar=parsed_ignored,
    metrica_principal=selected_primary_metric,
    coluna_data_principal=selected_primary_date,
    colunas=confirmed_columns,
)

# ---------------------------------------------------------------------------
# Etapa 3 — Cálculo Determinístico & Dashboard Interativo (Python)
# ---------------------------------------------------------------------------
st.divider()
st.header("3. Estatísticas Determinísticas e Dashboard")

try:
    diagnostics = diagnose_dataframe(working_table)
    report = analyze_dataframe(
        working_table,
        schema=confirmed_schema,
        extra_warnings=validation.avisos_unidades_mistas,
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

summary = report.resumo
kpis = [
    ("Registros válidos", f"{summary['registros']:,}".replace(",", "."), None),
    ("Colunas analisadas", str(summary["colunas"]), None),
    ("Anomalias detectadas", str(len(report.anomalias)), None),
]
primary = summary["metrica_principal"]
if primary:
    metric_entry = next(
        (m for m in report.indicadores["metricas"] if m["coluna"] == primary), None
    )
    if metric_entry and "total" in metric_entry:
        kpis.insert(0, (f"Total — {primary}", format_number(metric_entry["total"]), None))
    elif metric_entry:
        kpis.insert(0, (f"Média — {primary}", format_number(metric_entry["media"]), None))

if summary["periodo_inicio"] is not None:
    period_str = f"{summary['periodo_inicio']:%d/%m/%Y} a {summary['periodo_fim']:%d/%m/%Y}"
    kpis.append(("Período", period_str, f"Coluna: {summary['coluna_data_principal']}"))

for slot, (label, val, help_txt) in zip(st.columns(len(kpis)), kpis):
    slot.metric(label, val, help=help_txt)

tab_dash, tab_anom, tab_data = st.tabs(
    ["Dashboard & Indicadores", "Anomalias e Qualidade", "Dados Limpos & JSON"]
)

with tab_dash:
    if report.indicadores["metricas"]:
        st.subheader("Indicadores Numéricos")
        st.dataframe(
            pd.DataFrame(report.indicadores["metricas"]),
            use_container_width=True,
            hide_index=True,
        )

    time_series = report.indicadores["serie_temporal"]
    if time_series:
        st.subheader(f"Evolução Mensal — {time_series['operacao']} de {time_series['metrica']}")
        ts_df = pd.DataFrame(time_series["periodos"])
        st.line_chart(ts_df.set_index("periodo")["valor"])
        change = time_series["variacao_ultimo_periodo_percentual"]
        if change is not None:
            st.caption(f"Variação do último mês frente ao anterior: {change:+.1f}%.")
        if time_series["ultimo_periodo_pode_estar_incompleto"]:
            st.caption("Aviso: o último mês não vai até o último dia do calendário e pode estar incompleto.")

    if report.indicadores["por_categoria"]:
        st.subheader("Rankings por Categoria")
        for ranking in report.indicadores["por_categoria"]:
            col_left, col_right = st.columns([1, 1])
            top_df = pd.DataFrame(ranking["principais"])
            with col_left:
                st.markdown(f"**{ranking['coluna']}** ({ranking['operacao']} de `{ranking['metrica']}`)")
                st.dataframe(top_df, use_container_width=True, hide_index=True)
            with col_right:
                if not top_df.empty:
                    st.bar_chart(top_df.set_index("categoria")["valor"])

with tab_anom:
    if diagnostics.warnings or report.avisos_qualidade:
        for warn in dict.fromkeys(diagnostics.warnings + report.avisos_qualidade):
            st.warning(warn)

    if report.anomalias:
        st.caption("Clique em uma anomalia para inspecionar os registros exatos da planilha.")
        for anomaly in report.anomalias:
            label = f"{SEVERITY_LABEL[anomaly['gravidade']]} · {anomaly['descricao']}"
            affected = report.registros_afetados(anomaly)
            if affected is None:
                st.markdown(label)
                continue
            with st.expander(label):
                if anomaly["tipo"] == "outlier_iqr":
                    st.caption(
                        f"Intervalo esperado (IQR): {format_number(anomaly['limite_inferior'])} "
                        f"a {format_number(anomaly['limite_superior'])}."
                    )
                st.dataframe(
                    prepare_dataframe_for_display(affected.head(MAX_ROWS_SHOWN)),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.success("Nenhuma anomalia relevante detectada.")

with tab_data:
    st.subheader("Cópia limpa utilizada nos cálculos")
    st.dataframe(
        prepare_dataframe_for_display(report.dataframe.head(100)),
        use_container_width=True,
        hide_index=True,
    )
    if report.conversoes:
        with st.expander(f"Log de conversões ({len(report.conversoes)})"):
            st.dataframe(
                pd.DataFrame(report.conversoes)
                .drop(columns="_registros", errors="ignore")
                .astype(str),
                use_container_width=True,
                hide_index=True,
            )
    with st.expander("JSON compacto enviado ao Relatório Executivo"):
        st.json(report.to_dict(), expanded=False)

# ---------------------------------------------------------------------------
# Etapa 4 — Relatório Executivo com IA (Insights Auditados)
# ---------------------------------------------------------------------------
st.divider()
st.header("4. Relatório Executivo (Insights com IA)")
st.caption(
    "Envia exclusivamente o JSON de estatísticas agregadas (nunca as linhas brutas) "
    "e audita matematicamente todos os números citados."
)

exec_cache_key = f"exec_report:{sig}:{hash(report.to_json(indent=None))}"

if st.button("Gerar Relatório Executivo", type="primary", disabled=not bool(api_key_input)):
    with st.spinner("Redigindo relatório executivo e auditando números..."):
        try:
            audited = generate_executive_report(
                report, model=model_input, api_key=api_key_input
            )
            st.session_state[exec_cache_key] = audited
        except ExecutiveReportError as error:
            st.error(str(error))

if exec_cache_key in st.session_state:
    audited = st.session_state[exec_cache_key]
    if audited.auditoria_aprovada:
        st.success("Auditoria numérica aprovada: 100% dos números citados conferem com os cálculos em Python.")
    else:
        st.warning(
            "Auditoria numérica: os seguintes valores citados não foram encontrados literalmente no JSON: "
            + ", ".join(str(n) for n in audited.numeros_nao_encontrados)
        )

    md_text = format_executive_report_markdown(audited)
    st.markdown(md_text)

    pdf_bytes = generate_executive_report_pdf(audited, report=report)
    st.download_button(
        label="Baixar Relatório Executivo (.pdf)",
        data=pdf_bytes,
        file_name="relatorio_executivo.pdf",
        mime="application/pdf",
    )