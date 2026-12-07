"""Interface inicial do Spreadsheet Intelligence."""
from __future__ import annotations

import streamlit as st

from data_processor import (
    DataFileError,
    diagnose_dataframe,
    list_excel_sheets,
    load_file,
    prepare_dataframe_for_display,
)

st.set_page_config(
    page_title="Spreadsheet Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("Spreadsheet Intelligence")
st.caption(
    "Diagnóstico inicial de planilhas empresariais — vendas, finanças, clientes, "
    "estoque e operações."
)

st.markdown(
    """
    Envie um arquivo **Excel (.xlsx)** ou **CSV (.csv)** para visualizar sua
    estrutura, identificar problemas básicos de qualidade e consultar estatísticas
    descritivas. Nesta versão, os dados originais não são alterados.
    """
)

uploaded_file = st.file_uploader(
    "Selecione uma planilha",
    type=["xlsx", "csv"],
    help="Formatos aceitos: .xlsx e .csv",
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    selected_sheet = None

    if uploaded_file.name.lower().endswith(".xlsx"):
        try:
            sheets = list_excel_sheets(file_bytes)
            if len(sheets) > 1:
                selected_sheet = st.selectbox("Selecione a aba", options=sheets)
            else:
                selected_sheet = sheets[0]
        except DataFileError as error:
            st.error(str(error))
            st.stop()

    try:
        dataframe = load_file(
            file_bytes,
            filename=uploaded_file.name,
            sheet_name=selected_sheet,
        )
        diagnostics = diagnose_dataframe(dataframe)
    except DataFileError as error:
        st.error(str(error))
        st.stop()
    except Exception as error:
        st.error(f"Ocorreu um erro inesperado durante a análise: {error}")
        st.stop()

    st.success("Planilha carregada com sucesso.")

    st.subheader("Resumo da planilha")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Registros", f"{diagnostics.row_count:,}".replace(",", "."))
    metric_columns[1].metric("Colunas", diagnostics.column_count)
    metric_columns[2].metric("Valores ausentes", diagnostics.missing_cells)
    metric_columns[3].metric("Registros duplicados", diagnostics.duplicate_rows)

    st.subheader("Estrutura das colunas")
    st.dataframe(
        diagnostics.column_details,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Pré-visualização dos dados")
    display_dataframe = prepare_dataframe_for_display(dataframe.head(100))
    st.dataframe(display_dataframe, use_container_width=True, hide_index=True)
    st.caption("Exibindo até os primeiros 100 registros. A visualização pode adaptar tipos mistos, mas os dados originais permanecem inalterados.")

    st.subheader("Diagnóstico de qualidade")
    if diagnostics.warnings:
        for warning in diagnostics.warnings:
            st.warning(warning)
    else:
        st.success("Nenhum dos problemas estruturais básicos monitorados foi encontrado.")

    if diagnostics.empty_columns:
        st.info(
            "As colunas vazias foram identificadas, mas não foram removidas. "
            "A decisão de corrigir ou excluir dados será tratada em uma etapa posterior."
        )

    with st.expander("Estatísticas descritivas — colunas numéricas", expanded=True):
        if diagnostics.numeric_summary.empty:
            st.info("Não foram identificadas colunas numéricas.")
        else:
            st.dataframe(
                diagnostics.numeric_summary,
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("Resumo — colunas categóricas"):
        if diagnostics.categorical_summary.empty:
            st.info("Não foram identificadas colunas categóricas.")
        else:
            st.dataframe(
                diagnostics.categorical_summary,
                use_container_width=True,
                hide_index=True,
            )
else:
    st.info("Envie uma planilha para começar.")
    st.markdown(
        """
        **O que esta versão faz**
        - Lê arquivos CSV e Excel.
        - Permite selecionar abas de arquivos Excel.
        - Identifica tipos de colunas, valores ausentes e duplicatas.
        - Apresenta estatísticas descritivas básicas.
        """
    )
