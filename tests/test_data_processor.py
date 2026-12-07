from io import BytesIO

import pandas as pd
import pytest

from data_processor import (
    DataFileError,
    diagnose_dataframe,
    list_excel_sheets,
    load_file,
    prepare_dataframe_for_display,
)


def make_xlsx(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def test_load_csv():
    content = b"produto,quantidade\nCaneta,10\nCaderno,5\n"
    result = load_file(content, "vendas.csv")
    assert result.shape == (2, 2)
    assert result.loc[0, "produto"] == "Caneta"


def test_load_csv_semicolon_and_cp1252():
    content = "cidade;valor\nSão Paulo;12\n".encode("cp1252")
    result = load_file(content, "dados.csv")
    assert result.loc[0, "cidade"] == "São Paulo"


def test_load_excel():
    content = make_xlsx({"Vendas": pd.DataFrame({"valor": [10, 20]})})
    result = load_file(content, "vendas.xlsx")
    assert result["valor"].tolist() == [10, 20]


def test_list_excel_sheets_and_select_sheet():
    content = make_xlsx(
        {
            "Vendas": pd.DataFrame({"valor": [10]}),
            "Despesas": pd.DataFrame({"valor": [5]}),
        }
    )
    assert list_excel_sheets(content) == ["Vendas", "Despesas"]
    result = load_file(content, "empresa.xlsx", sheet_name="Despesas")
    assert result["valor"].tolist() == [5]


def test_missing_duplicates_and_empty_columns():
    frame = pd.DataFrame(
        {
            "valor": [10, 10, None],
            "categoria": ["A", "A", "B"],
            "auxiliar": [None, None, None],
        }
    )
    result = diagnose_dataframe(frame)
    assert result.missing_cells == 4
    assert result.duplicate_rows == 1
    assert result.empty_columns == ["auxiliar"]


def test_column_types_and_basic_statistics():
    frame = pd.DataFrame(
        {"quantidade": [2, 4, 6], "regiao": ["Sul", "Norte", "Sul"]}
    )
    result = diagnose_dataframe(frame)
    details = result.column_details.set_index("coluna")
    assert details.loc["quantidade", "tipo"].startswith("int")
    assert details.loc["regiao", "valores_distintos"] == 2
    assert not result.numeric_summary.empty
    assert not result.categorical_summary.empty


def test_whitespace_only_column_is_empty():
    frame = pd.DataFrame({"produto": ["A", "B", None], "observacao": ["   ", " ", ""]})
    result = diagnose_dataframe(frame)
    assert result.empty_columns == ["observacao"]
    assert any("observacao" in warning for warning in result.warnings)


def test_duplicate_column_names_generate_warning_without_crashing():
    frame = pd.DataFrame([[100, 200], [300, 400]], columns=["valor", "valor"])
    result = diagnose_dataframe(frame)
    assert result.column_count == 2
    assert any("nomes de colunas duplicados" in warning for warning in result.warnings)
    assert len(result.column_details) == 2


def test_categorical_only_dataframe_has_empty_numeric_summary_with_schema():
    frame = pd.DataFrame(
        {"produto": ["Notebook", "Mouse"], "regiao": ["Sudeste", "Sul"]}
    )
    result = diagnose_dataframe(frame)
    assert result.numeric_summary.empty
    assert result.numeric_summary.columns.tolist() == [
        "coluna", "count", "mean", "std", "min", "25%", "50%", "75%", "max"
    ]
    assert not result.categorical_summary.empty


def test_numeric_only_dataframe_has_numeric_summary_and_empty_categorical_summary():
    frame = pd.DataFrame({"quantidade": [1, 2, 3], "faturamento": [10.5, 20.5, 30.5]})
    result = diagnose_dataframe(frame)
    assert not result.numeric_summary.empty
    assert result.categorical_summary.empty
    assert result.categorical_summary.columns.tolist() == [
        "coluna", "valores_distintos", "valor_mais_frequente", "frequencia"
    ]


def test_mixed_python_types_are_reported():
    frame = pd.DataFrame({"quantidade": pd.Series([10, "dez", 20], dtype=object)})
    result = diagnose_dataframe(frame)
    assert any("quantidade" in warning and "tipos" in warning for warning in result.warnings)
    details = result.column_details.iloc[0]
    assert "int" in details["tipos_encontrados"]
    assert "str" in details["tipos_encontrados"]


def test_text_dates_brazilian_numeric_strings_and_formula_errors_are_reported():
    frame = pd.DataFrame(
        {
            "data_venda": ["15/03/2026", "2026-03-16", "17/03/2026"],
            "faturamento": ["1.250,50", "R$ 2.300,00", "500,00"],
            "resultado": ["OK", "#REF!", "#DIV/0!"],
        }
    )
    result = diagnose_dataframe(frame)
    warnings = " ".join(result.warnings)
    assert "datas armazenadas como texto" in warnings
    assert "números armazenados como texto" in warnings
    assert "erros de fórmula/célula" in warnings
    assert "data_venda" in warnings
    assert "faturamento" in warnings
    assert "resultado" in warnings


def test_prepare_dataframe_for_display_converts_mixed_object_column_on_copy():
    frame = pd.DataFrame({"valor": pd.Series([10, "indisponível", 20], dtype=object)})
    display_frame = prepare_dataframe_for_display(frame)
    assert str(display_frame["valor"].dtype) == "string"
    assert frame.iloc[0, 0] == 10
    assert isinstance(frame.iloc[0, 0], int)
    assert display_frame.iloc[0, 0] == "10"


def test_prepare_dataframe_for_display_handles_duplicate_column_names():
    frame = pd.DataFrame([[1, "dois"], [3, 4]], columns=["valor", "valor"])
    display_frame = prepare_dataframe_for_display(frame)
    assert display_frame.shape == (2, 2)
    assert frame.iloc[0, 0] == 1


def test_mixed_dataframe_can_be_serialized_to_arrow():
    pa = pytest.importorskip("pyarrow")
    frame = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "valor": pd.Series([10, "não informado", 30], dtype=object),
        }
    )
    display_frame = prepare_dataframe_for_display(frame)
    table = pa.Table.from_pandas(display_frame, preserve_index=False)
    assert table.num_rows == 3
    assert table.column("valor").to_pylist() == ["10", "não informado", "30"]
    assert isinstance(frame.iloc[0, 1], int)


def test_empty_file_raises():
    with pytest.raises(DataFileError, match="vazio"):
        load_file(b"", "vazio.csv")


def test_invalid_extension_raises():
    with pytest.raises(DataFileError, match="não suportado"):
        load_file(b"abc", "arquivo.txt")


def test_csv_without_rows_raises():
    with pytest.raises(DataFileError):
        load_file(b"coluna_a,coluna_b\n", "sem_registros.csv")


def test_invalid_excel_raises():
    with pytest.raises(DataFileError):
        load_file(b"isto nao e um excel", "invalido.xlsx")


def test_invalid_sheet_raises():
    content = make_xlsx({"Vendas": pd.DataFrame({"valor": [10]})})
    with pytest.raises(DataFileError, match="não existe"):
        load_file(content, "vendas.xlsx", sheet_name="Financeiro")


def test_excel_error_cells_are_preserved_and_diagnosed():
    from openpyxl import Workbook

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["resultado"])
    worksheet["A2"] = "#REF!"
    worksheet["A2"].data_type = "e"
    worksheet["A3"] = "#DIV/0!"
    worksheet["A3"].data_type = "e"
    buffer = BytesIO()
    workbook.save(buffer)

    loaded = load_file(buffer.getvalue(), "erros.xlsx")
    assert loaded["resultado"].tolist() == ["#REF!", "#DIV/0!"]
    result = diagnose_dataframe(loaded)
    assert any("erros de fórmula/célula" in warning for warning in result.warnings)


def test_excel_duplicate_headers_are_preserved_and_diagnosed():
    from openpyxl import Workbook

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["valor", "valor"])
    worksheet.append([10, 20])
    buffer = BytesIO()
    workbook.save(buffer)

    loaded = load_file(buffer.getvalue(), "cabecalhos_duplicados.xlsx")
    assert loaded.columns.tolist() == ["valor", "valor"]
    result = diagnose_dataframe(loaded)
    assert any("nomes de colunas duplicados" in warning for warning in result.warnings)
