from io import BytesIO

import pandas as pd
import pytest

from data_processor import (
    DataFileError,
    diagnose_dataframe,
    list_excel_sheets,
    load_file,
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
