"""Leitura e diagnóstico inicial de planilhas empresariais.

O módulo preserva os dados originais: nesta etapa ele diagnostica problemas,
mas não corrige, remove ou normaliza registros automaticamente.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd


class DataFileError(Exception):
    """Erro esperado ao ler ou validar um arquivo enviado pelo usuário."""


@dataclass
class DataDiagnostics:
    row_count: int
    column_count: int
    missing_cells: int
    duplicate_rows: int
    empty_columns: list[str]
    column_details: pd.DataFrame
    numeric_summary: pd.DataFrame
    categorical_summary: pd.DataFrame
    warnings: list[str]


SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}


def _read_bytes(file: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(file, (bytes, bytearray)):
        return bytes(file)
    try:
        content = file.getvalue()
    except AttributeError:
        content = file.read()
    if not content:
        raise DataFileError("O arquivo está vazio.")
    return content


def list_excel_sheets(file: bytes | bytearray | BinaryIO) -> list[str]:
    """Retorna os nomes das abas de um arquivo Excel."""
    content = _read_bytes(file)
    try:
        with pd.ExcelFile(BytesIO(content), engine="openpyxl") as workbook:
            if not workbook.sheet_names:
                raise DataFileError("O arquivo Excel não contém abas.")
            return workbook.sheet_names
    except DataFileError:
        raise
    except Exception as exc:
        raise DataFileError(
            "Não foi possível abrir o Excel. Verifique se o arquivo .xlsx é válido."
        ) from exc


def _read_csv(content: bytes) -> pd.DataFrame:
    # UTF-8 é tentado primeiro; cp1252 cobre muitos CSVs exportados no Windows.
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(
                BytesIO(content),
                sep=None,
                engine="python",
                encoding=encoding,
                on_bad_lines="error",
            )
        except pd.errors.EmptyDataError as exc:
            raise DataFileError("O CSV não contém dados.") from exc
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            last_error = exc
            continue
    raise DataFileError(
        "Não foi possível interpretar o CSV. Verifique a codificação, o separador "
        "e se todas as linhas possuem uma estrutura consistente."
    ) from last_error


def load_file(
    file: bytes | bytearray | BinaryIO,
    filename: str,
    sheet_name: str | None = None,
) -> pd.DataFrame:
    """Lê CSV ou XLSX e retorna um DataFrame sem alterar os valores."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataFileError("Formato não suportado. Envie um arquivo .csv ou .xlsx.")

    content = _read_bytes(file)
    if not content:
        raise DataFileError("O arquivo está vazio.")

    try:
        if extension == ".csv":
            dataframe = _read_csv(content)
        else:
            available_sheets = list_excel_sheets(content)
            selected_sheet = sheet_name or available_sheets[0]
            if selected_sheet not in available_sheets:
                raise DataFileError(
                    f"A aba '{selected_sheet}' não existe neste arquivo."
                )
            dataframe = pd.read_excel(
                BytesIO(content), sheet_name=selected_sheet, engine="openpyxl"
            )
    except DataFileError:
        raise
    except Exception as exc:
        raise DataFileError(
            "Não foi possível ler o arquivo. Verifique se ele não está corrompido "
            "e se sua extensão corresponde ao conteúdo."
        ) from exc

    if dataframe.empty and len(dataframe.columns) == 0:
        raise DataFileError("A planilha está vazia ou não possui cabeçalhos.")
    if dataframe.empty:
        raise DataFileError("A planilha possui cabeçalhos, mas não contém registros.")
    if len(dataframe.columns) == 0:
        raise DataFileError("A planilha não possui colunas.")

    return dataframe


def diagnose_dataframe(dataframe: pd.DataFrame) -> DataDiagnostics:
    """Produz diagnóstico estrutural e estatísticas descritivas básicas."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("diagnose_dataframe espera um pandas.DataFrame.")
    if dataframe.empty and len(dataframe.columns) == 0:
        raise DataFileError("Não há dados para diagnosticar.")

    empty_columns = [
        str(column)
        for column in dataframe.columns
        if dataframe[column].isna().all()
        or dataframe[column].astype("string").str.strip().eq("").fillna(True).all()
    ]

    details = []
    for column in dataframe.columns:
        series = dataframe[column]
        details.append(
            {
                "coluna": str(column),
                "tipo": str(series.dtype),
                "valores_preenchidos": int(series.notna().sum()),
                "valores_ausentes": int(series.isna().sum()),
                "valores_distintos": int(series.nunique(dropna=True)),
                "coluna_vazia": str(column) in empty_columns,
            }
        )
    column_details = pd.DataFrame(details)

    numeric = dataframe.select_dtypes(include="number")
    numeric_summary = (
        numeric.describe().T.reset_index(names="coluna")
        if not numeric.empty
        else pd.DataFrame(
            columns=["coluna", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        )
    )

    categorical_columns = dataframe.select_dtypes(
        include=["object", "category", "string", "bool"]
    )
    categorical_rows = []
    for column in categorical_columns.columns:
        counts = categorical_columns[column].value_counts(dropna=True)
        categorical_rows.append(
            {
                "coluna": str(column),
                "valores_distintos": int(categorical_columns[column].nunique(dropna=True)),
                "valor_mais_frequente": str(counts.index[0]) if not counts.empty else None,
                "frequencia": int(counts.iloc[0]) if not counts.empty else 0,
            }
        )
    categorical_summary = pd.DataFrame(
        categorical_rows,
        columns=["coluna", "valores_distintos", "valor_mais_frequente", "frequencia"],
    )

    missing_cells = int(dataframe.isna().sum().sum())
    duplicate_rows = int(dataframe.duplicated().sum())
    warnings: list[str] = []
    if missing_cells:
        warnings.append(f"Foram encontrados {missing_cells} valores ausentes.")
    if duplicate_rows:
        warnings.append(f"Foram encontrados {duplicate_rows} registros duplicados.")
    if empty_columns:
        warnings.append(
            "Colunas completamente vazias ou contendo apenas texto em branco: "
            + ", ".join(empty_columns)
        )
    if dataframe.columns.duplicated().any():
        duplicated_names = dataframe.columns[dataframe.columns.duplicated()].tolist()
        warnings.append(
            "Existem nomes de colunas duplicados: "
            + ", ".join(map(str, duplicated_names))
        )

    return DataDiagnostics(
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        missing_cells=missing_cells,
        duplicate_rows=duplicate_rows,
        empty_columns=empty_columns,
        column_details=column_details,
        numeric_summary=numeric_summary,
        categorical_summary=categorical_summary,
        warnings=warnings,
    )
