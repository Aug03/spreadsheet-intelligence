"""Leitura e diagnóstico inicial de planilhas empresariais.

O módulo preserva os dados originais: nesta etapa ele diagnostica problemas,
mas não corrige, remove ou normaliza registros automaticamente.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd
from openpyxl import load_workbook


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
NUMERIC_SUMMARY_COLUMNS = [
    "coluna", "count", "mean", "std", "min", "25%", "50%", "75%", "max"
]
CATEGORICAL_SUMMARY_COLUMNS = [
    "coluna", "valores_distintos", "valor_mais_frequente", "frequencia"
]
DATE_COLUMN_HINTS = ("data", "date", "dia", "dt_")
DATE_PATTERN = re.compile(
    r"^(?:\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"
)
BRAZILIAN_NUMBER_PATTERN = re.compile(
    r"^(?:R\$\s*)?-?\d{1,3}(?:\.\d{3})+(?:,\d+)?$|^(?:R\$\s*)?-?\d+(?:,\d+)$",
    re.IGNORECASE,
)
FORMULA_ERROR_PATTERN = re.compile(
    r"^#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!|SPILL!|CALC!)$",
    re.IGNORECASE,
)


def _read_bytes(file: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(file, (bytes, bytearray)):
        content = bytes(file)
    else:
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



def _read_excel_sheet(content: bytes, sheet_name: str) -> pd.DataFrame:
    """Lê uma aba preservando cabeçalhos repetidos e células de erro do Excel."""
    workbook = load_workbook(BytesIO(content), data_only=True, read_only=False)
    try:
        worksheet = workbook[sheet_name]
        rows = list(worksheet.iter_rows())
        if not rows:
            return pd.DataFrame()

        header_cells = rows[0]
        headers = [
            cell.value if cell.value is not None else f"Unnamed: {position}"
            for position, cell in enumerate(header_cells)
        ]
        records = []
        for row in rows[1:]:
            values = [cell.value for cell in row]
            # O pandas ignora linhas inteiramente vazias durante read_excel.
            if all(value is None for value in values):
                continue
            records.append(values)
        return pd.DataFrame(records, columns=headers)
    finally:
        workbook.close()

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
            dataframe = _read_excel_sheet(content, selected_sheet)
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


def _is_empty_series(series: pd.Series) -> bool:
    """True quando todos os valores são nulos, vazios ou só espaços."""
    as_text = series.astype("string").str.strip()
    return bool((series.isna() | as_text.eq("").fillna(False)).all())


def _python_type_names(series: pd.Series) -> list[str]:
    names = {
        type(value).__name__
        for value in series.dropna().tolist()
    }
    return sorted(names)


def _looks_like_text_dates(column_name: str, series: pd.Series) -> bool:
    """Detecta datas textuais de forma conservadora, sem converter a coluna."""
    if not any(hint in str(column_name).strip().lower() for hint in DATE_COLUMN_HINTS):
        return False
    values = series.dropna()
    if values.empty:
        return False
    text_values = values[values.map(lambda value: isinstance(value, str))].astype(str).str.strip()
    candidates = text_values[text_values.ne("")]
    if candidates.empty:
        return False
    matches = candidates.map(lambda value: bool(DATE_PATTERN.fullmatch(value)))
    return bool(matches.mean() >= 0.5)


def _looks_like_brazilian_numeric_text(series: pd.Series) -> bool:
    """Detecta strings com convenção numérica brasileira, sem convertê-las."""
    values = series.dropna()
    if values.empty:
        return False
    candidates = values[values.map(lambda value: isinstance(value, str))].astype(str).str.strip()
    if candidates.empty:
        return False
    matches = candidates.map(lambda value: bool(BRAZILIAN_NUMBER_PATTERN.fullmatch(value)))
    return bool(matches.any())


def prepare_dataframe_for_display(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Prepara uma cópia para o Streamlit/Arrow sem alterar o DataFrame original.

    Colunas object com tipos Python diferentes são convertidas para texto apenas
    na cópia de apresentação. Colunas com nomes duplicados também são suportadas.
    """
    display_frame = dataframe.copy(deep=True)
    for position in range(display_frame.shape[1]):
        series = display_frame.iloc[:, position]
        if series.dtype == "object" and len(_python_type_names(series)) > 1:
            display_frame.isetitem(position, series.astype("string"))
    return display_frame


def diagnose_dataframe(dataframe: pd.DataFrame) -> DataDiagnostics:
    """Produz diagnóstico estrutural e estatísticas descritivas básicas."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("diagnose_dataframe espera um pandas.DataFrame.")
    if dataframe.empty and len(dataframe.columns) == 0:
        raise DataFileError("Não há dados para diagnosticar.")

    column_names = [str(column) for column in dataframe.columns]
    empty_positions = [
        position
        for position in range(dataframe.shape[1])
        if _is_empty_series(dataframe.iloc[:, position])
    ]
    empty_columns = [column_names[position] for position in empty_positions]

    details = []
    mixed_type_columns: list[str] = []
    text_date_columns: list[str] = []
    brazilian_numeric_columns: list[str] = []
    formula_error_columns: dict[str, int] = {}

    for position, column in enumerate(dataframe.columns):
        series = dataframe.iloc[:, position]
        type_names = _python_type_names(series)
        if len(type_names) > 1:
            mixed_type_columns.append(str(column))
        if _looks_like_text_dates(str(column), series):
            text_date_columns.append(str(column))
        if _looks_like_brazilian_numeric_text(series):
            brazilian_numeric_columns.append(str(column))

        non_null_text = series.dropna().astype(str).str.strip()
        error_count = sum(
            1 for value in non_null_text if FORMULA_ERROR_PATTERN.fullmatch(value)
        )
        if error_count:
            formula_error_columns[str(column)] = error_count

        details.append(
            {
                "coluna": str(column),
                "tipo": str(series.dtype),
                "tipos_encontrados": ", ".join(type_names) if type_names else "—",
                "valores_preenchidos": int(series.notna().sum()),
                "valores_ausentes": int(series.isna().sum()),
                "valores_distintos": int(series.nunique(dropna=True)),
                "coluna_vazia": position in empty_positions,
            }
        )
    column_details = pd.DataFrame(details)

    numeric_positions = [
        position
        for position in range(dataframe.shape[1])
        if pd.api.types.is_numeric_dtype(dataframe.iloc[:, position].dtype)
    ]
    numeric = dataframe.iloc[:, numeric_positions]
    if numeric.shape[1]:
        # describe() pode aceitar nomes repetidos; renomeamos apenas a cópia.
        numeric_for_summary = numeric.copy()
        numeric_for_summary.columns = [column_names[p] for p in numeric_positions]
        numeric_summary = numeric_for_summary.describe().T.reset_index(names="coluna")
        numeric_summary = numeric_summary.reindex(columns=NUMERIC_SUMMARY_COLUMNS)
    else:
        numeric_summary = pd.DataFrame(columns=NUMERIC_SUMMARY_COLUMNS)

    categorical_rows = []
    for position, column in enumerate(dataframe.columns):
        series = dataframe.iloc[:, position]
        if (
            pd.api.types.is_object_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or pd.api.types.is_bool_dtype(series.dtype)
        ):
            counts = series.value_counts(dropna=True)
            categorical_rows.append(
                {
                    "coluna": str(column),
                    "valores_distintos": int(series.nunique(dropna=True)),
                    "valor_mais_frequente": str(counts.index[0]) if not counts.empty else None,
                    "frequencia": int(counts.iloc[0]) if not counts.empty else 0,
                }
            )
    categorical_summary = pd.DataFrame(
        categorical_rows, columns=CATEGORICAL_SUMMARY_COLUMNS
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

    duplicated_names = dataframe.columns[dataframe.columns.duplicated()].tolist()
    if len(duplicated_names):
        warnings.append(
            "Existem nomes de colunas duplicados: "
            + ", ".join(map(str, dict.fromkeys(duplicated_names)))
        )
    if mixed_type_columns:
        warnings.append(
            "Possíveis inconsistências de tipos (mais de um tipo de valor na coluna): "
            + ", ".join(dict.fromkeys(mixed_type_columns))
        )
    if text_date_columns:
        warnings.append(
            "Possíveis datas armazenadas como texto: "
            + ", ".join(dict.fromkeys(text_date_columns))
        )
    if brazilian_numeric_columns:
        warnings.append(
            "Possíveis números armazenados como texto no formato brasileiro: "
            + ", ".join(dict.fromkeys(brazilian_numeric_columns))
        )
    if formula_error_columns:
        descriptions = [
            f"{column} ({count})" for column, count in formula_error_columns.items()
        ]
        warnings.append(
            "Foram encontrados possíveis erros de fórmula/célula: "
            + ", ".join(descriptions)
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
