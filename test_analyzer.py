import json
from datetime import datetime
from io import BytesIO

import pandas as pd
import pytest

from analyzer import analyze_dataframe, parse_number
from data_processor import DataFileError, load_file

REGIOES = ["Sul", "Norte", "Sudeste"]
PRODUTOS = ["Notebook", "Mouse", "Teclado", "Monitor"]


def br(value: float) -> str:
    """Formata número no padrão brasileiro: 1250.5 -> '1.250,50'."""
    text = f"{value:,.2f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def faturamento(i: int) -> float:
    return 1000 + 50 * i


def make_sales_frame(n: int = 24) -> pd.DataFrame:
    """Vendas de jan a mar/2026 com datas mistas e valores em texto brasileiro."""
    rows = []
    for i in range(n):
        month, day = 1 + i // 8, 1 + (i % 8) * 3
        data = f"{day:02d}/{month:02d}/2026" if i % 2 == 0 else f"2026-{month:02d}-{day:02d}"
        rows.append(
            {
                "id_pedido": 1000 + i,
                "data_venda": data,
                "regiao": REGIOES[i % 3],
                "produto": PRODUTOS[i % 4],
                "quantidade": 1 + i % 5,
                "preco_unitario": 100.0 + i,
                "faturamento": br(faturamento(i)),
            }
        )
    return pd.DataFrame(rows)


def find(items, **conditions):
    return [
        item for item in items
        if all(item.get(key) == value for key, value in conditions.items())
    ]


def profile(report, column):
    return next(p for p in report.colunas if p.coluna == column)


# --- parse_number ---------------------------------------------------------

def test_parse_number_variants():
    assert parse_number("1.250,50") == 1250.5
    assert parse_number("R$ 2.300,00") == 2300.0
    assert parse_number("500,00") == 500.0
    assert parse_number("-R$ 1.000,00") == -1000.0
    assert parse_number("(1.000,00)") == -1000.0
    assert parse_number("12.5") == 12.5
    assert parse_number("15%") == 15.0
    assert parse_number(10) == 10.0
    assert parse_number("abc") is None
    assert parse_number("") is None
    assert parse_number(True) is None
    assert parse_number(None) is None


# --- conversões e tipos ---------------------------------------------------

def test_brazilian_text_is_converted_on_a_copy_only():
    frame = make_sales_frame()
    report = analyze_dataframe(frame)
    assert pd.api.types.is_numeric_dtype(report.dataframe["faturamento"])
    assert report.dataframe["faturamento"].sum() == sum(faturamento(i) for i in range(24))
    assert frame.loc[0, "faturamento"] == "1.000,00"  # original intacto
    assert find(report.conversoes, coluna="faturamento", conversao="texto_para_numero")


def test_mixed_date_formats_are_parsed_day_first_and_iso():
    report = analyze_dataframe(make_sales_frame())
    dates = report.dataframe["data_venda"]
    assert pd.api.types.is_datetime64_any_dtype(dates)
    assert dates.notna().all()
    assert dates.iloc[0] == pd.Timestamp("2026-01-01")   # texto dd/mm/aaaa
    assert dates.iloc[1] == pd.Timestamp("2026-01-04")   # texto ISO
    assert dates.iloc[16] == pd.Timestamp("2026-03-01")


def test_column_types_and_roles():
    report = analyze_dataframe(make_sales_frame())
    assert (profile(report, "id_pedido").tipo, profile(report, "id_pedido").papel) == ("identificador", None)
    assert profile(report, "regiao").tipo == "categorico"
    assert profile(report, "data_venda").tipo == "data"
    assert profile(report, "quantidade").papel == "quantidade"
    assert profile(report, "preco_unitario").papel == "preco"
    assert profile(report, "faturamento").papel == "valor"
    assert report.resumo["metrica_principal"] == "faturamento"
    assert report.resumo["coluna_data_principal"] == "data_venda"


def test_codes_with_leading_zeros_are_not_converted_to_numbers():
    frame = pd.DataFrame({"cliente": ["A", "B", "C"], "cpf": ["00123", "04567", "00089"]})
    report = analyze_dataframe(frame)
    assert profile(report, "cpf").tipo == "identificador"
    assert report.dataframe["cpf"].tolist() == ["00123", "04567", "00089"]


def test_sequential_price_is_a_metric_but_row_counter_is_an_identifier():
    frame = pd.DataFrame(
        {"n": [1, 2, 3, 4, 5, 6], "preco_unitario": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]}
    )
    report = analyze_dataframe(frame)
    assert profile(report, "n").tipo == "identificador"
    assert profile(report, "preco_unitario").tipo == "numerico"


def test_unit_cost_is_not_summed_and_stock_becomes_primary_metric():
    frame = pd.DataFrame(
        {"Produto": ["A", "B", "C"], "Custo Unit.": [10.0, 20.0, 30.0], "Estoque Atual": [5, 0, 8]}
    )
    report = analyze_dataframe(frame)
    assert profile(report, "Custo Unit.").papel == "preco"
    assert report.resumo["metrica_principal"] == "Estoque Atual"


def test_numeric_period_columns_become_categories():
    frame = pd.DataFrame({"ano": [2025, 2025, 2026], "mes": [11, 12, 1], "receita": [10.0, 20.0, 30.0]})
    report = analyze_dataframe(frame)
    assert profile(report, "ano").tipo == "categorico"
    assert profile(report, "ano").papel == "periodo"
    assert report.dataframe["ano"].tolist() == ["2025", "2025", "2026"]
    assert report.resumo["metrica_principal"] == "receita"


def test_duplicate_column_names_are_renamed_without_crashing():
    frame = pd.DataFrame([[100, 200], [300, 400]], columns=["valor", "valor"])
    report = analyze_dataframe(frame)
    assert [p.coluna for p in report.colunas] == ["valor", "valor_2"]
    assert find(report.conversoes, coluna="valor_2", conversao="nome_duplicado_renomeado")


# --- indicadores ----------------------------------------------------------

def test_metric_totals_only_for_summable_roles():
    report = analyze_dataframe(make_sales_frame())
    metrics = {m["coluna"]: m for m in report.indicadores["metricas"]}
    assert metrics["faturamento"]["total"] == sum(faturamento(i) for i in range(24))
    assert metrics["quantidade"]["total"] == sum(1 + i % 5 for i in range(24))
    assert "total" not in metrics["preco_unitario"]
    assert "id_pedido" not in metrics


def test_category_ranking_sums_and_shares():
    report = analyze_dataframe(make_sales_frame())
    ranking = find(report.indicadores["por_categoria"], coluna="regiao")[0]
    expected = {r: 0.0 for r in REGIOES}
    for i in range(24):
        expected[REGIOES[i % 3]] += faturamento(i)
    best = max(expected, key=expected.get)
    assert ranking["metrica"] == "faturamento"
    assert ranking["principais"][0]["categoria"] == best
    assert ranking["principais"][0]["valor"] == expected[best]
    shares = sum(item["participacao_percentual"] for item in ranking["principais"])
    assert shares == pytest.approx(100.0)
    assert ranking["demais"]["categorias"] == 0


def test_monthly_time_series():
    report = analyze_dataframe(make_sales_frame())
    series = report.indicadores["serie_temporal"]
    assert [p["periodo"] for p in series["periodos"]] == ["2026-01", "2026-02", "2026-03"]
    assert series["periodos"][0]["valor"] == sum(faturamento(i) for i in range(8))
    assert series["melhor_periodo"] == "2026-03"
    assert series["variacao_ultimo_periodo_percentual"] > 0
    assert series["ultimo_periodo_pode_estar_incompleto"] is True  # última data: 22/03


def test_time_series_fills_gap_months_with_zero():
    frame = pd.DataFrame(
        {"data": ["01/01/2026", "15/03/2026", "20/03/2026"], "receita": [100.0, 50.0, 50.0]}
    )
    series = analyze_dataframe(frame).indicadores["serie_temporal"]
    assert [p["valor"] for p in series["periodos"]] == [100, 0, 100]


def test_categorical_only_frame_uses_counts_and_has_no_time_series():
    frame = pd.DataFrame({"produto": ["A", "A", "B"], "regiao": ["Sul", "Sul", "Norte"]})
    report = analyze_dataframe(frame)
    assert report.indicadores["metricas"] == []
    assert report.indicadores["serie_temporal"] is None
    ranking = find(report.indicadores["por_categoria"], coluna="produto")[0]
    assert ranking["operacao"] == "contagem"
    assert ranking["principais"][0] == {
        "categoria": "A", "valor": 2.0, "registros": 2, "participacao_percentual": pytest.approx(66.666, rel=1e-3),
    }


# --- anomalias ------------------------------------------------------------

def test_outlier_is_detected_with_record_position():
    frame = make_sales_frame()
    frame.loc[5, "faturamento"] = "R$ 900.000,00"
    report = analyze_dataframe(frame)
    outliers = find(report.anomalias, tipo="outlier_iqr", coluna="faturamento")
    assert len(outliers) == 1
    assert outliers[0]["quantidade"] == 1
    assert outliers[0]["gravidade"] == "media"
    assert outliers[0]["exemplos"][0] == {"registro": 6, "valor": 900000.0}


def test_no_outliers_in_regular_data_and_small_samples_are_skipped():
    assert not find(analyze_dataframe(make_sales_frame()).anomalias, tipo="outlier_iqr")
    tiny = pd.DataFrame({"receita": [1.0, 2.0, 3.0, 1000.0]})
    assert not find(analyze_dataframe(tiny).anomalias, tipo="outlier_iqr")


def test_formula_errors_become_missing_and_are_reported():
    frame = make_sales_frame()
    frame.loc[2, "faturamento"] = "#DIV/0!"
    frame.loc[3, "faturamento"] = "#REF!"
    report = analyze_dataframe(frame)
    assert report.dataframe["faturamento"].isna().sum() == 2
    assert pd.api.types.is_numeric_dtype(report.dataframe["faturamento"])
    errors = find(report.anomalias, tipo="erro_formula", coluna="faturamento")
    assert errors[0]["quantidade"] == 2
    assert errors[0]["gravidade"] == "alta"


def test_unconvertible_values_are_reported():
    frame = make_sales_frame()
    frame.loc[4, "faturamento"] = "indisponível"
    report = analyze_dataframe(frame)
    issue = find(report.anomalias, tipo="valores_nao_convertidos", coluna="faturamento")[0]
    assert issue["quantidade"] == 1
    assert issue["exemplos"] == ["indisponível"]


def test_negative_quantity_duplicates_and_missing_are_flagged():
    frame = make_sales_frame()
    frame.loc[0, "quantidade"] = -3
    frame["observacao"] = [None] * 19 + ["ok"] * 5
    frame = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)       # duplicata (25 linhas, 80% ausente)
    report = analyze_dataframe(frame)
    assert find(report.anomalias, tipo="valores_negativos", coluna="quantidade")
    assert find(report.anomalias, tipo="linhas_duplicadas")[0]["quantidade"] == 1
    missing = find(report.anomalias, tipo="muitos_ausentes", coluna="observacao")[0]
    assert missing["gravidade"] == "alta"


def test_empty_column_and_severity_order():
    frame = make_sales_frame()
    frame["vazia"] = "   "
    frame.loc[2, "faturamento"] = "#N/A"
    report = analyze_dataframe(frame)
    assert profile(report, "vazia").tipo == "vazio"
    assert find(report.anomalias, tipo="coluna_vazia", coluna="vazia")
    order = {"alta": 0, "media": 1, "baixa": 2}
    severities = [order[a["gravidade"]] for a in report.anomalias]
    assert severities == sorted(severities)


# --- contrato de saída ----------------------------------------------------

def test_report_is_strictly_json_serializable():
    frame = make_sales_frame()
    frame.loc[2, "faturamento"] = "#DIV/0!"
    frame.loc[5, "faturamento"] = "R$ 900.000,00"
    frame.loc[7, "data_venda"] = None
    report = analyze_dataframe(frame)
    payload = json.loads(report.to_json())  # allow_nan=False: NaN quebraria aqui
    assert payload["resumo"]["registros"] == 24
    assert set(payload) == {
        "resumo", "colunas", "conversoes", "indicadores", "anomalias", "avisos_qualidade"
    }
    assert payload["indicadores"]["serie_temporal"]["registros_sem_data"] == 1
    assert len(report.to_json(indent=None)) < 20_000  # resumo compacto para a IA


def test_input_dataframe_is_not_mutated():
    frame = make_sales_frame()
    snapshot = frame.copy(deep=True)
    analyze_dataframe(frame)
    pd.testing.assert_frame_equal(frame, snapshot)


def test_empty_dataframe_raises():
    with pytest.raises(DataFileError):
        analyze_dataframe(pd.DataFrame())


def test_non_dataframe_raises_type_error():
    with pytest.raises(TypeError):
        analyze_dataframe([1, 2, 3])


# --- integração com a leitura de arquivos ---------------------------------

def test_end_to_end_excel_with_real_dates_and_text_numbers():
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Data da Venda", "Cliente", "Valor Total", "Qtd"])
    for i in range(12):
        sheet.append([datetime(2026, 1 + i // 4, 5 + i), f"Cliente {i % 3}", br(500 + 10 * i), 1 + i % 3])
    buffer = BytesIO()
    workbook.save(buffer)

    loaded = load_file(buffer.getvalue(), "vendas.xlsx")
    report = analyze_dataframe(loaded)

    assert profile(report, "Data da Venda").tipo == "data"
    assert profile(report, "Valor Total").papel == "valor"
    assert profile(report, "Qtd").papel == "quantidade"
    assert report.resumo["metrica_principal"] == "Valor Total"
    assert report.indicadores["serie_temporal"]["periodos"][0]["periodo"] == "2026-01"
    assert report.dataframe["Valor Total"].sum() == sum(500 + 10 * i for i in range(12))
