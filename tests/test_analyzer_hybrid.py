import json
from types import SimpleNamespace

import pandas as pd
import pytest

from analyzer import analyze_dataframe, parse_number
from data_processor import DataFileError
from executive_report import ExecutiveReport, InsightItem, generate_executive_report, generate_executive_report_pdf, AuditedExecutiveReport
from schema_inference import ColumnSchema, SheetSchema


def make_sales_schema() -> SheetSchema:
    return SheetSchema(
        linha_cabecalho=0,
        metrica_principal="VL_LIQ",
        coluna_data_principal="DT_EMISS",
        colunas=[
            ColumnSchema(coluna="NR_DOC", tipo="identificador", confianca="alta", justificativa="ID"),
            ColumnSchema(coluna="DT_EMISS", tipo="data", formato_data="DMY", confianca="alta", justificativa="Data"),
            ColumnSchema(coluna="REGIAO", tipo="categorico", confianca="alta", justificativa="Região"),
            ColumnSchema(coluna="QTD_EMB", tipo="numerico", papel="quantidade", formato_numero="neutro", confianca="alta", justificativa="Qtd"),
            ColumnSchema(coluna="PRC_UNIT", tipo="numerico", papel="preco", formato_numero="BR", confianca="alta", justificativa="Preço"),
            ColumnSchema(coluna="VL_LIQ", tipo="numerico", papel="valor", formato_numero="BR", confianca="alta", justificativa="Valor"),
        ],
    )


def make_sales_frame() -> pd.DataFrame:
    rows = []
    for i in range(12):
        rows.append(
            {
                "NR_DOC": f"{i + 1:05d}",
                "DT_EMISS": f"{(i % 28) + 1:02d}/0{(i % 3) + 1}/2026",
                "REGIAO": ["Sul", "Norte", "Sudeste"][i % 3],
                "QTD_EMB": (i % 4) + 1,
                "PRC_UNIT": f"{100 + i * 5},00",
                "VL_LIQ": f"{(100 + i * 5) * ((i % 4) + 1):,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
            }
        )
    return pd.DataFrame(rows)


def test_parse_number_supports_both_br_and_us_locales():
    assert parse_number("1.250,50", locale="BR") == 1250.50
    assert parse_number("1,250.50", locale="US") == 1250.50
    assert parse_number("1,250", locale="US") == 1250.0
    assert parse_number("(R$ 350,25)", locale="BR") == -350.25


def test_abbreviated_columns_and_dirty_numeric_column_work_via_schema():
    frame = pd.DataFrame(
        {
            "NR_DOC": [1, 2, 3, 4],
            "DT_EMISS": ["10/01/2026", "15/01/2026", "20/02/2026", "25/02/2026"],
            "REGIAO": ["Sul", "Norte", "Sul", "Sudeste"],
            "QTD_EMB": [2, 5, 1, 3],
            "PRC_UNIT": ["100,00", "200,00", "Grátis", "150,00"],
            "VL_LIQ": ["200,00", "1.000,00", "0,00", "450,00"],
        }
    )
    report = analyze_dataframe(frame, schema=make_sales_schema())

    metric_cols = [m["coluna"] for m in report.indicadores["metricas"]]
    assert "NR_DOC" not in metric_cols
    assert "PRC_UNIT" in metric_cols
    assert report.resumo["metrica_principal"] == "VL_LIQ"

    vl = next(m for m in report.indicadores["metricas"] if m["coluna"] == "VL_LIQ")
    assert vl["total"] == pytest.approx(1650.0)

    unconv = [a for a in report.anomalias if a["tipo"] == "valores_nao_convertidos"]
    assert len(unconv) == 1
    assert unconv[0]["coluna"] == "PRC_UNIT"
    assert json.loads(report.to_json())["resumo"]["registros"] == 4


def test_executive_report_numerical_audit_catches_hallucinations():
    frame = pd.DataFrame(
        {
            "NR_DOC": [10, 20],
            "DT_EMISS": ["01/03/2026", "15/03/2026"],
            "REGIAO": ["Sul", "Norte"],
            "QTD_EMB": [1, 2],
            "PRC_UNIT": ["50,00", "100,00"],
            "VL_LIQ": ["50,00", "200,00"],
        }
    )
    report = analyze_dataframe(frame, schema=make_sales_schema())

    fake_exec = ExecutiveReport(
        titulo_executivo="Relatório de Vendas",
        resumo_executivo="O faturamento total foi de R$ 250,00.",
        principais_insights=[
            InsightItem(
                titulo="Receita total",
                descricao="A soma líquida atingiu 250,00.",
                indicador_referencia="VL_LIQ.total",
                valores_citados=[250.0],
            ),
            InsightItem(
                titulo="Número inventado",
                descricao="Crescimento fictício de 9999.",
                indicador_referencia="inexistente",
                valores_citados=[9999.0],
            ),
        ],
        alertas_e_riscos=[],
        proximos_passos_recomendados=["Expandir vendas na região Sul."],
    )

    fake_client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=lambda **kwargs: SimpleNamespace(output_parsed=fake_exec)
        )
    )
    audited = generate_executive_report(report, client=fake_client, model="gpt-5.4-mini")
    assert audited.auditoria_aprovada is False
    assert audited.numeros_nao_encontrados == [9999.0]


def test_input_dataframe_is_not_mutated_and_leading_zeros_preserved():
    frame = make_sales_frame()
    snapshot = frame.copy(deep=True)

    report = analyze_dataframe(frame, schema=make_sales_schema())

    pd.testing.assert_frame_equal(frame, snapshot)
    assert report.dataframe["NR_DOC"].iloc[0] == "00001"
    assert pd.api.types.is_float_dtype(report.dataframe["VL_LIQ"])


def test_mixed_date_formats_dmy_and_iso():
    frame = pd.DataFrame(
        {
            "data": ["15/01/2026", "2026-02-20", "05/03/2026"],
            "valor": [100.0, 200.0, 300.0],
        }
    )
    schema = SheetSchema(
        linha_cabecalho=0,
        metrica_principal="valor",
        coluna_data_principal="data",
        colunas=[
            ColumnSchema(coluna="data", tipo="data", formato_data="DMY", confianca="alta", justificativa="Data"),
            ColumnSchema(coluna="valor", tipo="numerico", papel="valor", formato_numero="neutro", confianca="alta", justificativa="Valor"),
        ],
    )
    report = analyze_dataframe(frame, schema=schema)
    assert report.dataframe["data"].notna().all()
    assert list(report.dataframe["data"].dt.month) == [1, 2, 3]


def test_metric_totals_and_quartiles_match_pandas():
    frame = make_sales_frame()
    report = analyze_dataframe(frame, schema=make_sales_schema())
    metrics = {m["coluna"]: m for m in report.indicadores["metricas"]}

    assert "total" in metrics["VL_LIQ"]
    assert "total" in metrics["QTD_EMB"]
    assert "total" not in metrics["PRC_UNIT"]

    s = report.dataframe["VL_LIQ"]
    assert metrics["VL_LIQ"]["quartil_1"] == pytest.approx(s.quantile(0.25))
    assert metrics["VL_LIQ"]["mediana"] == pytest.approx(s.median())
    assert metrics["VL_LIQ"]["quartil_3"] == pytest.approx(s.quantile(0.75))


def test_duplicate_column_names_and_empty_column():
    frame = pd.DataFrame([[100.0, 200.0, "   "], [300.0, 400.0, None]], columns=["valor", "valor", "vazia"])
    schema = SheetSchema(
        linha_cabecalho=0,
        colunas=[
            ColumnSchema(coluna="valor", tipo="numerico", papel="valor", formato_numero="neutro", confianca="alta", justificativa="Valor"),
            ColumnSchema(coluna="vazia", tipo="vazio", confianca="alta", justificativa="Vazia"),
        ],
    )
    report = analyze_dataframe(frame, schema=schema)
    assert list(report.dataframe.columns) == ["valor", "valor_2", "vazia"]

    empty_anomaly = next(a for a in report.anomalias if a["tipo"] == "coluna_vazia")
    assert empty_anomaly["coluna"] == "vazia"
    assert report.registros_afetados(empty_anomaly) is None


def test_category_ranking_and_categorical_only_frame():
    sales = analyze_dataframe(make_sales_frame(), schema=make_sales_schema())
    ranking = next(r for r in sales.indicadores["por_categoria"] if r["coluna"] == "REGIAO")
    assert ranking["operacao"] == "soma"
    assert sum(item["participacao_percentual"] for item in ranking["principais"]) == pytest.approx(100.0)

    cat_frame = pd.DataFrame({"produto": ["A", "A", "B"], "regiao": ["Sul", "Sul", "Norte"]})
    cat_schema = SheetSchema(
        linha_cabecalho=0,
        colunas=[
            ColumnSchema(coluna="produto", tipo="categorico", confianca="alta", justificativa="Produto"),
            ColumnSchema(coluna="regiao", tipo="categorico", confianca="alta", justificativa="Região"),
        ],
    )
    cat_report = analyze_dataframe(cat_frame, schema=cat_schema)
    assert cat_report.indicadores["serie_temporal"] is None
    prod_rank = next(r for r in cat_report.indicadores["por_categoria"] if r["coluna"] == "produto")
    assert prod_rank["operacao"] == "contagem"
    assert prod_rank["principais"][0]["categoria"] == "A"
    assert prod_rank["principais"][0]["valor"] == 2


def test_time_series_fills_gap_months_with_zero():
    frame = pd.DataFrame(
        {
            "data": ["01/01/2026", "15/03/2026", "20/03/2026"],
            "receita": [100.0, 50.0, 50.0],
        }
    )
    schema = SheetSchema(
        linha_cabecalho=0,
        metrica_principal="receita",
        coluna_data_principal="data",
        colunas=[
            ColumnSchema(coluna="data", tipo="data", formato_data="DMY", confianca="alta", justificativa="Data"),
            ColumnSchema(coluna="receita", tipo="numerico", papel="valor", formato_numero="neutro", confianca="alta", justificativa="Receita"),
        ],
    )
    series = analyze_dataframe(frame, schema=schema).indicadores["serie_temporal"]
    assert [(p["periodo"], p["valor"]) for p in series["periodos"]] == [
        ("2026-01", 100.0),
        ("2026-02", 0.0),
        ("2026-03", 100.0),
    ]


def test_outliers_worst_first_more_than_five_and_small_sample_skip():
    small = pd.DataFrame({"receita": [10.0, 11.0, 12.0, 9999.0]})
    schema = SheetSchema(
        linha_cabecalho=0,
        colunas=[ColumnSchema(coluna="receita", tipo="numerico", papel="valor", formato_numero="BR", confianca="alta", justificativa="Receita")],
    )
    assert not any(a["tipo"] == "outlier_iqr" for a in analyze_dataframe(small, schema=schema).anomalias)

    regular = [f"{100 + i},00" for i in range(30)]
    outliers = ["10.000,00", "50.000,00", "20.000,00", "30.000,00", "40.000,00", "70.000,00", "60.000,00"]
    frame = pd.DataFrame({"receita": regular + outliers})
    report = analyze_dataframe(frame, schema=schema)

    anomaly = next(a for a in report.anomalias if a["tipo"] == "outlier_iqr")
    assert anomaly["quantidade"] == 7
    assert len(anomaly["exemplos"]) == 5

    affected = report.registros_afetados(anomaly)
    assert affected is not None
    assert len(affected) == 7
    assert list(affected["receita"]) == [
        "70.000,00",
        "60.000,00",
        "50.000,00",
        "40.000,00",
        "30.000,00",
        "20.000,00",
        "10.000,00",
    ]


def test_quality_anomalies_affected_rows_and_severity_order():
    frame = make_sales_frame()
    frame.loc[0, "QTD_EMB"] = -3
    frame.loc[2, "VL_LIQ"] = "#DIV/0!"
    frame.loc[4, "VL_LIQ"] = "indisponível"
    frame["OBS"] = [None] * 10 + ["ok", "ok"]
    frame["VAZIA"] = "   "
    frame = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)

    schema = make_sales_schema()
    schema.colunas.extend(
        [
            ColumnSchema(coluna="OBS", tipo="texto", confianca="alta", justificativa="Observação"),
            ColumnSchema(coluna="VAZIA", tipo="vazio", confianca="alta", justificativa="Vazia"),
        ]
    )

    report = analyze_dataframe(frame, schema=schema)
    severities = [a["gravidade"] for a in report.anomalias]
    order = {"alta": 0, "media": 1, "baixa": 2}
    assert [order[s] for s in severities] == sorted(order[s] for s in severities)

    by_type = {a["tipo"]: a for a in report.anomalias}
    assert {"erro_formula", "valores_nao_convertidos", "valores_negativos", "muitos_ausentes", "linhas_duplicadas", "coluna_vazia"} <= set(by_type)

    dup_rows = report.registros_afetados(by_type["linhas_duplicadas"])
    assert dup_rows is not None
    assert len(dup_rows) == 2
    assert list(dup_rows["registro"]) == [2, 13]


def test_report_is_strictly_json_serializable_without_internal_keys():
    frame = make_sales_frame()
    frame.loc[2, "VL_LIQ"] = "#DIV/0!"
    frame.loc[5, "VL_LIQ"] = "900.000,00"
    frame.loc[7, "DT_EMISS"] = None

    raw_json = analyze_dataframe(frame, schema=make_sales_schema()).to_json()
    assert '"_registros"' not in raw_json
    payload = json.loads(raw_json)
    assert payload["resumo"]["registros"] == 12


def test_invalid_inputs_raise_expected_errors():
    schema = make_sales_schema()
    with pytest.raises(TypeError):
        analyze_dataframe({"a": [1]}, schema=schema)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyze_dataframe(pd.DataFrame({"a": [1]}), schema=None)  # type: ignore[arg-type]
    with pytest.raises(DataFileError):
        analyze_dataframe(pd.DataFrame(), schema=schema)

def test_executive_report_pdf_generation_produces_valid_pdf_bytes():
    frame = make_sales_frame()
    report = analyze_dataframe(frame, schema=make_sales_schema())
    audited = AuditedExecutiveReport(
        relatorio=ExecutiveReport(
            titulo_executivo="Relatório Executivo — Vendas Q1",
            resumo_executivo="Desempenho consistente com concentração regional.",
            principais_insights=[
                InsightItem(
                    titulo="Volume Total",
                    descricao="A métrica VL_LIQ somou o esperado no trimestre.",
                    indicador_referencia="VL_LIQ.total",
                    valores_citados=[],
                )
            ],
            alertas_e_riscos=["2 registros com inconsistência verificados."],
            proximos_passos_recomendados=["Revisar lançamentos atípicos."],
        ),
        auditoria_aprovada=True,
        numeros_nao_encontrados=[],
    )
    pdf_bytes = generate_executive_report_pdf(audited, report=report)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000