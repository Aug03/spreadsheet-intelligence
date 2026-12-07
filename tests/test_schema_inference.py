from types import SimpleNamespace

import pandas as pd

from schema_inference import (
    ColumnSchema,
    SheetSchema,
    build_schema_sample,
    infer_sheet_schema,
    validate_schema_against_data,
)


class FakeResponsesAPI:
    def __init__(self, responses: list[SheetSchema]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        result = self._responses.pop(0)
        return SimpleNamespace(output_parsed=result)


class FakeOpenAIClient:
    def __init__(self, responses: list[SheetSchema]):
        self.responses = FakeResponsesAPI(responses)


def test_build_schema_sample_captures_out_of_pattern_values():
    raw = pd.DataFrame(
        [
            ["Produto", "Preco"],
            ["Notebook", "3.500,00"],
            ["Mouse", "120,00"],
            ["Teclado", "250,00"],
            ["Monitor", "1.200,00"],
            ["Cabo USB", "Grátis"],
        ]
    )
    sample = build_schema_sample(raw, header_row=0, seed=42)
    preco_col = next(c for c in sample["colunas"] if c["coluna"] == "Preco")
    assert preco_col["exemplos_fora_do_padrao"] == ["Grátis"]
    assert sample["total_linhas_brutas"] == 6


def test_infer_schema_handles_shifted_header_with_second_pass():
    raw = pd.DataFrame(
        [
            ["RELATÓRIO CORPORATIVO Q1", None, None],
            ["Exportado em 2026", None, None],
            ["VL_LIQ", "NR_DOC", "DT_EMISS"],
            ["1.500,00", "00123", "15/01/2026"],
            ["2.500,00", "00124", "20/02/2026"],
        ]
    )
    first_pass = SheetSchema(
        linha_cabecalho=2,
        linhas_ignorar=[0, 1],
        colunas=[],
    )
    second_pass = SheetSchema(
        linha_cabecalho=2,
        linhas_ignorar=[0, 1],
        metrica_principal="VL_LIQ",
        coluna_data_principal="DT_EMISS",
        colunas=[
            ColumnSchema(
                coluna="VL_LIQ",
                tipo="numerico",
                papel="valor",
                formato_numero="BR",
                confianca="alta",
                justificativa="Valor líquido financeiro.",
            ),
            ColumnSchema(
                coluna="NR_DOC",
                tipo="identificador",
                confianca="alta",
                justificativa="Número de documento fiscal.",
            ),
            ColumnSchema(
                coluna="DT_EMISS",
                tipo="data",
                formato_data="DMY",
                confianca="alta",
                justificativa="Data de emissão.",
            ),
        ],
    )
    client = FakeOpenAIClient([first_pass, second_pass])
    schema, _ = infer_sheet_schema(raw, client=client, model="gpt-5.4-mini")

    assert len(client.responses.calls) == 2
    assert client.responses.calls[0]["store"] is False
    assert schema.linha_cabecalho == 2
    assert [c.tipo for c in schema.colunas] == ["numerico", "identificador", "data"]


def test_validation_flags_ambiguous_dates_when_all_values_le_12():
    raw = pd.DataFrame(
        [
            ["data", "valor"],
            ["04/05/2026", "100,00"],
            ["01/02/2026", "200,00"],
        ]
    )
    schema = SheetSchema(
        linha_cabecalho=0,
        colunas=[
            ColumnSchema(
                coluna="data",
                tipo="data",
                formato_data="DMY",
                confianca="alta",
                justificativa="Data.",
            ),
            ColumnSchema(
                coluna="valor",
                tipo="numerico",
                papel="valor",
                formato_numero="BR",
                confianca="alta",
                justificativa="Valor.",
            ),
        ],
    )
    res = validate_schema_against_data(raw, schema)
    assert "data" in res.colunas_incertas
    assert any("≤ 12" in alert for alert in res.alertas_validacao)


def test_validation_proves_dmy_when_day_exceeds_12():
    raw = pd.DataFrame(
        [
            ["data"],
            ["04/05/2026"],
            ["25/05/2026"],
        ]
    )
    schema = SheetSchema(
        linha_cabecalho=0,
        colunas=[
            ColumnSchema(
                coluna="data",
                tipo="data",
                formato_data="MDY",
                confianca="alta",
                justificativa="Data.",
            ),
        ],
    )
    res = validate_schema_against_data(raw, schema)
    assert res.schema_validado.colunas[0].formato_data == "DMY"
    assert res.colunas_incertas == []


def test_validation_confirms_footer_total_and_detects_mixed_units():
    raw = pd.DataFrame(
        [
            ["Item", "Peso", "Total"],
            ["A", "500g", 100.0],
            ["B", "1.2kg", 250.0],
            ["TOTAL GERAL", None, 350.0],
        ]
    )
    schema = SheetSchema(
        linha_cabecalho=0,
        linhas_ignorar=[3],
        colunas=[
            ColumnSchema(coluna="Item", tipo="categorico", confianca="alta", justificativa="Item."),
            ColumnSchema(coluna="Peso", tipo="texto", confianca="media", justificativa="Peso."),
            ColumnSchema(coluna="Total", tipo="numerico", papel="valor", confianca="alta", justificativa="Total."),
        ],
    )
    res = validate_schema_against_data(raw, schema)
    assert any("confirmada matematicamente como totalizador" in a for a in res.alertas_validacao)
    assert any("unidades mistas" in w for w in res.avisos_unidades_mistas)