"""Geração de Relatório Executivo com IA (gpt-5.4-mini + Pydantic), auditoria e exportação PDF."""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from fpdf import FPDF
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from analyzer import AnalysisReport

load_dotenv()


class ExecutiveReportError(Exception):
    """Erro ao gerar o relatório executivo."""


class InsightItem(BaseModel):
    titulo: str = Field(description="Título curto e objetivo do achado de negócio.")
    descricao: str = Field(
        description="Explicação clara do insight fundamentada exclusivamente nos indicadores fornecidos."
    )
    indicador_referencia: str = Field(
        description="Nome do indicador, categoria ou série temporal do JSON que sustenta o insight."
    )
    valores_citados: list[float] = Field(
        default_factory=list,
        description="Lista exata dos números literais do JSON mencionados neste insight (não inclua somas ou cálculos derivados).",
    )


class ExecutiveReport(BaseModel):
    titulo_executivo: str
    resumo_executivo: str = Field(
        description="Síntese executiva em 2 a 3 parágrafos diretos sobre o desempenho e a saúde dos dados."
    )
    principais_insights: list[InsightItem]
    alertas_e_riscos: list[str] = Field(
        description="Riscos operacionais ou problemas de qualidade detectados nas anomalias."
    )
    proximos_passos_recomendados: list[str] = Field(
        description="Ações práticas recomendadas para a gestão."
    )


class AuditedExecutiveReport(BaseModel):
    relatorio: ExecutiveReport
    auditoria_aprovada: bool
    numeros_nao_encontrados: list[float]


EXECUTIVE_SYSTEM_PROMPT = """Você é um analista sênior de BI e estratégia empresarial.
Redija um relatório executivo claro, objetivo e acionável em português do Brasil com base
EXCLUSIVAMENTE no JSON de indicadores estatísticos fornecido.

Regras obrigatórias:
1. Nunca invente números, percentuais ou causas externas que não estejam no JSON.
2. Não faça contas derivadas (como somar percentuais de categorias); cite apenas os valores literais presentes no JSON.
3. Para cada item em `principais_insights`, preencha `indicador_referencia` e liste em `valores_citados` os valores numéricos exatos extraídos do JSON que você citou na descrição.
4. Destaque concentrações de receita/volume, tendências da série temporal (alertando se o último mês estiver incompleto) e anomalias críticas de qualidade de dados."""


def _collect_numbers_from_json(node: Any, acc: set[float]) -> None:
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        val = float(node)
        if not (math.isnan(val) or math.isinf(val)):
            acc.add(val)
            acc.add(round(val, 2))
            acc.add(round(val, 1))
            acc.add(round(val, 0))
    elif isinstance(node, dict):
        for v in node.values():
            _collect_numbers_from_json(v, acc)
    elif isinstance(node, list):
        for item in node:
            _collect_numbers_from_json(item, acc)


def audit_executive_report(
    exec_report: ExecutiveReport,
    stats_payload: dict[str, Any],
) -> AuditedExecutiveReport:
    """Confere se todos os números citados pela IA existem no JSON de estatísticas."""
    known_numbers: set[float] = set()
    _collect_numbers_from_json(stats_payload, known_numbers)

    missing: list[float] = []
    for insight in exec_report.principais_insights:
        for cited in insight.valores_citados:
            found = any(
                math.isclose(cited, known, rel_tol=0.01, abs_tol=0.05)
                for known in known_numbers
            )
            if not found:
                missing.append(cited)

    return AuditedExecutiveReport(
        relatorio=exec_report,
        auditoria_aprovada=len(missing) == 0,
        numeros_nao_encontrados=missing,
    )


def generate_executive_report(
    report: AnalysisReport,
    client: Any | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> AuditedExecutiveReport:
    """Envia apenas o resumo estatístico (report.to_dict()) para a OpenAI e audita a saída."""
    resolved_model = (model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")).strip()
    if client is None:
        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "cole_sua_chave_localmente":
            raise ExecutiveReportError(
                "OPENAI_API_KEY não configurada. Adicione sua chave no .env ou na barra lateral."
            )
        client = OpenAI(api_key=resolved_key)

    stats_payload = report.to_dict()
    user_prompt = (
        "Gere o relatório executivo a partir deste resumo estatístico:\n"
        + json.dumps(stats_payload, ensure_ascii=False, indent=2)
    )

    try:
        response = client.responses.parse(
            model=resolved_model,
            instructions=EXECUTIVE_SYSTEM_PROMPT,
            input=user_prompt,
            text_format=ExecutiveReport,
            store=False,
        )
    except AuthenticationError as exc:
        raise ExecutiveReportError("Chave da API OpenAI inválida.") from exc
    except RateLimitError as exc:
        raise ExecutiveReportError("Limite de uso ou créditos da OpenAI atingido.") from exc
    except APIConnectionError as exc:
        raise ExecutiveReportError("Falha de conexão com a OpenAI.") from exc
    except APIError as exc:
        raise ExecutiveReportError(f"Erro na API da OpenAI: {exc}") from exc

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise ExecutiveReportError("A IA não retornou um relatório estruturado válido.")

    return audit_executive_report(parsed, stats_payload)


def format_executive_report_markdown(audited: AuditedExecutiveReport) -> str:
    """Formata o relatório executivo auditado em Markdown para exibição na interface."""
    rep = audited.relatorio
    lines = [
        f"# {rep.titulo_executivo}",
        "",
        "## Resumo Executivo",
        rep.resumo_executivo,
        "",
        "## Principais Insights",
    ]
    for item in rep.principais_insights:
        lines.append(
            f"- **{item.titulo}** *(fonte: `{item.indicador_referencia}`)*: {item.descricao}"
        )

    if rep.alertas_e_riscos:
        lines.extend(["", "## Alertas e Riscos de Qualidade"])
        for risk in rep.alertas_e_riscos:
            lines.append(f"- {risk}")

    if rep.proximos_passos_recomendados:
        lines.extend(["", "## Próximos Passos Recomendados"])
        for step in rep.proximos_passos_recomendados:
            lines.append(f"- {step}")

    return "\n".join(lines)


def _pdf_safe_text(text: str) -> str:
    """Normaliza caracteres Unicode fora do Latin-1 para fontes padrão do FPDF2."""
    replacements = {
        "—": "-",
        "–": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "…": "...",
        "•": "-",
        "≤": "<=",
        "≥": ">=",
    }
    cleaned = str(text)
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _format_br_metric(value: float) -> str:
    number = float(value)
    text = f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


class _ExecutivePDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            _pdf_safe_text("Spreadsheet Intelligence | Relatório Executivo"),
            align="L",
        )
        self.cell(
            0,
            6,
            _pdf_safe_text(f"Gerado em {datetime.now():%d/%m/%Y %H:%M}"),
            align="R",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_draw_color(203, 213, 225)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(
            0,
            8,
            _pdf_safe_text(
                f"Indicadores calculados em Python/Pandas | Página {self.page_no()}/{{nb}}"
            ),
            align="C",
        )

    def section_heading(self, title: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(15, 23, 42)
        self.cell(0, 7, _pdf_safe_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(59, 130, 246)
        self.line(self.l_margin, self.get_y(), self.l_margin + 35, self.get_y())
        self.ln(3)


def generate_executive_report_pdf(
    audited: AuditedExecutiveReport,
    report: AnalysisReport | None = None,
) -> bytes:
    """Renderiza o relatório executivo auditado em bytes de um arquivo PDF."""
    rep = audited.relatorio
    pdf = _ExecutivePDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()

    # Título principal
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(
        0, 8, _pdf_safe_text(rep.titulo_executivo), new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(2)

    # Faixa de status da auditoria numérica
    if audited.auditoria_aprovada:
        pdf.set_fill_color(220, 252, 231)
        pdf.set_text_color(22, 101, 52)
        audit_msg = "Auditoria numérica aprovada: todos os números citados conferem com os cálculos em Python."
    else:
        pdf.set_fill_color(254, 243, 199)
        pdf.set_text_color(146, 64, 14)
        missing_txt = ", ".join(str(n) for n in audited.numeros_nao_encontrados)
        audit_msg = f"Atenção na auditoria numérica: valores derivados ou fora do JSON: {missing_txt}."

    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(
        0, 6, _pdf_safe_text(audit_msg), fill=True, new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(3)

    # Quadro de KPIs objetivos (quando o AnalysisReport é fornecido)
    if report is not None:
        summary = report.resumo
        kpi_parts = [
            f"Registros válidos: {summary['registros']:,}".replace(",", "."),
            f"Colunas: {summary['colunas']}",
            f"Anomalias: {len(report.anomalias)}",
        ]
        primary = summary.get("metrica_principal")
        if primary:
            metric_entry = next(
                (m for m in report.indicadores["metricas"] if m["coluna"] == primary), None
            )
            if metric_entry and "total" in metric_entry:
                kpi_parts.insert(0, f"Total ({primary}): {_format_br_metric(metric_entry['total'])}")
            elif metric_entry:
                kpi_parts.insert(0, f"Média ({primary}): {_format_br_metric(metric_entry['media'])}")

        pdf.set_fill_color(241, 245, 249)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.multi_cell(
            0,
            7,
            _pdf_safe_text("  |  ".join(kpi_parts)),
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(2)

    # Resumo Executivo
    pdf.section_heading("Resumo Executivo")
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(30, 41, 59)
    for paragraph in rep.resumo_executivo.split("\n"):
        clean_p = paragraph.strip()
        if clean_p:
            pdf.multi_cell(
                0, 5.5, _pdf_safe_text(clean_p), new_x="LMARGIN", new_y="NEXT"
            )
            pdf.ln(2)

    # Principais Insights
    pdf.section_heading("Principais Insights")
    for idx, item in enumerate(rep.principais_insights, start=1):
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(
            0,
            5.5,
            _pdf_safe_text(f"{idx}. {item.titulo} [Fonte: {item.indicador_referencia}]"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(
            0, 5.2, _pdf_safe_text(item.descricao), new_x="LMARGIN", new_y="NEXT"
        )
        pdf.ln(2)

    # Alertas e Riscos
    if rep.alertas_e_riscos:
        pdf.section_heading("Alertas e Riscos de Qualidade")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(51, 65, 85)
        for risk in rep.alertas_e_riscos:
            pdf.multi_cell(
                0, 5.2, _pdf_safe_text(f"- {risk}"), new_x="LMARGIN", new_y="NEXT"
            )
            pdf.ln(1)

    # Próximos Passos
    if rep.proximos_passos_recomendados:
        pdf.section_heading("Próximos Passos Recomendados")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(51, 65, 85)
        for step in rep.proximos_passos_recomendados:
            pdf.multi_cell(
                0, 5.2, _pdf_safe_text(f"- {step}"), new_x="LMARGIN", new_y="NEXT"
            )
            pdf.ln(1)

    return bytes(pdf.output())