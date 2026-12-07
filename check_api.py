"""Script rápido para validar OPENAI_API_KEY e o modelo configurado no .env."""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()


class PingResponse(BaseModel):
    status: str
    modelo_confirmado: str


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip()

    if not api_key or api_key == "cole_sua_chave_localmente":
        raise SystemExit(
            "ERRO: OPENAI_API_KEY não encontrada. Crie o arquivo .env a partir do .env.example."
        )

    client = OpenAI(api_key=api_key)
    start = time.perf_counter()

    response = client.responses.parse(
        model=model,
        instructions="Responda apenas confirmando que a conexão está ativa.",
        input="Teste de conexão do Spreadsheet Intelligence.",
        text_format=PingResponse,
        store=False,
    )
    elapsed = time.perf_counter() - start
    parsed = response.output_parsed

    print("Conexão com a OpenAI bem-sucedida!")
    print(f"Modelo solicitado : {model}")
    print(f"Resposta estruturada: {parsed.model_dump() if parsed else 'vazia'}")
    print(f"Tempo de resposta : {elapsed:.2f}s")

    usage = getattr(response, "usage", None)
    if usage:
        in_tok = getattr(usage, "input_tokens", 0)
        out_tok = getattr(usage, "output_tokens", 0)
        # Preço referência gpt-5.4-mini: US$ 0,75 / 1M entrada | US$ 4,50 / 1M saída
        est_cost = (in_tok * 0.75 + out_tok * 4.50) / 1_000_000
        print(f"Tokens usados     : {in_tok} entrada / {out_tok} saída")
        print(f"Custo estimado    : US$ {est_cost:.6f}")


if __name__ == "__main__":
    main()