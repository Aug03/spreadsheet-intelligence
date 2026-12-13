# Spreadsheet Intelligence - Arquitetura Híbrida

Aplicação local em Streamlit para análise de planilhas empresariais (CSV/XLSX) combinando **inferência semântica via OpenAI (`gpt-5.4-mini` + Pydantic)**, **checagem matemática e revisão interativa**, **cálculo determinístico em Python/Pandas** e **relatório executivo auditado**.

## Fluxo da Arquitetura

1. **Leitura Bruta (`data_processor.py`)**: Lê CSV/XLSX como grade bruta sem assumir que a linha 0 é o cabeçalho.
2. **Classificação Semântica + Validação (`schema_inference.py` + `st.data_editor`)**:
   - Extrai amostra mínima (~5 exemplos aleatórios, até 3 valores fora do padrão, 8 linhas do topo e 4 do rodapé).
   - Consulta a OpenAI (`store=False`) para inferir tipos, papéis de negócio, linha de cabeçalho e linhas de totalizador.
   - O Python valida matematicamente ambiguidades de datas (`<= 12`), localidade (`BR` vs. `US`) e soma do rodapé.
   - O usuário pode revisar e ajustar qualquer coluna na tabela editável (`st.data_editor`), recalculando os resultados ao vivo.
3. **Estatísticas Determinísticas + Dashboard (`analyzer.py` + `app.py`)**: Calcula totais, médias, quartis, rankings, evolução mensal e anomalias em 100% dos registros válidos.
4. **Relatório Executivo Auditado (`executive_report.py`)**: Envia apenas o JSON compacto de estatísticas (`report.to_dict()`) para a IA redigir insights, audita todos os números citados e permite exportar o relatório em PDF.

## Configuração no Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Crie o arquivo `.env` a partir do `.env.example` e preencha sua chave:

```env
OPENAI_API_KEY=sk-proj-sua_chave_aqui
OPENAI_MODEL=gpt-5.4-mini
```

## Validação e Execução

```powershell
# Testes offline (sem gastar créditos da API)
python -m pytest -v

# Testar conexão e custo da chave OpenAI
python check_api.py

# Rodar a aplicação
streamlit run app.py
```
