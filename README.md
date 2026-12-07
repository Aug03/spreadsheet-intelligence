# Spreadsheet Intelligence — Etapas 1 e 2

Aplicação local em Streamlit para carregar planilhas CSV/XLSX, realizar um diagnóstico estrutural e gerar uma análise automática (indicadores e anomalias).

## Requisitos

- Python 3.10 ou superior
- Windows PowerShell (ou terminal equivalente)

## Configuração no Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação do ambiente virtual, execute (somente para a sessão atual):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternativamente, use o Prompt de Comando:

```bat
.venv\Scripts\activate.bat
```

## Executar

```powershell
streamlit run app.py
```

O Streamlit normalmente abre `http://localhost:8501` no navegador.

## Testes

```powershell
pytest -v
```

## Funcionalidades da Etapa 1

- Upload de CSV e Excel (.xlsx).
- Seleção de aba em arquivos Excel com múltiplas abas.
- Pré-visualização dos primeiros 100 registros.
- Contagem de linhas, colunas, valores ausentes e duplicatas.
- Identificação de colunas vazias, inclusive quando contêm apenas espaços.
- Avisos para nomes de colunas duplicados e colunas com tipos mistos.
- Identificação heurística de possíveis datas e números brasileiros armazenados como texto.
- Identificação de células com erros do Excel, como `#REF!` e `#DIV/0!`.
- Tipos de dados e valores distintos.
- Estatísticas descritivas numéricas e resumo de categorias.
- Preparação de uma cópia segura para exibição de colunas com tipos mistos no Streamlit.

Os diagnósticos de datas e números são heurísticos: sinalizam possíveis problemas, mas não convertem valores. Os dados originais não são corrigidos, removidos ou normalizados automaticamente nesta etapa.

## Etapa 2 — Motor analítico (`analyzer.py`)

```python
from data_processor import load_file
from analyzer import analyze_dataframe

df = load_file(open("vendas.xlsx", "rb").read(), "vendas.xlsx")
report = analyze_dataframe(df)

report.dataframe        # cópia limpa (números e datas convertidos) — usada no dashboard
report.to_dict()        # resumo serializável — entrada da IA na Etapa 3
report.to_json()
```

O que o motor faz:

- **Converte numa cópia** textos numéricos brasileiros (`1.250,50`, `R$ 2.300,00`, `(1.000,00)`, `15%`) e datas em texto (`15/03/2026` = dia/mês/ano; `2026-03-15` = ISO). Células de erro (`#REF!`, `#DIV/0!`) viram ausentes. Tudo fica registrado em `report.conversoes`.
- **Classifica cada coluna** em `numerico`, `data`, `categorico`, `identificador`, `texto`, `booleano` ou `vazio` e infere o papel das numéricas (`valor`, `preco`, `quantidade`, `percentual`, `metrica`) pelo nome e pelo conteúdo. Códigos com zero à esquerda (`00123`) e colunas de ID nunca são tratados como números.
- **Calcula indicadores:** total/média/mediana/mínimo/máximo (totais só para `valor` e `quantidade`), ranking das principais categorias com participação percentual, e série mensal com variação do último mês.
- **Detecta anomalias:** outliers (IQR), erros de fórmula, valores que não puderam ser convertidos, negativos em quantidade/preço, duplicatas, colunas vazias e colunas com muitos ausentes. Ordenadas por gravidade.

Limites conhecidos (por design nesta etapa):

- A métrica principal é escolhida por heurística de nomes (faturamento, receita, valor, total…). Em planilhas com nomes pouco usuais pode ser `None`.
- Valores de receita e despesa na mesma coluna são somados juntos; use o ranking por categoria (ex.: coluna `Tipo`) para separá-los.
- `1,250` é lido como 1,25 (padrão brasileiro); formatos americanos (`1,250.00`) não são reconhecidos.

Rodar apenas os testes do motor: `pytest tests/test_analyzer.py -v`
