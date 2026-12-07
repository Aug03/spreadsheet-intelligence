# Spreadsheet Intelligence — Etapa 1

Aplicação local em Streamlit para carregar planilhas CSV/XLSX e realizar um diagnóstico estrutural inicial.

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

## Funcionalidades desta etapa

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
