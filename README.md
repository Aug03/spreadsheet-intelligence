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
- Identificação de colunas vazias.
- Tipos de dados e valores distintos.
- Estatísticas descritivas numéricas e resumo de categorias.

Os dados não são corrigidos nem removidos automaticamente nesta etapa.
