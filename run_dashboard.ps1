# Launch the interactive dashboard (http://localhost:8517). Needs setup_windows.ps1 -Dashboard.
param([string]$Python = "", [int]$Port = 8517)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Python) { $Python = Join-Path $here ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) { Write-Error "Python environment not found at $Python. Run setup_windows.ps1 -Dashboard first."; exit 1 }
& $Python -c "import streamlit, plotly" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Error "streamlit / plotly missing: run setup_windows.ps1 -Dashboard"; exit 1 }
$env:PYTHONUTF8 = "1"
& $Python -m streamlit run "$here\dashboard\app.py" --server.port $Port --browser.gatherUsageStats false
exit $LASTEXITCODE
