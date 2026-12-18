# One-time setup on Windows (PowerShell):   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
# Creates a CLEAN project-local environment (.venv, no system site-packages), installs the tested core versions and,
# on request, the optional groups; checks Python, Node.js, the pinned challenge kit and simulator; runs the tests.
#   -Dashboard  -Notebooks  -Formats  -ML     optional dependency groups
#   -Python <exe>                              interpreter to build the environment from (3.10 or newer)
#   -SkipTests                                 do not run pytest at the end
param([string]$Python = "python", [string]$Venv = "", [switch]$Dashboard, [switch]$Notebooks, [switch]$Formats, [switch]$ML,
      [switch]$SkipTests)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Venv) { $Venv = Join-Path $here ".venv" }
function Invoke-Native { param([string]$What, [scriptblock]$Cmd)
  & $Cmd
  if ($LASTEXITCODE -ne 0) { throw "FAILED ($LASTEXITCODE): $What" } }

$ver = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($LASTEXITCODE -ne 0) { throw "Python not found: $Python" }
if ([version]$ver -lt [version]"3.10") { throw "Python $ver found; 3.10 or newer is required" }
Write-Host "Python $ver ($Python)"
if (-not (Test-Path "$Venv\Scripts\python.exe")) { Invoke-Native "create venv" { & $Python -m venv $Venv } }
$py = "$Venv\Scripts\python.exe"
Invoke-Native "upgrade pip" { & $py -m pip install --upgrade pip --quiet }
Invoke-Native "core requirements" { & $py -m pip install -r "$here\requirements.txt" --quiet }
if ($Dashboard) { Invoke-Native "dashboard requirements" { & $py -m pip install -r "$here\requirements-dashboard.txt" --quiet } }
if ($Notebooks) { Invoke-Native "notebook requirements" { & $py -m pip install -r "$here\requirements-notebooks.txt" --quiet } }
if ($Formats) { Invoke-Native "file-format requirements" { & $py -m pip install -r "$here\requirements-formats.txt" --quiet } }
if ($ML) { Invoke-Native "ML requirements" { & $py -m pip install -r "$here\requirements-ml.txt" --index-url https://download.pytorch.org/whl/cpu --quiet } }
$env:PYTHONUTF8 = "1"
Invoke-Native "fetch and simulate" { & $py "$here\prepare.py" }
Invoke-Native "resource check" { & $py "$here\scripts\v3_check_resources.py" }
if (-not $SkipTests) { Invoke-Native "tests" { & $py -m pytest -q "$here\tests" } }
Write-Host "Setup done ($Venv). Analysis: .\run_all.ps1   Dashboard: .\run_dashboard.ps1 (needs -Dashboard)"
