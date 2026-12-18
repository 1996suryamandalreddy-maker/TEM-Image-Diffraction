# One-command local analysis of the 92 challenge cases (fresh every time; nothing is reused from earlier runs).
#   .\run_all.ps1                     predictions: hybrid CTF + frozen V3 diffraction -> local_predictions\ and predictions.csv
#                                     (~3-5 min on 14 workers; needs only the downloaded kit + data\fields_tem\ch_0_0)
#   .\run_all.ps1 -Validate           + rebuild the V3 validation data (keyed cache: changed inputs are refused, never reused),
#                                     calibrations and V3 benchmarks into results\v3\ (several hours; needs Node.js)
#   -Workers N                        worker processes (default: cores - 2); -Python <exe> (default .venv)
#   -SelfTestFailure                  runs a deliberately failing step to show that failures stop the script (exit 1)
param([string]$Python = "", [int]$Workers = 0, [switch]$Validate, [switch]$SelfTestFailure)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Python) { $Python = Join-Path $here ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) { Write-Error "Python environment not found at $Python. Run setup_windows.ps1 first."; exit 1 }
$env:PYTHONUTF8 = "1"
if ($Workers -gt 0) { $env:TEMCTF_WORKERS = "$Workers" }
$log = Join-Path $here "results\v3\run_all.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
"run_all.ps1 started $(Get-Date -Format s) python=$Python workers=$env:TEMCTF_WORKERS validate=$Validate" | Out-File $log -Encoding utf8
function Step { param([string]$Name, [string[]]$PyArgs)
  $t = Get-Date
  Write-Host ">> $Name"
  & $Python @PyArgs
  $code = $LASTEXITCODE
  "$Name exit=$code seconds=$([int]((Get-Date) - $t).TotalSeconds)" | Out-File $log -Append -Encoding utf8
  if ($code -ne 0) { throw "step '$Name' failed with exit code $code (see $log)" } }
Push-Location $here
$ok = $false
try {
  if ($SelfTestFailure) { Step "deliberate failure" @("-c", "import sys; sys.exit(3)") }
  Step "resource check" @("scripts\v3_check_resources.py")
  if ($Validate) {
    Step "legacy fields" @("scripts\s01_generate_fields.py")
    Step "legacy CTF sets" @("scripts\s02_make_datasets.py")
    Step "legacy diffraction fields" @("scripts\s04_diff_fields.py")
    Step "V3 diffraction dataset" @("scripts\v3_10_diff_dataset.py")
    Step "V3 CTF fields and sets" @("scripts\v3_20_ctf_sets.py")
    Step "diffraction calibration" @("scripts\v3_12_diff_calibrate.py")
    Step "diffraction evaluation" @("scripts\v3_13_diff_evaluate.py")
    Step "pooling validation (selection)" @("scripts\v3_14_pool_validate.py", "selection")
    Step "pooling validation (fresh)" @("scripts\v3_14_pool_validate.py", "fresh")
    Step "CTF evaluation" @("scripts\v3_30_ctf_evaluate.py", "fresh")
    Step "comparison tables" @("scripts\v3_50_compare.py")
  }
  Step "challenge predictions" @("scripts\s10_challenge_predict.py")
  $ok = $true
} finally { Pop-Location }
if ($ok) { Write-Host "run_all.ps1 finished: local_predictions\ and predictions.csv written (log: $log)"; "finished OK" | Out-File $log -Append -Encoding utf8 }
