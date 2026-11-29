# scripts/check.ps1 - local quality gate for the Face Recognition project.
#
# Steps, in order:
#   1. ruff over src/ and tests/ must not regress past the accepted baseline;
#   2. the four modules added by the thread/seams refactor must lint clean;
#   3. mypy --ignore-missing-imports must be clean on those same modules;
#   4. the full pytest suite must pass.
#
# The repo root is derived from $PSScriptRoot, so the script works from any
# working directory. It stays compatible with Windows PowerShell 5.1 as well as
# PowerShell 7+ (no PS7-only syntax) and is ASCII-only on purpose: PS 5.1 reads
# BOM-less scripts as ANSI.
#
# Exit codes: 0 = ok, 1 = ruff regression, 2 = missing tool or ruff error,
#             3 = new-module lint failure, 4 = mypy failure, 5 = pytest failure.

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuffBaseline = 35
$NewModules = @(
    "src/face_recognition/settings.py",
    "src/face_recognition/config_loader.py",
    "src/face_recognition/ui/controller.py",
    "src/face_recognition/ui/workers.py"
)

function Fail {
    param([int]$Code, [string]$Message)
    Write-Output ("check.ps1 FAILED: " + $Message)
    exit $Code
}

# Resolve a tool from the project venv, falling back to PATH when the venv is
# absent (for example on a fresh clone that installed the package globally).
function Resolve-Tool {
    param([string]$VenvPath, [string]$CommandName)
    if (Test-Path -LiteralPath $VenvPath -PathType Leaf) { return $VenvPath }
    $found = Get-Command $CommandName -ErrorAction SilentlyContinue
    if ($null -ne $found) { return $found.Source }
    return $null
}

# Run a native tool and capture both its output and its exit code. Native stderr
# is data here, so the caller's terminating preference is suspended meanwhile.
function Invoke-Tool {
    param([string]$Exe, [string[]]$ToolArgs)
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = @(& $Exe @ToolArgs 2>&1 | ForEach-Object { "$_" })
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    if ($null -eq $code) { $code = 0 }
    return [pscustomobject]@{ Lines = $lines; ExitCode = $code }
}

$Python = Resolve-Tool (Join-Path $RepoRoot ".venv\Scripts\python.exe") "python"
$Ruff = Resolve-Tool (Join-Path $RepoRoot ".venv\Scripts\ruff.exe") "ruff"
if ($null -eq $Python) { Fail 2 "python not found (looked for .venv\Scripts\python.exe and PATH)" }
if ($null -eq $Ruff) { Fail 2 "ruff not found (looked for .venv\Scripts\ruff.exe and PATH)" }

# Run every tool from the repo root so ruff/mypy/pytest pick up pyproject.toml.
Set-Location -LiteralPath $RepoRoot

# 1. Repo-wide lint baseline. Findings are allowed up to the baseline, which
#    only ever goes down; exceeding it is a regression.
$repoLint = Invoke-Tool $Ruff @("check", "src", "tests", "--output-format", "concise")
if ($repoLint.ExitCode -gt 1) {
    $repoLint.Lines | ForEach-Object { Write-Output $_ }
    Fail 2 "ruff could not run (exit $($repoLint.ExitCode))"
}
$findings = @($repoLint.Lines | Where-Object { $_ -match ':[0-9]+:[0-9]+: [A-Z]+[0-9]+ ' })
$ruffCount = $findings.Count
if ($ruffCount -gt $RuffBaseline) {
    $findings | ForEach-Object { Write-Output $_ }
    Fail 1 "ruff regression: $ruffCount findings > baseline $RuffBaseline"
}
Write-Output "ruff: $ruffCount findings (baseline $RuffBaseline)"

# 2. The refactor's own modules must be clean.
$newLint = Invoke-Tool $Ruff (@("check") + $NewModules)
$newLint.Lines | ForEach-Object { Write-Output $_ }
if ($newLint.ExitCode -ne 0) { Fail 3 "ruff reported problems in the new modules" }

# 3. Type-check the same four modules.
$mypy = Invoke-Tool $Python (@("-m", "mypy", "--ignore-missing-imports") + $NewModules)
$mypy.Lines | ForEach-Object { Write-Output $_ }
if ($mypy.ExitCode -ne 0) { Fail 4 "mypy reported problems in the new modules" }

# 4. Full test suite.
$pytestResult = Invoke-Tool $Python @("-m", "pytest", "-q")
$pytestResult.Lines | ForEach-Object { Write-Output $_ }
if ($pytestResult.ExitCode -ne 0) { Fail 5 "pytest failed (exit $($pytestResult.ExitCode))" }

Write-Output "check.ps1 OK (ruff=$ruffCount)"
exit 0
