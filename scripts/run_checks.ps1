<#
.SYNOPSIS
    Run DocuMind static analysis, formatting, and test quality gates.

.EXAMPLE
    .\scripts\run_checks.ps1
    .\scripts\run_checks.ps1 -Full
#>
param(
    [switch]$Full,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

function Resolve-DocuMindPython([string]$Override) {
    if ($Override -and (Test-Path $Override)) { return $Override }
    if ($env:DOCUMIND_PYTHON -and (Test-Path $env:DOCUMIND_PYTHON)) { return $env:DOCUMIND_PYTHON }
    $candidates = @()
    if ($env:CONDA_PREFIX) {
        $candidates += (Join-Path $env:CONDA_PREFIX "python.exe")
    }
    if ($env:USERPROFILE) {
        $candidates += (Join-Path $env:USERPROFILE "anaconda3\envs\documind\python.exe")
        $candidates += (Join-Path $env:USERPROFILE "miniconda3\envs\documind\python.exe")
    }
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) { return $candidate }
    }
    return "python"
}

function Invoke-GateStep([string]$Label, [scriptblock]$Command) {
    Write-Host "==> $Label" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

try {
    $Py = Resolve-DocuMindPython $Python
    Write-Host "Using Python: $Py" -ForegroundColor DarkGray

    Invoke-GateStep "Ruff lint check" {
        & $Py -m ruff check src tests scripts streamlit_app.py
    }

    Invoke-GateStep "Black format check" {
        & $Py -m black --check src tests scripts streamlit_app.py
    }

    if ($Full) {
        Invoke-GateStep "Full Pytest + Branch Coverage suite" {
            & $Py -m coverage run -m pytest -q -rs tests
        }
        Invoke-GateStep "Coverage summary & SonarQube XML" {
            & $Py -m coverage report
            if ($LASTEXITCODE -ne 0) { return }
            & $Py -m coverage xml -o coverage.xml
        }
    }
    else {
        Invoke-GateStep "Fast Pytest suite (-m 'not slow')" {
            & $Py -m pytest -q -rs -m "not slow" tests
        }
    }

    Write-Host "All quality gate checks passed." -ForegroundColor Green
}
finally {
    Pop-Location
}
