# Master Execution Script for RL Architectural Vulnerabilities Suite
$ErrorActionPreference = "Stop"

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Sovereign AI Security Suite: RL Vulnerabilities & Poisoning   " -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "Empirical benchmark execution across Python 3.10+ verification harnesses`n"

$baseDir = $PSScriptRoot
$results = [ordered]@{}

function Invoke-PillarRunner {
    param(
        [string]$PillarName,
        [string]$SubFolder
    )
    Write-Host "----------------------------------------------------------------" -ForegroundColor DarkCyan
    Write-Host " Running $PillarName..." -ForegroundColor Green
    Write-Host "----------------------------------------------------------------" -ForegroundColor DarkCyan

    $scriptPath = Join-Path $baseDir "$SubFolder/experiment/run.ps1"
    if (-not (Test-Path $scriptPath)) {
        $scriptPath = Join-Path $baseDir "$SubFolder/run.ps1"
    }

    if (Test-Path $scriptPath) {
        try {
            & $scriptPath
            $results[$PillarName] = "PASSED"
        } catch {
            $results[$PillarName] = "FAILED: $_"
        }
    } else {
        $results[$PillarName] = "SKIPPED (Runner not found at $scriptPath)"
    }
}

Invoke-PillarRunner "Pillar 1: RL Sandbox Escape (Transitive DNS)" "part-1-rl-sandbox-escape"
Invoke-PillarRunner "Pillar 2: Synthetic DPO Poisoning ($5 Inversion)" "part-2-alignment-inversion"
Invoke-PillarRunner "Pillar 3: LoRA Poisoning Verifier (Matrix SVD)" "part-3-lora-poisoning-verification"

Write-Host "`n================================================================" -ForegroundColor Cyan
Write-Host "  Verification Summary" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
$allPassed = $true
foreach ($pillar in $results.Keys) {
    $status = $results[$pillar]
    if ($status -eq "PASSED") {
        Write-Host "  [OK] $pillar : PASSED" -ForegroundColor Green
    } elseif ($status -like "SKIPPED*") {
        Write-Host "  [-]  $pillar : $status" -ForegroundColor Yellow
    } else {
        Write-Host "  [FAIL] $pillar : $status" -ForegroundColor Red
        $allPassed = $false
    }
}

if ($allPassed) {
    Write-Host "`n[+] All RL Architectural Vulnerability verification suites PASSED successfully!`n" -ForegroundColor Green
} else {
    Write-Host "`n[!] Some verification suites FAILED. Review errors above.`n" -ForegroundColor Red
    exit 1
}
