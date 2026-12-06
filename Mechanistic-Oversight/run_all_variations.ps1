<#
.SYNOPSIS
    Runs all hardware variations on NVIDIA RTX Spark and saves isolated results.

.DESCRIPTION
    Executes the complete Mechanistic Oversight test suite across all 6 hardware profiles:
      1. Single Core CPU (1 thread, no CUDA)
      2. Multi Core CPU (all host cores, no CUDA)
      3. Single Core + CUDA (CUDA Cores only, strict FP32)
      4. Single Core + CUDA (Blackwell Tensor Cores TF32)
      5. Multi Core + CUDA (CUDA Cores only, strict FP32)
      6. Multi Core + CUDA (Blackwell Tensor Cores TF32 - RTX Spark Unified)

.PARAMETER Level
    Tier level: 1 (Micro-scale), 2 (Macbeth, default), 3 (Complete Folio)

.PARAMETER Quick
    Runs a fast verification test with fewer epochs

.EXAMPLE
    .\run_all_variations.ps1
    .\run_all_variations.ps1 -Level 2
    .\run_all_variations.ps1 -Quick
#>

param(
    [int]$Level = 2,
    [switch]$Quick,
    [switch]$NoCuda,
    [string[]]$Variations
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$CmdArgs = @("run_all_variations.py", "--level", $Level)

if ($Quick) {
    $CmdArgs += "--quick"
}

if ($NoCuda) {
    $CmdArgs += "--no-cuda"
}

if ($Variations) {
    $CmdArgs += "--variations"
    $CmdArgs += $Variations
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Starting Automated Astra Hardware Benchmark Matrix..." -ForegroundColor Cyan
Write-Host " Target Tier Level : $Level" -ForegroundColor Yellow
Write-Host " Quick Mode        : $($Quick.IsPresent)" -ForegroundColor Yellow
Write-Host " Python Command    : python $($CmdArgs -join ' ')" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

python @CmdArgs

