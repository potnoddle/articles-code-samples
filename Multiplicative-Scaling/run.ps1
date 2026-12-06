# run.ps1 - Automated Execution Harness for Multiplicative AI Scaling Experiment
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   THE MULTIPLICATIVE FRONTIER: EMPIRICAL SCALING HARNESS        " -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Check Python environment
$PythonCmd = "python"
if (-not (Get-Command $PythonCmd -ErrorAction SilentlyContinue)) {
    Write-Error "Python not found in system PATH."
    exit 1
}

# Set models directory
$ModelsDir = "C:\AI\Models"
if (-not (Test-Path $ModelsDir)) {
    New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
}
$env:HF_HOME = "$ModelsDir\huggingface"
$env:TRANSFORMERS_CACHE = "$ModelsDir\transformers"
$env:TORCH_HOME = "$ModelsDir\torch"

Write-Host "[1/3] Validating experimental benchmark datasets and models cache ($ModelsDir)..." -ForegroundColor Yellow
if (-not (Test-Path "data/reasoning_benchmark.json") -or -not (Test-Path "data/swarm_coordination.json")) {
    Write-Error "Benchmark data files missing under data/ directory."
    exit 1
}

Write-Host "[2/3] Executing Multiplicative Scaling Verification Suite..." -ForegroundColor Yellow
python run_experiment.py `
    --hardware "NVIDIA RTX Spark N1X / Ampere Architecture" `
    --models-dir $ModelsDir `
    --data-file "data/reasoning_benchmark.json" `
    --swarm-file "data/swarm_coordination.json" `
    --results-dir "results"

Write-Host "[3/3] Experiment completed! Results generated in results/:" -ForegroundColor Green
Get-ChildItem -Path "results" | Format-Table Name, Length, LastWriteTime

if (Test-Path "results/evaluation_summary.txt") {
    Write-Host "`n--- SUMMARY AUDIT PREVIEW ---" -ForegroundColor Cyan
    Get-Content "results/evaluation_summary.txt" -Head 35
}
