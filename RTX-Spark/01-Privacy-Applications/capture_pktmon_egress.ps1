<#
.SYNOPSIS
    Captures NIC traffic with pktmon while a local LLM server handles prompts, plus an idle baseline.
.DESCRIPTION
    Run from an ELEVATED PowerShell. Start your local OpenAI-compatible server first (llama-server, vLLM, Ollama).
    pktmon cannot tie packets to a process, so the script captures twice: once idle, once under load.
    Compare the two. Loopback traffic never reaches the NICs, so a clean result means the prompts
    caused no extra external packets.
.EXAMPLE
    .\capture_pktmon_egress.ps1 -BaseUrl http://127.0.0.1:54505/v1 -ApiKey $env:LLAMA_API_KEY
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8000/v1",
    [string]$ApiKey  = $env:LLAMA_API_KEY,
    [string]$Endpoint = "embeddings",      # use chat/completions for chat models
    [int]$IdleSeconds = 10,
    [string]$OutDir = (Join-Path (Get-Location) "pktmon_out")
)
$ErrorActionPreference = "Stop"

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { throw "Run this script from an elevated (administrator) PowerShell. pktmon needs admin rights." }
New-Item -ItemType Directory -Force $OutDir | Out-Null

function Invoke-Capture([string]$Name, [scriptblock]$Work) {
    pktmon stop 2>$null | Out-Null
    pktmon filter remove | Out-Null
    pktmon start --capture --comp nics --pkt-size 0 --file-name (Join-Path $OutDir "$Name.etl") | Out-Null
    try { & $Work } finally { pktmon stop | Out-Null }
    pktmon counters > (Join-Path $OutDir "$Name.counters.txt")
    pktmon etl2txt  (Join-Path $OutDir "$Name.etl") -o (Join-Path $OutDir "$Name.txt")    | Out-Null
    pktmon etl2pcap (Join-Path $OutDir "$Name.etl") -o (Join-Path $OutDir "$Name.pcapng") | Out-Null
}

$payloads = @(
    "Patent claim 1: A method for routing agent tool calls across a tiered model pool.",
    "Payroll ledger: employee 4471, gross 6120.00, tax code 1257L.",
    "Clinical note: patient reports intermittent chest tightness."
)

Write-Host "[1/2] Idle baseline for $IdleSeconds s..."
Invoke-Capture "idle" { Start-Sleep -Seconds $IdleSeconds }

Write-Host "[2/2] Capture under load..."
Invoke-Capture "load" {
    foreach ($p in $payloads) {
        $body = if ($Endpoint -eq "embeddings") { @{ input = $p; model = "local" } }
                else { @{ model = "local"; messages = @(@{ role = "user"; content = $p }) } }
        Invoke-RestMethod "$BaseUrl/$Endpoint" -Method Post -ContentType "application/json" `
            -Headers @{ Authorization = "Bearer $ApiKey" } -Body ($body | ConvertTo-Json -Depth 5) | Out-Null
    }
    Start-Sleep -Seconds ([math]::Max(1, [int]($IdleSeconds / 2)))
}

$port = ([uri]$BaseUrl).Port
$hits = (Select-String -Path (Join-Path $OutDir "load.txt") -Pattern ":$port\b" -ErrorAction SilentlyContinue | Measure-Object).Count
$idleLines = (Get-Content (Join-Path $OutDir "idle.txt") | Measure-Object -Line).Lines
$loadLines = (Get-Content (Join-Path $OutDir "load.txt") | Measure-Object -Line).Lines
$summary = [ordered]@{
    captured_at = (Get-Date).ToString("s")
    base_url = $BaseUrl
    idle_text_lines = $idleLines
    load_text_lines = $loadLines
    packets_mentioning_server_port = $hits
    note = "Background traffic is expected. Compare idle and load. Zero packets on the server port means no NIC traffic to the model."
}
$summary | ConvertTo-Json | Tee-Object (Join-Path $OutDir "summary.json")
Write-Host "Files saved in $OutDir"
