<#
.SYNOPSIS
    Checks whether a local LLM server opens any non-loopback connection while it serves prompts. No admin rights needed.
.DESCRIPTION
    Samples the TCP table for the server process every 50 ms during three requests, and compares NIC byte counters
    before and after. NIC counters include other apps, so the per-process connection list is the main evidence.
    The 50 ms sample can miss a very short connection. For stronger evidence run capture_pktmon_egress.ps1 as admin.
.EXAMPLE
    .\measure_loopback_egress.ps1 -BaseUrl http://127.0.0.1:54505/v1 -ProcessName llama-server -ApiKey $env:LLAMA_API_KEY
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = "http://127.0.0.1:8000/v1",
    [string]$ProcessName = "llama-server",
    [string]$ApiKey = $env:LLAMA_API_KEY,
    [string]$Endpoint = "embeddings",
    [string]$OutFile = ""
)
$ErrorActionPreference = "Stop"
if (-not $OutFile) { $OutFile = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "loopback_egress_result.json" }

$port = ([uri]$BaseUrl).Port
$srv = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction Stop | Select-Object -First 1
$proc = Get-Process -Id $srv.OwningProcess
if ($proc.ProcessName -notlike "$ProcessName*") { Write-Warning "Port $port is owned by '$($proc.ProcessName)', not '$ProcessName'." }

function Get-NicTotals { $n = Get-NetAdapterStatistics | Where-Object { $_.Name -notmatch "Loopback" }
    [pscustomobject]@{ sent = ($n | Measure-Object SentBytes -Sum).Sum; recv = ($n | Measure-Object ReceivedBytes -Sum).Sum } }
$nic0 = Get-NicTotals

$payloads = @("Patent claim 1: routing agent tool calls.", "Payroll ledger: employee 4471.", "Clinical note: chest tightness.")
$remote = New-Object System.Collections.Generic.HashSet[string]
$results = @()
foreach ($p in $payloads) {
    $body = if ($Endpoint -eq "embeddings") { @{ input = $p; model = "local" } }
            else { @{ model = "local"; messages = @(@{ role = "user"; content = $p }) } }
    $job = Start-Job { param($u,$k,$b) try { Invoke-RestMethod $u -Method Post -Body $b -ContentType "application/json" -Headers @{Authorization="Bearer $k"} -TimeoutSec 60 | Out-Null; "ok" } catch { "err: $($_.Exception.Message)" } } `
        -ArgumentList "$BaseUrl/$Endpoint", $ApiKey, ($body | ConvertTo-Json -Depth 5)
    while ($job.State -eq "Running") {
        Get-NetTCPConnection -OwningProcess $proc.Id -ErrorAction SilentlyContinue |
            Where-Object { $_.RemoteAddress -notin "127.0.0.1","::1","0.0.0.0","::" } |
            ForEach-Object { [void]$remote.Add("$($_.RemoteAddress):$($_.RemotePort) $($_.State)") }
        Start-Sleep -Milliseconds 50
    }
    $results += [string](Receive-Job $job); Remove-Job $job
}
$nic1 = Get-NicTotals
[ordered]@{
    measured_at = (Get-Date).ToString("s"); pid = $proc.Id; bind_address = $srv.LocalAddress; port = $port
    request_results = $results
    non_loopback_connections_seen = @($remote)
    nic_sent_delta_bytes = $nic1.sent - $nic0.sent
    nic_received_delta_bytes = $nic1.recv - $nic0.recv
    note = "NIC deltas include all apps. The connection list is the main evidence."
} | ConvertTo-Json -Depth 4 | Tee-Object -FilePath $OutFile
