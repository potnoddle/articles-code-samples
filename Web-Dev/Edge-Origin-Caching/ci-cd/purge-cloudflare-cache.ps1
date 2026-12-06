<#
.SYNOPSIS
    Purges Cloudflare Edge Cache following an automated production deployment.
    Calls Cloudflare REST API v4 /zones/{zone_id}/purge_cache.
#>
param(
    [Parameter(Mandatory=$false)]
    [string]$ZoneId = $env:CLOUDFLARE_ZONE_ID,

    [Parameter(Mandatory=$false)]
    [string]$ApiToken = $env:CLOUDFLARE_API_TOKEN,

    [switch]$PurgeEverything = $true
)

if (-not $ZoneId -or -not $ApiToken) {
    Write-Error "CLOUDFLARE_ZONE_ID and CLOUDFLARE_API_TOKEN environment variables must be defined."
    exit 1
}

$uri = "https://api.cloudflare.com/client/v4/zones/$ZoneId/purge_cache"
$headers = @{
    "Authorization" = "Bearer $ApiToken"
    "Content-Type"  = "application/json"
}

$body = @{
    purge_everything = [bool]$PurgeEverything
} | ConvertTo-Json

Write-Host "Triggering Cloudflare cache purge for Zone: $ZoneId..." -ForegroundColor Cyan

try {
    $response = Invoke-RestMethod -Uri $uri -Method Post -Headers $headers -Body $body
    if ($response.success) {
        Write-Host "Cloudflare cache purged successfully." -ForegroundColor Green
    } else {
        Write-Error "Cloudflare API returned failure: $($response.errors | ConvertTo-Json)"
        exit 1
    }
} catch {
    Write-Error "Failed to purge Cloudflare cache: $_"
    exit 1
}
