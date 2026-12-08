$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$metadataScript = Join-Path $projectRoot ".runtime\OrbbecSDK\shared\obsensor_metadata_win10.ps1"

if (-not (Test-Path -LiteralPath $metadataScript)) {
    throw "Orbbec metadata script was not found: $metadataScript"
}

Write-Host "Registering frame metadata for connected and previously connected Orbbec devices..."
& $metadataScript -op install_all
