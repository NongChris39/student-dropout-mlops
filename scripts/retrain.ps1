$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
python -m src.pipeline --refresh
if ($LASTEXITCODE -ne 0) { throw 'Réentraînement échoué' }
Write-Host 'Vérifier reports/metrics.json et MLflow; promouvoir explicitement la version choisie : python -m src.registry NUMERO'
