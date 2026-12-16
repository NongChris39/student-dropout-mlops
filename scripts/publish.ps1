param([Parameter(Mandatory=$true)][string]$RepositoryUrl)
$ErrorActionPreference = 'Stop'
function Run-Git { & git @args; if ($LASTEXITCODE -ne 0) { throw "Git a échoué : $args" } }
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Test-Path .git)) { Run-Git init -b main }
Run-Git add .
Run-Git commit -m 'Projet MLOps - prédiction du décrochage'
if (-not (git remote)) { Run-Git remote add origin $RepositoryUrl }
Run-Git push -u origin main
