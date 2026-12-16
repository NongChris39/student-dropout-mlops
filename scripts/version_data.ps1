$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (-not (Test-Path .git)) { git init -b main }
if (-not (Test-Path .dvc)) { dvc init }
# DVC exige que le fichier suivi ne soit pas déjà ignoré globalement par Git.
# Le CSV brut est ignoré par le .gitignore du dossier data/raw.
dvc add data/raw/data.csv
if ($LASTEXITCODE -ne 0) { throw 'DVC add a échoué' }
git add .dvc .dvcignore data/raw/data.csv.dvc data/raw/.gitignore
