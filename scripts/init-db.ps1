# ITERA Smart Sentinel - Database Init
# Runs SQL migrations against PostgreSQL container.
# Usage: .\scripts\init-db.ps1

$ErrorActionPreference = "Stop"

$SQL_FILES = @("001_create_dimensions.sql", "002_create_facts.sql", "003_create_views.sql")

foreach ($f in $SQL_FILES) {
    Write-Host "Applying $f ..." -ForegroundColor Yellow
    Get-Content "sql/$f" -Raw | docker exec -i sentinel-postgres psql -U postgres -d sentinel_db
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $f" -ForegroundColor Red; exit 1 }
}

Write-Host "Database ready." -ForegroundColor Green
docker exec sentinel-postgres psql -U postgres -d sentinel_db -c "\dt"
