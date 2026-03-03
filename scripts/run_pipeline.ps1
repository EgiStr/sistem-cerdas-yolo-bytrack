# ITERA Smart Sentinel - Setup & Run Infrastructure
# Starts Docker services, creates Kafka topics, inits DB, prints next steps.
# Usage: .\scripts\run_pipeline.ps1

$ErrorActionPreference = "Stop"

# 1. Start Docker services
Write-Host "Starting Docker services..." -ForegroundColor Cyan
docker compose up -d
Start-Sleep -Seconds 10

# 2. Kafka topics
& "$PSScriptRoot\setup_kafka_topics.ps1"

# 3. Database schema
& "$PSScriptRoot\init-db.ps1"

# 4. Next steps
Write-Host "`n=== Infrastructure Ready ===" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  Terminal 1: .\scripts\spark_submit.ps1" -ForegroundColor Yellow
Write-Host "  Terminal 2: uv run python -m src.pipeline.main --source test.mp4" -ForegroundColor Yellow
Write-Host "  Grafana:    http://localhost:3000 (admin/admin)" -ForegroundColor Yellow
Write-Host "  Spark UI:   http://localhost:8080" -ForegroundColor Yellow
