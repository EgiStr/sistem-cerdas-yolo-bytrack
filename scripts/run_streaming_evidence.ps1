# ================================================================
# Evidence Collector — Subbab 5
# Distribusi dan Pemrosesan Aliran Data (Kafka & Spark Streaming)
# ================================================================
#
# Script ini menjalankan pengumpulan evidence secara berurutan:
#   1. Kafka evidence (topic structure, producer/consumer, E2E latency)
#   2. Spark metrics (micro-batch duration, processing rate)
#
# Prerequisites:
#   docker compose up -d   (Kafka, PostgreSQL, Spark running)
#
# Usage:
#   .\scripts\run_streaming_evidence.ps1
#   .\scripts\run_streaming_evidence.ps1 -NumEvents 500
#   .\scripts\run_streaming_evidence.ps1 -SkipSpark
# ================================================================

param(
    [int]$NumEvents = 200,
    [string]$SparkUrl = "http://localhost:4040",
    [int]$MaxBatches = 30,
    [switch]$SkipSpark,
    [switch]$WriteDb
)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot\..

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  ITERA Smart Sentinel — Streaming Evidence Collector" -ForegroundColor Cyan
Write-Host "  Subbab 5: Distribusi & Pemrosesan Aliran Data" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

# ── Step 1: Check Docker services ─────────────────────────────
Write-Host "`n[1/4] Checking Docker services..." -ForegroundColor Yellow
$kafkaRunning = docker ps --filter "name=sentinel-kafka" --format "{{.Names}}" 2>$null
$postgresRunning = docker ps --filter "name=sentinel-postgres" --format "{{.Names}}" 2>$null
$sparkRunning = docker ps --filter "name=sentinel-spark-master" --format "{{.Names}}" 2>$null

if ($kafkaRunning) {
    Write-Host "  ✅ Kafka is running" -ForegroundColor Green
} else {
    Write-Host "  ❌ Kafka not running. Start with: docker compose up -d" -ForegroundColor Red
    Write-Host "  Attempting to start..." -ForegroundColor Yellow
    docker compose up -d kafka zookeeper
    Start-Sleep -Seconds 15
}

if ($postgresRunning) {
    Write-Host "  ✅ PostgreSQL is running" -ForegroundColor Green
} else {
    Write-Host "  ⚠️  PostgreSQL not running" -ForegroundColor Yellow
}

if ($sparkRunning) {
    Write-Host "  ✅ Spark Master is running" -ForegroundColor Green
} else {
    Write-Host "  ⚠️  Spark not running (Part 4 will be skipped)" -ForegroundColor Yellow
}

# ── Step 2: Run Kafka evidence ─────────────────────────────────
Write-Host "`n[2/4] Running Kafka evidence collection..." -ForegroundColor Yellow
Write-Host "       ($NumEvents events, topic structure, E2E latency)" -ForegroundColor DarkGray

uv run python scripts/evidence_streaming.py `
    --num-events $NumEvents `
    --spark-url $SparkUrl `
    --consumer-timeout 15

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n  ✅ Kafka evidence saved to benchmark/evidence_streaming.json" -ForegroundColor Green
} else {
    Write-Host "`n  ❌ Kafka evidence collection failed (exit code: $LASTEXITCODE)" -ForegroundColor Red
}

# ── Step 3: Run Spark metrics collector ────────────────────────
if (-not $SkipSpark) {
    Write-Host "`n[3/4] Running Spark Streaming metrics collector..." -ForegroundColor Yellow
    Write-Host "       (max $MaxBatches batches, trigger=5s)" -ForegroundColor DarkGray
    Write-Host "       NOTE: Send events via pipeline or evidence_streaming.py" -ForegroundColor DarkGray
    Write-Host "             while this is running to capture non-empty batches." -ForegroundColor DarkGray

    $sparkSubmitArgs = @(
        "--packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1",
        "/app/spark/spark_metrics_collector.py",
        "--max-batches", "$MaxBatches"
    )
    if ($WriteDb) {
        $sparkSubmitArgs += "--write-db"
    }

    if ($sparkRunning) {
        Write-Host "  Submitting to Spark cluster via Docker..." -ForegroundColor DarkGray
        docker exec sentinel-spark-master /opt/bitnami/spark/bin/spark-submit @sparkSubmitArgs
    } else {
        Write-Host "  ⚠️  Spark not running in Docker. Trying local spark-submit..." -ForegroundColor Yellow
        Write-Host "  If spark-submit is not in PATH, run manually:" -ForegroundColor DarkGray
        Write-Host "    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8,org.postgresql:postgresql:42.7.1 spark/spark_metrics_collector.py --max-batches $MaxBatches" -ForegroundColor DarkGray

        try {
            spark-submit `
                --packages "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8,org.postgresql:postgresql:42.7.1" `
                spark/spark_metrics_collector.py `
                --max-batches $MaxBatches
        } catch {
            Write-Host "  ❌ spark-submit not found. Install Spark or run via Docker." -ForegroundColor Red
        }
    }
} else {
    Write-Host "`n[3/4] Skipping Spark metrics (--SkipSpark)" -ForegroundColor DarkGray
}

# ── Step 4: Summary ────────────────────────────────────────────
Write-Host "`n[4/4] Evidence files generated:" -ForegroundColor Yellow

$files = @(
    "benchmark/evidence_streaming.json",
    "benchmark/spark_streaming_metrics.json"
)

foreach ($f in $files) {
    if (Test-Path $f) {
        $size = (Get-Item $f).Length
        Write-Host "  ✅ $f ($([math]::Round($size/1024, 1)) KB)" -ForegroundColor Green
    } else {
        Write-Host "  ⏭️  $f (not generated)" -ForegroundColor DarkGray
    }
}

Write-Host "`n================================================================" -ForegroundColor Cyan
Write-Host "  Evidence collection complete!" -ForegroundColor Cyan
Write-Host "  Output files in benchmark/ directory" -ForegroundColor Cyan
Write-Host "================================================================`n" -ForegroundColor Cyan
