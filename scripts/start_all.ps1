# ITERA Smart Sentinel - Start Full Pipeline
# Runs Spark (background) + Detection pipeline (foreground).
# Usage:
#   .\scripts\start_all.ps1                        # default: test.mp4
#   .\scripts\start_all.ps1 -Video my.mp4 -Display # with display

param(
    [string]$Video = "test.mp4",
    [switch]$Display,
    [switch]$NoKafka
)

$ErrorActionPreference = "Stop"

# Check video file exists
if (-not (Test-Path $Video)) {
    Write-Host "Video not found: $Video" -ForegroundColor Red; exit 1
}

# Start Spark in background (skip if already running)
$sparkRunning = docker exec sentinel-spark-master ps aux 2>$null | Select-String "stream_processor"
if (-not $sparkRunning) {
    Write-Host "Starting Spark stream processor..." -ForegroundColor Cyan
    docker exec -d sentinel-spark-master spark-submit `
        --master "spark://spark-master:7077" `
        --packages "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1" `
        --conf "spark.jars.ivy=/tmp/.ivy2" `
        --conf "spark.sql.shuffle.partitions=4" `
        --conf "spark.driver.host=spark-master" `
        --conf "spark.driver.bindAddress=0.0.0.0" `
        /app/spark/stream_processor.py
    Write-Host "Waiting 15s for Spark..." -ForegroundColor DarkGray
    Start-Sleep 15
} else {
    Write-Host "Spark already running." -ForegroundColor Green
}

# Start detection pipeline
Write-Host "Starting detection pipeline... (Ctrl+C to stop)" -ForegroundColor Green
$args_list = @("run", "python", "-m", "src.pipeline.main", "--source", $Video)
if ($Display) { $args_list += "--display" }
if ($NoKafka) { $args_list += "--no-kafka" }
& uv @args_list
