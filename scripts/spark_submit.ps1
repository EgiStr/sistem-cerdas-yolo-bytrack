# ============================================
# ITERA Smart Sentinel - Spark Submit (Windows)
# ============================================
# Usage: .\scripts\spark_submit.ps1
# Prerequisites: docker compose up -d

$ErrorActionPreference = "Stop"
$CONTAINER = "sentinel-spark-master"
$WORKER_CONTAINER = "sentinel-spark-worker"
$KAFKA_CONTAINER = "sentinel-kafka"
$PACKAGES  = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1"
$CHECKPOINT_DIR = "/tmp/sentinel-checkpoints"
$IVY_DIR = "/tmp/.ivy2"

# ── Preflight ─────────────────────────────────────────────────
$running = docker ps --filter "name=$CONTAINER" --format "{{.Names}}" 2>$null
if ($running -ne $CONTAINER) {
    Write-Host "[ERROR] $CONTAINER is not running. Run: docker compose up -d" -ForegroundColor Red
    exit 1
}

$workerRunning = docker ps --filter "name=$WORKER_CONTAINER" --format "{{.Names}}" 2>$null
if ($workerRunning -ne $WORKER_CONTAINER) {
    Write-Host "[ERROR] $WORKER_CONTAINER is not running. Run: docker compose up -d" -ForegroundColor Red
    exit 1
}

$kafkaRunning = docker ps --filter "name=$KAFKA_CONTAINER" --format "{{.Names}}" 2>$null
if ($kafkaRunning -ne $KAFKA_CONTAINER) {
    Write-Host "[ERROR] $KAFKA_CONTAINER is not running. Run: docker compose up -d" -ForegroundColor Red
    exit 1
}

Write-Host "Waiting for Kafka broker readiness..." -ForegroundColor Yellow
$maxAttempts = 30
$attempt = 0
$kafkaReady = $false
while ($attempt -lt $maxAttempts) {
    $attempt++
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    docker exec $KAFKA_CONTAINER kafka-broker-api-versions --bootstrap-server localhost:9092 1> $null 2> $null
    $ErrorActionPreference = $previousErrorActionPreference
    if ($LASTEXITCODE -eq 0) {
        $kafkaReady = $true
        break
    }
    Start-Sleep -Seconds 2
}

if (-not $kafkaReady) {
    Write-Host "[ERROR] Kafka is not ready after $($maxAttempts * 2) seconds." -ForegroundColor Red
    exit 1
}

Write-Host "Ensuring checkpoint path is writable by Spark executors..." -ForegroundColor Yellow
docker exec $CONTAINER sh -lc "mkdir -p $CHECKPOINT_DIR && chown -R spark:spark $CHECKPOINT_DIR && chmod -R u+rwX,g+rwX $CHECKPOINT_DIR"

Write-Host "Ensuring Ivy cache path is writable by Spark submit user..." -ForegroundColor Yellow
docker exec $CONTAINER sh -lc "mkdir -p $IVY_DIR && chown -R spark:spark $IVY_DIR && chmod -R u+rwX,g+rwX $IVY_DIR"

Write-Host "`nSubmitting stream_processor.py ... (Ctrl+C to stop)`n" -ForegroundColor Cyan

docker exec -u spark -it $CONTAINER spark-submit `
    --master "spark://spark-master:7077" `
    --packages "$PACKAGES" `
    --conf "spark.jars.ivy=/tmp/.ivy2" `
    --conf "spark.sql.shuffle.partitions=4" `
    --conf "spark.driver.host=spark-master" `
    --conf "spark.driver.bindAddress=0.0.0.0" `
    /app/spark/stream_processor.py

Write-Host "`n[DONE] Spark job exited." -ForegroundColor Cyan
