# ============================================
# ITERA Smart Sentinel - Spark Submit (Windows)
# ============================================
# Usage: .\scripts\spark_submit.ps1
# Prerequisites: docker compose up -d

$ErrorActionPreference = "Stop"
$CONTAINER = "sentinel-spark-master"
$PACKAGES  = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1"

# ── Preflight ─────────────────────────────────────────────────
$running = docker ps --filter "name=$CONTAINER" --format "{{.Names}}" 2>$null
if ($running -ne $CONTAINER) {
    Write-Host "[ERROR] $CONTAINER is not running. Run: docker compose up -d" -ForegroundColor Red
    exit 1
}

Write-Host "`nSubmitting stream_processor.py ... (Ctrl+C to stop)`n" -ForegroundColor Cyan

docker exec -it $CONTAINER spark-submit `
    --master "spark://spark-master:7077" `
    --packages "$PACKAGES" `
    --conf "spark.jars.ivy=/tmp/.ivy2" `
    --conf "spark.sql.shuffle.partitions=4" `
    --conf "spark.driver.host=spark-master" `
    --conf "spark.driver.bindAddress=0.0.0.0" `
    /app/spark/stream_processor.py

Write-Host "`n[DONE] Spark job exited." -ForegroundColor Cyan
