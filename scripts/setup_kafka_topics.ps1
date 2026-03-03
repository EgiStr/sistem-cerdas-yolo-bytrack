# ITERA Smart Sentinel - Kafka Topic Setup
# Usage: .\scripts\setup_kafka_topics.ps1

$ErrorActionPreference = "Stop"
$K = "sentinel-kafka"
$B = "localhost:9092"

Write-Host "Creating Kafka topics..." -ForegroundColor Cyan

docker exec $K kafka-topics --create --if-not-exists --topic video.detections `
    --partitions 3 --replication-factor 1 --bootstrap-server $B `
    --config retention.ms=3600000
Write-Host "  video.detections (1h retention)" -ForegroundColor Green

docker exec $K kafka-topics --create --if-not-exists --topic video.violations `
    --partitions 3 --replication-factor 1 --bootstrap-server $B `
    --config retention.ms=86400000
Write-Host "  video.violations (24h retention)" -ForegroundColor Green

docker exec $K kafka-topics --list --bootstrap-server $B
