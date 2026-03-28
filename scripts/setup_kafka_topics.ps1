# ITERA Smart Sentinel - Kafka Topic Setup
# Usage: .\scripts\setup_kafka_topics.ps1

param(
    [int]$DetectionsPartitions = 3,
    [int]$ViolationsPartitions = 3,
    [int]$ReplicationFactor = 1
)

$ErrorActionPreference = "Stop"
$K = "sentinel-kafka"
$B = "localhost:9092"

Write-Host "Waiting for Kafka broker readiness..." -ForegroundColor Yellow
$maxAttempts = 30
$attempt = 0
$ready = $false
while ($attempt -lt $maxAttempts) {
    $attempt++
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    docker exec $K kafka-broker-api-versions --bootstrap-server $B 1> $null 2> $null
    $ErrorActionPreference = $previousErrorActionPreference
    if ($LASTEXITCODE -eq 0) {
        $ready = $true
        Write-Host "Kafka is ready." -ForegroundColor Green
        break
    }
    Start-Sleep -Seconds 2
}

if (-not $ready) {
    throw "Kafka broker is not reachable at $B after $($maxAttempts * 2) seconds. Ensure Docker services are up: docker compose up -d zookeeper kafka"
}

Write-Host "Creating Kafka topics..." -ForegroundColor Cyan

docker exec $K kafka-topics --create --if-not-exists --topic video.detections `
    --partitions $DetectionsPartitions --replication-factor $ReplicationFactor --bootstrap-server $B `
    --config retention.ms=3600000
Write-Host "  video.detections ($DetectionsPartitions partitions, rf=$ReplicationFactor, 1h retention)" -ForegroundColor Green

docker exec $K kafka-topics --create --if-not-exists --topic video.violations `
    --partitions $ViolationsPartitions --replication-factor $ReplicationFactor --bootstrap-server $B `
    --config retention.ms=86400000
Write-Host "  video.violations ($ViolationsPartitions partitions, rf=$ReplicationFactor, 24h retention)" -ForegroundColor Green

docker exec $K kafka-topics --list --bootstrap-server $B
