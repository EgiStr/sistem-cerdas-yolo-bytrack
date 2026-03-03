#!/usr/bin/env bash
# ITERA Smart Sentinel - Kafka Topic Setup
# Usage: bash scripts/setup_kafka_topics.sh
set -euo pipefail

K="sentinel-kafka"
B="localhost:9092"

echo "Creating Kafka topics..."

docker exec $K kafka-topics --create --if-not-exists --topic video.detections \
    --partitions 3 --replication-factor 1 --bootstrap-server $B \
    --config retention.ms=3600000
echo "  video.detections (1h retention)"

docker exec $K kafka-topics --create --if-not-exists --topic video.violations \
    --partitions 3 --replication-factor 1 --bootstrap-server $B \
    --config retention.ms=86400000
echo "  video.violations (24h retention)"

docker exec $K kafka-topics --list --bootstrap-server $B
