#!/usr/bin/env bash
# ITERA Smart Sentinel - Setup & Run Infrastructure
# Usage: bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 1. Start Docker services
echo "Starting Docker services..."
docker compose up -d
sleep 10

# 2. Kafka topics
bash scripts/setup_kafka_topics.sh

# 3. Database schema
for f in sql/001_create_dimensions.sql sql/002_create_facts.sql sql/003_create_views.sql; do
    echo "Applying $f ..."
    cat "$f" | docker exec -i sentinel-postgres psql -U postgres -d sentinel_db
done

echo ""
echo "=== Infrastructure Ready ==="
echo "  Terminal 1: .\scripts\spark_submit.ps1"
echo "  Terminal 2: uv run python -m src.pipeline.main --source test.mp4"
echo "  Grafana:    http://localhost:3000 (admin/admin)"
echo "  Spark UI:   http://localhost:8080"
