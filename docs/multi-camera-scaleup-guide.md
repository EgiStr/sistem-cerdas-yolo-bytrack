# ITERA Smart Sentinel - Multi-Camera Scale-Up Guide

This guide explains how to run and scale the system for many camera sources in production.

## 1. Scope

This guide covers:

1. Why `event_id` is safe for multi-camera idempotency.
2. Kafka sizing and topic setup for many camera streams.
3. Spark Structured Streaming tuning for ingestion bursts.
4. PostgreSQL sink scaling with stage-table upsert flow.
5. Operations runbook and rollout checklist.

This guide assumes the current codebase where:

1. Producer partition key is camera-aware (`camera_id:track_id`).
2. Spark deduplicates by `event_id` and writes through `fact_violations_stage` plus DB upsert function.
3. Database enforces unique `event_id` on `fact_violations`.

## 2. Event Identity in Multi-Camera Production

### 2.1 Is `event_id` enough?

Yes, for transport-level idempotency and sink duplicate protection:

1. `event_id` is generated as UUIDv4 in app schema.
2. Spark stream deduplicates by `event_id` with watermark.
3. PostgreSQL enforces unique index on `event_id`.

This combination is the correct base for at-least-once pipelines with replay/retry.

### 2.2 What `event_id` does not solve

`event_id` does not merge separate business events that were generated again with a new UUID after restart/replay logic.

If you need strict business-level dedup across restarts, add a secondary logical key in analytics policy, for example:

`camera_id + violation_type + track_id + 10-second time bucket`

Keep `event_id` as technical idempotency key regardless.

## 3. Recommended Runtime Topology

Use process-per-camera or shard-per-worker topology.

### 3.1 Ingestion workers

1. Run one detector pipeline per camera, or small shards (2-4 cameras per worker).
2. Isolate failures so one broken RTSP stream does not block all streams.
3. Keep `CAMERA_ID` unique per source.

### 3.2 Kafka

1. Keep `video.detections` and `video.violations` as separate topics.
2. Use enough partitions for peak parallelism.
3. In production use replication factor >= 3.

### 3.3 Spark

1. Scale executors/cores first, then tune trigger interval.
2. Keep checkpoint reset disabled in production.
3. Tune `maxOffsetsPerTrigger` by watching consumer lag.

### 3.4 PostgreSQL

1. Keep unique index on `fact_violations.event_id`.
2. Use stage table + DB-native upsert function.
3. Partition fact table by date when retention grows.

## 4. Quick Start Commands

### 4.1 Start infrastructure

```powershell
docker compose up -d
```

### 4.2 Configure Kafka topics for desired scale

Script now supports partitions and replication factor:

```powershell
.\scripts\setup_kafka_topics.ps1 -DetectionsPartitions 12 -ViolationsPartitions 12 -ReplicationFactor 3
```

For local single-broker dev keep `-ReplicationFactor 1`.

### 4.3 Apply database migrations

```powershell
.\scripts\init-db.ps1
```

### 4.4 Start Spark stream processor

```powershell
.\scripts\spark_submit.ps1
```

### 4.5 Start camera pipelines (PowerShell example)

One process per camera:

```powershell
$env:CAMERA_ID="gate_utama_01"; uv run python -m src.pipeline.main --source rtsp://camera-01
$env:CAMERA_ID="gate_utama_02"; uv run python -m src.pipeline.main --source rtsp://camera-02
```

Background jobs example:

```powershell
Start-Job -ScriptBlock { $env:CAMERA_ID="cam_01"; uv run python -m src.pipeline.main --source rtsp://cam01 }
Start-Job -ScriptBlock { $env:CAMERA_ID="cam_02"; uv run python -m src.pipeline.main --source rtsp://cam02 }
Start-Job -ScriptBlock { $env:CAMERA_ID="cam_03"; uv run python -m src.pipeline.main --source rtsp://cam03 }
```

## 5. Sizing Profiles (Starting Point)

Use these as baseline profiles, then tune from real lag/latency metrics.

| Profile | Camera Count | Kafka Partitions (`violations`) | Spark Trigger | `maxOffsetsPerTrigger` | Notes |
|---|---:|---:|---|---:|---|
| Small | 1-10 | 6 | 10s | 1000 | Single worker cluster OK |
| Medium | 11-30 | 12 | 5-10s | 2000-5000 | Add Spark worker resources |
| Large | 31-100 | 24+ | 3-5s | 5000-20000 | Multi-broker Kafka + DB tuning required |

Rules of thumb:

1. Keep partition count >= active consumer parallelism.
2. Increase partitions before reducing trigger interval too aggressively.
3. Keep 30-40% headroom at peak throughput.

## 6. Data Path and Idempotency Flow

Current sink flow:

1. Spark parses and enriches events.
2. Spark drops duplicate `event_id` in micro-batch.
3. Spark appends batch to `fact_violations_stage`.
4. Spark calls `upsert_fact_violations_stage()`.
5. PostgreSQL performs `INSERT ... ON CONFLICT (event_id) DO NOTHING`.
6. Stage table is truncated by function.

Why this is scalable:

1. No driver-side `IN (...)` list for large batches.
2. Dedup decision runs in database engine.
3. Works well for bursty multi-camera event patterns.

## 7. Monitoring and SLOs

Track these continuously:

### 7.1 Ingestion

1. Per-camera FPS.
2. Frame read failures / reconnect count.
3. Per-camera violation rate.

### 7.2 Kafka

1. Producer error rate.
2. Consumer lag by topic and group.
3. Under-replicated partitions (production clusters).

### 7.3 Spark

1. Batch duration.
2. Input rows per batch.
3. Processed rows per second.
4. Checkpoint and restart behavior.

### 7.4 PostgreSQL

1. Insert/upsert latency.
2. Index bloat and table growth.
3. Long-running queries and lock waits.

Suggested initial SLOs:

1. P95 stream-to-db latency < 10s.
2. Consumer lag stable and draining after burst.
3. Duplicate inserts blocked at DB (no conflicting duplicate rows).

## 8. Failure and Recovery Runbook

### 8.1 Spark restart

1. Keep checkpoint directory intact.
2. Restart stream processor.
3. Verify lag drains and no duplicate fact rows are inserted.

Only use checkpoint reset for maintenance/rebuild:

```powershell
$env:SPARK_RESET_CHECKPOINT_ON_START="true"
.\scripts\spark_submit.ps1
```

Then return it to false.

### 8.2 Kafka broker issue

1. Verify broker health and topic availability.
2. Re-run topic setup script if needed (safe with `--if-not-exists`).
3. Confirm producer delivery logs and consumer lag recovery.

### 8.3 Database pressure

1. Check upsert function execution time.
2. Validate indexes (`uq_fv_event_id`, date/camera indexes).
3. If sustained pressure persists, increase DB resources and partition fact table.

## 9. Production Hardening Checklist

1. Kafka replication factor >= 3.
2. Broker count >= 3.
3. TLS/auth enabled for Kafka and DB.
4. Secrets managed securely (not plaintext env in production).
5. Alerting configured for lag, batch failures, and DB write errors.
6. Backup and restore test completed.
7. Soak test (8-24h) passed with target camera count.
8. Burst test passed at >= 2x expected peak.

## 10. Validation Queries

Check event id integrity:

```sql
SELECT COUNT(*) AS total_rows,
       COUNT(event_id) AS rows_with_event_id,
       COUNT(*) - COUNT(event_id) AS rows_missing_event_id,
       COUNT(DISTINCT event_id) AS distinct_event_id
FROM fact_violations;
```

Check duplicates (should return 0 rows):

```sql
SELECT event_id, COUNT(*) AS n
FROM fact_violations
GROUP BY event_id
HAVING COUNT(*) > 1;
```

Check stage table drained:

```sql
SELECT COUNT(*) AS stage_rows
FROM fact_violations_stage;
```

## 11. Known Limits and Next Improvements

1. Add optional logical dedup key for business-level dedup across restarts.
2. Add camera shard supervisor script for easier multi-process lifecycle.
3. Add per-camera topic option if strict camera isolation is required.
4. Add periodic archive/retention policy for large fact tables.

---

Maintainer note:

When changing scale-sensitive settings, update both runtime and documentation together to avoid configuration drift.
