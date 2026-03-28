"""
Evidence Script — Subbab 5: Distribusi dan Pemrosesan Aliran Data
(Apache Kafka & Spark Structured Streaming)

Collects evidence for:
  1. Kafka Topic Structure (metadata, partitions, replication, broker info)
  2. Producer Throughput & Delivery Guarantee (produce N events, verify acks)
  3. Consumer Verification (consume all, verify zero message loss)
  4. Spark Structured Streaming Metrics (via REST API at :4040)

Prerequisites:
  - Docker services running: docker compose up -d
  - (Optional) Spark stream processor running for Part 4

Usage:
    uv run python scripts/evidence_streaming.py
    uv run python scripts/evidence_streaming.py --num-events 500
    uv run python scripts/evidence_streaming.py --spark-url http://localhost:4040
"""

import json
import time
import sys
import os
import argparse
import uuid
import statistics
from datetime import datetime, timezone
from collections import defaultdict

from confluent_kafka import Producer, Consumer, KafkaError, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic
from loguru import logger

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import settings
from src.utils.schemas import ViolationEvent, BoundingBox

# Try to import requests for Spark REST API
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════
BOOTSTRAP_SERVERS = settings.kafka_bootstrap_servers
TOPIC = settings.kafka_topic_violations
OUTPUT_PATH = "benchmark/evidence_streaming.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Streaming evidence collector")
    parser.add_argument("--num-events", type=int, default=200,
                        help="Number of synthetic events to produce (default: 200)")
    parser.add_argument("--spark-url", type=str, default="http://localhost:4040",
                        help="Spark UI base URL for REST API metrics")
    parser.add_argument("--kafka-servers", type=str, default=BOOTSTRAP_SERVERS,
                        help="Kafka bootstrap servers")
    parser.add_argument("--topic", type=str, default=TOPIC,
                        help="Kafka topic name")
    parser.add_argument("--consumer-timeout", type=float, default=15.0,
                        help="Seconds to wait for consumer to drain all messages")
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════
# PART 1: Kafka Topic Structure & Broker Metadata
# ═══════════════════════════════════════════════════════════════
def collect_kafka_metadata(bootstrap_servers: str, topic: str) -> dict:
    """Collect Kafka cluster and topic metadata."""
    print("\n" + "=" * 70)
    print("PART 1: KAFKA TOPIC STRUCTURE & BROKER METADATA")
    print("=" * 70)

    admin = AdminClient({"bootstrap.servers": bootstrap_servers})

    # ── Cluster metadata ──
    metadata = admin.list_topics(timeout=10)
    broker_info = []
    for broker_id, broker in metadata.brokers.items():
        broker_info.append({
            "broker_id": broker_id,
            "host": broker.host,
            "port": broker.port,
        })
        print(f"  Broker {broker_id}: {broker.host}:{broker.port}")

    # ── All topics ──
    all_topics = sorted(metadata.topics.keys())
    print(f"\n  Topics in cluster ({len(all_topics)}):")
    for t in all_topics:
        print(f"    - {t}")

    # ── Target topic detail ──
    topic_meta = metadata.topics.get(topic)
    if topic_meta is None:
        print(f"\n  [WARN] Topic '{topic}' not found. Creating it...")
        new_topic = NewTopic(topic, num_partitions=1, replication_factor=1)
        fs = admin.create_topics([new_topic])
        for t_name, f in fs.items():
            try:
                f.result()
                print(f"  Created topic: {t_name}")
            except Exception as e:
                print(f"  Topic creation note: {e}")
        # Re-fetch metadata
        time.sleep(2)
        metadata = admin.list_topics(timeout=10)
        topic_meta = metadata.topics.get(topic)

    partitions = {}
    if topic_meta:
        print(f"\n  Topic: {topic}")
        print(f"  Partitions: {len(topic_meta.partitions)}")
        for pid, pdata in topic_meta.partitions.items():
            part_detail = {
                "partition_id": pid,
                "leader": pdata.leader,
                "replicas": list(pdata.replicas),
                "isrs": list(pdata.isrs),
            }
            partitions[pid] = part_detail
            print(f"    Partition {pid}: leader={pdata.leader}, "
                  f"replicas={pdata.replicas}, ISR={pdata.isrs}")

    # ── Watermark offsets (low/high) per partition ──
    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": f"evidence-metadata-{uuid.uuid4().hex[:8]}",
        "auto.offset.reset": "earliest",
    })

    offset_info = {}
    if topic_meta:
        for pid in topic_meta.partitions:
            tp = TopicPartition(topic, pid)
            low, high = consumer.get_watermark_offsets(tp, timeout=5)
            offset_info[pid] = {"low": low, "high": high, "messages_available": high - low}
            print(f"    Partition {pid} offsets: low={low}, high={high}, "
                  f"available={high - low}")
    consumer.close()

    result = {
        "bootstrap_servers": bootstrap_servers,
        "brokers": broker_info,
        "total_topics": len(all_topics),
        "all_topic_names": all_topics,
        "target_topic": topic,
        "num_partitions": len(partitions),
        "partitions": partitions,
        "offsets_per_partition": offset_info,
        "replication_factor": len(list(partitions.values())[0]["replicas"]) if partitions else 0,
    }

    print(f"\n  Replication factor: {result['replication_factor']}")
    return result


# ═══════════════════════════════════════════════════════════════
# PART 2: Producer Throughput & Delivery Guarantee
# ═══════════════════════════════════════════════════════════════
def generate_synthetic_event(idx: int) -> ViolationEvent:
    """Generate a synthetic ViolationEvent for testing."""
    return ViolationEvent(
        event_id=f"evidence-test-{uuid.uuid4().hex[:12]}",
        track_id=1000 + (idx % 50),  # 50 unique tracks
        timestamp=datetime.now(timezone.utc),
        camera_id=settings.camera_id,
        violation_type="no_helmet",
        confidence=0.75 + (idx % 25) * 0.01,
        bbox=BoundingBox(x1=100 + idx % 50, y1=200, x2=250 + idx % 50, y2=400),
        frame_number=idx * 5,
        processing_latency_ms=15.0 + (idx % 10),
    )


def build_partition_key(event: ViolationEvent) -> bytes:
    """Mirror runtime producer key format: camera_id:track_id."""
    return f"{event.camera_id}:{event.track_id}".encode("utf-8")


def run_producer_benchmark(bootstrap_servers: str, topic: str,
                           num_events: int) -> dict:
    """Produce N events, measure throughput and delivery success rate."""
    print("\n" + "=" * 70)
    print(f"PART 2: PRODUCER THROUGHPUT ({num_events} events)")
    print("=" * 70)

    delivered = []
    failed = []
    delivery_latencies = []

    def delivery_callback(err, msg):
        ts = time.perf_counter()
        if err is not None:
            failed.append(str(err))
        else:
            delivered.append({
                "partition": msg.partition(),
                "offset": msg.offset(),
                "latency_ms": 0,  # updated below
            })

    producer = Producer({
        "bootstrap.servers": bootstrap_servers,
        "client.id": "sentinel-evidence-producer",
        "enable.idempotence": True,
        "acks": "all",
        "retries": 1000000,
        "max.in.flight.requests.per.connection": 5,
        "retry.backoff.ms": 100,
        "linger.ms": 5,
        "batch.num.messages": 100,
        "compression.type": "snappy",
    })

    # ── Produce events ──
    event_ids_sent = []
    payloads_bytes = []
    send_timestamps = []

    print(f"  Producing {num_events} events to '{topic}'...")
    produce_start = time.perf_counter()

    for i in range(num_events):
        event = generate_synthetic_event(i)
        payload = json.dumps(event.to_kafka_dict()).encode("utf-8")
        event_ids_sent.append(event.event_id)
        payloads_bytes.append(len(payload))
        send_timestamps.append(time.perf_counter())

        producer.produce(
            topic=topic,
            key=build_partition_key(event),
            value=payload,
            callback=delivery_callback,
        )
        # Poll periodically to trigger callbacks
        if i % 50 == 0:
            producer.poll(0)

    # Flush all remaining
    remaining = producer.flush(timeout=30)
    produce_end = time.perf_counter()
    produce_duration = produce_end - produce_start

    total_bytes = sum(payloads_bytes)
    avg_payload = total_bytes / num_events if num_events > 0 else 0

    # ── Compute metrics ──
    msgs_per_sec = num_events / produce_duration if produce_duration > 0 else 0
    bytes_per_sec = total_bytes / produce_duration if produce_duration > 0 else 0
    delivery_rate = len(delivered) / num_events * 100 if num_events > 0 else 0

    result = {
        "num_events_sent": num_events,
        "num_delivered": len(delivered),
        "num_failed": len(failed),
        "num_remaining_in_queue": remaining,
        "delivery_success_rate_pct": round(delivery_rate, 2),
        "produce_duration_s": round(produce_duration, 3),
        "throughput_msgs_per_sec": round(msgs_per_sec, 1),
        "throughput_bytes_per_sec": round(bytes_per_sec, 1),
        "throughput_kb_per_sec": round(bytes_per_sec / 1024, 2),
        "total_bytes_sent": total_bytes,
        "avg_payload_bytes": round(avg_payload, 1),
        "compression": "snappy",
        "acks_mode": "all",
        "producer_config": {
            "linger_ms": 5,
            "batch_num_messages": 100,
            "retries": 1000000,
            "enable_idempotence": True,
            "max_in_flight_requests_per_connection": 5,
        },
        "partition_key_format": "camera_id:track_id",
        "event_ids_sent": event_ids_sent,
        "failed_errors": failed[:10],  # first 10 errors max
    }

    print(f"  Delivered:  {len(delivered)}/{num_events} "
          f"({delivery_rate:.1f}%)")
    print(f"  Failed:     {len(failed)}")
    print(f"  Duration:   {produce_duration:.3f}s")
    print(f"  Throughput: {msgs_per_sec:.1f} msgs/sec, "
          f"{bytes_per_sec / 1024:.2f} KB/sec")
    print(f"  Avg payload: {avg_payload:.0f} bytes")

    return result


# ═══════════════════════════════════════════════════════════════
# PART 3: Consumer Verification (Zero Message Loss)
# ═══════════════════════════════════════════════════════════════
def run_consumer_verification(bootstrap_servers: str, topic: str,
                              expected_event_ids: list[str],
                              timeout_sec: float) -> dict:
    """Consume messages and verify all produced events are received."""
    print("\n" + "=" * 70)
    print(f"PART 3: CONSUMER VERIFICATION ({len(expected_event_ids)} expected)")
    print("=" * 70)

    group_id = f"evidence-verify-{uuid.uuid4().hex[:8]}"
    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
        "fetch.min.bytes": 1,
        "fetch.wait.max.ms": 100,
    })
    consumer.subscribe([topic])

    received_events = []
    received_event_ids = set()
    consume_latencies = []
    sample_messages = []
    partition_counts = defaultdict(int)

    print(f"  Consuming from '{topic}' (timeout={timeout_sec}s)...")
    consume_start = time.perf_counter()
    last_msg_time = time.perf_counter()
    total_bytes_received = 0

    while True:
        elapsed = time.perf_counter() - last_msg_time
        if elapsed > timeout_sec:
            break

        msg = consumer.poll(timeout=1.0)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                continue
            logger.warning(f"Consumer error: {msg.error()}")
            continue

        last_msg_time = time.perf_counter()
        value = json.loads(msg.value().decode("utf-8"))
        event_id = value.get("event_id", "")
        msg_bytes = len(msg.value())
        total_bytes_received += msg_bytes

        received_events.append({
            "event_id": event_id,
            "partition": msg.partition(),
            "offset": msg.offset(),
            "timestamp_type": msg.timestamp()[0],
            "timestamp_ms": msg.timestamp()[1],
        })
        received_event_ids.add(event_id)
        partition_counts[msg.partition()] += 1

        # Store first 3 as sample JSON
        if len(sample_messages) < 3:
            sample_messages.append({
                "kafka_metadata": {
                    "topic": msg.topic(),
                    "partition": msg.partition(),
                    "offset": msg.offset(),
                    "key": msg.key().decode("utf-8") if msg.key() else None,
                    "timestamp_ms": msg.timestamp()[1],
                },
                "payload": value,
            })

    consume_end = time.perf_counter()
    consume_duration = consume_end - consume_start
    consumer.close()

    # ── Verify message completeness ──
    expected_set = set(expected_event_ids)
    matched = expected_set & received_event_ids
    missing = expected_set - received_event_ids
    extra = received_event_ids - expected_set  # from previous runs or other producers

    num_expected = len(expected_event_ids)
    num_matched = len(matched)
    num_total_received = len(received_events)
    match_rate = num_matched / num_expected * 100 if num_expected > 0 else 0
    consume_rate = num_total_received / consume_duration if consume_duration > 0 else 0

    result = {
        "consumer_group_id": group_id,
        "num_expected": num_expected,
        "num_total_received": num_total_received,
        "num_matched": num_matched,
        "num_missing": len(missing),
        "num_extra_from_previous": len(extra),
        "match_rate_pct": round(match_rate, 2),
        "message_loss": len(missing),
        "message_loss_pct": round((len(missing) / num_expected * 100) if num_expected > 0 else 0, 2),
        "consume_duration_s": round(consume_duration, 3),
        "consume_rate_msgs_per_sec": round(consume_rate, 1),
        "total_bytes_received": total_bytes_received,
        "partition_distribution": dict(partition_counts),
        "sample_messages": sample_messages,
        "missing_event_ids": list(missing)[:10],  # first 10
    }

    print(f"  Total received:   {num_total_received} messages")
    print(f"  Matched to sent:  {num_matched}/{num_expected} ({match_rate:.1f}%)")
    print(f"  Missing:          {len(missing)}")
    print(f"  Extra (previous): {len(extra)}")
    print(f"  Duration:         {consume_duration:.3f}s")
    print(f"  Consumer rate:    {consume_rate:.1f} msgs/sec")
    print(f"  Partitions:       {dict(partition_counts)}")

    if len(missing) == 0 and num_matched == num_expected:
        print(f"  ✅ ZERO MESSAGE LOSS — All {num_expected} events verified!")
    else:
        print(f"  ⚠️  {len(missing)} messages missing out of {num_expected}")

    return result


# ═══════════════════════════════════════════════════════════════
# PART 4: Spark Structured Streaming Metrics (REST API)
# ═══════════════════════════════════════════════════════════════
def collect_spark_metrics(spark_url: str) -> dict:
    """Query Spark UI REST API for streaming statistics."""
    print("\n" + "=" * 70)
    print("PART 4: SPARK STRUCTURED STREAMING METRICS")
    print("=" * 70)

    if not HAS_REQUESTS:
        print("  [SKIP] 'requests' library not installed. Install with: uv add requests")
        return {"status": "skipped", "reason": "requests library not available"}

    base_url = spark_url.rstrip("/")

    # ── Get application list ──
    try:
        resp = requests.get(f"{base_url}/api/v1/applications", timeout=5)
        resp.raise_for_status()
        apps = resp.json()
    except Exception as e:
        print(f"  [SKIP] Spark UI not reachable at {base_url}: {e}")
        print(f"  Make sure Spark stream processor is running and UI is at {base_url}")
        return {"status": "unreachable", "spark_url": base_url, "error": str(e)}

    if not apps:
        print("  [SKIP] No Spark applications found")
        return {"status": "no_applications", "spark_url": base_url}

    app = apps[0]
    app_id = app["id"]
    app_name = app.get("name", "unknown")
    print(f"  Application: {app_name} ({app_id})")

    result = {
        "status": "connected",
        "spark_url": base_url,
        "app_id": app_id,
        "app_name": app_name,
    }

    # ── Streaming statistics ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/streaming/statistics",
            timeout=5,
        )
        if resp.status_code == 200:
            stats = resp.json()
            result["streaming_statistics"] = stats
            print(f"  Avg Input Rate:       {stats.get('avgInputRate', 'N/A')} events/sec")
            print(f"  Avg Scheduling Delay: {stats.get('avgSchedulingDelay', 'N/A')} ms")
            print(f"  Avg Processing Time:  {stats.get('avgProcessingTime', 'N/A')} ms")
            print(f"  Avg Total Delay:      {stats.get('avgTotalDelay', 'N/A')} ms")
        else:
            print(f"  Streaming stats endpoint returned {resp.status_code} — "
                  f"may be using Structured Streaming (different API)")
    except Exception as e:
        print(f"  Could not fetch streaming statistics: {e}")

    # ── SQL/Structured Streaming queries ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/sql",
            timeout=5,
        )
        if resp.status_code == 200:
            sql_queries = resp.json()
            streaming_queries = [
                q for q in sql_queries
                if q.get("status", "").upper() == "RUNNING"
                or "streaming" in q.get("description", "").lower()
                or q.get("runningJobs") 
            ]
            result["num_sql_queries"] = len(sql_queries)
            result["num_streaming_queries"] = len(streaming_queries)
            print(f"  SQL Queries: {len(sql_queries)} total, "
                  f"{len(streaming_queries)} streaming")
    except Exception as e:
        print(f"  Could not fetch SQL queries: {e}")

    # ── Structured Streaming query progress (Spark 3.x) ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/streaming/batches",
            timeout=5,
        )
        if resp.status_code == 200:
            batches = resp.json()
            result["recent_batches"] = batches[:20] if isinstance(batches, list) else batches
            if isinstance(batches, list) and len(batches) > 0:
                batch_durations = []
                input_rows_list = []
                for b in batches:
                    bd = b.get("batchDuration", b.get("processingTime"))
                    if bd is not None:
                        batch_durations.append(bd)
                    ir = b.get("numInputRows", b.get("inputSize"))
                    if ir is not None:
                        input_rows_list.append(ir)

                if batch_durations:
                    result["batch_duration_stats_ms"] = {
                        "mean": round(statistics.mean(batch_durations), 1),
                        "median": round(statistics.median(batch_durations), 1),
                        "min": min(batch_durations),
                        "max": max(batch_durations),
                    }
                    print(f"  Batch Duration (ms): mean={result['batch_duration_stats_ms']['mean']}, "
                          f"median={result['batch_duration_stats_ms']['median']}")

                if input_rows_list:
                    result["input_rows_per_batch_stats"] = {
                        "mean": round(statistics.mean(input_rows_list), 1),
                        "total": sum(input_rows_list),
                        "max": max(input_rows_list),
                    }
                    print(f"  Input rows/batch: mean={result['input_rows_per_batch_stats']['mean']}, "
                          f"total={result['input_rows_per_batch_stats']['total']}")
    except Exception as e:
        print(f"  Could not fetch batch info: {e}")

    # ── Jobs info ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/jobs",
            timeout=5,
        )
        if resp.status_code == 200:
            jobs = resp.json()
            job_status_counts = defaultdict(int)
            for j in jobs:
                job_status_counts[j.get("status", "UNKNOWN")] += 1
            result["jobs_summary"] = {
                "total": len(jobs),
                "by_status": dict(job_status_counts),
            }
            print(f"  Jobs: {len(jobs)} total — {dict(job_status_counts)}")
    except Exception as e:
        print(f"  Could not fetch jobs: {e}")

    # ── Executors info ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/executors",
            timeout=5,
        )
        if resp.status_code == 200:
            executors = resp.json()
            executor_info = []
            for ex in executors:
                executor_info.append({
                    "id": ex.get("id"),
                    "host": ex.get("hostPort"),
                    "totalCores": ex.get("totalCores"),
                    "memoryUsed_bytes": ex.get("memoryUsed"),
                    "maxMemory_bytes": ex.get("maxMemory"),
                    "totalTasks": ex.get("totalTasks"),
                    "activeTasks": ex.get("activeTasks"),
                    "completedTasks": ex.get("completedTasks"),
                    "failedTasks": ex.get("failedTasks"),
                    "totalInputBytes": ex.get("totalInputBytes"),
                })
            result["executors"] = executor_info
            print(f"  Executors: {len(executors)}")
            for ex in executor_info:
                print(f"    [{ex['id']}] cores={ex['totalCores']}, "
                      f"tasks={ex['totalTasks']}, "
                      f"memory={ex['memoryUsed_bytes']}")
    except Exception as e:
        print(f"  Could not fetch executors: {e}")

    # ── Environment info ──
    try:
        resp = requests.get(
            f"{base_url}/api/v1/applications/{app_id}/environment",
            timeout=5,
        )
        if resp.status_code == 200:
            env = resp.json()
            spark_props = {k: v for k, v in env.get("sparkProperties", [])}
            result["spark_config"] = {
                "spark.master": spark_props.get("spark.master"),
                "spark.driver.memory": spark_props.get("spark.driver.memory"),
                "spark.sql.shuffle.partitions": spark_props.get("spark.sql.shuffle.partitions"),
                "spark.app.name": spark_props.get("spark.app.name"),
                "spark.sql.streaming.trigger": spark_props.get(
                    "spark.sql.streaming.trigger.processingTime"),
            }
            print(f"  Config: master={spark_props.get('spark.master')}, "
                  f"driver.memory={spark_props.get('spark.driver.memory')}")
    except Exception as e:
        print(f"  Could not fetch environment: {e}")

    return result


# ═══════════════════════════════════════════════════════════════
# PART 5: End-to-End Latency (Producer → Consumer round-trip)
# ═══════════════════════════════════════════════════════════════
def measure_e2e_latency(bootstrap_servers: str, topic: str,
                        num_pings: int = 20) -> dict:
    """Measure end-to-end produce→consume latency for individual messages."""
    print("\n" + "=" * 70)
    print(f"PART 5: END-TO-END KAFKA LATENCY ({num_pings} pings)")
    print("=" * 70)

    # Dedicated consumer for latency test
    latency_group = f"evidence-latency-{uuid.uuid4().hex[:8]}"
    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": latency_group,
        "auto.offset.reset": "latest",
        "fetch.min.bytes": 1,
        "fetch.wait.max.ms": 50,
    })
    consumer.subscribe([topic])

    # Drain any pending messages first
    print("  Draining pending messages...")
    drain_start = time.time()
    while time.time() - drain_start < 3:
        msg = consumer.poll(0.5)
        if msg is None:
            break

    producer = Producer({
        "bootstrap.servers": bootstrap_servers,
        "client.id": "sentinel-latency-probe",
        "enable.idempotence": True,
        "acks": "all",
        "retries": 1000000,
        "max.in.flight.requests.per.connection": 5,
        "linger.ms": 0,  # No batching for latency test
    })

    latencies_ms = []
    print(f"  Sending {num_pings} latency probes...")

    for i in range(num_pings):
        event = generate_synthetic_event(10000 + i)
        ping_id = f"latency-ping-{uuid.uuid4().hex[:8]}"
        event.event_id = ping_id
        payload = json.dumps(event.to_kafka_dict()).encode("utf-8")

        t_send = time.perf_counter()
        producer.produce(
            topic=topic,
            key=build_partition_key(event),
            value=payload,
        )
        producer.flush(timeout=5)

        # Wait for the message to appear
        t_received = None
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            msg = consumer.poll(0.1)
            if msg is None:
                continue
            if msg.error():
                continue
            value = json.loads(msg.value().decode("utf-8"))
            if value.get("event_id") == ping_id:
                t_received = time.perf_counter()
                break

        if t_received:
            lat = (t_received - t_send) * 1000
            latencies_ms.append(lat)

    consumer.close()

    if not latencies_ms:
        print("  [WARN] No latency measurements collected")
        return {"status": "no_measurements"}

    result = {
        "num_pings": num_pings,
        "num_successful": len(latencies_ms),
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2),
            "median": round(statistics.median(latencies_ms), 2),
            "min": round(min(latencies_ms), 2),
            "max": round(max(latencies_ms), 2),
            "p95": round(sorted(latencies_ms)[int(len(latencies_ms) * 0.95)], 2)
                   if len(latencies_ms) >= 2 else round(max(latencies_ms), 2),
            "stdev": round(statistics.stdev(latencies_ms), 2)
                     if len(latencies_ms) >= 2 else 0,
        },
        "all_latencies_ms": [round(l, 2) for l in latencies_ms],
    }

    print(f"  Successful:    {len(latencies_ms)}/{num_pings}")
    print(f"  Mean latency:  {result['latency_ms']['mean']:.2f} ms")
    print(f"  Median:        {result['latency_ms']['median']:.2f} ms")
    print(f"  Min:           {result['latency_ms']['min']:.2f} ms")
    print(f"  Max:           {result['latency_ms']['max']:.2f} ms")
    print(f"  P95:           {result['latency_ms']['p95']:.2f} ms")

    return result


# ═══════════════════════════════════════════════════════════════
# PART 6: Spark foreachBatch Metrics Collector
#         (runs as Spark stream processor wrapper)
# ═══════════════════════════════════════════════════════════════
def generate_spark_metrics_collector_info() -> dict:
    """
    Info about the Spark batch metrics that stream_processor.py
    already captures via foreachBatch print statements.
    
    The Spark trigger is set to processingTime='10 seconds' in
    stream_processor.py, meaning micro-batches execute every 10s.
    """
    print("\n" + "=" * 70)
    print("PART 6: SPARK STREAM PROCESSOR CONFIGURATION")
    print("=" * 70)

    config = {
        "trigger_interval": "10 seconds",
        "watermark_duration": "30 seconds",
        "dedup_keys": ["event_id"],
        "output_mode": "append",
        "sink_type": "foreachBatch → stage table + PostgreSQL upsert",
        "checkpoint_dir": settings.spark_checkpoint_dir,
        "kafka_source": {
            "bootstrap_servers": settings.kafka_bootstrap_servers_internal,
            "topic": settings.kafka_topic_violations,
            "starting_offsets": "latest",
            "max_offsets_per_trigger": 1000,
            "fail_on_data_loss": False,
        },
        "spark_config": {
            "master": settings.spark_master,
            "driver_memory": settings.spark_driver_memory,
            "shuffle_partitions": 4,
            "app_name": "ITERA-Smart-Sentinel-StreamProcessor",
        },
        "enrichment": {
            "time_dimensions": [
                "hour", "minute", "day_of_week", "date",
                "week_of_year", "month", "year", "time_period"
            ],
            "time_period_labels": {
                "05-10": "pagi",
                "11-14": "siang",
                "15-17": "sore",
                "else": "malam",
            },
        },
        "database_target": {
            "tables": ["dim_time", "fact_violations"],
            "jdbc_url": f"jdbc:postgresql://{settings.supabase_db_host}:{settings.supabase_db_port}/{settings.supabase_db_name}",
            "write_mode": "append",
        },
    }

    print(f"  Trigger:        {config['trigger_interval']} micro-batch")
    print(f"  Watermark:      {config['watermark_duration']}")
    print(f"  Dedup keys:     {config['dedup_keys']}")
    print(f"  Kafka topic:    {config['kafka_source']['topic']}")
    print(f"  Max offsets/trigger: {config['kafka_source']['max_offsets_per_trigger']}")
    print(f"  DB target:      {config['database_target']['tables']}")
    print(f"  Spark master:   {config['spark_config']['master']}")
    print(f"  Driver memory:  {config['spark_config']['driver_memory']}")

    return config


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    args = parse_args()

    print("=" * 70)
    print("  ITERA Smart Sentinel — Streaming Evidence Collector")
    print("  Subbab 5: Distribusi & Pemrosesan Aliran Data")
    print("=" * 70)
    print(f"  Kafka:      {args.kafka_servers}")
    print(f"  Topic:      {args.topic}")
    print(f"  Events:     {args.num_events}")
    print(f"  Spark URL:  {args.spark_url}")
    print(f"  Output:     {OUTPUT_PATH}")
    print("=" * 70)

    all_results = {
        "metadata": {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "script": "scripts/evidence_streaming.py",
            "purpose": "Subbab 5 — Distribusi dan Pemrosesan Aliran Data "
                       "(Apache Kafka & Spark Structured Streaming)",
        },
    }

    # ── Part 1: Kafka metadata ──
    try:
        all_results["kafka_topic_structure"] = collect_kafka_metadata(
            args.kafka_servers, args.topic
        )
    except Exception as e:
        logger.error(f"Part 1 failed: {e}")
        all_results["kafka_topic_structure"] = {"error": str(e)}

    # ── Part 2: Producer throughput ──
    try:
        producer_result = run_producer_benchmark(
            args.kafka_servers, args.topic, args.num_events
        )
        all_results["producer_throughput"] = producer_result
        event_ids_sent = producer_result.get("event_ids_sent", [])
    except Exception as e:
        logger.error(f"Part 2 failed: {e}")
        all_results["producer_throughput"] = {"error": str(e)}
        event_ids_sent = []

    # ── Part 3: Consumer verification ──
    try:
        all_results["consumer_verification"] = run_consumer_verification(
            args.kafka_servers, args.topic, event_ids_sent, args.consumer_timeout
        )
    except Exception as e:
        logger.error(f"Part 3 failed: {e}")
        all_results["consumer_verification"] = {"error": str(e)}

    # ── Part 4: Spark metrics ──
    try:
        all_results["spark_streaming_metrics"] = collect_spark_metrics(args.spark_url)
    except Exception as e:
        logger.error(f"Part 4 failed: {e}")
        all_results["spark_streaming_metrics"] = {"error": str(e)}

    # ── Part 5: E2E latency ──
    try:
        all_results["e2e_kafka_latency"] = measure_e2e_latency(
            args.kafka_servers, args.topic, num_pings=20
        )
    except Exception as e:
        logger.error(f"Part 5 failed: {e}")
        all_results["e2e_kafka_latency"] = {"error": str(e)}

    # ── Part 6: Spark config info ──
    try:
        all_results["spark_processor_config"] = generate_spark_metrics_collector_info()
    except Exception as e:
        logger.error(f"Part 6 failed: {e}")
        all_results["spark_processor_config"] = {"error": str(e)}

    # ── Summary ──
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)

    kafka_ok = "error" not in all_results.get("kafka_topic_structure", {})
    producer_ok = "error" not in all_results.get("producer_throughput", {})
    consumer_ok = "error" not in all_results.get("consumer_verification", {})
    spark_ok = all_results.get("spark_streaming_metrics", {}).get("status") == "connected"
    latency_ok = "latency_ms" in all_results.get("e2e_kafka_latency", {})

    # Remove verbose event_ids from output JSON (keep count only)
    if "event_ids_sent" in all_results.get("producer_throughput", {}):
        ids = all_results["producer_throughput"].pop("event_ids_sent")
        all_results["producer_throughput"]["event_ids_sent_count"] = len(ids)

    if "missing_event_ids" in all_results.get("consumer_verification", {}):
        missing = all_results["consumer_verification"]["missing_event_ids"]
        all_results["consumer_verification"]["missing_event_ids_sample"] = missing[:5]
        if "missing_event_ids" in all_results["consumer_verification"]:
            del all_results["consumer_verification"]["missing_event_ids"]

    status_map = {
        "Kafka Topic Structure": "✅" if kafka_ok else "❌",
        "Producer Throughput": "✅" if producer_ok else "❌",
        "Consumer Verification": "✅" if consumer_ok else "❌",
        "Spark Metrics": "✅" if spark_ok else "⏭️  (Spark not running)",
        "E2E Latency": "✅" if latency_ok else "❌",
    }

    for name, status in status_map.items():
        print(f"  {status} {name}")

    # Key numbers
    if producer_ok:
        pt = all_results["producer_throughput"]
        print(f"\n  Producer: {pt['throughput_msgs_per_sec']} msgs/sec, "
              f"{pt['delivery_success_rate_pct']}% delivered")
    if consumer_ok:
        cv = all_results["consumer_verification"]
        print(f"  Consumer: {cv['match_rate_pct']}% matched, "
              f"{cv['message_loss']} lost")
    if latency_ok:
        el = all_results["e2e_kafka_latency"]["latency_ms"]
        print(f"  E2E Latency: mean={el['mean']}ms, p95={el['p95']}ms")

    # ── Save ──
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)

    print(f"\n  Results saved to: {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
