"""
Spark Streaming Metrics Collector — Evidence for Subbab 5

A wrapper around the Spark stream processor that captures detailed
per-batch metrics (processing rate, batch duration, input rows, latency)
and writes them to a JSON file for thesis evidence.

This script runs as a Spark job and should be submitted via spark-submit:

    # Inside Docker (via spark-master container)
    docker exec sentinel-spark-master /opt/bitnami/spark/bin/spark-submit \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1 \
        /app/spark/spark_metrics_collector.py --max-batches 30

    # Or via local Spark
    spark-submit \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8,org.postgresql:postgresql:42.7.1 \
        spark/spark_metrics_collector.py --max-batches 30
"""

import os
import sys
import json
import time
import argparse
import pathlib

from datetime import datetime

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, FloatType,
)

# ── Load .env ──
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    env_file = pathlib.Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

# ── Config ──
KAFKA_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL",
                          os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"))
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC_VIOLATIONS", "video.violations")

DB_HOST = os.getenv("SUPABASE_DB_HOST_INTERNAL",
                     os.getenv("SUPABASE_DB_HOST", "postgres"))
DB_PORT = os.getenv("SUPABASE_DB_PORT", "5432")
DB_NAME = os.getenv("SUPABASE_DB_NAME", "sentinel_db")
DB_USER = os.getenv("SUPABASE_DB_USER", "postgres")
DB_PASSWORD = os.getenv("SUPABASE_DB_PASSWORD", "localpassword")

SSL_MODE = "disable" if DB_HOST in ("localhost", "postgres") else "require"
JDBC_URL = f"jdbc:postgresql://{DB_HOST}:{DB_PORT}/{DB_NAME}?sslmode={SSL_MODE}&prepareThreshold=0"
CHECKPOINT_DIR = os.getenv("SPARK_CHECKPOINT_DIR", "/tmp/sentinel-metrics-checkpoints")
# Default output: /app/benchmark inside Docker, or <project>/benchmark locally
_default_output = str(pathlib.Path(__file__).resolve().parent.parent / "benchmark")
# Fallback to /tmp if the default dir's parent isn't writable (Docker read-only mounts)
if not os.access(pathlib.Path(_default_output).parent, os.W_OK):
    _default_output = "/tmp"
OUTPUT_DIR = os.getenv("SPARK_METRICS_OUTPUT_DIR", _default_output)

# ── Event Schema ──
EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), False),
    StructField("track_id", IntegerType(), False),
    StructField("timestamp", StringType(), False),
    StructField("camera_id", StringType(), False),
    StructField("violation_type", StringType(), False),
    StructField("confidence", FloatType(), False),
    StructField("bbox_x1", IntegerType(), True),
    StructField("bbox_y1", IntegerType(), True),
    StructField("bbox_x2", IntegerType(), True),
    StructField("bbox_y2", IntegerType(), True),
    StructField("frame_number", IntegerType(), True),
    StructField("processing_latency_ms", FloatType(), True),
    StructField("evidence_image_url", StringType(), True),
])

# ── Metrics storage ──
batch_metrics = []
stream_start_time = None


def parse_args():
    parser = argparse.ArgumentParser(description="Spark Streaming Metrics Collector")
    parser.add_argument("--max-batches", type=int, default=30,
                        help="Stop after N batches (default: 30)")
    parser.add_argument("--trigger-interval", type=str, default="5 seconds",
                        help="Spark trigger processingTime (default: '5 seconds')")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: benchmark/spark_streaming_metrics.json)")
    parser.add_argument("--write-db", action="store_true", default=False,
                        help="Also write to PostgreSQL (default: metrics only)")
    return parser.parse_args()


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("ITERA-Sentinel-MetricsCollector")
        .master(os.getenv("SPARK_MASTER", "local[2]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
        .getOrCreate()
    )


def read_kafka_stream(spark: SparkSession) -> DataFrame:
    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_SERVERS)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", "latest")
        .option("maxOffsetsPerTrigger", 1000)
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        raw_stream
        .select(
            F.from_json(
                F.col("value").cast("string"),
                EVENT_SCHEMA
            ).alias("event"),
            F.col("timestamp").alias("kafka_timestamp"),
        )
        .select("event.*", "kafka_timestamp")
        .withColumn("event_timestamp", F.to_timestamp(F.col("timestamp")))
    )
    return parsed


def enrich_with_time_dimensions(df: DataFrame) -> DataFrame:
    return (
        df
        .withColumn("hour", F.hour("event_timestamp"))
        .withColumn("minute", F.minute("event_timestamp"))
        .withColumn("day_of_week", F.dayofweek("event_timestamp"))
        .withColumn("date", F.to_date("event_timestamp"))
        .withColumn("week_of_year", F.weekofyear("event_timestamp"))
        .withColumn("month", F.month("event_timestamp"))
        .withColumn("year", F.year("event_timestamp"))
        .withColumn(
            "time_period",
            F.when(F.col("hour").between(5, 10), "pagi")
            .when(F.col("hour").between(11, 14), "siang")
            .when(F.col("hour").between(15, 17), "sore")
            .otherwise("malam")
        )
    )


def deduplicate_events(df: DataFrame) -> DataFrame:
    return (
        df
        .withWatermark("event_timestamp", "30 seconds")
        .dropDuplicatesWithinWatermark(["track_id", "camera_id"])
    )


def write_to_postgres_with_metrics(write_db: bool):
    """Create a foreachBatch function that captures metrics."""

    def process_batch(batch_df: DataFrame, batch_id: int):
        global batch_metrics, stream_start_time

        batch_start = time.perf_counter()

        if stream_start_time is None:
            stream_start_time = time.time()

        if batch_df.isEmpty():
            metric = {
                "batch_id": batch_id,
                "timestamp": datetime.now().isoformat(),
                "input_rows": 0,
                "processing_time_ms": 0,
                "rows_per_sec": 0,
                "is_empty": True,
                "cumulative_rows": sum(m["input_rows"] for m in batch_metrics),
                "elapsed_since_start_s": round(time.time() - stream_start_time, 2),
            }
            batch_metrics.append(metric)
            print(f"[Batch {batch_id}] Empty batch (no new events)")
            return

        count = batch_df.count()

        # ── Optionally write to PostgreSQL ──
        db_write_ms = 0
        if write_db:
            db_start = time.perf_counter()
            jdbc_props = {
                "user": DB_USER,
                "password": DB_PASSWORD,
                "driver": "org.postgresql.Driver",
            }

            # Simplified write: directly to fact_violations
            # (Full FK resolution is in stream_processor.py)
            try:
                spark = batch_df.sparkSession

                time_df = (
                    batch_df.select(
                        F.col("event_timestamp").alias("full_timestamp"),
                        F.to_date("event_timestamp").alias("date"),
                        F.year("event_timestamp").alias("year"),
                        F.month("event_timestamp").alias("month"),
                        F.dayofweek("event_timestamp").alias("day_of_week"),
                        F.hour("event_timestamp").alias("hour_of_day"),
                        F.col("time_period").alias("time_name"),
                        F.when(F.dayofweek("event_timestamp").isin(1, 7), True)
                         .otherwise(False).alias("is_weekend"),
                        F.lit(False).alias("is_exam_period"),
                    ).distinct()
                )

                existing_ts = (
                    spark.read.jdbc(JDBC_URL, "dim_time", properties=jdbc_props)
                    .select("full_timestamp")
                )
                new_time = time_df.join(existing_ts, "full_timestamp", "left_anti")
                if new_time.count() > 0:
                    new_time.write.jdbc(JDBC_URL, "dim_time", mode="append",
                                        properties=jdbc_props)

                dim_time = spark.read.jdbc(JDBC_URL, "dim_time", properties=jdbc_props)\
                    .select(F.col("time_id"), F.col("full_timestamp").alias("dt_ts"))
                dim_camera = spark.read.jdbc(JDBC_URL, "dim_camera", properties=jdbc_props)\
                    .select(F.col("camera_pk"), F.col("camera_id").alias("dc_cid"))
                dim_vtype = spark.read.jdbc(JDBC_URL, "dim_violation_type", properties=jdbc_props)\
                    .select(F.col("type_pk"), F.col("type_code").alias("dv_tc"))

                fact_df = (
                    batch_df
                    .join(dim_time, batch_df["event_timestamp"] == dim_time["dt_ts"], "left")
                    .join(dim_camera, batch_df["camera_id"] == dim_camera["dc_cid"], "left")
                    .join(dim_vtype, batch_df["violation_type"] == dim_vtype["dv_tc"], "left")
                    .select(
                        F.col("time_id").alias("timestamp_fk"),
                        F.col("camera_pk").alias("camera_fk"),
                        F.col("type_pk").alias("violation_type_fk"),
                        batch_df["track_id"], batch_df["confidence"],
                        batch_df["bbox_x1"], batch_df["bbox_y1"],
                        batch_df["bbox_x2"], batch_df["bbox_y2"],
                        batch_df["frame_number"], batch_df["processing_latency_ms"],
                        F.lit(1).alias("violation_count"),
                        batch_df["hour"], batch_df["minute"],
                        batch_df["day_of_week"], batch_df["date"],
                        batch_df["week_of_year"], batch_df["month"],
                        batch_df["year"], batch_df["time_period"],
                        batch_df["event_timestamp"].alias("created_at"),
                        batch_df["evidence_image_url"],
                    )
                )

                fact_df.write.jdbc(JDBC_URL, "fact_violations", mode="append",
                                   properties=jdbc_props)
                db_write_ms = (time.perf_counter() - db_start) * 1000

            except Exception as e:
                print(f"[Batch {batch_id}] DB write error: {e}")
                db_write_ms = (time.perf_counter() - db_start) * 1000

        batch_end = time.perf_counter()
        processing_ms = (batch_end - batch_start) * 1000
        rows_per_sec = count / (processing_ms / 1000) if processing_ms > 0 else 0

        cumulative_rows = sum(m["input_rows"] for m in batch_metrics) + count

        metric = {
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(),
            "input_rows": count,
            "processing_time_ms": round(processing_ms, 2),
            "db_write_time_ms": round(db_write_ms, 2),
            "rows_per_sec": round(rows_per_sec, 1),
            "is_empty": False,
            "cumulative_rows": cumulative_rows,
            "elapsed_since_start_s": round(time.time() - stream_start_time, 2),
        }
        batch_metrics.append(metric)

        print(f"[Batch {batch_id}] ✅ {count} rows | "
              f"{processing_ms:.1f}ms | {rows_per_sec:.1f} rows/sec"
              + (f" | DB: {db_write_ms:.1f}ms" if write_db else ""))

    return process_batch


def save_metrics(output_path: str, trigger_interval: str):
    """Save collected batch metrics to JSON."""
    non_empty = [m for m in batch_metrics if not m.get("is_empty", True)]
    empty_count = len(batch_metrics) - len(non_empty)

    summary = {
        "collection_info": {
            "collected_at": datetime.now().isoformat(),
            "script": "spark/spark_metrics_collector.py",
            "purpose": "Subbab 5 — Spark Structured Streaming batch metrics",
            "kafka_servers": KAFKA_SERVERS,
            "kafka_topic": KAFKA_TOPIC,
            "trigger_interval": trigger_interval,
            "total_batches": len(batch_metrics),
            "non_empty_batches": len(non_empty),
            "empty_batches": empty_count,
        },
        "aggregate_stats": {},
        "per_batch_metrics": batch_metrics,
    }

    if non_empty:
        processing_times = [m["processing_time_ms"] for m in non_empty]
        rows_per_sec_list = [m["rows_per_sec"] for m in non_empty]
        input_rows_list = [m["input_rows"] for m in non_empty]
        db_times = [m.get("db_write_time_ms", 0) for m in non_empty if m.get("db_write_time_ms", 0) > 0]

        total_rows = sum(input_rows_list)
        total_time_s = batch_metrics[-1].get("elapsed_since_start_s", 0) if batch_metrics else 0

        def calc_stats(arr):
            if not arr:
                return {}
            arr_sorted = sorted(arr)
            n = len(arr_sorted)
            return {
                "mean": round(sum(arr) / n, 2),
                "median": round(arr_sorted[n // 2], 2),
                "min": round(min(arr), 2),
                "max": round(max(arr), 2),
                "p95": round(arr_sorted[int(n * 0.95)], 2) if n >= 2 else round(max(arr), 2),
                "stdev": round(
                    (sum((x - sum(arr)/n)**2 for x in arr) / max(n-1, 1))**0.5, 2
                ) if n >= 2 else 0,
                "count": n,
            }

        summary["aggregate_stats"] = {
            "total_rows_processed": total_rows,
            "total_elapsed_s": total_time_s,
            "overall_throughput_rows_per_sec": round(total_rows / total_time_s, 2) if total_time_s > 0 else 0,
            "processing_time_ms": calc_stats(processing_times),
            "rows_per_sec": calc_stats(rows_per_sec_list),
            "input_rows_per_batch": calc_stats(input_rows_list),
        }

        if db_times:
            summary["aggregate_stats"]["db_write_time_ms"] = calc_stats(db_times)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  SPARK STREAMING METRICS SUMMARY")
    print(f"{'='*60}")
    print(f"  Total batches:     {len(batch_metrics)} ({len(non_empty)} non-empty)")
    if non_empty:
        stats = summary["aggregate_stats"]
        print(f"  Total rows:        {stats['total_rows_processed']}")
        print(f"  Elapsed:           {stats['total_elapsed_s']}s")
        print(f"  Overall rate:      {stats['overall_throughput_rows_per_sec']} rows/sec")
        print(f"  Batch duration:    {stats['processing_time_ms']}")
        print(f"  Rows/batch:        {stats['input_rows_per_batch']}")
    print(f"  Saved to: {output_path}")
    print(f"{'='*60}")


def main():
    args = parse_args()
    output_path = args.output or os.path.join(OUTPUT_DIR, "spark_streaming_metrics.json")

    print("=" * 60)
    print("  ITERA Smart Sentinel — Spark Metrics Collector")
    print("=" * 60)
    print(f"  Kafka:     {KAFKA_SERVERS} / {KAFKA_TOPIC}")
    print(f"  Trigger:   {args.trigger_interval}")
    print(f"  Max batch: {args.max_batches}")
    print(f"  Write DB:  {args.write_db}")
    print(f"  Output:    {output_path}")
    print("=" * 60)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # Clean checkpoint
    import shutil
    if os.path.exists(CHECKPOINT_DIR):
        shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)

    stream = read_kafka_stream(spark)
    enriched = enrich_with_time_dimensions(stream)
    deduped = deduplicate_events(enriched)

    batch_handler = write_to_postgres_with_metrics(write_db=args.write_db)

    query = (
        deduped.writeStream
        .foreachBatch(batch_handler)
        .outputMode("append")
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime=args.trigger_interval)
        .start()
    )

    print(f"\n🚀 Collecting metrics for up to {args.max_batches} batches...")
    print(f"   Send events to Kafka topic '{KAFKA_TOPIC}' to see non-empty batches.")
    print(f"   Press Ctrl+C to stop early.\n")

    try:
        while True:
            time.sleep(1)
            if len(batch_metrics) >= args.max_batches:
                print(f"\n  Reached {args.max_batches} batches. Stopping...")
                break
    except KeyboardInterrupt:
        print("\n  Stopping early (Ctrl+C)...")

    query.stop()
    spark.stop()
    save_metrics(output_path, args.trigger_interval)


if __name__ == "__main__":
    main()
