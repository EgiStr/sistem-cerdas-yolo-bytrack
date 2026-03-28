"""
Spark Structured Streaming Processor

Consumes violation events from Kafka, deduplicates by event_id
within a time window, enriches with time dimensions, and writes
to PostgreSQL (Supabase) Star Schema.

Usage:
    /opt/spark/bin/spark-submit \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.postgresql:postgresql:42.7.1 \
        spark/stream_processor.py
"""

import os

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, FloatType, TimestampType,
)

# Load environment variables (handle Spark's system Python without dotenv)
import pathlib
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Manual .env parsing for Spark (runs in system Python, not uv venv)
    env_file = pathlib.Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

# ─── Configuration ─────────────────────────────────────────────
# When running inside Docker, use internal container hostnames:
#   Kafka: kafka:29092  |  Postgres: postgres:5432
# When running on host (native Python), use localhost.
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
CHECKPOINT_DIR = os.getenv("SPARK_CHECKPOINT_DIR", "/tmp/sentinel-checkpoints")
FACT_STAGE_TABLE = "fact_violations_stage"
FACT_UPSERT_QUERY = "(SELECT upsert_fact_violations_stage() AS inserted_count) AS upsert_result"


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse boolean environment flags with a safe default."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


RESET_CHECKPOINT_ON_START = _env_bool("SPARK_RESET_CHECKPOINT_ON_START", False)
SPARK_SESSION_TIMEZONE = os.getenv("SPARK_SESSION_TIMEZONE", "Asia/Jakarta")

# ─── Event Schema ──────────────────────────────────────────────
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


def create_spark_session() -> SparkSession:
    """Create Spark session optimized for 12GB RAM constraint."""
    return (
        SparkSession.builder
        .appName("ITERA-Smart-Sentinel-StreamProcessor")
        .master(os.getenv("SPARK_MASTER", "local[2]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", SPARK_SESSION_TIMEZONE)
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
        .getOrCreate()
    )


def read_kafka_stream(spark: SparkSession) -> DataFrame:
    """Read violation events from Kafka topic as a streaming DataFrame."""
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

    # Parse JSON from Kafka value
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
        .withColumn(
            "event_timestamp",
            F.to_timestamp(F.col("timestamp"))
        )
    )

    return parsed


def enrich_with_time_dimensions(df: DataFrame) -> DataFrame:
    """
    Add time dimension fields for the Star Schema.

    Extracts hour, day_of_week, date, etc. from event timestamp.
    Also maps to Indonesian time period labels.
    """
    enriched = (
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

    return enriched


def deduplicate_events(df: DataFrame) -> DataFrame:
    """
    Deduplicate events by event_id within a 30-second watermark window.

    Uses watermark to handle late-arriving events and dropDuplicates
    for idempotent stream-side deduplication.
    """
    deduped = (
        df
        .withWatermark("event_timestamp", "30 seconds")
        .dropDuplicatesWithinWatermark(["event_id"])
    )

    return deduped


def write_to_postgres(batch_df: DataFrame, batch_id: int):
    """
    Write a micro-batch to PostgreSQL Star Schema (sesuai Gambar 3.2).

    Called by foreachBatch sink for each micro-batch.
    Flow: populate dim_time → resolve FKs → write fact_violations.
    """
    if batch_df.isEmpty():
        return

    spark = batch_df.sparkSession
    count = batch_df.count()
    print(f"[Batch {batch_id}] Processing {count} violations...")

    jdbc_properties = {
        "user": DB_USER,
        "password": DB_PASSWORD,
        "driver": "org.postgresql.Driver",
    }

    # ── 1. Populate dim_time with new timestamps ──────────────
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
        )
        .distinct()
    )

    # Avoid duplicate inserts (dim_time.full_timestamp is UNIQUE)
    existing_ts = (
        spark.read.jdbc(JDBC_URL, "dim_time", properties=jdbc_properties)
        .select("full_timestamp")
    )
    new_time = time_df.join(existing_ts, "full_timestamp", "left_anti")

    if new_time.count() > 0:
        new_time.write.jdbc(
            url=JDBC_URL,
            table="dim_time",
            mode="append",
            properties=jdbc_properties,
        )

    # ── 2. Read dimension tables for FK resolution ────────────
    dim_time = (
        spark.read.jdbc(JDBC_URL, "dim_time", properties=jdbc_properties)
        .select(
            F.col("time_id"),
            F.col("full_timestamp").alias("dt_full_timestamp"),
        )
    )
    dim_camera = (
        spark.read.jdbc(JDBC_URL, "dim_camera", properties=jdbc_properties)
        .select(
            F.col("camera_pk"),
            F.col("camera_id").alias("dc_camera_id"),
        )
    )
    dim_vtype = (
        spark.read.jdbc(JDBC_URL, "dim_violation_type", properties=jdbc_properties)
        .select(
            F.col("type_pk"),
            F.col("type_code").alias("dv_type_code"),
        )
    )

    # ── 3. Join batch with dimensions to resolve FKs ──────────
    fact_df = (
        batch_df
        .join(
            dim_time,
            batch_df["event_timestamp"] == dim_time["dt_full_timestamp"],
            "left",
        )
        .join(
            dim_camera,
            batch_df["camera_id"] == dim_camera["dc_camera_id"],
            "left",
        )
        .join(
            dim_vtype,
            batch_df["violation_type"] == dim_vtype["dv_type_code"],
            "left",
        )
        .select(
            # Event identity (idempotent sink key)
            batch_df["event_id"],
            # Star Schema foreign keys (Gambar 3.2)
            F.col("time_id").alias("timestamp_fk"),
            F.col("camera_pk").alias("camera_fk"),
            F.col("type_pk").alias("violation_type_fk"),
            # Degenerate dimensions & measures
            batch_df["track_id"],
            batch_df["confidence"],
            batch_df["bbox_x1"],
            batch_df["bbox_y1"],
            batch_df["bbox_x2"],
            batch_df["bbox_y2"],
            batch_df["frame_number"],
            batch_df["processing_latency_ms"],
            F.lit(1).alias("violation_count"),
            # Denormalized time fields (Grafana optimization)
            batch_df["hour"],
            batch_df["minute"],
            batch_df["day_of_week"],
            batch_df["date"],
            batch_df["week_of_year"],
            batch_df["month"],
            batch_df["year"],
            batch_df["time_period"],
            batch_df["event_timestamp"].alias("created_at"),
            batch_df["evidence_image_url"],
        )
    )

    # Drop rows that failed FK resolution and deduplicate within this batch.
    fact_df = (
        fact_df
        .filter(
            F.col("event_id").isNotNull()
            & F.col("timestamp_fk").isNotNull()
            & F.col("camera_fk").isNotNull()
            & F.col("violation_type_fk").isNotNull()
        )
        .dropDuplicates(["event_id"])
    )

    if fact_df.isEmpty():
        print(f"[Batch {batch_id}] Skipped (no valid rows after FK resolution)")
        return

    # ── 4. Stage rows then run DB-native UPSERT ───────────────
    # This avoids collecting IDs to the driver and scales better with many cameras.
    fact_df.write.jdbc(
        url=JDBC_URL,
        table=FACT_STAGE_TABLE,
        mode="append",
        properties=jdbc_properties,
    )

    # Execute INSERT ... ON CONFLICT inside PostgreSQL via function.
    upsert_result = spark.read.jdbc(
        JDBC_URL,
        FACT_UPSERT_QUERY,
        properties=jdbc_properties,
    ).collect()
    written_count = int(upsert_result[0]["inserted_count"]) if upsert_result else 0

    if written_count == 0:
        print(f"[Batch {batch_id}] Skipped (all rows already written)")
        return

    print(f"[Batch {batch_id}] ✅ Written {written_count} violations to PostgreSQL")


def main():
    """Entry point for Spark Structured Streaming job."""
    print("=" * 60)
    print("⚡ ITERA Smart Sentinel - Spark Stream Processor")
    print("=" * 60)
    print(f"Kafka: {KAFKA_SERVERS} / {KAFKA_TOPIC}")
    print(f"PostgreSQL: {JDBC_URL}")
    print(f"Checkpoint: {CHECKPOINT_DIR}")
    print("=" * 60)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # Checkpoint reset is opt-in. Default keeps state for safe recovery.
    if RESET_CHECKPOINT_ON_START:
        import shutil
        if os.path.exists(CHECKPOINT_DIR):
            shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
            print(f"🧹 Cleared checkpoint (explicit reset): {CHECKPOINT_DIR}")
        else:
            print(f"🧹 Checkpoint reset requested but path missing: {CHECKPOINT_DIR}")
    else:
        print("ℹ️  Checkpoint reset disabled (set SPARK_RESET_CHECKPOINT_ON_START=true to reset)")

    # Read from Kafka
    stream = read_kafka_stream(spark)

    # Enrich with time dimensions
    enriched = enrich_with_time_dimensions(stream)

    # Deduplicate
    deduped = deduplicate_events(enriched)

    # Write to PostgreSQL
    query = (
        deduped.writeStream
        .foreachBatch(write_to_postgres)
        .outputMode("append")
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime="10 seconds")
        .start()
    )

    print("🚀 Stream processor running... Press Ctrl+C to stop")

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        print("\n⏹️  Stopping stream processor...")
        query.stop()
        spark.stop()
        print("✅ Stream processor stopped")


if __name__ == "__main__":
    main()
