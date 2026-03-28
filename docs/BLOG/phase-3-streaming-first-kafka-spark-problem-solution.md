# Why I Went Streaming-First: Kafka + Spark for Decision-Critical Data

*By Egistr*

## Series

Part 3 of 5.

Full series:

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Navigation:

- Previous: [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
- Next: [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)

In a safety monitoring system, timing changes everything. A correct result that arrives too late is still a failure.

In this Phase 3 journal, I want to explain the architecture decision behind my pipeline:

**Why I used a streaming-first design, why Kafka, and why Spark Structured Streaming.**

---

## 1. The Real Problem Was Not Storage, It Was Time

My original pain point was manual monitoring. The process was not only labor intensive; it also failed to produce consistent historical evidence for hotspot analysis.

I needed both:

1. Real-time event flow for immediate awareness.
2. Historical event quality for trend and policy decisions.

A pure batch-first design would make the second requirement easier, but it would weaken the first one.

## 2. Why Streaming-First Instead of Batch-First

I chose streaming-first (Kappa-style thinking) because the event itself is the product.

If my pipeline can process event streams continuously, then:

1. I can observe violations close to event time.
2. I can persist the same events for historical analytics.
3. I can replay logs for recovery and reprocessing.

This avoids the complexity of maintaining two separate logic paths for speed and batch layers.

## 3. Why Kafka Instead of Direct Write to Database

A common question is: why not write violations directly from the detector process into PostgreSQL?

Because direct coupling is fragile in real-time systems.

Kafka solves key reliability problems:

1. **Decoupling**: producer and consumer can scale independently.
2. **Durable log**: events are persisted and can be replayed.
3. **Backpressure tolerance**: consumers can lag temporarily without dropping producer flow.
4. **Multiple consumers**: analytics, monitoring, and debugging can subscribe independently.

For my case, this means the detection loop can stay focused on vision latency while downstream analytics evolves separately.

## 4. Why Spark Structured Streaming Instead of a Custom Consumer Loop

A custom Kafka consumer is easy to start but hard to harden.

Spark Structured Streaming gives me:

1. Declarative streaming transformations.
2. Built-in watermarking and dedup patterns.
3. Checkpoint-based recovery semantics.
4. Easier integration into micro-batch ETL for data mart loading.

This is important because my target output is not a dashboard counter only. It is a structured analytics store that must remain consistent over time.

## 5. How Reliability Is Implemented in This Project

The stack already uses several reliability guards:

1. **Kafka producer idempotence** (`enable.idempotence=true`) with `acks=all`.
2. **Event-level dedup** in Spark with watermark on `event_timestamp` and key `event_id`.
3. **Idempotent sink behavior** using unique index on `event_id` in `fact_violations`.
4. **Checkpoint reset is opt-in**, not automatic on every startup.

This does not magically create perfect exactly-once semantics across all external systems, but it provides strong effectively-once behavior for this architecture pattern.

## 6. What I Learned From the Streaming Metrics

From the latest Spark streaming metrics artifact:

1. Non-empty batch processing time was around 1.7s to 3.8s.
2. Throughput on non-empty batches averaged about 14.17 rows/sec.
3. Empty batches dominated when event traffic was low.

Interpretation:

1. The pipeline is healthy for current violation volume.
2. It still needs burst testing before enterprise rollout.
3. Current risk is not architecture mismatch, but scaling hardening and observability depth.

## 7. Final Takeaway

I use streaming-first because my decisions are time-sensitive.

I use Kafka because my producers and consumers must be decoupled yet reliable.

I use Spark Structured Streaming because I need maintainable stream ETL with recovery behavior, not only message consumption.

That combination is what makes real-time analytics practical instead of fragile.

## Continue the Series

- Previous: [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
- Next: [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)

---

## Sources

1. Kreps, *Questioning the Lambda Architecture* (O'Reilly Radar). https://www.oreilly.com/radar/questioning-the-lambda-architecture/
2. Kreps, *I Heart Logs: Event Data, Stream Processing, and Data Integration*. https://books.google.com/books?id=gdiYBAAAQBAJ
3. Apache Kafka Documentation. https://kafka.apache.org/documentation/
4. Zaharia et al., *Structured Streaming: A Declarative API for Real-Time Applications in Apache Spark* (SIGMOD 2018). https://people.eecs.berkeley.edu/~matei/papers/2018/sigmod_structured_streaming.pdf
5. Apache Spark Structured Streaming Programming Guide. https://spark.apache.org/docs/3.5.1/structured-streaming-programming-guide.html
6. Databricks, *Checkpoints and Write-Ahead Logs*. https://docs.databricks.com/aws/en/structured-streaming/checkpoints.html
7. Ayae et al., *A Video Analysis Framework using Apache Kafka and Apache Spark Streaming* (IEEE Big Data 2017). https://www.is.ocha.ac.jp/~oguchi_lab/Publications/paper2017/bigdata2017_ayae.pdf
8. Internal benchmark artifact: `benchmark/spark_streaming_metrics.json` (ITERA Smart Sentinel project repository).
