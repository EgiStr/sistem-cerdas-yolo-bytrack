# From Events to Decisions: Why I Built a Star Schema Data Mart

*By Egistr*

## Series

Part 4 of 5.

Full series:

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Navigation:

- Previous: [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
- Next: [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Detecting helmet violations is only step one. The real value appears when those events become actionable insights for policy and operations.

In this Phase 4 journal, I explain one important design decision:

**Why I transformed streaming events into a star schema data mart instead of keeping everything as raw event logs only.**

---

## 1. The Problem After Detection: Data Was Available, Insight Was Not

Even with real-time events flowing from Kafka and Spark, decision makers still asked practical questions:

1. Which hours are consistently risky?
2. Which camera locations contribute most violations?
3. Is system confidence stable over time?
4. Is processing latency increasing during peak periods?

Raw event logs can answer these questions, but query complexity and dashboard latency become painful quickly.

## 2. Why I Needed a Data Mart Layer

I needed a storage design optimized for analytics, not transaction processing.

The data mart gives me:

1. Clear event grain in the fact table.
2. Reusable descriptive dimensions (camera, violation type, time).
3. Fast aggregation paths for Grafana panels.
4. Stable semantic layer for KPI definitions.

Without this layer, every dashboard query would repeatedly reconstruct logic from raw streams.

## 3. Why Star Schema Was the Right Fit

I chose star schema because my dominant workload is analytical aggregation.

The design pattern is simple and effective:

1. `fact_violations` stores event-level measures.
2. `dim_time`, `dim_camera`, and `dim_violation_type` provide context dimensions.
3. Analytical views expose business-ready query outputs.

I also keep denormalized time fields in the fact table to reduce join pressure for high-frequency dashboard queries.

This is a deliberate trade-off: slightly more storage, significantly faster operational analytics.

## 4. Problem-Solution Mapping in the Data Mart

### Problem A: Dashboard needs low-latency summaries

Solution:

1. Predefined SQL views for KPI, trend, camera stats, heatmap, and recent violations.
2. Consistent metric logic in SQL views, not duplicated in dashboard panels.

### Problem B: Temporal analysis needs stable dimensions

Solution:

1. Spark enriches and writes structured time attributes.
2. `dim_time` preserves canonical time breakdown for daily and intraday analysis.

### Problem C: Need to preserve event uniqueness

Solution:

1. `event_id` persisted from detector event model.
2. Unique index in fact table to prevent duplicate event writes.

## 5. Practical Impact

This architecture changes how decisions are made:

1. Operations can monitor near real-time KPI movement.
2. Management can evaluate trends by hour, date, and location.
3. Investigations can link event rows with evidence URLs.

So the system is no longer only a detector. It becomes a decision support pipeline with traceable evidence.

## 6. Final Takeaway

Streaming gives speed. Data mart gives clarity.

I built the star schema because I needed both immediate visibility and defensible historical analysis. For campus safety governance, that combination is the difference between dashboards that look good and dashboards that drive action.

## Continue the Series

- Previous: [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
- Next: [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

---

## Sources

1. Kimball and Ross, *The Data Warehouse Toolkit: The Definitive Guide to Dimensional Modeling* (3rd ed.).
2. Kimball and Ross, *The Data Warehouse Toolkit* (canonical dimensional modeling reference).
3. Vyas, *Demystifying Dimensional Modeling for Modern Data Warehousing* (2025). https://al-kindipublishers.org/index.php/jcsts/article/view/9184
4. Spark Structured Streaming Programming Guide. https://spark.apache.org/docs/3.5.1/structured-streaming-programming-guide.html
5. Kafka Documentation. https://kafka.apache.org/documentation/
6. Internal SQL artifacts: `sql/001_create_dimensions.sql`, `sql/002_create_facts.sql`, `sql/003_create_views.sql` (ITERA Smart Sentinel project repository).
