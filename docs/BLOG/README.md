# Medium Blog Pack - ITERA Smart Sentinel (Phase Series)

This folder contains Medium-ready blog drafts in a problem-solution format.

## Series Parts

1. `phase-1-architecture-critique-problem-solution.md`
   - Part 1: project background and origin story.

2. `phase-2-yolov8-bytetrack-problem-solution.md`
   - Part 2: model choice rationale and accuracy-latency trade-off.

3. `phase-3-streaming-first-kafka-spark-problem-solution.md`
   - Part 3: streaming-first architecture and reliability rationale.

4. `phase-4-star-schema-datamart-problem-solution.md`
   - Part 4: event-to-analytics transformation with star schema.

5. `phase-5-enterprise-readiness-problem-solution.md`
   - Part 5: roadmap from prototype to enterprise-grade operations.

## Bonus Deep Dive

1. `spark-job-workflow-best-practices-audit.md`
   - Comprehensive walkthrough of Spark job internals and best-practices audit.

2. `ingestion-layer-cctv-to-kafka-best-practices-audit.md`
   - End-to-end ingestion walkthrough from CCTV frames to Kafka with best-practices audit.

3. `data-warehouse-to-grafana-big-data-analysis-workflow.md`
   - Comprehensive walkthrough of the analytics path from data warehouse to Grafana panels.

4. `architecture-benchmark-testing-playbook.md`
   - Technical benchmark playbook for testing architecture performance across CV, Kafka, Spark, and data mart layers.

5. `bedah-code-benchmark-itera-smart-sentinel.md`
   - Technical code dissection of benchmark internals from CV pipeline to Kafka, Spark, and resource profiling.

6. `single-camera-big-data-multicamera-evidence-medium.md`
   - Medium-style clarification article on single-camera scope vs big-data claim, including multi-camera simulation evidence plan linked to thesis objectives and limitations.

## Recommended Publish Order

1. `phase-1-architecture-critique-problem-solution.md`
   - Theme: why this project started and what real problem it solves.

2. `phase-2-yolov8-bytetrack-problem-solution.md`
   - Theme: model choice rationale and accuracy-latency trade-off.

3. `phase-3-streaming-first-kafka-spark-problem-solution.md`
   - Theme: architecture rationale and real-time decision requirements.

4. `phase-4-star-schema-datamart-problem-solution.md`
   - Theme: how event streams become decision-ready analytics.

5. `phase-5-enterprise-readiness-problem-solution.md`
   - Theme: roadmap from prototype to enterprise-grade operations.

6. `spark-job-workflow-best-practices-audit.md` (bonus)
   - Theme: deep technical walkthrough of Structured Streaming internals and hardening backlog.

7. `ingestion-layer-cctv-to-kafka-best-practices-audit.md` (bonus)
   - Theme: deep technical walkthrough of ingestion internals from source video to Kafka producer.

8. `data-warehouse-to-grafana-big-data-analysis-workflow.md` (bonus)
   - Theme: deep technical walkthrough of big data analysis from warehouse semantic views to Grafana insights.

9. `architecture-benchmark-testing-playbook.md` (bonus)
   - Theme: technical methodology and evidence-driven results for architecture benchmarking.

10. `bedah-code-benchmark-itera-smart-sentinel.md` (bonus)
   - Theme: implementation-level walkthrough of benchmark code, metrics instrumentation, and evidence traceability.

11. `single-camera-big-data-multicamera-evidence-medium.md` (bonus)
   - Theme: defendable argument for big-data-readiness with explicit multi-camera simulation roadmap and evidence checklist.

## Quick Publishing Checklist (Per Post)

1. Keep title + byline format.
2. Keep the problem-solution section flow.
3. Keep the Sources section (do not remove references).
4. Add 1-2 project screenshots (pipeline diagram, Grafana panel, or benchmark chart).
5. Add tags (suggestion): `data-engineering`, `computer-vision`, `kafka`, `spark`, `machine-learning`.

## Notes

1. The drafts already include source links aligned with the thesis bibliography and project artifacts.
2. Internal artifact references can be converted into screenshot evidence for public Medium readers.
