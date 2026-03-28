# Why I Started This Project: The Real Problem Behind ITERA Smart Sentinel

*By Egistr*

## Series

Part 1 of 5.

Full series:

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Navigation:

- Next: [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)

---

I did not start this project because I wanted to build another computer vision demo.

I started it because there was a real safety gap in campus operations.

At ITERA, motorcycle traffic is high, and helmet violations still happen in daily movement flows. Manual monitoring by security teams is important, but it has obvious limits:

1. It cannot cover all locations all the time.
2. It depends on human attention at specific moments.
3. It produces weak historical records for policy decisions.

That became the core motivation for this project.

## 1. The Problem I Saw on Campus

The issue was never just "who is violating right now." The larger issue was the absence of reliable evidence over time.

Without structured historical data, it is hard to answer practical questions:

1. Which location is most risky?
2. At what hour do violations spike?
3. Is intervention policy actually reducing violations?

So the project needed to solve both operational monitoring and data-driven governance.

## 2. Why I Chose a Data-Driven Safety Approach

From the beginning, my goal was to convert visual events into decision evidence.

That means each violation should not stop at visual detection. It should become a traceable event with context:

1. When it happened.
2. Where it happened.
3. How confident the model was.
4. Which tracked entity triggered the event.

This is what turns surveillance into policy input.

## 3. The Original Project Idea in One Sentence

Build an end-to-end system that detects helmet violations from CCTV streams and stores clean event data so campus stakeholders can act based on patterns, not assumptions.

## 4. Why This Matters Beyond Technical Metrics

High FPS and good mAP are useful, but they are not the final objective.

The bigger objective is institutional impact:

1. Help UPT K3L identify risk hotspots.
2. Support preventive interventions at the right hours.
3. Shift campus safety from reactive monitoring to evidence-based action.

In other words, this project is not only about AI accuracy. It is about making safety decisions more accountable.

## 5. How This Background Shapes the Whole Series

This Phase 1 background explains why the next phases exist:

1. Part 2 explains why YOLOv8 + ByteTrack was chosen for robust detection and tracking.
2. Part 3 explains why streaming-first architecture was necessary for time-critical events.
3. Part 4 explains why a star schema data mart was needed for analytics and dashboards.
4. Part 5 explains what is still needed for enterprise-grade operations.

So this first part is not a technical deep dive. It is the project origin story and the decision context for everything that follows.

## 6. Final Takeaway

I started this project because campus safety needed better evidence, not just better observation.

The core idea is simple: detect events in real time, preserve them as reliable data, and use that data to drive better decisions.

That is the real background of ITERA Smart Sentinel.

## Continue the Series

- Next: [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)

---

## Sources

1. Institut Teknologi Sumatera, data and institutional policy references used in project background and campus safety context.
2. Safitri, N. A., study references on helmet compliance behavior in student populations.
3. ITERA project documentation: methodology and architecture notes in repository docs.
4. Internal project evidence and benchmark artifacts for the Smart Sentinel pipeline.
