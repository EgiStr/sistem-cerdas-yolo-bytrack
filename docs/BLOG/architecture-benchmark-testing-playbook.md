# Cara Saya Benchmark Arsitektur ITERA Smart Sentinel: Dari CV Pipeline Sampai Streaming dan Data Mart

*By Egistr*

## Posisi Artikel

Tulisan ini adalah bonus deep dive untuk seri ITERA Smart Sentinel.

Core series (Part 1-5):

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Fokus artikel ini:

**Bagaimana saya melakukan benchmark untuk menguji arsitektur end-to-end, bukan hanya model AI secara terpisah.**

---

## 1. Problem Statement: Benchmark Model Saja Tidak Cukup

Banyak proyek computer vision berhenti pada metrik model seperti mAP atau inference latency. Masalahnya, sistem produksi tidak hanya terdiri dari model.

Di arsitektur ini, event harus melewati:

1. Deteksi dan tracking.
2. Validasi pelanggaran berbasis aturan temporal dan spasial.
3. Pengiriman event ke Kafka.
4. Pemrosesan Spark Structured Streaming.
5. Penyimpanan di data mart dan konsumsi dashboard.

Jadi benchmark saya dirancang untuk menjawab satu pertanyaan utama:

**Di titik mana arsitektur mulai melambat, kehilangan data, atau menurunkan kualitas insight?**

---

## 2. Benchmark Matrix yang Saya Pakai

Saya memecah benchmark menjadi 5 lapisan supaya diagnosis bottleneck lebih tajam.

### Layer A - Vision Pipeline Benchmark

Script:

1. `tests/benchmark_pipeline.py`
2. `scripts/evidence_benchmark.py`

Tujuan:

1. Mengukur FPS dan latency per komponen (YOLO, ByteTrack, violation logic).
2. Mengukur stabilitas track ID dan re-identification behavior.
3. Mengukur funnel penyaringan dari raw detections ke final confirmed violations.

### Layer B - Streaming Reliability Benchmark

Script:

1. `scripts/evidence_streaming.py`
2. `scripts/_send_waves.py` (opsional, untuk traffic bergelombang)

Tujuan:

1. Audit metadata topic Kafka (partition, replica, offsets).
2. Ukur producer throughput dan delivery success.
3. Verifikasi message loss dari producer ke consumer.
4. Ukur round-trip latency Kafka producer-consumer.

### Layer C - Spark Micro-Batch Benchmark

Script/artefak:

1. `spark/spark_metrics_collector.py`
2. `benchmark/spark_streaming_metrics.json`

Tujuan:

1. Ukur batch duration, rows per batch, dan throughput non-empty batches.
2. Melihat rasio empty-vs-non-empty batch pada traffic nyata.

### Layer D - Resource Benchmark

Script:

1. `tests/resource_benchmark.py`
2. `tests/system_resource_benchmark.py`

Tujuan:

1. Profil CPU/memory proses pipeline.
2. Profil sistem lintas komponen (pipeline, Kafka, Spark) pada workload yang sama.

### Layer E - Data Mart Sanity Benchmark

Artefak:

1. `benchmark/evidence_datamart.json`

Tujuan:

1. Memastikan data yang masuk warehouse konsisten dengan query analitik.
2. Validasi kesiapan layer view untuk Grafana.

---

## 3. Cara Menjalankan Benchmark (Reproducible Commands)

Contoh command yang saya pakai:

```bash
# 1) Pipeline benchmark komprehensif
uv run python tests/benchmark_pipeline.py --source test.mp4 --frames 3000

# 2) Evidence benchmark (track stability + filtering funnel)
uv run python scripts/evidence_benchmark.py

# 3) Streaming evidence (Kafka metadata + producer/consumer)
uv run python scripts/evidence_streaming.py --num-events 500

# 4) Spark stream metrics collector
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8,org.postgresql:postgresql:42.7.1 \
  spark/spark_metrics_collector.py --max-batches 12

# 5) Resource benchmark (single process)
uv run python tests/resource_benchmark.py --source test.mp4 --frames 3000

# 6) Resource benchmark (system-wide)
uv run python tests/system_resource_benchmark.py --source test.mp4 --frames 3000
```

Catatan:

1. Untuk benchmark streaming, pastikan Kafka aktif.
2. Untuk metrik Spark, Spark stream processor atau metrics collector harus berjalan.
3. Gunakan workload yang sama antar run agar angka bisa dibandingkan fair.

---

## 4. Hasil Utama yang Saya Dapat

### 4.1 Pipeline throughput dan latency

Sumber: `benchmark/benchmark_results.json`

Highlight:

1. Frames diproses: 3000 (1280x720, CPU).
2. FPS mean: 16.74 (P95: 18.68).
3. Total pipeline latency mean: 60.81 ms.
4. Inference latency mean: 58.94 ms.
5. Tracking latency mean: 1.81 ms.
6. Violation check latency mean: 0.05 ms.

Interpretasi:

1. Bottleneck utama ada di inferensi YOLO.
2. Tracking dan violation logic relatif ringan.
3. Arsitektur masih layak untuk near real-time monitoring pada setup uji ini.

### 4.2 ByteTrack stability dan filtering funnel

Sumber: `benchmark/evidence_results.json`

Highlight tracking:

1. Total unique tracks: 134.
2. ID switch incidents: 0.
3. Avg track lifetime: 82.2 frame.
4. High continuity tracks: 88.8%.

Highlight filtering funnel:

1. Raw no-helmet detections: 4068.
2. Lolos IoA filter: 3628 (89.2%).
3. N-frame confirmed instances: 3512.
4. Unique final violations: 57.
5. Dedup reduction: 98.4%.

Interpretasi:

1. Stabilitas tracking bagus untuk use case ini.
2. Temporal + dedup logic sangat agresif menekan event duplikat/noise.

### 4.3 Kafka reliability dan throughput

Sumber: `benchmark/evidence_streaming.json`

Highlight:

1. Topic `video.violations`: 3 partition.
2. Producer 500 event: 100% delivered, 0 failed.
3. Producer throughput: 11485.8 msg/s (test burst).
4. Consumer match rate: 100% (500/500 event benchmark terbaca).
5. Message loss: 0.
6. Kafka round-trip latency mean: 4.16 ms (median 2.65 ms).

Interpretasi:

1. Layer Kafka cukup kuat menangani burst skenario benchmark.
2. Delivery guarantee bekerja baik pada setting uji saat ini.

### 4.4 Spark micro-batch behavior

Sumber: `benchmark/spark_streaming_metrics.json`

Highlight:

1. Total batch: 12.
2. Non-empty batch: 3 (empty batch: 9).
3. Total rows processed: 100.
4. Processing time non-empty mean: 2397.29 ms.
5. Non-empty throughput mean: 14.17 rows/sec.

Interpretasi:

1. Pada event rate saat ini, Spark lebih sering idle menunggu data (wajar untuk traffic bursty).
2. Batch non-empty berjalan stabil, tetapi belum mewakili stress test high-volume.

### 4.5 Data mart readiness

Sumber: `benchmark/evidence_datamart.json`

Highlight:

1. `fact_violations`: 5480 baris.
2. `dim_time`: 5471 baris.
3. `dim_camera`: 3 baris.
4. `dim_violation_type`: 2 baris.
5. `vw_kpi_summary`: metrik harian dan all-time tersedia.

Interpretasi:

1. Layer analitik sudah siap untuk dashboard KPI/trend/heatmap berbasis view.

---

## 5. Audit Best Practices Benchmarking

### Yang sudah baik

| Area | Status | Catatan |
|---|---|---|
| Multi-layer benchmark design | Baik | Tidak hanya model, tapi end-to-end arsitektur |
| Evidence artifact discipline | Baik | Hasil disimpan ke JSON, mudah ditrace ulang |
| Latency decomposition | Baik | Komponen bottleneck mudah diidentifikasi |
| Streaming verification | Baik | Ada verifikasi delivery success dan message loss |
| Data mart validation | Baik | Ada validasi row counts + view outputs |

### Yang perlu ditingkatkan

| Area | Risiko | Rekomendasi |
|---|---|---|
| Spark stress profile | Belum mewakili high sustained load | Tambah skenario soak test dan burst berulang |
| Statistical confidence | Satu run bisa bias kondisi sesaat | Jalankan multi-run dan laporkan mean plus CI |
| Benchmark isolation | Data lama topic bisa mengganggu pembacaan | Tambah pre-run cleanup/namespace topic khusus benchmark |
| Cross-script consistency | Sebagian script bisa drift terhadap schema terbaru | Audit rutin script benchmark saat schema berubah |
| Resource correlation | CPU/memory belum selalu dikaitkan ke throughput per fase | Tambah timeline korelasi resource vs latency spikes |

---

## 6. Pelajaran Utama dari Benchmark Arsitektur Ini

Jika diringkas:

1. **Bottleneck utama sistem saat ini ada di inferensi model.**
2. **Layer event-streaming sudah kuat untuk reliability dasar.**
3. **Spark siap untuk traffic saat ini, tapi perlu stress test untuk klaim skala besar.**
4. **Warehouse dan semantic views sudah cukup matang untuk analitik operasional.**

Artinya, keputusan peningkatan berikutnya sebaiknya diprioritaskan ke:

1. Optimasi inferensi (model/runtime/device).
2. Stress test streaming berkelanjutan.
3. Hardening observability lintas pipeline-stream-warehouse.

---

## 7. Penutup

Benchmark arsitektur yang baik bukan soal mengejar satu angka tertinggi, tapi soal memahami karakter sistem secara menyeluruh:

1. Di mana sistem cepat.
2. Di mana sistem rapuh.
3. Apa yang harus dioptimasi dulu agar dampaknya paling besar.

Dengan pendekatan multi-layer ini, saya bisa menjelaskan performa sistem secara jujur, terukur, dan bisa direproduksi oleh orang lain.

---

## Sources

1. Pipeline benchmark script: `tests/benchmark_pipeline.py`
2. Pipeline evidence script: `scripts/evidence_benchmark.py`
3. Streaming evidence script: `scripts/evidence_streaming.py`
4. Streaming wave helper: `scripts/_send_waves.py`
5. Stage capture script: `scripts/capture_pipeline_evidence.py`
6. Resource benchmark script: `tests/resource_benchmark.py`
7. System resource benchmark script: `tests/system_resource_benchmark.py`
8. Benchmark artifact: `benchmark/benchmark_results.json`
9. Benchmark artifact: `benchmark/evidence_results.json`
10. Benchmark artifact: `benchmark/evidence_streaming.json`
11. Benchmark artifact: `benchmark/spark_streaming_metrics.json`
12. Benchmark artifact: `benchmark/evidence_datamart.json`
