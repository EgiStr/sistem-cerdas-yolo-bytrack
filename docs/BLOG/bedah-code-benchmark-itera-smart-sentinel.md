# Bedah Code ITERA Smart Sentinel: Cara Pipeline Benchmark Ini Bekerja End-to-End

*By Egistr*

## Posisi Artikel

Tulisan ini adalah bonus deep dive yang membedah implementasi benchmark pada ITERA Smart Sentinel.

Jika artikel benchmark playbook membahas metodologi dan angka hasil, artikel ini fokus ke level kode:

1. Di file mana proses penting dieksekusi.
2. Bagaimana data metrik dikumpulkan.
3. Kenapa hasil benchmark bisa dipercaya untuk evaluasi arsitektur.

---

## 1. Problem Framing: Kenapa Perlu Bedah Code

Banyak laporan benchmark berhenti di angka, misalnya FPS rata-rata atau latency median. Tantangannya, pembaca tidak bisa menilai apakah angka tersebut:

1. Konsisten dari sisi implementasi.
2. Diambil dari titik ukur yang tepat.
3. Benar-benar merepresentasikan beban end-to-end.

Karena itu, artikel ini membedah kode benchmark sebagai audit teknis. Tujuannya bukan sekadar "berapa cepat", tetapi "bagaimana cara ukur dilakukan".

---

## 2. Peta File Benchmark

Berikut peta file inti yang dipakai:

1. `tests/benchmark_pipeline.py`
   - Benchmark utama pipeline deteksi, tracking, dan validasi pelanggaran.
2. `scripts/evidence_benchmark.py`
   - Evidence CV lanjutan: stabilitas ByteTrack, re-identification, filtering funnel, dan dekomposisi latency.
3. `scripts/evidence_streaming.py`
   - Evidence streaming: metadata topic Kafka, producer throughput, consumer verification, dan Spark REST metrics.
4. `spark/spark_metrics_collector.py`
   - Collector batch-level metrics untuk Structured Streaming.
5. `tests/resource_benchmark.py`
   - Profil resource untuk satu proses pipeline.
6. `tests/system_resource_benchmark.py`
   - Profil resource lintas komponen: pipeline, Kafka, Spark.

---

## 3. Bedah Kode Pipeline Benchmark

### 3.1 Class utama dan lifecycle eksekusi

Di `tests/benchmark_pipeline.py`, lifecycle benchmark dikelola oleh class `PipelineBenchmark`.

Alurnya:

1. Inisialisasi storage metrik (latency, FPS, class counts, tracking, violations).
2. Buka video source dan inisialisasi komponen (`HelmetDetector`, `ObjectTracker`, `ViolationDetector`).
3. Loop per frame untuk inferensi, tracking, dan violation check.
4. Simpan metrik per frame.
5. Kompilasi hasil menjadi struktur JSON terstandar.

Kelebihan desain ini: satu frame diproses dalam urutan deterministik, sehingga dekomposisi latency bisa dibaca per komponen.

### 3.2 Titik ukur yang dipakai

Pada method `run`, timer dipasang di tiga blok utama:

1. YOLO inference.
2. ByteTrack update.
3. Violation checking.

Lalu total pipeline latency dihitung per frame, dan FPS frame-level dihitung dari total latency tersebut.

Dari sisi observability, ini bagus karena:

1. Bisa memisahkan bottleneck model dari bottleneck logic pasca-model.
2. Bisa menilai seberapa mahal tambahan tracking dan validasi dibanding inferensi.

### 3.3 Kompilasi statistik

Method `_compile_results` menghitung:

1. Mean, median, p95, p99 untuk latency.
2. Distribusi throughput (FPS).
3. Distribusi deteksi per kelas.
4. Ringkasan tracking dan total pelanggaran terkonfirmasi.

Output disusun dalam JSON yang siap dipakai untuk analisis Bab 4 dan visualisasi tambahan.

### 3.4 Dua modul pelengkap dalam file yang sama

File ini juga berisi:

1. `ThresholdComparison`
   - Menguji dampak `confirm_frames` (N=1, N=3, N=5).
2. `KafkaBenchmark`
   - Mengukur kecepatan producer dan latency kirim pesan.

Artinya, satu script bisa dipakai untuk baseline CV pipeline sekaligus sanity check streaming producer.

---

## 4. Bedah Kode Evidence CV (Tracking dan Filtering)

File `scripts/evidence_benchmark.py` memperluas benchmark dasar menjadi evidence yang lebih diagnostik.

### 4.1 Apa yang ditambahkan

Selain metrik kecepatan, script ini menangkap:

1. Track lifetime per objek.
2. Dugaan ID switch lewat heuristic pergerakan centroid.
3. Gap visibility untuk analisis re-identification.
4. Filtering funnel dari raw no-helmet sampai unique confirmed violation.

### 4.2 Filtering funnel yang direplikasi manual

Poin penting: script ini tidak hanya membaca output akhir dari `ViolationDetector`, tetapi juga mereplikasi logika tahap demi tahap:

1. Hitung raw no-helmet detections.
2. Terapkan IoA ke motor.
3. Terapkan N-frame streak.
4. Terapkan dedup per track.

Dengan pendekatan ini, tim bisa menjelaskan kenapa event final jauh lebih sedikit dari deteksi mentah. Ini penting untuk menjawab pertanyaan auditor: "apakah sistem overcounting?"

### 4.3 Struktur output

Output ke `benchmark/evidence_results.json` berisi blok:

1. `bytetrack_stability`
2. `reidentification`
3. `filtering_funnel`
4. `latency_decomposition`
5. `fps_timeseries`

Struktur ini sangat cocok untuk dipetakan ke tabel teknis atau grafik pendukung di artikel ilmiah.

---

## 5. Bedah Kode Evidence Streaming

File `scripts/evidence_streaming.py` memecah pengujian streaming jadi empat part.

### 5.1 Part 1: Kafka metadata audit

Fungsi `collect_kafka_metadata` mengambil:

1. Daftar broker.
2. Daftar topic.
3. Detail partition, leader, replica, ISR.
4. Watermark offset low/high per partition.

Ini memberikan konteks infrastruktur sebelum throughput diuji.

### 5.2 Part 2: Producer throughput test

Fungsi `run_producer_benchmark` mengirim event sintetis dengan konfigurasi reliability ketat:

1. `enable.idempotence = True`
2. `acks = all`
3. `retries` tinggi
4. kompresi `snappy`

Metrik yang dicatat meliputi:

1. Delivery success rate.
2. Messages per second.
3. Byte throughput.
4. Payload size rata-rata.

### 5.3 Part 3: Consumer verification

Fungsi `run_consumer_verification` membandingkan `expected_event_ids` vs event yang benar-benar diterima consumer.

Keluaran utamanya:

1. Match rate.
2. Message loss (jumlah dan persen).
3. Event yang hilang atau extra.

Bagian ini yang membuat klaim "zero loss" menjadi terverifikasi, bukan asumsi.

### 5.4 Part 4: Spark REST snapshot

Fungsi `collect_spark_metrics` mencoba mengambil statistik Spark via REST API UI. Jika endpoint tidak aktif, script menandai status dengan jelas (unreachable/no applications), sehingga hasil benchmark tidak menyesatkan.

---

## 6. Bedah Kode Spark Batch Metrics Collector

File `spark/spark_metrics_collector.py` adalah jembatan antara event stream Kafka dan bukti micro-batch behavior.

### 6.1 Alur data

1. Baca stream Kafka (`read_kafka_stream`).
2. Parse JSON event sesuai schema.
3. Enrich dimensi waktu.
4. Deduplikasi dengan watermark (`dropDuplicatesWithinWatermark`).
5. Tulis metrik per batch via `foreachBatch` handler.

### 6.2 Kenapa foreachBatch penting

Handler `write_to_postgres_with_metrics` mengukur durasi proses batch secara langsung di sisi eksekusi Spark:

1. Berapa rows masuk per batch.
2. Berapa ms waktu proses batch.
3. Berapa rows/sec.
4. Opsional: waktu tulis ke DB.

Metrik ini kemudian dirangkum oleh `save_metrics` menjadi statistik agregat dan detail batch-level.

---

## 7. Bedah Kode Resource Benchmark

### 7.1 Process-level

`tests/resource_benchmark.py` memakai `ResourceMonitor` untuk sampling:

1. CPU percent proses saat ini.
2. RSS memory proses saat ini.

Ini cocok untuk mengukur overhead pipeline Python secara fokus.

### 7.2 System-level lintas komponen

`tests/system_resource_benchmark.py` memakai `SystemResourceMonitor` yang mencoba menemukan proses:

1. Pipeline Python.
2. Kafka (Java process dengan kata kunci cmdline tertentu).
3. Spark (SparkSubmit process).

Kemudian ketiganya disampling serempak. Hasil ini lebih representatif untuk skenario operasional karena mengukur beban ekosistem, bukan satu service saja.

---

## 8. End-to-End Flow yang Terbentuk

Jika disederhanakan, alur benchmark di codebase ini adalah:

1. Frame video -> YOLO detection.
2. Detection -> ByteTrack identity persistence.
3. Track -> violation logic (IoA + temporal + dedup).
4. Violation event -> Kafka producer.
5. Kafka -> Spark Structured Streaming micro-batch.
6. Spark -> data mart evidence.
7. Semua tahap -> JSON artifacts untuk audit dan visualisasi.

Keuntungan terbesar dari desain ini adalah traceability: setiap klaim hasil benchmark punya jejak script dan artefak yang bisa diulang.

---

## 9. Rekomendasi Penguatan Kode Benchmark

Dari sudut bedah implementasi, ada beberapa penguatan praktis:

1. Tambahkan mode multi-run otomatis untuk confidence interval.
2. Tambahkan seed dan isolasi topic benchmark agar run lebih reproducible.
3. Samakan schema output lintas script agar agregasi cross-layer lebih mudah.
4. Tambahkan korelasi timestamp lintas layer (pipeline, Kafka, Spark, DB) untuk root-cause latency tracing.

---

## 10. Penutup

Bedah code benchmark ini menunjukkan bahwa kekuatan utama ITERA Smart Sentinel bukan hanya pada model deteksi, tetapi pada disiplin pengukuran lintas arsitektur.

Dengan implementasi benchmark seperti ini, tim bisa menjawab tiga pertanyaan kritis secara evidence-based:

1. Di mana bottleneck paling dominan?
2. Seberapa andal delivery event saat burst?
3. Apakah pipeline analitik tetap stabil saat data bergerak dari edge ke warehouse?

Jawaban terhadap tiga pertanyaan ini yang membuat optimasi berikutnya jadi tepat sasaran.

---

## Sources

1. `tests/benchmark_pipeline.py`
2. `scripts/evidence_benchmark.py`
3. `scripts/evidence_streaming.py`
4. `spark/spark_metrics_collector.py`
5. `tests/resource_benchmark.py`
6. `tests/system_resource_benchmark.py`
7. `benchmark/benchmark_results.json`
8. `benchmark/evidence_results.json`
9. `benchmark/evidence_streaming.json`
10. `benchmark/spark_streaming_metrics.json`
11. `benchmark/evidence_datamart.json`
