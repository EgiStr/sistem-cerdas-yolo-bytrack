# Bedah Tuntas Spark Job: Cara Kerja Structured Streaming dari Kafka ke Data Mart (Plus Audit Best Practices)

*By Egistr*

## Posisi Artikel

Tulisan ini adalah **bonus deep dive** untuk seri ITERA Smart Sentinel.

Core series (Part 1-5):

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Di artikel ini, saya fokus menjawab pertanyaan paling praktis dari pembaca teknis:

**"Sebenarnya Spark job ini bekerja seperti apa, dari event mentah sampai jadi fakta analitik yang aman dipakai dashboard?"**

---

## 1. Problem Statement: Event Real-Time Belum Tentu Siap Jadi Data Analitik

Banyak sistem berhenti di "data sudah masuk Kafka". Masalahnya, data stream mentah belum otomatis layak untuk analisis bisnis karena:

1. Potensi duplikasi event (retry, restart, late data).
2. Event belum punya dimensi waktu yang siap query analitik.
3. Foreign key ke dimensi bisa gagal kalau referensi tidak cocok.
4. Restart service berisiko menulis ulang data lama jika tidak ada mekanisme idempotent.

Jadi, Spark job di proyek ini tidak hanya "consumer Kafka", tetapi **lapisan quality gate + transform + reliable sink**.

---

## 2. Gambaran Alur Kerja Spark Job

Lokasi implementasi utama ada di `spark/stream_processor.py`.

Alurnya:

1. Spark membaca event dari topik Kafka `video.violations`.
2. Payload JSON diparse ke skema terstruktur.
3. Timestamp event dinormalisasi ke `event_timestamp`.
4. Event diperkaya menjadi atribut waktu (jam, tanggal, week, periode `pagi/siang/sore/malam`).
5. Dedup stream dilakukan dengan watermark 30 detik berbasis `event_id`.
6. Tiap micro-batch diproses lewat `foreachBatch`.
7. `dim_time` diisi dulu untuk timestamp baru.
8. Foreign key (`time`, `camera`, `violation type`) di-resolve lewat join ke tabel dimensi.
9. Baris valid ditulis ke `fact_violations_stage`.
10. Fungsi PostgreSQL `upsert_fact_violations_stage()` menjalankan `INSERT ... ON CONFLICT DO NOTHING` ke `fact_violations`.

Secara mental model, Spark di sini bekerja sebagai "kontrol kualitas event" sebelum event jadi fakta bisnis.

---

## 3. Bedah Kode per Tahap (Comprehensive Walkthrough)

### Tahap A - Session & Runtime Guardrails

Spark session dikonfigurasi dengan mode lokal, memory limit ringan, timezone sesi, dan checkpoint behavior.

Hal penting:

1. Timezone sesi diset (`SPARK_SESSION_TIMEZONE`, default `Asia/Jakarta`) agar agregasi jam/hari konsisten.
2. Checkpoint reset bersifat **opt-in** (`SPARK_RESET_CHECKPOINT_ON_START=true`), bukan default.
3. Endpoint Kafka/Postgres bisa switch antara host internal container vs localhost.

Kenapa ini penting:

1. Timezone drift sering jadi akar bug KPI harian.
2. Checkpoint yang tidak sengaja dihapus bisa menyebabkan replay tidak terkontrol.

### Tahap B - Ingestion dari Kafka

Spark membaca stream dengan opsi:

1. `startingOffsets=latest`
2. `maxOffsetsPerTrigger=1000`
3. `failOnDataLoss=false`

Interpretasi praktis:

1. Sistem diprioritaskan untuk monitoring "sekarang" (bukan reprocess seluruh history saat start baru).
2. Ada pembatas burst per trigger supaya batch tidak meledak tiba-tiba.
3. `failOnDataLoss=false` membuat job tetap jalan saat ada gap offset, dengan trade-off: data loss bisa silent jika tidak dipantau.

### Tahap C - Parsing & Schema Contract

Payload dari Kafka diparse ke `EVENT_SCHEMA` yang eksplisit: `event_id`, `track_id`, `timestamp`, `camera_id`, `violation_type`, confidence, bbox, frame, latency, dan URL bukti.

Keuntungan schema-first:

1. Mencegah tipe data liar masuk ke layer warehouse.
2. Memudahkan observability karena field kontraknya jelas.
3. Meminimalkan "schema surprise" di downstream query.

### Tahap D - Time Enrichment

Dari `event_timestamp`, Spark menurunkan field:

1. `hour`, `minute`, `day_of_week`, `date`, `week_of_year`, `month`, `year`
2. `time_period` dengan label lokal: `pagi/siang/sore/malam`

Ini membuat query Grafana lebih ringan karena banyak dimensi sudah siap pakai tanpa transform tambahan.

### Tahap E - Stream Dedup (Stateful)

Dedup dilakukan dengan:

1. `withWatermark("event_timestamp", "30 seconds")`
2. `dropDuplicatesWithinWatermark(["event_id"])`

Makna operasional:

1. Jika event kembar datang dalam jendela watermark, duplikat dibuang di sisi Spark.
2. State dedup tidak tumbuh tanpa batas karena ada watermark expiry.

### Tahap F - foreachBatch: jantung sink reliability

Setiap micro-batch masuk ke `write_to_postgres(batch_df, batch_id)`.

Sub-langkahnya:

1. Batch kosong di-skip cepat (`isEmpty`).
2. `dim_time` candidate dibuat dari timestamp unik.
3. Timestamp yang belum ada dimasukkan ke `dim_time` (left anti join terhadap existing timestamp).
4. Tabel dimensi (`dim_time`, `dim_camera`, `dim_violation_type`) dibaca untuk FK lookup.
5. Batch join ke dimensi untuk mengisi `timestamp_fk`, `camera_fk`, `violation_type_fk`.
6. Baris dengan FK null difilter (quality gate).
7. Dedup lokal batch pada `event_id` diterapkan lagi sebagai safety belt.
8. Data valid ditulis ke `fact_violations_stage`.
9. Fungsi DB-native `upsert_fact_violations_stage()` memindahkan data ke fact final via `ON CONFLICT(event_id) DO NOTHING`, lalu truncate stage.

Kenapa model stage + upsert ini bagus:

1. Menghindari `collect()` daftar ID besar ke driver.
2. Menjaga idempotensi di sisi database (lapisan terakhir yang paling menentukan).
3. Cocok untuk scaling jumlah kamera ke depan.

---

## 4. Semantik Recovery: Apa yang Terjadi Saat Job Restart?

Kombinasi checkpoint Spark + unique key `event_id` + upsert DB memberi semantik **effectively-once** untuk use case ini:

1. Spark menyimpan progress offset + state dedup di checkpoint.
2. Jika terjadi retry/replay, event yang sudah pernah masuk fact akan ditolak oleh unique index `event_id`.
3. Hasil akhirnya: risiko duplikasi turun drastis tanpa arsitektur sink yang terlalu kompleks.

Catatan penting: ini bukan klaim exactly-once universal lintas semua komponen eksternal, tetapi desainnya sudah kuat untuk kebutuhan analitik operasional.

---

## 5. Interpretasi Metrik Nyata (Bukan Teori)

Berdasarkan artefak `benchmark/spark_streaming_metrics.json`:

1. Total batch: 12
2. Batch non-empty: 3
3. Total row diproses: 100
4. Rata-rata processing time batch non-empty: ~2397 ms
5. Rata-rata throughput batch non-empty: ~14.17 rows/sec

Pembacaan yang fair:

1. Untuk volume uji saat ini, pipeline berjalan stabil.
2. Dominasi empty batch wajar pada trafik event yang bursty dan tidak kontinu.
3. Benchmark ini cukup untuk validasi fungsional, tetapi belum cukup untuk menyatakan production-scale readiness.

---

## 6. Audit Best Practices Spark (Status Saat Ini)

Berikut audit ringkas saya untuk implementasi sekarang.

| Area | Status | Catatan |
|---|---|---|
| Schema contract eksplisit | Baik | Parsing event pakai `StructType`, mengurangi ambiguity |
| Stateful dedup + watermark | Baik | Dedup by `event_id` + window lateness 30 detik |
| Idempotent sink | Baik | Unique key + `ON CONFLICT DO NOTHING` |
| Checkpoint discipline | Baik | Reset tidak otomatis, perlu flag eksplisit |
| Pemisahan concern | Baik | Ingest, transform, sink dipisah jelas |
| Observability teknis | Perlu ditingkatkan | Logging masih print dasar, belum metrik terstandar per stage |
| Efisiensi foreachBatch | Cukup | Ada beberapa action berulang (`isEmpty`, `count`, `count` lagi) |
| Skalabilitas dimension lookup | Cukup | Baca tabel dimensi tiap batch, aman di skala kecil-menengah |
| Hardening produksi | Perlu ditingkatkan | Checkpoint default `/tmp` dan konfigurasi tuning belum profile prod |

Kesimpulan audit:

**Arsitektur sudah on-track ke best practices untuk fase proyek saat ini, tetapi masih ada pekerjaan hardening agar benar-benar siap skala enterprise.**

---

## 7. Improvement Backlog yang Paling Berdampak

Jika saya lanjutkan ke tahap hardening, urutan prioritas saya:

1. **Kurangi action berulang di foreachBatch**
   - Persist `batch_df` sekali, lakukan hitungan/metrik dari cache, lalu `unpersist`.
2. **Optimasi lookup dimensi**
   - Hindari full read dimensi besar per batch; gunakan strategi cache berkala atau pendekatan DB merge yang lebih direct.
3. **Perkuat checkpoint storage**
   - Pindahkan dari `/tmp` ke volume persisten yang punya kebijakan backup.
4. **Tambah observability operasional**
   - Ekspos metrik batch duration, input rate, dropped rows, FK-resolution failure, upsert insert-count ke dashboard ops.
5. **Pisahkan profile dev/staging/prod**
   - Tune `shuffle partitions`, trigger interval, dan resource config sesuai environment, bukan satu profil untuk semua.
6. **Data loss visibility**
   - Karena `failOnDataLoss=false`, pasang alert jika ada indikasi gap offset agar tidak silent.

---

## 8. Penutup: Cara Menjelaskan Spark Secara Mudah ke Pembaca

Kalau harus diringkas ke satu kalimat:

**Spark Structured Streaming di proyek ini adalah mesin micro-batch yang menjaga event tetap bersih, konsisten, dan idempotent sebelum masuk data mart.**

Buat pembaca non-Spark, cara paling mudah memahami alurnya:

1. Kafka = antrean event.
2. Spark = operator validasi + enrichment + dedup.
3. PostgreSQL = sistem pencatatan final yang tahan replay.

Dengan framing ini, pembaca biasanya langsung paham kenapa Spark bukan sekadar "consumer", tapi komponen kualitas data real-time.

---

## Sources

1. Apache Spark Structured Streaming Programming Guide. https://spark.apache.org/docs/3.5.1/structured-streaming-programming-guide.html
2. Zaharia et al. (2018), *Structured Streaming: A Declarative API for Real-Time Applications* (SIGMOD). https://people.eecs.berkeley.edu/~matei/papers/2018/sigmod_structured_streaming.pdf
3. Apache Kafka Documentation. https://kafka.apache.org/documentation/
4. Internal implementation: `spark/stream_processor.py`
5. Internal SQL upsert helper: `sql/007_add_stage_upsert.sql`
6. Internal evidence: `benchmark/spark_streaming_metrics.json`
