# Dari Data Warehouse ke Grafana: Cara Kerja Big Data Analysis di ITERA Smart Sentinel

*By Egistr*

## Posisi Artikel

Tulisan ini adalah bonus deep dive untuk seri ITERA Smart Sentinel.

Core series (Part 1-5):

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Artikel ini menjawab pertanyaan berikut:

"Bagaimana data dari warehouse diproses menjadi insight visual di Grafana, dan apakah desain analisisnya sudah mengikuti best practices?"

---

## 1. Problem Statement: Data Banyak Tidak Otomatis Jadi Insight

Setelah ingestion dan streaming berjalan, tantangan berikutnya adalah analitik.

Masalah umum pada sistem real-time:

1. Data event tersedia, tetapi KPI sulit dibaca cepat oleh operator.
2. Query dashboard bisa lambat jika langsung menembak tabel mentah.
3. Definisi metrik menjadi tidak konsisten jika tiap panel menulis SQL sendiri.
4. Tim non-teknis kesulitan memahami pola harian tanpa layer semantik.

Karena itu, proyek ini tidak berhenti di penyimpanan event. Ada layer analitik yang dirancang agar data warehouse bisa "berbicara" ke Grafana secara konsisten.

---

## 2. Fondasi Data Warehouse: Star Schema untuk Query Analitik

Struktur warehouse dibangun lewat SQL migration:

1. `sql/001_create_dimensions.sql` untuk tabel dimensi.
2. `sql/002_create_facts.sql` untuk tabel fakta pelanggaran.
3. `sql/003_create_views.sql` untuk semantic views yang dipakai dashboard.

### 2.1 Dimensi utama

1. `dim_time` untuk konteks waktu (tanggal, jam, periode).
2. `dim_camera` untuk lokasi kamera.
3. `dim_violation_type` untuk klasifikasi pelanggaran.

### 2.2 Fakta utama

`fact_violations` menyimpan grain event-level: satu baris mewakili satu violation event yang sudah terkonfirmasi.

Kolom penting:

1. Kunci idempoten: `event_id`.
2. Foreign key: `timestamp_fk`, `camera_fk`, `violation_type_fk`.
3. Measure: `confidence`, `processing_latency_ms`, `violation_count`.
4. Denormalized time fields: `hour`, `date`, `day_of_week`, `time_period` untuk percepat query Grafana.

Kenapa ada field waktu yang didenormalisasi?

1. Mengurangi kebutuhan join untuk panel yang di-refresh sering.
2. Menjaga dashboard tetap responsif saat volume event bertambah.

---

## 3. Semantic Layer: Satu Panel, Satu View

Prinsip yang dipakai di `sql/003_create_views.sql` sangat jelas:

1. Logika bisnis ditempatkan di view SQL.
2. Query panel Grafana dibuat sesederhana mungkin, mayoritas `SELECT * FROM vw_...`.
3. Formatting (ROUND, COALESCE, CASE) dikunci di view, bukan di UI.

Contoh pola:

```sql
CREATE OR REPLACE VIEW vw_kpi_summary AS
SELECT ...
FROM ...;

-- Di dashboard
SELECT * FROM vw_kpi_summary;
```

Manfaatnya:

1. Konsistensi KPI antar panel.
2. Mudah audit definisi metrik.
3. Perubahan logika cukup di satu tempat (view), bukan banyak panel.

---

## 4. Data-to-Visual Mapping: Warehouse ke Grafana

Dashboard utama berada di `grafana/dashboards/sentinel_dashboard.json`.

Berikut peta alur data analitik dari view ke panel:

### 4.1 KPI Overview

Source view:

1. `vw_kpi_summary`

Panel output:

1. Pelanggaran Hari Ini
2. Avg Confidence
3. Avg Latency
4. Total Pelanggaran (All Time)

Nilai operasional:

1. Satu baris ringkasan untuk situational awareness cepat.

### 4.2 Tren dan Distribusi

Source views:

1. `vw_daily_trend`
2. `vw_camera_stats`

Panel output:

1. Tren Pelanggaran Harian (time series)
2. Distribusi per Kamera (bar chart)

Nilai operasional:

1. Menjawab "naik turun pelanggaran" dan "kamera mana paling berisiko".

### 4.3 Pola Pelanggaran

Source views:

1. `vw_heatmap_hour_day`
2. `vw_time_period_distribution`
3. `vw_hourly_bar`
4. `vw_confidence_distribution`

Panel output:

1. Grid Jam x Hari
2. Distribusi Waktu (pagi/siang/sore/malam)
3. Pelanggaran per Jam
4. Distribusi Confidence Model

Nilai operasional:

1. Menemukan hotspot waktu.
2. Memantau apakah model kurang yakin pada jam tertentu.

### 4.4 Analisis Tipe dan Lokasi

Source views:

1. `vw_violation_type_distribution`
2. `vw_violation_type_detail`
3. `vw_camera_geomap`

Panel output:

1. Distribusi Tipe Pelanggaran
2. Detail Tipe Pelanggaran
3. Peta Lokasi Kamera ITERA
4. Detail Kamera - Risk Analysis

Nilai operasional:

1. Menyatukan konteks jenis pelanggaran dengan konteks geografis kamera.

### 4.5 Analisis Harian Deep Dive

Dashboard memakai variable `selected_date` (query dari `fact_violations`) untuk men-drive analisis satu hari penuh.

Source views harian:

1. `vw_daily_narrative`
2. `vw_daily_15min_breakdown`
3. `vw_daily_period_stats`
4. `vw_daily_cumulative`
5. `vw_daily_peak_analysis`
6. `vw_daily_confidence_latency_trend`
7. `vw_daily_intraday_heatmap`
8. `vw_daily_camera_geomap`

Panel output:

1. KPI naratif harian
2. Dinamika 15 menit
3. Komposisi periode waktu
4. Akumulasi pelanggaran per hari
5. Top 5 jam tersibuk
6. Trend confidence dan latency
7. Heatmap intraday
8. Risk map per kamera untuk tanggal terpilih

Nilai operasional:

1. Cocok untuk post-mortem dan evaluasi kebijakan berbasis tanggal kejadian.

### 4.6 Log Detail

Source view:

1. `vw_recent_violations`

Panel output:

1. 100 pelanggaran terakhir

Nilai operasional:

1. Audit trail cepat untuk verifikasi dan investigasi manual.

---

## 5. Bagaimana Grafana Mengambil Data Secara Otomatis

Provisioning Grafana di proyek ini membuat dashboard siap jalan tanpa setup manual berulang.

Komponen penting:

1. `grafana/provisioning/datasources/local-postgres.yaml`
   - Mendefinisikan datasource PostgreSQL lokal (`uid: sentinel-postgres`).
2. `grafana/provisioning/dashboards/dashboard.yml`
   - Mengarahkan Grafana membaca dashboard dari folder JSON.
3. `grafana/dashboards/sentinel_dashboard.json`
   - Definisi panel, query SQL, variable, dan layout.

Arti praktisnya:

1. Deploy ulang environment tidak mengharuskan setup dashboard dari nol.
2. Konfigurasi dashboard menjadi versioned artifact dalam repository.

---

## 6. Audit Best Practices: Sudah Sejauh Mana?

### 6.1 Yang sudah bagus

| Area | Status | Catatan |
|---|---|---|
| Star schema untuk analitik | Baik | Fact + dimensi jelas, sesuai use case agregasi |
| Semantic views | Baik | Logika KPI terkonsolidasi di SQL view |
| Query dashboard sederhana | Baik | Mayoritas panel hanya `SELECT * FROM vw_...` |
| Dukungan analisis multi-level | Baik | KPI harian, intraday, geomap, detail log tersedia |
| Index untuk query umum | Baik | Index pada date/hour/camera/event_id mendukung performa |
| Timezone awareness | Baik | Dashboard diset `Asia/Jakarta` dan view harian konsisten |

### 6.2 Gap yang perlu diperbaiki

| Area | Risiko | Rekomendasi |
|---|---|---|
| Materialization strategy | View kompleks bisa berat saat data membesar | Pertimbangkan materialized view untuk panel terberat |
| Credential hygiene | Ada contoh datasource dengan kredensial statis | Pindahkan secret ke env/secret manager untuk produksi |
| Query contract discipline | Masih ada panel dengan SQL eksplisit per kebutuhan tanggal | Tetapkan style guide panel SQL agar tetap seragam |
| Data quality guardrails | Dashboard valid, tapi kualitas data belum otomatis diuji | Tambah data quality test untuk null FK, outlier latency, duplikasi |
| Retensi dan partisi | Tabel fakta dapat membesar cepat | Tambah strategi partitioning/archiving berbasis tanggal |

Kesimpulan audit:

Untuk fase pilot, desain warehouse-to-Grafana ini sudah kuat dan sangat edukatif. Untuk skala enterprise, fokus berikutnya ada pada performance hardening, governance secret, dan quality observability.

---

## 7. Alur End-to-End yang Perlu Diingat Pembaca

Jika diringkas dalam satu urutan:

1. Event violation masuk ke `fact_violations`.
2. SQL views mentransform event menjadi metrik bisnis.
3. Grafana panel memanggil view sesuai kebutuhan visual.
4. Variable tanggal memfilter daily deep-dive tanpa ubah query dasar warehouse.
5. Operator membaca insight, bukan raw data.

Inilah inti big data analysis yang praktis: bukan sekadar menyimpan data besar, tetapi menyajikan data yang benar, cepat, dan dapat ditindaklanjuti.

---

## Sources

1. Internal warehouse dimensions: `sql/001_create_dimensions.sql`
2. Internal fact table and indexing: `sql/002_create_facts.sql`
3. Internal analytical semantic views: `sql/003_create_views.sql`
4. Grafana dashboard definition: `grafana/dashboards/sentinel_dashboard.json`
5. Grafana datasource provisioning: `grafana/provisioning/datasources/local-postgres.yaml`
6. Grafana dashboard provisioning: `grafana/provisioning/dashboards/dashboard.yml`
7. Internal context article: `docs/BLOG/phase-4-star-schema-datamart-problem-solution.md`
