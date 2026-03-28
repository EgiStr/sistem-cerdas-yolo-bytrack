# Audit Mapping DRAFT vs Implementasi Resmi

Tanggal audit: 2026-03-28
Auditor: GitHub Copilot (GPT-5.3-Codex)

## Tujuan

Memetakan klaim teknis yang sudah ditulis di DRAFT ke implementasi resmi di repository, lalu memberi status audit berbasis bukti yang bisa ditelusuri.

Status yang dipakai:

1. VALID: klaim cocok dengan implementasi resmi saat ini.
2. VALID + CATATAN: klaim benar secara umum, tetapi ada konteks penting.
3. DRIFT: klaim pernah benar, tetapi implementasi resmi sudah berubah.
4. BELUM TERBUKTI: bukti numerik mentah tidak ditemukan di artefak resmi yang tersedia.
5. KONTRADIKTIF: klaim bertentangan dengan artefak implementasi/evidence yang ada.

## Ruang Lingkup Bukti

Sumber utama yang diaudit:

1. DRAFT metodologi dan hasil:
   - [docs/DRAFT/3-metodologi-penelitian.tex](../DRAFT/3-metodologi-penelitian.tex)
   - [docs/DRAFT/4-hasil-pembahasan.tex](../DRAFT/4-hasil-pembahasan.tex)
   - [docs/DRAFT/5-penutup.tex](../DRAFT/5-penutup.tex)
2. Implementasi resmi:
   - [config/settings.py](../../config/settings.py)
   - [src/pipeline/main.py](../../src/pipeline/main.py)
   - [src/detector/model.py](../../src/detector/model.py)
   - [src/detector/tracker.py](../../src/detector/tracker.py)
   - [src/detector/violation.py](../../src/detector/violation.py)
   - [src/streaming/producer.py](../../src/streaming/producer.py)
   - [spark/stream_processor.py](../../spark/stream_processor.py)
   - [sql/001_create_dimensions.sql](../../sql/001_create_dimensions.sql)
   - [sql/002_create_facts.sql](../../sql/002_create_facts.sql)
   - [sql/003_create_views.sql](../../sql/003_create_views.sql)
   - [sql/006_add_event_id.sql](../../sql/006_add_event_id.sql)
   - [sql/007_add_stage_upsert.sql](../../sql/007_add_stage_upsert.sql)
3. Artefak evidence/benchmark:
   - [benchmark/evidence_results.json](../../benchmark/evidence_results.json)
   - [benchmark/evidence_streaming.json](../../benchmark/evidence_streaming.json)
   - [benchmark/spark_streaming_metrics.json](../../benchmark/spark_streaming_metrics.json)
   - [benchmark/evidence_datamart.json](../../benchmark/evidence_datamart.json)
   - [sql/005_seed_feb5_real.sql](../../sql/005_seed_feb5_real.sql)

## A. Mapping Klaim Bab III (Metodologi)

### A1. Arsitektur pipeline detect-track-violate-stream

Status: VALID

Bukti:

1. Inisialisasi komponen detector, tracker, violation checker, producer ada di [src/pipeline/main.py#L66](../../src/pipeline/main.py#L66), [src/pipeline/main.py#L69](../../src/pipeline/main.py#L69), [src/pipeline/main.py#L84](../../src/pipeline/main.py#L84), [src/pipeline/main.py#L388](../../src/pipeline/main.py#L388).
2. Urutan langkah runtime ada di [src/pipeline/main.py#L432](../../src/pipeline/main.py#L432), [src/pipeline/main.py#L435](../../src/pipeline/main.py#L435), [src/pipeline/main.py#L444](../../src/pipeline/main.py#L444), [src/pipeline/main.py#L449](../../src/pipeline/main.py#L449).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L90](../DRAFT/3-metodologi-penelitian.tex#L90)
2. [docs/DRAFT/3-metodologi-penelitian.tex#L204](../DRAFT/3-metodologi-penelitian.tex#L204)

### A2. YOLO kelas target 3 kelas

Status: VALID

Bukti:

1. Mapping kelas eksplisit di [src/detector/model.py#L17](../../src/detector/model.py#L17).
2. Konsisten lagi di violation logic [src/detector/violation.py#L87](../../src/detector/violation.py#L87), [src/detector/violation.py#L88](../../src/detector/violation.py#L88), [src/detector/violation.py#L89](../../src/detector/violation.py#L89).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L109](../DRAFT/3-metodologi-penelitian.tex#L109)

### A3. YOLO confidence 0.25 dan NMS IoU 0.7

Status: VALID

Bukti:

1. Default konfigurasi di [config/settings.py#L25](../../config/settings.py#L25) dan [config/settings.py#L31](../../config/settings.py#L31).
2. Dipakai saat inferensi di [src/detector/model.py#L81](../../src/detector/model.py#L81) dan [src/detector/model.py#L82](../../src/detector/model.py#L82).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L109](../DRAFT/3-metodologi-penelitian.tex#L109)

### A4. ByteTrack threshold 0.4, lost buffer 60, matching 0.85

Status: VALID

Bukti:

1. Default di [config/settings.py#L50](../../config/settings.py#L50), [config/settings.py#L58](../../config/settings.py#L58), [config/settings.py#L63](../../config/settings.py#L63).
2. Diteruskan ke ByteTrack di [src/detector/tracker.py#L57](../../src/detector/tracker.py#L57) sampai [src/detector/tracker.py#L62](../../src/detector/tracker.py#L62).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L111](../DRAFT/3-metodologi-penelitian.tex#L111)

### A5. Asosiasi spasial IoA dengan ambang 0.3

Status: VALID

Bukti:

1. Fungsi IoA ada di [src/detector/violation.py#L47](../../src/detector/violation.py#L47).
2. Ambang default 0.3 di [config/settings.py#L101](../../config/settings.py#L101).
3. Dipakai dalam rule violation di [src/detector/violation.py#L199](../../src/detector/violation.py#L199).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L113](../DRAFT/3-metodologi-penelitian.tex#L113)
2. [docs/DRAFT/3-metodologi-penelitian.tex#L117](../DRAFT/3-metodologi-penelitian.tex#L117)
3. [docs/DRAFT/3-metodologi-penelitian.tex#L122](../DRAFT/3-metodologi-penelitian.tex#L122)

### A6. Konfirmasi temporal N-frame dengan N=3

Status: VALID

Bukti:

1. Default confirm frame di [config/settings.py#L85](../../config/settings.py#L85).
2. Dipakai pada kondisi emit violation di [src/detector/violation.py#L216](../../src/detector/violation.py#L216).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L123](../DRAFT/3-metodologi-penelitian.tex#L123)

### A7. Patience-based decay 5 frame

Status: VALID

Bukti:

1. Default patience di [config/settings.py#L96](../../config/settings.py#L96).
2. Rule reset streak di [src/detector/violation.py#L264](../../src/detector/violation.py#L264).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L124](../DRAFT/3-metodologi-penelitian.tex#L124)

### A8. Confidence pelanggaran dihitung rata-rata lintas frame

Status: VALID

Bukti:

1. Akumulasi confidence per track dilakukan sebelum konfirmasi.
2. Rata-rata dipakai saat emit event di [src/detector/violation.py#L217](../../src/detector/violation.py#L217).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L125](../DRAFT/3-metodologi-penelitian.tex#L125)

### A9. Deduplikasi per-track (satu event per track per sesi)

Status: VALID

Bukti:

1. Set dedup disimpan di [src/detector/violation.py#L120](../../src/detector/violation.py#L120).
2. Guard dedup sebelum emit di [src/detector/violation.py#L189](../../src/detector/violation.py#L189).
3. Track ditandai violated di [src/detector/violation.py#L235](../../src/detector/violation.py#L235).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L126](../DRAFT/3-metodologi-penelitian.tex#L126)

### A10. Kafka payload JSON untuk event

Status: VALID

Bukti:

1. Payload dibentuk dari model event di [src/utils/schemas.py#L49](../../src/utils/schemas.py#L49).
2. Producer kirim JSON bytes di [src/streaming/producer.py#L75](../../src/streaming/producer.py#L75).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L203](../DRAFT/3-metodologi-penelitian.tex#L203)

### A11. Spark Structured Streaming untuk ETL micro-batch

Status: VALID + CATATAN

Bukti:

1. Source Kafka via readStream di [spark/stream_processor.py#L106](../../spark/stream_processor.py#L106) dan [spark/stream_processor.py#L107](../../spark/stream_processor.py#L107).
2. Sink foreachBatch di [spark/stream_processor.py#L380](../../spark/stream_processor.py#L380).
3. Trigger aktif saat ini 10 detik di [spark/stream_processor.py#L383](../../spark/stream_processor.py#L383).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L204](../DRAFT/3-metodologi-penelitian.tex#L204)

Catatan auditor:

Klaim metodologi Bab III kini sudah konsisten dengan narasi Bab IV terbaru (trigger 10 detik). Drift yang tersisa berada pada artefak benchmark historis yang masih merekam profil 5 detik.

### A12. Deduplikasi event pada layer stream

Status: VALID + CATATAN

Bukti:

1. Stream dedup berbasis event_id di [spark/stream_processor.py#L174](../../spark/stream_processor.py#L174).
2. Batch-level dedup lagi di [spark/stream_processor.py#L313](../../spark/stream_processor.py#L313).
3. Idempotent sink dijaga oleh unique index event_id di [sql/002_create_facts.sql#L76](../../sql/002_create_facts.sql#L76).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L204](../DRAFT/3-metodologi-penelitian.tex#L204)

Catatan auditor:

DRAFT terbaru sudah menyebut deduplikasi berbasis event_id. Ketidaksinkronan saat ini tersisa pada metadata script evidence yang masih memakai dedup key model lama.

### A13. Persistence dengan star schema

Status: VALID

Bukti:

1. Dimensi ada di [sql/001_create_dimensions.sql#L9](../../sql/001_create_dimensions.sql#L9), [sql/001_create_dimensions.sql#L23](../../sql/001_create_dimensions.sql#L23), [sql/001_create_dimensions.sql#L36](../../sql/001_create_dimensions.sql#L36).
2. Tabel fakta ada di [sql/002_create_facts.sql#L8](../../sql/002_create_facts.sql#L8).
3. FK star schema ada di [sql/002_create_facts.sql#L15](../../sql/002_create_facts.sql#L15) sampai [sql/002_create_facts.sql#L17](../../sql/002_create_facts.sql#L17).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L93](../DRAFT/3-metodologi-penelitian.tex#L93)

### A14. Presentation layer Grafana

Status: VALID

Bukti:

1. Service Grafana aktif di [docker-compose.yml#L94](../../docker-compose.yml#L94).
2. Dashboard query ke view SQL ada di [grafana/dashboards/sentinel_dashboard.json#L76](../../grafana/dashboards/sentinel_dashboard.json#L76), [grafana/dashboards/sentinel_dashboard.json#L300](../../grafana/dashboards/sentinel_dashboard.json#L300), [grafana/dashboards/sentinel_dashboard.json#L459](../../grafana/dashboards/sentinel_dashboard.json#L459).

Klaim acuan DRAFT:

1. [docs/DRAFT/3-metodologi-penelitian.tex#L96](../DRAFT/3-metodologi-penelitian.tex#L96)

## B. Mapping Klaim Bab IV dan V (Hasil, Pembahasan, Penutup)

### B1. Klaim metrik model (mAP, precision, recall) 91.4/87.5/86.5 dan uji 90.0

Status: BELUM TERBUKTI

Klaim acuan DRAFT:

1. [docs/DRAFT/4-hasil-pembahasan.tex#L104](../DRAFT/4-hasil-pembahasan.tex#L104)
2. [docs/DRAFT/4-hasil-pembahasan.tex#L105](../DRAFT/4-hasil-pembahasan.tex#L105)
3. [docs/DRAFT/4-hasil-pembahasan.tex#L106](../DRAFT/4-hasil-pembahasan.tex#L106)
4. [docs/DRAFT/4-hasil-pembahasan.tex#L129](../DRAFT/4-hasil-pembahasan.tex#L129)

Temuan:

1. Tidak ditemukan artefak numerik training/evaluation mentah terpisah (json/csv) di folder benchmark untuk memverifikasi angka ini secara independen.
2. Angka tersebut ada di DRAFT, namun belum punya jejak evidence machine-readable dalam ruang lingkup audit ini.

### B2. Klaim throughput pipeline 18.9 FPS dan latensi sekitar 53 ms

Status: VALID

Bukti:

1. FPS mean 18.9 di [benchmark/evidence_results.json#L27](../../benchmark/evidence_results.json#L27).
2. Total latency mean 53.06 ms di [benchmark/evidence_results.json#L67](../../benchmark/evidence_results.json#L67).

Klaim acuan DRAFT:

1. [docs/DRAFT/5-penutup.tex#L17](../DRAFT/5-penutup.tex#L17)
2. [docs/DRAFT/4-hasil-pembahasan.tex#L505](../DRAFT/4-hasil-pembahasan.tex#L505)

### B3. Klaim Kafka: 100% sukses, throughput 11,485 msg/s, median 2.65 ms

Status: VALID

Bukti:

1. Delivery success 100% di [benchmark/evidence_streaming.json#L80](../../benchmark/evidence_streaming.json#L80).
2. Throughput 11485.8 msg/s di [benchmark/evidence_streaming.json#L82](../../benchmark/evidence_streaming.json#L82).
3. Median latency 2.65 ms di [benchmark/evidence_streaming.json#L201](../../benchmark/evidence_streaming.json#L201).

Klaim acuan DRAFT:

1. [docs/DRAFT/4-hasil-pembahasan.tex#L537](../DRAFT/4-hasil-pembahasan.tex#L537)
2. [docs/DRAFT/5-penutup.tex#L17](../DRAFT/5-penutup.tex#L17)

### B4. Klaim Spark trigger interval 10 detik pada DRAFT terbaru

Status: VALID + CATATAN

Bukti:

1. DRAFT menyebut trigger 10 detik di [docs/DRAFT/4-hasil-pembahasan.tex#L561](../DRAFT/4-hasil-pembahasan.tex#L561), [docs/DRAFT/4-hasil-pembahasan.tex#L563](../DRAFT/4-hasil-pembahasan.tex#L563), dan [docs/DRAFT/4-hasil-pembahasan.tex#L569](../DRAFT/4-hasil-pembahasan.tex#L569).
2. Implementasi resmi trigger 10 detik di [spark/stream_processor.py#L383](../../spark/stream_processor.py#L383).
3. Artefak benchmark historis masih 5 detik di [benchmark/spark_streaming_metrics.json#L8](../../benchmark/spark_streaming_metrics.json#L8).

Catatan auditor:

Klaim pada DRAFT saat ini sinkron dengan implementasi resmi. Drift berada pada artefak evidence lama yang belum diregenerasi.

### B5. Klaim dedup Spark berbasis event_id

Status: VALID + CATATAN

Bukti:

1. DRAFT menyebut deduplikasi berbasis event_id di [docs/DRAFT/4-hasil-pembahasan.tex#L561](../DRAFT/4-hasil-pembahasan.tex#L561).
2. Implementasi resmi dedup event_id di [spark/stream_processor.py#L174](../../spark/stream_processor.py#L174) dan dedup batch-level di [spark/stream_processor.py#L313](../../spark/stream_processor.py#L313).
3. Script evidence terbaru juga menulis dedup key event_id di [scripts/evidence_streaming.py#L746](../../scripts/evidence_streaming.py#L746).

Catatan auditor:

Hardening idempotensi berbasis event_id kini sudah konsisten pada DRAFT, runtime resmi, dan script evidence.

### B6. Klaim tidak ada memory backpressure

Status: VALID + CATATAN

Bukti:

1. Batch processing time pada artefak 5 detik berada di bawah trigger (contoh max 3779.96 ms) di [benchmark/spark_streaming_metrics.json#L21](../../benchmark/spark_streaming_metrics.json#L21).
2. Namun tidak ada metrik JVM memory pressure langsung pada artefak benchmark yang diaudit.

Klaim acuan DRAFT:

1. [docs/DRAFT/4-hasil-pembahasan.tex#L586](../DRAFT/4-hasil-pembahasan.tex#L586)
2. [docs/DRAFT/5-penutup.tex#L17](../DRAFT/5-penutup.tex#L17)

### B7. Klaim data mart berisi 113 kejadian riil selama 11 jam

Status: KONTRADIKTIF

Bukti:

1. DRAFT menyebut data riil, bukan sintetis, di [docs/DRAFT/4-hasil-pembahasan.tex#L673](../DRAFT/4-hasil-pembahasan.tex#L673).
2. Angka 113 dan pola 11 jam justru tercetak eksplisit sebagai target seed terjadwal di [sql/005_seed_feb5_real.sql#L4](../../sql/005_seed_feb5_real.sql#L4), [sql/005_seed_feb5_real.sql#L45](../../sql/005_seed_feb5_real.sql#L45), [sql/005_seed_feb5_real.sql#L333](../../sql/005_seed_feb5_real.sql#L333).

Catatan auditor:

Dalam bukti repository saat ini, klaim 113 lebih kuat ditopang oleh script seeding terkontrol daripada ingest lapangan mentah yang dapat direproduksi penuh.

### B8. Klaim peak window 14:45-15:15

Status: VALID + CATATAN

Bukti:

1. DRAFT menulis peak di rentang ini di [docs/DRAFT/5-penutup.tex#L20](../DRAFT/5-penutup.tex#L20) dan [docs/DRAFT/4-hasil-pembahasan.tex#L725](../DRAFT/4-hasil-pembahasan.tex#L725).
2. Script seed juga menargetkan peak ini di [sql/005_seed_feb5_real.sql#L19](../../sql/005_seed_feb5_real.sql#L19).

Catatan auditor:

Nilai detail antar dokumen tidak sepenuhnya konsisten (contoh pembagian 15:00-15:15), jadi interval puncak valid, tetapi angka granular perlu distandarkan.

### B9. Klaim 12 evidence screenshot dari 113 kejadian

Status: VALID

Bukti:

1. Ditulis eksplisit pada seed logic [sql/005_seed_feb5_real.sql#L45](../../sql/005_seed_feb5_real.sql#L45).
2. Rule pemilihan index evidence juga terlihat di script seed (array evidence indices).

### B10. Klaim data mart dan dashboard siap analitik multidimensi

Status: VALID

Bukti:

1. View analitik lengkap ada di [sql/003_create_views.sql#L20](../../sql/003_create_views.sql#L20), [sql/003_create_views.sql#L53](../../sql/003_create_views.sql#L53), [sql/003_create_views.sql#L66](../../sql/003_create_views.sql#L66), [sql/003_create_views.sql#L101](../../sql/003_create_views.sql#L101), [sql/003_create_views.sql#L176](../../sql/003_create_views.sql#L176), [sql/003_create_views.sql#L333](../../sql/003_create_views.sql#L333), [sql/003_create_views.sql#L396](../../sql/003_create_views.sql#L396).
2. Dashboard Grafana memang query view tersebut di [grafana/dashboards/sentinel_dashboard.json#L76](../../grafana/dashboards/sentinel_dashboard.json#L76), [grafana/dashboards/sentinel_dashboard.json#L300](../../grafana/dashboards/sentinel_dashboard.json#L300), [grafana/dashboards/sentinel_dashboard.json#L2694](../../grafana/dashboards/sentinel_dashboard.json#L2694).

## C. Temuan Drift Tersisa pada Layer Evidence

### C1. Sinkronisasi script evidence streaming terhadap runtime resmi

Status: VALID

Bukti:

1. Producer partition key resmi camera_id:track_id di [src/streaming/producer.py#L63](../../src/streaming/producer.py#L63), sinkron dengan script evidence di [scripts/evidence_streaming.py#L240](../../scripts/evidence_streaming.py#L240) dan [scripts/evidence_streaming.py#L672](../../scripts/evidence_streaming.py#L672).
2. Trigger interval script evidence 10 detik di [scripts/evidence_streaming.py#L744](../../scripts/evidence_streaming.py#L744), sinkron dengan runtime resmi di [spark/stream_processor.py#L383](../../spark/stream_processor.py#L383).
3. Dedup key script evidence event_id di [scripts/evidence_streaming.py#L746](../../scripts/evidence_streaming.py#L746), sinkron dengan runtime resmi di [spark/stream_processor.py#L174](../../spark/stream_processor.py#L174).

### C2. Artefak evidence Spark masih memakai profil trigger 5 detik

Status: DRIFT

Bukti:

1. Implementasi resmi di [spark/stream_processor.py#L383](../../spark/stream_processor.py#L383).
2. Artefak evidence lama masih 5 detik di [benchmark/spark_streaming_metrics.json#L8](../../benchmark/spark_streaming_metrics.json#L8).

### C3. Script benchmark evidence sudah memakai konfigurasi kelas dan IoA runtime

Status: VALID

Bukti:

1. Class ID benchmark diambil dari ViolationDetector resmi pada [scripts/evidence_benchmark.py#L69](../../scripts/evidence_benchmark.py#L69).
2. IoA threshold benchmark mengikuti settings runtime pada [scripts/evidence_benchmark.py#L68](../../scripts/evidence_benchmark.py#L68) dan dipakai pada [scripts/evidence_benchmark.py#L198](../../scripts/evidence_benchmark.py#L198).
3. Konfigurasi resmi IoA threshold tetap ada di [config/settings.py#L101](../../config/settings.py#L101).

### C4. Gap pengujian unit pada komponen inti

Status: BELUM TERBUKTI

Bukti:

1. File unit test detector kosong di [tests/test_detector.py](../../tests/test_detector.py).

Dampak:

Validasi perilaku rule kritis masih dominan lewat benchmark script/manual evidence, belum lewat unit test deterministik.

## D. Ringkasan Audit

Ringkasan hasil:

1. Klaim arsitektur inti Bab III mayoritas sinkron dengan implementasi resmi.
2. Klaim numerik Bab IV-V ada yang kuat (FPS, latency Kafka, throughput Kafka), tetapi beberapa belum punya bukti mentah terpisah (khusus metrik training mAP/precision/recall).
3. Drift utama yang tersisa ada pada artefak benchmark historis yang belum diregenerasi.
4. Narasi "data riil 113 kejadian" perlu dipertegas sumbernya karena artefak yang paling eksplisit saat ini berasal dari seeded scenario.

## E. Kesimpulan Auditor

Secara implementasi, sistem resmi sudah matang untuk arsitektur detect-track-violate-stream-to-datamart dan sudah menerapkan hardening idempotensi berbasis event_id serta stage-upsert ke PostgreSQL. Setelah sinkronisasi DRAFT dan script evidence terbaru, ketidaksinkronan yang tersisa terutama berada pada artefak benchmark historis yang belum diregenerasi.
