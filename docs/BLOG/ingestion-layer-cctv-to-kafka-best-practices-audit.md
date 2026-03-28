# Dari CCTV ke Kafka: Bedah End-to-End Ingestion Layer ITERA Smart Sentinel

*By Egistr*

## Posisi Artikel

Tulisan ini adalah **bonus deep dive** untuk seri ITERA Smart Sentinel.

Core series (Part 1-5):

1. [Part 1 - Project Background and Origin](phase-1-architecture-critique-problem-solution.md)
2. [Part 2 - YOLOv8 + ByteTrack](phase-2-yolov8-bytetrack-problem-solution.md)
3. [Part 3 - Streaming-First Kafka + Spark](phase-3-streaming-first-kafka-spark-problem-solution.md)
4. [Part 4 - Star Schema Data Mart](phase-4-star-schema-datamart-problem-solution.md)
5. [Part 5 - Enterprise Readiness](phase-5-enterprise-readiness-problem-solution.md)

Artikel ini fokus ke satu pertanyaan praktis yang paling sering muncul:

**"Bagaimana cara kerja ingestion layer dari kamera CCTV, diproses model AI, lalu dikirim ke Kafka secara andal?"**

---

## 1. Problem Statement: Ingestion Layer Bukan Sekadar "Baca Video"

Di sistem real-time, ingestion layer sering dianggap simpel: baca frame, inferensi, kirim pesan.

Padahal jika tujuannya data operasional yang bisa dipercaya, ingestion layer harus menyelesaikan beberapa risiko sekaligus:

1. Sumber video bisa putus (RTSP tidak stabil).
2. Prediksi model bisa flicker antar frame.
3. Identitas objek bisa patah saat occlusion.
4. Event bisa duplikat jika tidak ada dedup logic.
5. Kirim ke Kafka bisa gagal saat traffic naik atau broker lambat.

Jadi, ingestion layer di proyek ini didesain sebagai **quality gate real-time**, bukan hanya jalur transport data mentah.

---

## 2. Gambaran Besar Arsitektur Ingestion

Entry point ada di `src/pipeline/main.py` melalui class `SentinelPipeline`.

Urutan modulnya:

1. Video source (`cv2.VideoCapture`) dari file atau RTSP.
2. Detector (`src/detector/model.py`) berbasis YOLOv8.
3. Tracker (`src/detector/tracker.py`) berbasis ByteTrack.
4. Violation checker (`src/detector/violation.py`) berbasis aturan spasial + temporal.
5. Evidence capture (`src/pipeline/evidence.py`) untuk screenshot bukti.
6. Producer Kafka (`src/streaming/producer.py`) untuk publish event final.

Output ingestion layer bukan semua deteksi, tetapi **event pelanggaran yang sudah terkonfirmasi**.

---

## 3. End-to-End Workflow: Langkah demi Langkah

### Step A - Buka Sumber CCTV / Video

Pipeline memanggil `_open_video()` untuk membuka sumber dari argumen `--source` atau `settings.video_source`.

Perilaku penting:

1. Metadata video (resolusi, FPS, jumlah frame) dilog saat startup.
2. Jika `read()` gagal dan sumbernya RTSP, pipeline mencoba reconnect otomatis setelah jeda 2 detik.

Kenapa ini penting:

1. Sistem real-world tidak boleh mati hanya karena gangguan jaringan sesaat.

### Step B - Frame Stride untuk Kontrol Throughput

Sebelum inferensi, pipeline menerapkan `frame_stride`.

1. Jika stride > 1, frame di-skip dengan `cap.grab()` (lebih murah daripada decode penuh).
2. Effective FPS dihitung ulang dan dipakai untuk inisialisasi tracker.

Dampaknya:

1. Bisa menyesuaikan beban CPU di perangkat edge.
2. Menjaga stabilitas saat hardware terbatas.

### Step C - Deteksi Objek dengan YOLOv8

`HelmetDetector` menjalankan inferensi per frame dan mengembalikan `supervision.Detections`.

Kontrak kelas model:

1. `0 = DRIVER_HELMET`
2. `1 = DRIVER_NO_HELMET`
3. `2 = MOTORCYCLE`

Guardrail yang sudah ada:

1. Model warmup saat inisialisasi.
2. Fallback ke CPU jika warmup/device gagal.
3. Threshold confidence dan IoU diatur dari `config/settings.py`.

### Step D - Tracking Antar Frame dengan ByteTrack

Hasil deteksi masuk ke `ObjectTracker.update()`.

Tujuan tracking:

1. Menjaga identitas objek tetap konsisten antar frame.
2. Mengurangi noise keputusan frame-by-frame.
3. Memberi fondasi untuk aturan temporal (N-frame confirmation).

Konfigurasi tracker juga terpusat di settings (activation threshold, lost buffer, matching threshold, frame rate).

### Step E - Validasi Pelanggaran (Core Business Logic)

`ViolationDetector.check()` adalah jantung kualitas event.

Aturan yang diterapkan:

1. Hanya class `NO_HELMET` yang jadi kandidat pelanggaran.
2. Kandidat harus lolos minimum confidence khusus violation logic.
3. Kandidat harus beririsan (IoA) dengan objek motor agar bukan pejalan kaki.
4. Kandidat harus bertahan `confirm_frames` berturut-turut.
5. Satu `track_id` hanya boleh mengeluarkan satu event per sesi (dedup per-track).
6. Ada `patience_frames` agar streak tidak langsung reset saat deteksi hilang sesaat.

Ini mengubah output dari "deteksi mentah" menjadi **event kebijakan yang lebih defensible**.

### Step F - Enrichment Event + Evidence Capture

Saat violation terkonfirmasi:

1. Pipeline menghitung `processing_latency_ms` di level frame.
2. Pipeline menyimpan screenshot evidence via `EvidenceCapture.save()`.
3. URL bukti (`evidence_image_url`) ditempel ke event.

Dengan pola ini, setiap event bukan hanya angka, tetapi punya jejak visual untuk audit manual.

### Step G - Serialisasi Event ke Contract Kafka

Objek `ViolationEvent` dari `src/utils/schemas.py` diserialisasi dengan `to_kafka_dict()`.

Field utama yang dikirim:

1. `event_id` (UUID)
2. `track_id`
3. `timestamp` (ISO 8601 UTC)
4. `camera_id`
5. `violation_type`
6. `confidence`
7. `bbox_x1..bbox_y2`
8. `frame_number`
9. `processing_latency_ms`
10. `evidence_image_url`

Data contract ini membuat downstream consumer (Spark, debug consumer, analytics) punya struktur yang stabil.

### Step H - Publish ke Kafka dengan Reliability Guard

`ViolationProducer` memakai `confluent_kafka.Producer` dengan konfigurasi penting:

1. `enable.idempotence=true`
2. `acks=all`
3. `retries=1000000`
4. `compression.type=snappy`
5. key partisi: `camera_id:track_id`

Implikasi praktis:

1. Retry lebih aman terhadap duplikasi pada producer side.
2. Ordering per key lebih terjaga.
3. Throughput lebih baik dengan batching + compression.

Saat antrean penuh (`BufferError`), producer melakukan flush lalu retry sekali.

---

## 4. Sequence Ringkas yang Mudah Dipahami Pembaca

Kalau diringkas seperti sequence diagram tekstual:

1. CCTV mengirim frame.
2. Pipeline membaca frame.
3. YOLO mendeteksi rider/motor.
4. ByteTrack memberi `track_id` stabil.
5. Violation logic memvalidasi IoA + N-frame + dedup.
6. Event diperkaya latency + URL evidence.
7. Event diserialisasi ke JSON contract.
8. Kafka producer publish ke topik `video.violations`.

Hasil akhirnya adalah aliran event pelanggaran yang sudah melewati filter kualitas utama.

---

## 5. Audit Best Practices untuk Ingestion Layer

### Apa yang Sudah Kuat

| Area | Status | Catatan |
|---|---|---|
| Separation of concerns | Baik | Detector, tracker, violation logic, producer dipisah modul |
| Konfigurasi terpusat | Baik | Semua threshold/endpoint lewat `Settings` (`.env`) |
| Temporal + spatial validation | Baik | IoA + N-frame + patience menurunkan false positive |
| Event schema eksplisit | Baik | `ViolationEvent` + `to_kafka_dict()` menjaga kontrak data |
| Producer reliability baseline | Baik | Idempotence + `acks=all` + retry + compression |
| Graceful RTSP handling | Baik | Ada reconnect logic saat stream terputus |
| Evidence traceability | Baik | Event membawa URL screenshot sebagai bukti |

### Gap yang Perlu Ditingkatkan

| Area | Risiko | Rekomendasi |
|---|---|---|
| Pipeline sink coupling | Producer lambat bisa menahan loop frame | Tambah in-memory queue/worker async antara inferensi dan publish |
| Crash safety sebelum flush | Event in-flight bisa hilang jika proses crash mendadak | Tambah local outbox/durable buffer untuk mode kritis |
| Observability producer | Sulit ukur drop/retry trend secara kuantitatif | Ekspor metrik delivery success/failure, queue depth, retry rate |
| Security Kafka | Belum terlihat konfigurasi TLS/SASL di default | Siapkan profile staging/prod dengan auth dan encryption |
| Schema governance | Evolusi schema raw JSON berisiko breaking consumer | Pertimbangkan Schema Registry (Avro/Protobuf/JSON Schema) |
| Timestamp semantics | Masih berbasis waktu proses event, bukan source timestamp kamera | Tambah event-time dari metadata CCTV jika tersedia |

Kesimpulan audit:

**Untuk fase riset dan pilot operasional, ingestion layer ini sudah mengikuti banyak praktik yang benar. Untuk enterprise scale, fokus berikutnya adalah decoupling internal, observability, security, dan governance schema.**

---

## 6. Checklist Hardening yang Bisa Dieksekusi Bertahap

1. Tambahkan queue asinkron `pipeline -> kafka publisher` agar inferensi tidak blocking.
2. Tambahkan metrik teknis ingestion ke dashboard ops (publish latency, failure count, retry count).
3. Terapkan profile environment dev/staging/prod untuk setting Kafka security.
4. Definisikan kontrak schema versioning agar perubahan field tidak merusak consumer.
5. Uji skenario gangguan: broker down, network jitter, burst event rate, restart mendadak.

Dengan checklist ini, ingestion layer akan naik kelas dari "berjalan baik" ke "tahan operasi jangka panjang".

---

## 7. Penutup

Ingestion layer adalah tempat paling krusial dalam pipeline visi komputer real-time.

Kalau layer ini lemah, semua tahap downstream ikut rapuh. Kalau layer ini kuat, dashboard dan analitik punya fondasi data yang bisa dipercaya.

Di ITERA Smart Sentinel, jalur CCTV -> AI -> Kafka sudah dibangun dengan struktur yang sehat: modular, terukur, dan cukup robust untuk pilot. Langkah berikutnya adalah hardening operasional agar siap untuk skala institusi.

---

## Sources

1. Internal implementation: `src/pipeline/main.py`
2. Internal detector module: `src/detector/model.py`
3. Internal tracker module: `src/detector/tracker.py`
4. Internal violation logic: `src/detector/violation.py`
5. Internal producer module: `src/streaming/producer.py`
6. Internal event schemas: `src/utils/schemas.py`
7. Internal settings contract: `config/settings.py`
8. Apache Kafka Documentation. https://kafka.apache.org/documentation/
9. Confluent Python Client Docs. https://docs.confluent.io/platform/current/clients/confluent-kafka-python/html/index.html
