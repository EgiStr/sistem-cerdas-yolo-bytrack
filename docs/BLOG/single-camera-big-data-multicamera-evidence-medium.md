# Satu Kamera, Tapi Disebut Ekosistem Big Data? Ini Jawaban Jujurnya

*By Egistr*

Ada pertanyaan yang sangat valid dari pembaca:

**"Kalau sumber videonya baru 1 kamera, apakah ini pantas disebut big data?"**

Jawaban singkat saya:

**Untuk skala data saat ini: belum big data dalam arti volume masif produksi.**

**Untuk arsitektur dan kesiapan operasional: ini sudah didesain sebagai ekosistem big data streaming yang siap diskalakan ke multi-camera.**

Dan justru di situlah poin pentingnya: skripsi ini bukan klaim "sudah ratusan kamera", tetapi klaim "arsitektur end-to-end sudah benar untuk tumbuh ke ratusan kamera."

---

## Kenapa 1 Kamera Tetap Relevan Secara Ilmiah

Di [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex), tujuan penelitian jelas:

1. Membangun deteksi pelanggaran helm berbasis YOLOv8.
2. Mengintegrasikan YOLOv8 + ByteTrack ke event stream real-time.
3. Menyimpan event ke data mart untuk analitik historis.

Ini berarti kontribusi utamanya adalah **validasi arsitektur data pipeline**, bukan sekadar memperbesar jumlah kamera.

Satu kamera dipakai sebagai **kontrol eksperimen** agar:

1. Validitas metode bisa diuji bersih (tanpa noise operasional multi-source).
2. Bottleneck bisa diisolasi per layer (deteksi, Kafka, Spark, sink database).
3. Evidence performa awal bisa direproduksi konsisten.

Secara metodologis, ini normal untuk fase prototype sistem.

---

## Hubungan Langsung Dengan Batasan Penelitian

Di [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex), ada batasan eksplisit:

1. Data diambil pada periode waktu tertentu.
2. Fokus pada pelanggaran helm.
3. Fokus pada desain dan evaluasi end-to-end event-driven.
4. Tidak melakukan studi komparatif arsitektur streaming vs non-streaming.
5. Evaluasi dibatasi oleh kapasitas komputasi perangkat keras pada satu mesin pengujian, sehingga multi-kamera skala besar diposisikan sebagai skenario simulasi bertahap, bukan operasi produksi penuh.

Artinya, "belum banyak kamera" itu **bukan kelemahan tersembunyi**, tapi memang **scope yang dinyatakan sejak awal**.

Yang fair adalah menilai:

1. Apakah pipeline event-driven bekerja benar dari edge sampai data mart?
2. Apakah idempotency, dedup, dan observability siap saat kamera ditambah?
3. Apakah ada rencana scale-up yang terukur?

Jawabannya: ya, dan basisnya sudah ada di implementasi sekarang.

---

## Kenapa Benchmark Dipakai 3001 Frame, Bukan Semua Frame?

Ini pertanyaan yang sering muncul saat sidang: "kalau mau akurat, kenapa tidak diproses semua frame saja?"

Jawaban teknisnya: **karena tujuan benchmark utama adalah perbandingan yang adil, berulang, dan bisa direproduksi**, bukan satu kali run paling panjang.

### 1) Fixed window membuat perbandingan apple-to-apple

Dengan budget frame yang sama (sekitar 3000 frame), kita bisa membandingkan konfigurasi secara fair:

1. Model/threshold A vs B.
2. Perubahan `confirm_frames` dan parameter tracking.
3. Dampak optimasi kode pada FPS dan latency.

Kalau panjang video/run berbeda-beda, hasilnya sering bias karena kondisi scene juga berubah.

### 2) Benchmark ilmiah butuh pengulangan, bukan run tunggal super panjang

Dalam praktik, 3 run @3000 frame biasanya lebih informatif daripada 1 run all-frames, karena:

1. Kita bisa lihat konsistensi (median, p95, deviasi).
2. Outlier lebih mudah terdeteksi.
3. Waktu eksperimen tetap masuk akal untuk iterasi.

Ini penting untuk fase penelitian yang menuntut banyak siklus uji-analisis-perbaikan.

### 3) Kenapa angkanya bisa 3001 di sebagian artefak?

Di artefak [benchmark/evidence_results.json](benchmark/evidence_results.json), tercatat `total_frames_processed: 3001`.
Sumbernya adalah logika loop pada [scripts/evidence_benchmark.py](scripts/evidence_benchmark.py#L86) yang membuat satu frame ekstra ikut terhitung.

Jadi, secara desain eksperimen ini adalah **window sekitar 3000 frame**; angka 3001 adalah efek teknis perhitungan loop, bukan perubahan filosofi benchmark.

### 4) "Tidak semua frame" bukan berarti "tidak pernah all-frames"

Mode all-frames tetap tersedia dan memang perlu untuk final check.
Di script benchmark utama, opsi ini sudah eksplisit (`--frames 0`):

1. [tests/benchmark_pipeline.py](tests/benchmark_pipeline.py#L14)
2. [tests/resource_benchmark.py](tests/resource_benchmark.py#L9)

Praktik yang defensible adalah dua lapis:

1. **Benchmark komparatif rutin**: fixed window (sekitar 3000 frame) untuk evaluasi parameter dan regresi performa.
2. **Validasi akhir/soak**: all-frames untuk memastikan tidak ada degradasi saat durasi panjang.

Dengan pendekatan ini, hasil tetap ketat secara metodologis sekaligus realistis secara waktu dan resource.

---

## Kapan Baru Layak Disebut Big Data Penuh?

Secara praktik, label "big data" biasanya kuat saat kombinasi ini muncul:

1. **Volume** tinggi (banyak kamera, resolusi tinggi, 24/7, retensi panjang).
2. **Velocity** tinggi (event stream kontinu, burst traffic).
3. **Variety** tinggi (video, metadata, log operasional, dimensi analitik).
4. **Veracity/Value** terjaga (dedup benar, KPI konsisten, keputusan bisa ditindaklanjuti).

Saat ini, proyek ini sudah kuat pada **Velocity + Variety + Value path**, dan sedang bergerak ke **Volume** melalui scale-up multi-camera.

Jadi klaim yang paling jujur adalah:

**"Arsitektur big data-ready, dengan volume produksi yang masih tahap awal."**

---

## Evidence Plan: Simulasi Multi-Camera yang Bisa Dibuktikan

Ini bagian terpenting agar diskusi tidak berhenti di opini.

### A. Prinsip Simulasi

Gunakan pendekatan **logical multi-camera**:

1. Jalankan banyak proses pipeline paralel.
2. Set tiap proses dengan `CAMERA_ID` berbeda.
3. Sumber video boleh sama untuk stress-test ingestion, atau berbeda untuk realism.

Panduan dasarnya sudah ada di [docs/multi-camera-scaleup-guide.md](docs/multi-camera-scaleup-guide.md).

### B. Skenario Uji Bertahap

1. **Baseline**: 1 kamera (kondisi referensi).
2. **Small scale**: 4 kamera paralel.
3. **Medium scale**: 8-16 kamera paralel.
4. **Burst stress**: gelombang event untuk uji lag dan sink pressure.

### C. Metrik Evidence yang Wajib Keluar

1. Per-camera ingest FPS.
2. Kafka producer delivery success (%), lag consumer, dan message loss.
3. Spark micro-batch duration, inputRows, processedRows/s.
4. End-to-end latency (event dibuat sampai masuk fact table).
5. Integritas sink:
   1. Duplikasi `event_id` = 0.
   2. Stage table tetap terdrain.
6. Resource envelope:
   1. CPU/memory pipeline.
   2. CPU/memory Kafka/Spark.

### D. Artefak yang Sudah Tersedia di Repo

Untuk mulai evidence multi-camera, fondasi benchmark sudah siap:

1. [docs/BLOG/architecture-benchmark-testing-playbook.md](docs/BLOG/architecture-benchmark-testing-playbook.md)
2. [tests/system_resource_benchmark.py](tests/system_resource_benchmark.py)
3. [scripts/evidence_streaming.py](scripts/evidence_streaming.py)
4. [spark/spark_metrics_collector.py](spark/spark_metrics_collector.py)
5. [scripts/_send_waves.py](scripts/_send_waves.py)

Jadi ini bukan rencana kosong. Tooling-nya sudah ada; yang perlu ditambah adalah campaign run multi-camera terstruktur.

---

## Contoh Narasi Evidence yang Kuat untuk Bab Pembahasan

Kalimat yang lebih kuat daripada "sistem ini scalable" adalah seperti ini:

1. "Pada simulasi 8 kamera paralel, producer delivery success tetap 100% tanpa message loss." 
2. "P95 end-to-end latency tetap di bawah ambang operasional yang ditetapkan selama 30 menit burn-in test." 
3. "Tidak ditemukan duplikasi `event_id` pada `fact_violations` setelah replay dan restart Spark." 
4. "Kenaikan kamera 1 -> 8 meningkatkan throughput secara sub-linear dan bottleneck dominan bergeser ke inferensi edge, bukan ke Kafka broker." 

Dengan pola ini, klaim skalabilitas jadi evidence-driven, bukan normatif.

---

## Menjembatani Ke Tujuan Penelitian (Bukan Keluar Jalur)

Simulasi multi-camera tidak mengubah tujuan utama skripsi, justru memperkuatnya:

1. Tujuan 1 (deteksi): diuji stabilitas inferensi saat concurrency naik.
2. Tujuan 2 (streaming): diuji ketahanan event stream saat banyak source.
3. Tujuan 3 (data mart): diuji konsistensi analitik saat ingest bursty.

Dengan kata lain, multi-camera simulation adalah **evidence extension**, bukan ganti topik.

---

## Bottom Line

Kalau pertanyaannya:

**"Satu kamera bisa langsung dibilang big data production?"**

Jawabannya: **belum**.

Kalau pertanyaannya:

**"Apakah arsitekturnya valid sebagai fondasi ekosistem big data dan siap dibuktikan lewat simulasi multi-camera?"**

Jawabannya: **ya, dan jalur evidencenya sudah jelas, terukur, dan bisa dieksekusi dari repo saat ini.**

Itu posisi yang jujur, ilmiah, dan bisa dipertahankan saat sidang.

---

## Suggested Next Step (Praktis)

Jika Anda mau, saya bisa lanjutkan langsung dengan artikel lanjutan berjudul:

**"Dari 1 ke 16 Kamera: Hasil Simulasi Multi-Camera ITERA Smart Sentinel"**

formatnya tinggal evidence table + grafik + interpretasi risiko operasional.