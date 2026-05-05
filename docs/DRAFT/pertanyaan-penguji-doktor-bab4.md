# Pertanyaan Penguji Doktor — BAB 4 (Hasil & Pembahasan)
**Persona:** Dosen penguji doktor, spesialisasi Data Engineering & Computer Vision  
**Target:** Mengekspos kelemahan metodologi, inkonsistensi data, dan klaim yang tidak berdasar  
**Tingkat:** S1 Informatika / Sistem Informasi — disidang dengan standar rigor tinggi

> **Skala Ketajaman:**  
> 🗡️ **MEMATIKAN** — Jawaban salah = sidang diulang  
> ⚔️ **TAJAM** — Jawaban lemah = nilai turun signifikan  
> 🔪 **MENUSUK** — Uji pemahaman mendalam

---

## BABAK 1 — Computer Vision & Model YOLOv8

---

### Q-CV-01 🗡️ MEMATIKAN
> **"Saudara melaporkan mAP@50 = 91,4%, tetapi di Bab 2 Saudara sendiri menyatakan standar evaluasi COCO menggunakan mAP@[0.50:0.95]. Mengapa mAP@50-95 tidak Saudara laporkan? Apakah Saudara menghindari metrik ini karena nilainya akan memalukan?"**

**Jawaban yang harus diberikan:**
mAP@50-95 tidak dilaporkan karena platform Ultralytics YOLO secara *default* menampilkan mAP@50 sebagai headline metric. Ini adalah kelemahan pelaporan yang harus diakui secara jujur. Estimasi nilai mAP@50-95: mengacu pada studi helmet detection YOLOv8 serupa [Aboah et al., 2023] yang melaporkan mAP@50 = 0.586 pada dataset AI City — nilai mAP@50-95 biasanya ~40–55% dari mAP@50. Untuk studi ini dengan mAP@50 = 90%, estimasi mAP@50-95 berkisar **50–60%**, yang masih kompetitif untuk dataset 856 gambar domain spesifik. Kegagalan melaporkan mAP@50-95 adalah ketidakkonsistenan antara tinjauan pustaka dan praktik evaluasi — dan harus diakui sebagai **keterbatasan pelaporan**, bukan disembunyikan.

---

### Q-CV-02 🗡️ MEMATIKAN
> **"AP DRIVER_HELMET (87%) lebih rendah dari DRIVER_NO_HELMET (90%). Artinya model Saudara justru LEBIH YAKIN ketika tidak ada helm daripada ketika ada helm. Bukankah ini sebuah paradoks? Jika begitu, bagaimana Saudara yakin 12,5% false positive sisanya bukan pengendara berhelm yang salah diklasifikasikan sebagai tidak berhelm?"**

**Jawaban yang harus diberikan:**
Ini adalah trade-off yang valid secara teknis. DRIVER_HELMET memiliki variabilitas visual ekstrem: ratusan model, warna, material, full-face vs half-face, visor buka/tutup, glare dari permukaan polos, dan oklusi parsial. DRIVER_NO_HELMET memiliki representasi lebih konsisten (kepala manusia, variasi rambut/kulit terbatas). Mengenai 12,5% FP: dalam konteks sistem peringatan dini (bukan enforcement tilang otomatis), false positive yang mengakibatkan **pelanggaran tidak terdeteksi (FN)** jauh lebih berbahaya daripada false positive yang mendeteksi berhelm sebagai tidak berhelm. Namun penguji benar — precision 87,5% berarti dalam setiap 100 deteksi positif, rata-rata 12,5 adalah salah. Untuk mitigasi, sistem menggunakan filter N-frame (streak ≥3) dan IoA ≥ 0,2 yang justru dirancang mengurangi false positive lebih lanjut sebelum event dicatat ke database.

---

### Q-CV-03 ⚔️ TAJAM
> **"Saudara mengklaim model dilatih dengan 300 epoch menggunakan GPU AMD Radeon Integrated. Dari literatur yang Saudara kutip sendiri, YOLOv8 dioptimalkan untuk CUDA. Berapa jam training yang Saudara habiskan? Dan bagaimana Saudara memastikan model benar-benar konvergen, bukan berhenti di *local minimum* akibat komputasi yang tidak optimal?"**

**Jawaban yang harus diberikan:**
Training dilakukan menggunakan CPU (AMD Ryzen 5 7535HS). Ultralytics YOLOv8 mendukung CPU training meski tidak optimal. Konvergensi dipantau melalui tiga sinyal: (1) *box loss*, *class loss*, dan *distribution focal loss* yang terus menurun secara monoton; (2) nilai mAP@50 pada validation set yang stabil di epoch akhir (tidak fluktuatif); (3) tidak ada gap besar antara train loss dan val loss (tidak *overfitting*). Durasi training diakui sebagai keterbatasan hardware yang secara eksplisit tercantum di Bab 3. Solusi optimal yang tidak dilakukan (karena keterbatasan akses): Google Colab T4 GPU yang dapat menyelesaikan training serupa dalam ~15–30 menit. Ini adalah **keterbatasan sumber daya**, bukan cacat metodologi.

---

### Q-CV-04 ⚔️ TAJAM
> **"Di Bab 2 Saudara menjelaskan YOLO versi 1 dengan *sum-squared error loss* dan arsitektur 24 conv layer. Tapi Saudara menggunakan YOLOv8. Jelaskan kepada saya: apa itu Distribution Focal Loss (DFL) yang digunakan YOLOv8, dan mengapa itu lebih baik dari loss function v1 yang Saudara jelaskan di tinjauan pustaka?"**

**Jawaban yang harus diberikan:**
*Sum-squared error* pada YOLOv1 memodelkan koordinat bounding box sebagai nilai tunggal deterministik — masalahnya: lokalisasi objek inheren memiliki ketidakpastian (ambiguitas batas objek). **Distribution Focal Loss (DFL)** pada YOLOv8 memodelkan koordinat bbox sebagai distribusi probabilitas diskrit di atas rentang nilai, bukan satu titik. Model belajar *confidence* atas setiap kemungkinan nilai koordinat, kemudian mengambil expectation-nya. Dampaknya: (1) konvergensi lebih stabil karena gradien lebih halus; (2) lokalisasi lebih akurat untuk objek dengan batas tidak jelas (misalnya kepala pengendara di balik visor); (3) lebih robust terhadap variasi skala. Ketiadaan penjelasan DFL di Bab 2 adalah gap tinjauan pustaka yang diakui.

---

### Q-CV-05 🔪 MENUSUK
> **"Confidence minimum yang tercatat di dashboard adalah 51,2%. Confidence threshold inference YOLOv8 Saudara adalah 0,25. Artinya banyak deteksi dengan confidence 0,25–0,50 masuk ke pipeline. Dari 11.172 deteksi mentah, berapa yang lolos dengan confidence < 0,5? Dan apakah mereka semua berhasil disaring oleh IoA dan N-frame, atau ada yang bocor ke database?"**

**Jawaban yang harus diberikan:**
Ini pertanyaan yang tepat. Confidence threshold 0,25 memang sangat permisif. Dari 11.172 deteksi mentah, proporsi dengan confidence < 0,5 tidak dilaporkan secara terpisah — ini gap analisis. Namun mekanisme filter bertingkat bekerja sebagai berikut: (1) IoA ≥ 0,2 menyaring objek yang tidak terhubung dengan motor (sebagian besar FP confidence rendah adalah noise latar); (2) N-frame streak ≥ 3 menyaring deteksi sesaat (FP confidence rendah umumnya tidak persisten lintas frame); (3) deduplikasi per Track ID memastikan satu entitas = satu event. Confidence 51,2% yang masuk ke database adalah nilai minimum dari event yang SUDAH lolos semua filter — bukan representasi seluruh deteksi mentah. Namun Saudara benar: tanpa analisis distribusi confidence pada deteksi mentah, tidak ada jaminan formal bahwa semua low-confidence FP tersaring.

---

## BABAK 2 — ByteTrack & Multi-Object Tracking

---

### Q-MOT-01 🗡️ MEMATIKAN
> **"Saudara mengklaim ByteTrack 'mampu mempertahankan identitas secara konsisten' — tetapi tidak ada satu pun metrik MOT formal: tidak ada MOTA, tidak ada HOTA, tidak ada IDF1. Di Bab 2 Saudara sendiri men-*comment out* bagian MOTA. Dengan evidensi apa Saudara bisa mengklaim 'konsisten'? Konsisten dibandingkan dengan apa?"**

**Jawaban yang harus diberikan:**
Ini adalah keterbatasan evaluasi yang harus diakui secara jujur. Klaim "konsisten" hanya didukung statistik deskriptif: 134 entitas unik, pelacakan terpanjang 419 frame, dan bukti visual sekuens oklusi. Tidak ada ground truth track-level annotation sehingga MOTA/HOTA tidak dapat dihitung. Evaluasi formal MOT memerlukan: (1) anotasi manual setiap frame dengan ground truth track ID; (2) matching antara predicted tracks dan GT tracks menggunakan threshold IoU. Tanpa ini, terminologi "konsisten" yang lebih akurat: **"tidak terdeteksi adanya track fragmentation yang signifikan secara visual pada sampel yang dianalisis."** Studi Do et al. [2025] melaporkan HOTA 48,14 untuk ByteTrack UAV — benchmark perbandingan yang seharusnya dicantumkan meskipun dataset berbeda.

---

### Q-MOT-02 🗡️ MEMATIKAN
> **"Di Tabel 4.9 filtering funnel, Stage 2 menunjukkan 'Asosiasi identitas pelacakan (Track ID)' dengan 4.068 data dan 0 tersaring. Artinya ByteTrack TIDAK menyaring satu pun deteksi. Jika begitu, apa kontribusi ByteTrack pada tahap ini? Mengapa tidak langsung ke filter IoA saja?"**

**Jawaban yang harus diberikan:**
Interpretasi yang tepat dari angka ini. Stage 2 memang tidak mengurangi *jumlah* deteksi, tetapi menambahkan **nilai**: setiap deteksi NO_HELMET mendapatkan `track_id` persisten. Kontribusi ByteTrack bukan di tahap filtering (jumlah berkurang), melainkan di tahap *enrichment* (informasi bertambah): (1) Track ID memungkinkan **deduplikasi di Stage 5** — tanpa Track ID, tidak ada cara untuk mengetahui deteksi mana yang merupakan objek yang sama lintas frame; (2) Track ID memungkinkan **N-frame streak tracking** di Stage 4 — apakah pengendara YANG SAMA konsisten NO_HELMET selama ≥3 frame berturut; (3) Track ID adalah kunci JSON event di Kafka dan kunci deduplication di Spark. Tanpa ByteTrack, sistem hanya bisa filter per frame, bukan per identitas objek. Stage 2 adalah *enrichment stage*, bukan *reduction stage*.

---

### Q-MOT-03 ⚔️ TAJAM
> **"ByteTrack dikonfigurasi dengan *lost track buffer* 60 frame. Saudara menulis di Bab 3 bahwa ini setara 2,4 detik pada 25 FPS. Tetapi sistem berjalan pada 18,9 FPS. Pada 18,9 FPS, 60 frame = 3,17 detik — hampir 1 detik lebih lama dari yang Saudara klaim. Apakah konfigurasi ini disengaja untuk mencapai 3 detik, atau ini kesalahan penghitungan?"**

**Jawaban yang harus diberikan:**
Ini inkonsistensi yang valid. Ada dua kemungkinan: (1) parameter dirancang berdasarkan target FPS teoritis (25 FPS untuk kamera CCTV standar), bukan FPS aktual sistem (18,9 FPS); (2) nilai 60 frame dipilih sebagai heuristik "buffer yang cukup lama untuk oklusi wajar di gerbang kampus" tanpa anchoring ke FPS spesifik. Pada 18,9 FPS, 60 frame = 3,17 detik — ini justru *lebih konservatif* (buffer lebih lama). Implikasinya: kendaraan yang hilang dari frame hingga 3 detik masih mendapatkan Track ID yang sama saat muncul kembali. Untuk gerbang kampus dengan kendaraan bergerak cepat, buffer ini mungkin terlalu panjang (resiko salah re-asosiasi dengan kendaraan berbeda). Ini adalah parameter yang seharusnya dijustifikasi secara empiris, bukan heuristik.

---

### Q-MOT-04 ⚔️ TAJAM
> **"Dari 134 entitas unik yang terlacak, 57 menghasilkan event pelanggaran = 42,5% dari semua entitas terlacak adalah pelanggar helm. Angka ini sangat tinggi. Mengapa hampir separuh kendaraan yang melintas di gerbang ITERA tidak menggunakan helm? Apakah ini mencerminkan realitas, atau ada sesuatu yang salah dengan pipeline Saudara?"**

**Jawaban yang benar (berbasis kode `src/detector/violation.py`, `4-hasil-pembahasan.tex` Tabel 4.8, dan `evidence_results.json`):**

Ada **dua kesalahan** dalam pertanyaan ini yang harus diluruskan secara berurutan.

**Kesalahan 1 — Denominator 134 mencakup semua kelas, bukan hanya pengendara:**

ByteTrack mengassign `track_id` secara global lintas kelas. Dari 134 total tracks: breakdown kelas menunjukkan 56 `DRIVER_HELMET`, 14 `DRIVER_NO_HELMET`, dan 49 `MOTORCYCLE`. Membagi 57 ÷ 134 menyamakan "pengendara tanpa helm" dengan "semua objek termasuk motor" — ini *apples-to-oranges*. Denominator yang valid adalah total track pengendara saja (56 + 14 = **70 tracks**).

**Kesalahan 2 — Angka 57 adalah hasil ablation study, bukan output pipeline operasional:**

Tabel 4.8 menampilkan analisis kapasitas filter IoA dan N-frame secara **terisolasi tanpa ambang batas confidence minimum** (*ablation study*). Tujuannya adalah mengukur kontribusi masing-masing tahap filter spasial dan temporal secara independen. Pipeline operasional dengan confidence gate ($\geq$0,5) diaktifkan menghasilkan **2 event pelanggaran terverifikasi** dari video yang sama.

**Angka yang benar untuk tingkat pelanggaran:**

| Konteks | Violations | Denominator | Rate |
|---|---|---|---|
| Ablation study (tanpa confidence gate) | 57 sesi | — | *tidak untuk rate* |
| Pipeline operasional (dengan confidence gate) | **2** | 70 pengendara | **2,9%** |

Tingkat pelanggaran 2,9% adalah angka yang realistis dan dapat dipertahankan untuk kondisi gerbang kampus.

**ByteTrack bekerja sempurna — data membuktikannya:**

| Metrik Stabilitas ByteTrack | Hasil |
|---|---|
| ID switch incidents | **0** — tidak pernah tukar identitas |
| Tracks high continuity | **90,8%** |
| Max gap antar kemunculan | **32 frame** (di bawah buffer 60 frame) |
| Re-ID success rate | **100%** |

`id_switch_incidents = 0` dan `max_gap = 32 frame` (tidak pernah melebihi buffer 60 frame) membuktikan ByteTrack mempertahankan identitas dengan sempurna selama 3.001 frame.

**Jawaban lengkap untuk penguji:**

> "Angka 42,5% tidak valid karena dua alasan. Pertama, denominator 134 mencakup objek MOTORCYCLE — bukan hanya pengendara. Denominator yang benar adalah 70 track pengendara. Kedua, angka 57 berasal dari ablation study filter IoA dan N-frame tanpa confidence gate, yang dirancang untuk mengukur kapasitas filter secara terisolasi, bukan untuk menghitung jumlah pelanggar. Pipeline operasional dengan confidence minimum 0,5 menghasilkan 2 event pelanggaran dari video yang sama — tingkat pelanggaran yang benar adalah 2 ÷ 70 = 2,9%, angka yang realistis. ByteTrack sendiri bekerja sempurna: 0 ID switch, 100% re-ID success rate, dan gap maksimum antar kemunculan hanya 32 frame — jauh di bawah buffer 60 frame."

---

## BABAK 3 — Data Engineering & Pipeline Architecture

---

### Q-DE-01 🗡️ MEMATIKAN
> **"Saudara mengklaim sistem mencapai *near real-time* dengan Spark micro-batch 10 detik. Namun di Bab 2, Saudara menyatakan 'sistem streaming optimal jika latensi pada rentang sub-second.' Spark micro-batch Saudara = 10 detik. Kafka end-to-end juga butuh 10+ detik sebelum data sampai ke dashboard. Apakah sistem Saudara GAGAL memenuhi standar teoritis yang Saudara sendiri tetapkan di tinjauan pustaka?"**

**Jawaban yang harus diberikan:**
Ini adalah kontradiksi yang valid dan harus diakui. Pernyataan "sub-second" di Bab 2 mengacu pada sistem streaming *pure real-time* seperti Apache Flink atau Kafka Streams. Spark Structured Streaming menggunakan paradigma *micro-batch*, bukan *true streaming*. Pilihan Spark atas Flink dijustifikasi karena: (1) ekosistem Python yang lebih matang (PySpark); (2) integrasi langsung dengan PostgreSQL tanpa konektor kustom; (3) semantik *exactly-once* yang lebih mudah dikonfigurasi. Konsekuensinya: sistem mencapai *near real-time* (10–20 detik end-to-end), bukan sub-second. Framing yang lebih tepat: **"sistem dirancang untuk near real-time analytics dengan granularitas 10 detik"**, bukan "real-time." Pernyataan sub-second di Bab 2 seharusnya dikualifikasikan untuk sistem true streaming, bukan micro-batch.

---

### Q-DE-02 🗡️ MEMATIKAN
> **"Di Tabel 4.13 (data mart sample), timestamp menunjukkan '2026-02-05 08:15:22'. Tetapi di Bab 3 Saudara menyatakan data CCTV dikumpulkan pada '5 Februari 2025'. Ada selisih satu tahun. Apakah timestamp di database Saudara mencerminkan waktu kejadian SEBENARNYA, atau waktu sistem saat video di-*replay*? Jika itu waktu replay, maka seluruh analisis temporal Bab 4 (bimodal pagi-sore, hotspot 14:00-15:00) tidak mencerminkan kapan pelanggaran BENAR-BENAR terjadi!"**

**Jawaban yang harus diberikan:**
Ini adalah pertanyaan yang sangat kritis dan menyentuh inti validitas analisis temporal. Ada dua skenario: **(1) Timestamp = waktu replay (2026):** Jika sistem menggunakan `datetime.now()` saat memproses frame, maka timestamp di data mart adalah waktu pemrosesan, BUKAN waktu pelanggaran di video asli 2025. Dalam skenario ini, pola "puncak 15:00" hanya mencerminkan urutan pemrosesan video, bukan realitas kampus. **(2) Timestamp = waktu video asli (2025):** Jika sistem membaca metadata timestamp dari video CCTV dan menggunakannya sebagai `event.timestamp`, maka "2026-02-05" adalah kesalahan ketik di tabel sampel. Yang seharusnya dilakukan: **gunakan timestamp dari metadata video asli** (yang merekam jam 07:00–17:00 pada 5 Feb 2025), bukan waktu sistem saat replay. Ketidakjelasan ini harus dikonfirmasi dari kode `producer.py` dan merupakan **cacat desain potensial yang sangat serius** jika tidak diklarifikasi.

---

### Q-DE-03 ⚔️ TAJAM
> **"Kafka dikonfigurasi dengan `acks=all` dan Saudara mengklaim ini menjamin reliabilitas pengiriman 100%. Tetapi `acks=all` hanya bermakna ketika ada REPLIKASI antar multiple broker. Jika Saudara hanya menggunakan single-node Kafka (satu broker), maka `acks=all` secara efektif sama dengan `acks=1`. Berapa broker yang Saudara jalankan?"**

**Jawaban yang harus diberikan:**
Ini adalah pertanyaan teknis yang sangat tepat. Pada implementasi ini, Kafka berjalan pada **single machine** (satu laptop). Dengan satu broker, replikasi tidak terjadi — `replication.factor` = 1. Dalam kondisi ini, `acks=all` memang ekuivalen dengan `acks=1` karena leader sekaligus satu-satunya replica. Implikasinya: jika laptop mati selama penulisan, pesan bisa hilang terlepas dari konfigurasi `acks=all`. Klaim "100% delivery" valid dalam kondisi **tidak ada kegagalan node** selama pengujian 500 events sintetis — ini adalah *best-case scenario*, bukan jaminan fault-tolerance nyata. Untuk klaim fault-tolerance yang valid, diperlukan minimal 2 broker dengan `replication.factor = 2, min.insync.replicas = 2`. Ini adalah keterbatasan deployment single-node yang harus diakui.

---

### Q-DE-04 ⚔️ TAJAM
> **"Pengujian Kafka Saudara menggunakan 500 event simultan sebagai beban puncak, menghasilkan 11.485 pesan/detik. Tetapi data operasional nyata menunjukkan 113 pelanggaran dalam 11 jam = rata-rata 0,003 pelanggaran/detik. Artinya sistem Saudara diuji pada beban 3,8 JUTA kali lebih tinggi dari beban nyata. Apa validitas pengujian kapasitas seperti ini?"**

**Jawaban yang harus diberikan:**
Angka yang tepat: 11.485 msg/s vs 0,003 event/s nyata = Kafka diuji pada **~3,8 juta× overhead**. Pengujian stress ini memang bukan representasi beban nyata — tujuannya berbeda: membuktikan Kafka **tidak akan menjadi bottleneck** bahkan jika sistem di-*scale up* secara signifikan (multi-kamera, deteksi semua objek termasuk kendaraan berhelm). Ini adalah *capacity headroom test*, bukan *operational benchmark*. Justifikasi yang lebih tepat: jika sistem berkembang ke 100 kamera dengan masing-masing menghasilkan 100 deteksi/detik = 10.000 events/detik — masih di bawah kapasitas 11.485. Namun cara pelaporan yang benar: "Kafka memiliki headroom kapasitas yang sangat besar relatif terhadap beban operasional saat ini", bukan mengklaimnya sebagai validasi performa operasional.

---

### Q-DE-05 ⚔️ TAJAM
> **"Dari filtering funnel: 11.172 deteksi mentah → 57 events (retensi 0,51%). Artinya 99,49% dari semua output YOLOv8 dibuang. Dengan precision model 87,5%, proporsi true positive dari 11.172 deteksi seharusnya ~9.775. Mengapa 9.718 true positive juga terbuang? Apakah filter Saudara terlalu agresif?"**

**Jawaban yang harus diberikan:**
Analisis yang tepat — tetapi perlu konteks penting. Tabel 4.8 adalah *ablation study* filter IoA dan N-frame **tanpa confidence gate**, untuk mengukur kapasitas masing-masing tahap secara terisolasi. Dari 11.172 deteksi total: hanya 4.068 adalah NO_HELMET (36,4%) — sisanya MOTORCYCLE (34%) dan DRIVER_HELMET (29%). "99,49% dibuang" **bukan berarti true positive dibuang** — mayoritas adalah MOTOR dan DRIVER_HELMET yang tidak relevan untuk counter pelanggaran, ditambah deteksi berulang dari Track ID yang sama. Dari 4.068 NO_HELMET yang masuk ablation test: 3.512 frame-level confirmations lolos IoA + N-frame, tereduksi menjadi 57 sesi unik (reduksi 98,4%). Pada pipeline operasional dengan confidence gate ($\geq$0,5): hanya 1.602 NO_HELMET yang lolos confidence filter → 35 lolos IoA → 25 lolos N-frame → **2 event unik**. Perbandingan 57 (ablation) vs 2 (operasional) justru membuktikan pentingnya confidence gate sebagai lapisan pertama pertahanan. Filter tidak terlalu agresif — bertingkat dan saling melengkapi.

---

### Q-DE-06 🔪 MENUSUK
> **"Saudara menggunakan watermark 30 detik di Spark untuk deduplikasi berbasis `event_id`. Jika ada dua event dengan `event_id` yang sama tiba dengan jarak > 30 detik (misalnya karena network delay), event kedua akan dianggap bukan duplikat dan dimasukkan ke database. Seberapa yakin Saudara bahwa tidak ada duplikasi di 113 records yang tersimpan?"**

**Jawaban yang harus diberikan:**
Pertanyaan yang valid secara arsitektur. Watermark 30 detik memang menciptakan **jendela toleransi**: event dengan `event_id` yang sama yang tiba dalam 30 detik dijamin di-deduplikasi; di luar itu, tidak dijamin. Dalam konteks operasional (satu laptop, latency Kafka median 2,65ms): kemungkinan delay > 30 detik sangat kecil dalam kondisi normal. Namun untuk jaminan *exactly-once* yang benar, mekanisme yang lebih robust adalah: (1) unique constraint `UNIQUE(event_id)` di PostgreSQL level — `INSERT ... ON CONFLICT (event_id) DO NOTHING`; (2) gunakan upsert mekanisme yang sudah diimplementasikan. Jika `event_id` adalah UUID yang di-*generate* per event unik (berbeda untuk setiap Track ID per sesi), duplikasi hanya bisa terjadi jika ada bug di UUID generator atau crash-restart scenario. Untuk skala saat ini (113 records), risiko dapat dianggap minimal, tetapi untuk produksi skala besar perlu unique constraint di DB layer.

---

## BABAK 4 — Analitik & Validitas Klaim

---

### Q-ANA-01 🗡️ MEMATIKAN
> **"Saudara menyebut pola pelanggaran membentuk 'distribusi bimodal' — dua puncak: pagi (08:00) dan sore (14:00–15:00). Tetapi data Saudara menunjukkan TIGA puncak: 08:00 (18 events, 15,9%), 14:00 (19 events, 16,8%), dan 15:00 (23 events, 20,4%). Itu namanya TRIMODAL, bukan bimodal. Apakah Saudara paham perbedaan bimodal dan trimodal dalam statistik deskriptif?"**

**Jawaban yang harus diberikan:**
Penguji benar secara terminologi. Distribusi dengan tiga puncak yang berbeda secara statistik disebut **trimodal**, bukan bimodal. "Bimodal" pada teks merujuk pada pengelompokan pagi (08:00) vs sore (14:00+15:00) sebagai dua klaster waktu utama — interpretasi *informal* berdasarkan periode aktivitas kampus (masuk pagi vs pulang sore), bukan definisi statistik formal. Penggunaan istilah "bimodal" yang tepat: distribusi memiliki dua *modal class* yang dominan. Jika 14:00 dan 15:00 dianggap satu periode sore (sama-sama dipengaruhi hujan dan pergantian kelas), maka "bimodal" bisa dipertahankan dengan justifikasi bahwa 14:00–15:00 adalah satu episode — bukan dua. Namun framing yang lebih akurat: **"distribusi dengan dua klaster waktu: pagi (07:00–09:00) dan sore (14:00–16:00), dengan puncak tertinggi pada pukul 15:00."**

---

### Q-ANA-02 🗡️ MEMATIKAN
> **"Saudara mengklaim 'algoritma YOLOv8 tidak mengalami model drift' berdasarkan kestabilan confidence 79,9% selama 11 jam. Saya harus mengingatkan Saudara: *model drift* dalam machine learning adalah fenomena yang terjadi ketika distribusi data input BERUBAH SEIRING WAKTU — bukan setelah 11 jam pada satu hari, tetapi setelah minggu atau bulan. Apakah Saudara memahami definisi model drift yang sebenarnya, atau Saudara baru saja membuat klaim yang sama sekali tidak Saudara pahami?"**

**Jawaban yang harus diberikan:**
Penguji benar sepenuhnya. **Model drift** (atau *concept drift / data drift*) adalah perubahan gradual pada hubungan antara input data dan output model akibat perubahan distribusi input dari waktu ke waktu — biasanya diukur pada skala minggu hingga bulan. Contoh: model yang dilatih pada video siang hari mungkin mengalami drift saat digunakan di malam hari, atau model yang dilatih di musim kering mungkin drift saat musim hujan mengubah kondisi visual. Kestabilan confidence 79,9% selama **11 jam dalam satu hari** hanya membuktikan **stabilitas intra-session**, bukan ketiadaan drift jangka panjang. Pernyataan yang benar seharusnya: **"Model menunjukkan stabilitas inferensi selama sesi pengujian 11 jam pada kondisi lingkungan yang relatif konsisten."** Klaim "tidak ada model drift" adalah kesalahan terminologi yang serius dan harus dikoreksi.

---

### Q-ANA-03 ⚔️ TAJAM
> **"Saudara mengklaim lonjakan pelanggaran pada 14:45–15:15 dipengaruhi 'hujan lebat' dan 'pergantian kelas'. Ini adalah klaim kausal yang sangat kuat. Di halaman mana dalam laporan ini Saudara mencantumkan data curah hujan dari BMKG tanggal 5 Februari 2025? Di halaman mana jadwal kuliah ITERA yang membuktikan kelas berakhir pukul 15:00?"**

**Jawaban yang harus diberikan:**
Data curah hujan BMKG dan jadwal kuliah ITERA tidak dicantumkan dalam laporan — ini adalah **kelemahan klaim kausal** yang harus diakui. Klaim tersebut adalah **inferensi kualitatif berbasis observasi lapangan**, bukan evidensi kuantitatif. Untuk memperkuat: (1) data curah hujan BMKG untuk Lampung/Bandar Lampung pada 5 Februari 2025 pukul 14:00–15:00 dapat diakses secara publik; (2) jadwal kuliah ITERA dapat diperoleh dari SIAKAD. Tanpa kedua sumber ini, klaim yang lebih jujur: **"Observasi lapangan mengindikasikan kemungkinan korelasi dengan hujan dan pergantian kelas — hipotesis yang perlu diverifikasi dengan data eksternal."** Klaim kausal tanpa data pendukung adalah *speculation*, bukan temuan penelitian.

---

### Q-ANA-04 ⚔️ TAJAM
> **"Saudara melaporkan 57 events dari evaluasi pipeline 3.001 frame, dan 113 violations di data mart dari 11 jam operasional. Dua angka yang berbeda untuk dua konteks berbeda. Namun di §4.3 analisis lapangan, Saudara menganalisis 113 violations. Sementara evaluasi pipeline diBab 4.2 menggunakan 57 events dari 3.001 frame. Seberapa besar video yang Saudara evaluasi? 3.001 frame = berapa menit video? Dan bagaimana 57 menjadi 113?"**

**Jawaban yang harus diberikan:**
Pertanyaan yang valid tentang konsistensi dataset. 3.001 frame ÷ 18,9 FPS ≈ **158 detik (~2,6 menit)** video. Sementara data operasional adalah 11 jam = 39.600 detik. Kedua angka memang bukan dari run yang sama dan memiliki konteks berbeda: (1) **57 sesi** = hasil ablation study filter IoA dan N-frame pada segmen evaluasi 3.001 frame **tanpa confidence gate** — ini bukan jumlah pelanggaran yang diklaim terjadi; (2) **2 violations** = output pipeline operasional pada segmen yang sama dengan confidence gate aktif; (3) **113 violations** = akumulasi dari run operasional 11 jam penuh dengan pipeline lengkap. Hubungan yang benar: 57 (ablation, tanpa confidence gate) → 2 (operasional, 2,6 menit) → 113 (operasional, 11 jam). Angka 57 tidak dimaksudkan untuk dibandingkan langsung dengan 113 karena konteks pengujiannya berbeda secara fundamental. Hal ini sudah dijelaskan secara eksplisit dalam caption Tabel 4.8.

---

### Q-ANA-05 ⚔️ TAJAM
> **"Latensi maksimum tercatat 124ms pada pukul 15:00 (beban puncak 23 kejadian). Saudara menyebut ini 'masih di bawah batas kegagalan sistem.' Definisi 'batas kegagalan sistem' Saudara adalah berapa milidetik? Di bagian mana dalam laporan ini Saudara mendefinisikan angka tersebut?"**

**Jawaban yang harus diberikan:**
"Batas kegagalan sistem" tidak pernah didefinisikan secara kuantitatif dalam laporan — ini adalah **klaim tanpa referensi** yang harus diakui. Yang seharusnya dilakukan: tetapkan SLA (Service Level Agreement) di Bab 3 Metodologi, misalnya: "sistem dinyatakan gagal jika latensi edge processing melebihi X ms, mengakibatkan frame drop > Y%." Nilai 124ms pada puncak beban (vs rata-rata 49ms) menunjukkan peningkatan ~2,5× dari rata-rata — masih dalam rentang operasional wajar. Referensi yang dapat digunakan: standar CCTV analytics latency untuk *monitoring* (non-enforcement) umumnya < 500ms dianggap acceptable [Ayae et al., 2017]. Dengan referensi ini, 124ms jauh di bawah batas — tetapi angka "batas kegagalan" harus eksplisit, bukan tersirat.

---

### Q-ANA-06 🔪 MENUSUK
> **"Data mart Saudara hanya memiliki SATU kamera: `gate_utama_01`. Saudara mengklaim sistem ini sebagai bagian dari infrastruktur *smart campus*. Dengan satu kamera di satu titik selama satu hari, dimensi `dim_camera` Saudara berisi... satu baris. Dimensi `dim_violation_type` berisi... satu jenis pelanggaran. Apakah ini *data mart*, atau ini sebenarnya hanya sebuah *CSV file* yang disimpan di PostgreSQL dengan nama yang lebih keren?"**

**Jawaban yang harus diberikan:**
Pertanyaan yang menyentuh substansi kontribusi arsitektur. Secara teknis: satu kamera + satu violation type = tabel dimensi yang sangat sederhana. Namun **nilai arsitektur star schema** tidak terletak pada ukuran dimensi saat ini, melainkan pada **kapasitas ekspansi**: (1) tambah 10 kamera → `dim_camera` grows, tidak perlu ubah skema; (2) tambah jenis pelanggaran (kecepatan, parkir liar) → `dim_violation_type` grows; (3) query analytics tetap sama meski data bertambah. Ini adalah prinsip **dimensional modeling** [Kimball, 2002]: rancang skema untuk analisis multi-dimensi, bukan hanya untuk data saat ini. Analoginya: blueprint gedung 20 lantai sah secara arsitektur meskipun lantai 1 baru selesai dibangun. Namun penguji benar bahwa **bukti skema bintang vs tabel biasa** membutuhkan minimal 2 kamera aktif dan query multi-dimensi nyata untuk menunjukkan keunggulannya.

---

## BABAK 5 — Pertanyaan Jebakan Terakhir

---

### Q-TRAP-01 🗡️ MEMATIKAN
> **"Saudara melaporkan confidence event terendah di database = 51,2%. Namun di metodologi, confidence threshold ByteTrack *track activation* adalah 0,4 dan Saudara juga menyebut 'rata-rata confidence dari N frame yang terakumulasi'. Confidence 51,2% sudah melewati threshold 0,4 di ByteTrack. Tapi apakah objek dengan confidence rata-rata 51,2% SEHARUSNYA dikategorikan sebagai pelanggaran, mengingat model memiliki tingkat ketidakpastian ~48,8% pada deteksi tersebut?"**

**Jawaban yang harus diberikan:**
Pertanyaan yang sangat tepat. Confidence 51,2% yang tercatat adalah **rata-rata dari ≥3 frame** berturut-turut — bukan confidence satu frame tunggal. Ini berarti selama ≥3 frame, model rata-rata 51,2% yakin bahwa objek adalah NO_HELMET. Dari perspektif Bayesian: probabilitas 51,2% memang di atas threshold acak (50%), tetapi hanya sedikit. Justifikasi: (1) filter ini adalah *pipeline threshold* untuk *alerting system*, bukan *legal evidence* — precision yang lebih tinggi menguntungkan tapi tidak harus sempurna; (2) event dengan confidence ~51% mungkin adalah kasus tepi (objek jauh, oklusi tinggi) yang tetap lolos N-frame karena persisten; (3) *operational use case* adalah untuk mengarahkan personel patroli, bukan menerbitkan tilang. Untuk use case ini, false positive dengan confidence rendah lebih baik daripada false negative (pelanggar tidak terdeteksi). Namun untuk transparansi, tabel hasil seharusnya memisahkan events berdasarkan rentang confidence.

---

### Q-TRAP-02 ⚔️ TAJAM
> **"Saudara menyebut sistem ini sebagai 'purwarupa' (*prototype*). Tetapi di abstrak/kesimpulan Saudara mengklaim ini 'mendukung pengambilan keputusan berbasis data di Itera.' Apakah UPT K3L ITERA sudah diberitahu tentang sistem ini? Apakah ada stakeholder yang memvalidasi keluaran sistem? Atau ini hanya demo teknis yang belum pernah digunakan oleh siapa pun?"**

**Jawaban yang harus diberikan:**
Data CCTV diperoleh dari UPT K3L melalui **izin resmi tertulis** (disebutkan di Bab 3) — artinya ada komunikasi formal dengan stakeholder. Namun validasi operasional oleh UPT K3L terhadap keluaran sistem (apakah 113 violations dianggap representatif oleh Satpam yang bertugas di hari yang sama) tidak dilakukan. Ini adalah gap antara *technical validation* dan *operational validation*. Sistem memang berada pada tahap *prototype* — kontribusinya adalah bukti konsep (*proof of concept*) bahwa pipeline teknis dapat berjalan end-to-end dan menghasilkan data yang secara statistik konsisten. Untuk menjadi *production system*, diperlukan: (1) validasi stakeholder terhadap akurasi events; (2) integrasi dengan sistem existing UPT K3L; (3) pengujian multi-hari dan multi-kamera; (4) audit keamanan data (CCTV footage adalah data sensitif).

---

### Q-TRAP-03 🔪 MENUSUK
> **"Jika saya memberi Saudara anggaran untuk memperbaiki SATU hal dalam penelitian ini — tambah lebih banyak data, ganti ke GPU, tambah lebih banyak kamera, atau evaluasi formal ByteTrack dengan MOTA — mana yang Saudara pilih dan mengapa?"**

**Jawaban yang harus diberikan:**
Pilihan terbaik adalah **lebih banyak data dari hari yang berbeda** — bukan GPU, bukan kamera tambahan, bukan evaluasi formal. Alasannya: (1) seluruh klaim temporal ("bimodal," "hotspot 15:00," "pola pelanggaran kampus") hanya valid jika konsisten lintas hari; (2) dataset training 856 gambar dari satu sumber sangat rentan terhadap domain shift — data dari hari, cuaca, dan kondisi pencahayaan berbeda akan meningkatkan generalisasi model secara signifikan; (3) GPU hanya mempercepat training/inference tetapi tidak memperbaiki validitas ilmiah; (4) kamera tambahan menambah kompleksitas tanpa memperbaiki akar masalah validasi; (5) MOTA/HOTA penting tapi tidak mengubah kontribusi utama sistem. Data yang lebih bervariasi adalah investasi yang memberikan return paling tinggi terhadap kualitas seluruh penelitian.

---

## Ringkasan: Hierarki Pertanyaan Mematikan

| Urutan | Kode | Topik | Dampak Jika Salah Jawab |
|--------|------|-------|------------------------|
| 1 | Q-DE-02 | Timestamp 2026 vs 2025 — analisis temporal invalided | Sidang diulang |
| 2 | Q-CV-01 | mAP@50-95 tidak dilaporkan | Nilai C |
| 3 | Q-ANA-02 | Model drift diklaim dari 1 hari | Nilai C |
| 4 | Q-DE-01 | Spark bukan sub-second, kontradiksi teori | Nilai B |
| 5 | Q-MOT-01 | Tidak ada MOTA/HOTA untuk ByteTrack | Nilai B |
| 6 | Q-MOT-02 | Stage 2 funnel 0 tersaring | Nilai B |
| 7 | Q-DE-03 | acks=all vs single broker | Nilai B- |
| 8 | Q-ANA-01 | Bimodal vs trimodal | Nilai B- |
| 9 | Q-ANA-03 | Klaim kausal hujan tanpa data BMKG | Nilai B- |
| 10 | Q-CV-02 | Paradoks AP HELMET < NO_HELMET | Nilai B |

---

*Disiapkan oleh: Dosen Penguji Doktor — Data Engineering & Computer Vision*  
*Sumber: Analisis langsung dari 4-hasil-pembahasan.tex + cross-check lintas bab 1–3*
