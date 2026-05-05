# Ringkasan & Analisis Kritis — BAB IV: Hasil dan Pembahasan
**Proyek:** ITERA Smart Sentinel — Sistem Deteksi & Analitik Pelanggaran Helm Real-time  
**Sumber:** `docs/DRAFT/4-hasil-pembahasan.tex`  
**Dibuat untuk:** Pembelajaran singkat + tinjauan kritis per subbab

---

## Daftar Isi

1. [§4.1 Pengembangan Model Deteksi Helm Berbasis YOLOv8](#41-pengembangan-model-deteksi-helm-berbasis-yolov8)
   - [§4.1.1 Eksplorasi Data dan Analisis Distribusi Objek](#411-eksplorasi-data-dan-analisis-distribusi-objek)
   - [§4.1.2 Pra-pemrosesan dan Strategi Augmentasi Data](#412-pra-pemrosesan-dan-strategi-augmentasi-data)
   - [§4.1.3 Konfigurasi Pemisahan Dataset dan Dinamika Pelatihan](#413-konfigurasi-pemisahan-dataset-dan-dinamika-pelatihan)
   - [§4.1.4 Evaluasi Kuantitatif dan Analisis Kinerja Model](#414-evaluasi-kuantitatif-dan-analisis-kinerja-model)
2. [§4.2 Integrasi YOLOv8 dan ByteTrack dalam Pipeline Streaming Real-time](#42-integrasi-yolov8-dan-bytetrack-dalam-pipeline-streaming-real-time)
   - [§4.2.1 Arsitektur dan Orkestrasi Pipeline](#421-arsitektur-dan-orkestrasi-pipeline)
   - [§4.2.2 Evaluasi Stabilitas Pelacakan Multi-Objek (ByteTrack)](#422-evaluasi-stabilitas-pelacakan-multi-objek-bytetrack)
   - [§4.2.3 Evaluasi Logika Spasial (IoA) dan Temporal (N-Frame)](#423-evaluasi-logika-spasial-ioa-dan-temporal-n-frame)
   - [§4.2.4 Karakterisasi Throughput dan Latensi Infrastruktur](#424-karakterisasi-throughput-dan-latensi-infrastruktur)
   - [§4.2.5 Reliabilitas Apache Kafka](#425-reliabilitas-apache-kafka)
   - [§4.2.6 Dinamika Micro-Batch Apache Spark](#426-dinamika-micro-batch-apache-spark)
3. [§4.3 Implementasi Data Mart Analitik Pelanggaran Helm](#43-implementasi-data-mart-analitik-pelanggaran-helm)
   - [§4.3.1 Star Schema pada PostgreSQL](#431-star-schema-pada-postgresql)
   - [§4.3.2 Visualisasi Dasbor Grafana](#432-visualisasi-dasbor-grafana)
   - [§4.3.3 Analisis Wawasan Lapangan](#433-analisis-wawasan-lapangan)

---

## §4.1 Pengembangan Model Deteksi Helm Berbasis YOLOv8

### Ringkasan Umum

Bagian ini membangun fondasi visi komputer sistem: mulai dari eksplorasi dataset CCTV, strategi augmentasi, dinamika pelatihan 300 epoch, hingga evaluasi kuantitatif model YOLOv8. Tujuannya adalah memvalidasi apakah modul deteksi layak diintegrasikan ke pipeline streaming sebelum melangkah ke tahap berikutnya.

---

### §4.1.1 Eksplorasi Data dan Analisis Distribusi Objek

#### Poin-Poin Kunci

- **Dataset mentah:** 390 citra unik dari kamera CCTV, resolusi median 1280×720 piksel.
- **Total anotasi:** 2.369 objek dengan rata-rata 6,1 anotasi/citra.
- **Distribusi kelas (tiga kelas):**
  - `MOTORCYCLE` — 921 anotasi (38,9%)
  - `DRIVER_HELMET` — 730 anotasi (30,8%)
  - `DRIVER_NO_HELMET` — 718 anotasi (30,3%)
- **Keseimbangan kelas:** Proporsi antar kelas relatif seimbang; perbedaan `HELMET` vs `NO_HELMET` hanya 12 anotasi.
- **Annotation heatmap:** Seluruh kelas terkonsentrasi di area tengah–kanan atas citra, mencerminkan lintasan utama kendaraan di gerbang masuk kampus.
- **Implikasi ROI:** Pola spasial asimetris ini mendukung penerapan Region of Interest (ROI) untuk menekan komputasi pada area latar pasif (langit, trotoar, jalur berlawanan).

#### Analisis Kritis

> Model dilatih pada dataset yang relatif kecil (390 citra). Dalam konteks computer vision modern, dataset sekecil ini berpotensi memunculkan masalah overfitting terhadap kondisi spesifik gerbang ITERA. Keseimbangan kelas (`HELMET` vs `NO_HELMET`) memang baik, namun tidak ada keterangan apakah distribusi kondisi pencahayaan (siang, sore, hujan) sudah terwakili secara merata di 390 citra tersebut.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa keseimbangan kelas penting dalam pelatihan model deteksi?**  
> **A:** Pada kondisi kelas tidak seimbang (*class imbalance*), model deep learning cenderung bias ke kelas mayoritas dan dapat mengabaikan kelas minoritas. Karena jumlah `HELMET` dan `NO_HELMET` hampir setara (~730 vs ~718), model tidak terdorong untuk "shortcut" ke satu kelas saja. Hal ini penting agar *precision* dan *recall* keduanya tidak jomplang [Oksuz et al., 2020; Johnson & Khoshgoftaar, 2019].

**Q2: Apa implikasi dari pola heatmap yang terkonsentrasi di area tertentu?**  
> **A:** Konsentrasi spasial yang konsisten memungkinkan penerapan ROI statis yang efisien. Sisi positifnya: komputasi lebih fokus, *false positive* dari latar berkurang. Sisi negatifnya: model bisa underperform jika gerbang baru dipasang kamera dengan sudut pandang berbeda karena model "terbiasa" dengan distribusi spasial tertentu.

**Q3: Apakah 390 citra cukup untuk melatih model deteksi yang robust?**  
> **A:** Secara teori, tidak ideal. Namun dengan augmentasi ×3, dataset efektif menjadi ~856 sampel. Studi seperti Aboah et al. (2023) menunjukkan bahwa strategi *few-shot data sampling* dengan YOLOv8 dapat menghasilkan performa kompetitif meskipun dataset terbatas — kuncinya ada pada kualitas anotasi dan keragaman augmentasi.

---

### §4.1.2 Pra-pemrosesan dan Strategi Augmentasi Data

#### Poin-Poin Kunci

- **Input standarisasi:** Semua citra di-*auto-orient* dan di-*resize* ke 640×640 piksel.
- **Rasio augmentasi:** Setiap citra asli menghasilkan 3 variasi sintetis → total **856 sampel pelatihan**.
- **Enam teknik augmentasi yang diterapkan:**

| Teknik | Parameter | Tujuan Simulasi |
|--------|-----------|-----------------|
| Rotation | −8° hingga +8° | Kemiringan kamera akibat getaran tiang |
| Shear | ±10° | Inkonsistensi sudut pandang |
| Exposure adjustment | ±10% | Fluktuasi iluminasi harian |
| Gaussian blur | hingga 1,4 piksel | Distorsi fokus / kabut |
| Additive noise | hingga 1,09% | Kondisi cuaca / sensor noise |
| Motion blur | — | Artefak gerak kendaraan cepat |

- **Filosofi augmentasi:** Mereplikasi gangguan visual persisten pada kamera pengawas luar ruang.
- **Manfaat fotometrik:** Mencegah overfitting terhadap intensitas warna tertentu, mendorong representasi semantik lebih kuat.

#### Analisis Kritis

> Pilihan parameter augmentasi (rotasi ±8°, shear ±10°) cukup konservatif. Kamera CCTV gerbang kampus memang relatif stabil, sehingga pilihan ini logis. Namun tidak ada augmentasi **weather simulation** (rain streak, fog) secara eksplisit — padahal data lapangan menunjukkan hujan sebagai faktor utama lonjakan pelanggaran (lihat §4.3.3.2). Ini bisa menjadi celah generalisasi model pada kondisi hujan.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa resolusi input YOLOv8 distandarkan ke 640×640 meskipun citra asli 1280×720?**  
> **A:** 640×640 adalah resolusi default YOLOv8 yang mengoptimalkan keseimbangan antara kecepatan inferensi dan akurasi deteksi. Downscaling dari 1280×720 memang membuang beberapa detail, namun mempercepat komputasi secara signifikan — penting untuk target real-time. Jika akurasi pada objek kecil menjadi isu, resolusi bisa dinaikkan ke 1280, tetapi akan mengorbankan FPS.

**Q2: Apakah augmentasi yang digunakan sudah merepresentasikan kondisi operasional lapangan dengan baik?**  
> **A:** Sebagian besar sudah. Namun, kondisi **hujan** yang terbukti menjadi penyebab lonjakan pelanggaran (§4.3.3.2) tidak secara eksplisit disimulasikan melalui augmentasi *rain streak* atau *fog overlay*. Ini adalah gap yang layak diperbaiki pada iterasi dataset berikutnya.

**Q3: Mengapa rasio augmentasi dipilih ×3 (bukan ×5 atau ×10)?**  
> **A:** Augmentasi berlebihan dapat menghasilkan sampel yang terlalu mirip satu sama lain dan tidak lagi memberikan variasi yang bermakna (*diminishing returns*). Rasio ×3 adalah kompromi praktis — cukup untuk meningkatkan diversitas tanpa risiko distribusi data sintetis mendominasi distribusi nyata.

---

### §4.1.3 Konfigurasi Pemisahan Dataset dan Dinamika Pelatihan

#### Poin-Poin Kunci

- **Split dataset:** 82% train (699) / 9% validasi (79) / 9% test (78).
- **Durasi pelatihan:** 300 epoch.
- **Tiga komponen loss yang dipantau:** `box_loss`, `class_loss`, `DFL (Distribution Focal Loss)`.
- **Fase 1 (epoch 0–40):** Kurva validasi turun tajam — model mempelajari ciri dasar objek besar (motor).
- **Fase 2 (epoch 50–150):** Fluktuasi dan lonjakan pada `val/box_loss` dan `val/dfl_loss` — generalisasi spasial belum stabil, false positive meningkat sesaat.
- **Fase 3 (epoch 150–300):** Fluktuasi mereda, kurva validasi stabil, tidak ada gejala *overfitting*.

#### Analisis Kritis

> Rasio split 82/9/9 adalah pilihan yang kurang konvensional. Split standar yang lebih umum adalah 70/15/15 atau 80/10/10. Dengan hanya 79 sampel validasi, varians metrik validasi bisa cukup tinggi. Fluktuasi di fase kedua lebih mungkin disebabkan oleh ukuran validasi set yang kecil, bukan murni karena dinamika pelatihan.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa terjadi fluktuasi pada kurva validasi di epoch 50–150?**  
> **A:** Ada dua penjelasan komplementer: (1) model mulai mendeteksi fitur yang lebih halus (kepala pengendara) sehingga lebih sensitif terhadap variasi — memunculkan false positive dari latar yang menyerupai helm; (2) ukuran validasi set yang kecil (79 sampel) memperbesar varians per-epoch. Literatur mengonfirmasi bahwa masalah *scale imbalance* dan *class imbalance* dapat menurunkan stabilitas validasi sebelum konvergensi [Oksuz et al., 2020].

**Q2: Apakah 300 epoch sudah cukup atau terlalu banyak?**  
> **A:** Model menunjukkan konvergensi mendekati epoch 300 tanpa overfitting — ini indikasi 300 epoch adalah batas yang tepat untuk dataset ini. Namun, tanpa *early stopping* dengan kriteria eksplisit (misal: validasi loss tidak turun selama 30 epoch), ada risiko sumber daya komputasi terbuang pada epoch akhir yang hanya memberikan perbaikan marginal.

**Q3: Mengapa DFL (Distribution Focal Loss) digunakan alih-alih loss standar?**  
> **A:** DFL adalah inovasi YOLOv8 yang memodelkan distribusi probabilitas koordinat bounding box (bukan nilai titik tunggal). Ini membantu model lebih baik dalam mengestimasi batas objek yang tidak beraturan atau dalam skala kecil — relevan untuk kepala pengendara yang kecil dan sering terpotong.

---

### §4.1.4 Evaluasi Kuantitatif dan Analisis Kinerja Model

#### Poin-Poin Kunci

**Hasil validasi set (agregat):**

| Metrik | Nilai |
|--------|-------|
| mAP@50 | **91,4%** |
| Precision | 87,5% |
| Recall | 86,5% |
| F1 Score (estimasi) | ~87,0% |

**Hasil test set (per kelas):**

| Kelas | AP@50 |
|-------|-------|
| Keseluruhan | 90,0% |
| `MOTORCYCLE` | **94,0%** |
| `DRIVER_NO_HELMET` | 90,0% |
| `DRIVER_HELMET` | 87,0% |

- **Gap `MOTORCYCLE` vs kepala pengendara:** 7 poin — tantangan utama bukan di objek besar, melainkan klasifikasi atribut mikro.
- **`NO_HELMET` > `HELMET` dalam AP (90% vs 87%):** Fitur "tidak berhelm" lebih mudah dipelajari dibanding variasi visual helm (warna, bentuk, glare, oklusi parsial).
- **Perbandingan literatur:** mAP@50 91,4% di atas rata-rata studi YOLOv8 helmet detection (Aboah et al., 2023 melaporkan mAP 58,61%; Lotlikar et al., 2026 melaporkan 75,7%) — konteks dataset berbeda.

#### Analisis Kritis

> Nilai mAP@50 yang tinggi (91,4%) harus diinterpretasikan dengan hati-hati: IoU threshold 50% adalah standar yang relatif longgar. Pada threshold yang lebih ketat (mAP@50-95), performa biasanya turun signifikan karena lokalisasi bounding box kepala pengendara yang kecil menjadi jauh lebih sulit. Dokumen tidak melaporkan mAP@50-95, yang merupakan *gap reporting* yang perlu diperhatikan.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa `DRIVER_NO_HELMET` memiliki AP lebih tinggi dari `DRIVER_HELMET`?**  
> **A:** Fitur visual "tanpa helm" pada dasarnya lebih konsisten: terlihat rambut/kepala telanjang dengan kontur yang relatif seragam. Sebaliknya, helm hadir dalam ratusan variasi warna, bentuk, dan material — ditambah glare dari helm polos/mengkilap dan oklusi parsial pada kerumunan — sehingga feature space `HELMET` jauh lebih variatif dan sulit dikonsolidasi oleh model.

**Q2: Apa arti practical dari selisih precision (87,5%) dan recall (86,5%) hanya 1 poin?**  
> **A:** Selisih kecil menunjukkan model tidak terlalu *agresif* (banyak false positive) maupun terlalu *konservatif* (banyak false negative). Ini penting dalam konteks sistem pelanggaran: terlalu banyak false positive akan membebani operator dengan alarm palsu, terlalu banyak false negative akan melewatkan pelanggar nyata.

**Q3: Apakah mAP@50 91,4% sudah cukup untuk deployment operasional?**  
> **A:** Untuk konteks kampus dengan operator manusia sebagai pengawas akhir, ya — sudah memadai. Namun untuk sistem enforcer otomatis (misalnya langsung menerbitkan surat tilang), standar yang lebih tinggi (>95% precision) diperlukan. Filter downstream (IoA + N-Frame) membantu mengompensasi sisa error model pada level pipeline.

---

## §4.2 Integrasi YOLOv8 dan ByteTrack dalam Pipeline Streaming Real-time

### Ringkasan Umum

Bagian ini adalah inti teknis sistem: bagaimana output model dikemas dalam pipeline end-to-end dari piksel kamera hingga event stream terstruktur di Kafka. Melibatkan dua lapisan filter cerdas (IoA spasial + N-Frame temporal) dan diakhiri dengan evaluasi performa infrastruktur (throughput, Kafka, Spark).

---

### §4.2.1 Arsitektur dan Orkestrasi Pipeline

#### Poin-Poin Kunci

**Enam tahap pipeline end-to-end:**

```
[OpenCV Frame] → [YOLOv8 Deteksi] → [ByteTrack Tracking] → [Filter IoA] → [Filter N-Frame] → [Kafka JSON]
```

| Tahap | Fungsi | Output Data |
|-------|--------|-------------|
| 1. Akuisisi | Frame 1280×720 → resize 640×640 | Matriks piksel ~2,76 MB |
| 2. YOLOv8 | Inferensi spasial | BBox + class + confidence (~1,5 KB) |
| 3. ByteTrack | Persistensi identitas antar-frame | Track ID per objek |
| 4. Filter IoA | Validasi "benarkah pengendara motor?" (threshold ≥0,2) | Relasi spatial (~200 Byte) |
| 5. N-Frame | Konfirmasi temporal (streak ≥3 frame berurutan) | Status valid/invalid |
| 6. Kafka Producer | Serialisasi JSON + kompresi Snappy | Event ~350 Byte |

- **Rasio kompresi data:** ~2,76 MB → ~350 Byte = kompresi **>8.000×**
- **JSON payload** berisi: `event_id` (UUID), `track_id`, `timestamp`, `camera_id`, `violation_type`, `confidence`, `bbox`, `frame_number`, `latency_ms`

#### Analisis Kritis

> Desain pipeline ini mengikuti prinsip *stream processing* latensi rendah yang baik. Namun terdapat *single point of failure* pada simpul tepi (edge node): jika proses Python crash, tidak ada mekanisme recovery otomatis yang dijelaskan dalam dokumen. Arsitektur produksi seharusnya memiliki *watchdog process* atau container orchestration (Docker/Kubernetes).

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa pipeline tidak menyimpan frame video secara permanen di disk?**  
> **A:** Pendekatan *stream processing* tanpa penyimpanan perantara (*zero-persistent-frame*) mengurangi kebutuhan storage dan latensi secara signifikan. Frame video 1280×720 pada 18 FPS akan menghasilkan ~180 GB/hari jika disimpan penuh. Yang disimpan hanya event JSON ~350 Byte/kejadian — jauh lebih efisien untuk analitik operasional.

**Q2: Mengapa dipilih kompresi Snappy untuk Kafka bukan GZIP?**  
> **A:** Snappy menawarkan trade-off yang lebih baik untuk use case real-time: kecepatan kompresi/dekompresi jauh lebih tinggi dari GZIP meskipun rasio kompresinya lebih rendah. Untuk payload kecil (~350 Byte) yang perlu diproses dengan latensi rendah, Snappy adalah pilihan tepat.

**Q3: Apa risiko jika threshold IoA diturunkan di bawah 0,2?**  
> **A:** Threshold lebih rendah akan membuat filter lebih permisif — lebih banyak "pengendara" yang lolos tanpa validasi fisik yang kuat bahwa mereka benar-benar di atas motor. Ini bisa meningkatkan false positive, terutama untuk pejalan kaki yang kebetulan berdiri dekat area parkir motor.

---

### §4.2.2 Evaluasi Stabilitas Pelacakan Multi-Objek (ByteTrack)

#### Poin-Poin Kunci

- **Durasi pengujian:** 3.001 frame video operasional gerbang kampus.
- **Statistik pelacakan ByteTrack:**

| Parameter | Hasil |
|-----------|-------|
| Total objek unik terlacak | 134 entitas |
| Rata-rata objek aktif/frame | 3,36 objek |
| Puncak objek simultan | **11 objek** |
| Durasi pelacakan terpanjang | **419 frame** |

- **Mekanisme anti-ID-switch saat oklusi:**
  1. Asosiasi dua tahap: memanfaatkan deteksi *low-confidence* untuk menyambung trajektori yang terputus.
  2. *Lost buffer* 60 frame: identitas tidak langsung hilang saat objek sesaat tertutup kendaraan lain.
- **Manfaat utama Track ID:** Satu pelanggar = satu `Track ID` = satu catatan pelanggaran (mencegah penghitungan ganda).

#### Analisis Kritis

> Dokumen tidak menyertakan metrik standar evaluasi MOT (Multi-Object Tracking) seperti **HOTA**, **MOTA**, atau **IDF1**. Angka "419 frame durasi terpanjang" dan "11 objek simultan" adalah statistik deskriptif, bukan metrik kualitas tracking. Tanpa MOTA/IDF1, klaim "stabil" sulit dibandingkan secara apples-to-apples dengan studi ByteTrack lainnya.

#### Pertanyaan Kritis & Jawaban

**Q1: Apa perbedaan mendasar antara ByteTrack dan algoritma tracking lain seperti SORT atau DeepSORT?**  
> **A:** SORT hanya mengasosiasikan deteksi berkonfidensi tinggi. DeepSORT menambahkan *appearance features* (ReID) yang mahal secara komputasi. **ByteTrack** [Zhang et al., ECCV 2022] menggunakan *semua* kotak deteksi (termasuk low-confidence) dalam asosiasi dua tahap: pertama asosiasi deteksi tinggi dengan track aktif, kemudian deteksi rendah untuk "menyelamatkan" track yang hampir hilang — tanpa overhead ReID.

**Q2: Mengapa buffer 60 frame dipilih untuk menahan Track ID saat objek menghilang?**  
> **A:** 60 frame pada ~18 FPS ≈ 3,3 detik. Ini cukup untuk menangani oklusi sejenak oleh kendaraan besar (truk/bus) yang melintas. Buffer terlalu pendek akan menyebabkan ID fragmentation; terlalu panjang akan membuat track "hantu" yang tidak lagi relevan memenuhi memori dan mengganggu matching dengan deteksi baru.

**Q3: Bagaimana sistem memastikan satu pengendara tidak dicatat dua kali sebagai dua pelanggar berbeda?**  
> **A:** Melalui kombinasi ByteTrack (persistensi `Track ID` antar-frame) dan deduplikasi di tahap 5 (satu `Track ID` hanya boleh memicu satu `event_id` unik). Tanpa keduanya, seorang pengendara melintas 5 detik pada 15 FPS bisa tercatat 75 kali — membuat dashboard bias secara masif.

---

### §4.2.3 Evaluasi Logika Spasial (IoA) dan Temporal (N-Frame)

#### Poin-Poin Kunci

**Filtering funnel pada 3.001 frame:**

| Tahap | Deskripsi | Jumlah Data | Tersaring | Retensi |
|-------|-----------|-------------|-----------|---------|
| 0 | Deteksi mentah YOLO (semua objek) | 11.172 | — | 100,0% |
| 1 | Seleksi objek `NO_HELMET` | 4.068 | 7.104 | 36,4% |
| 2 | Asosiasi Track ID | 4.068 | 0 | 36,4% |
| 3 | Filter IoA ≥0,2 (terhadap motor) | 3.628 | 440 | 32,5% |
| 4 | N-Frame streak ≥3 | 3.512 | 116 | 31,4% |
| 5 | Deduplikasi per-Track | **57** | 3.455 | **0,51%** |

- **Filter IoA menyaring 440 deteksi** yang tidak memiliki relasi spasial valid dengan sepeda motor (pejalan kaki, objek ambigu).
- **Filter N-Frame menyaring 116 deteksi** tidak konsisten antar-bingkai (bayangan, pantulan cahaya sesaat).
- **Hasil akhir:** 57 kejadian unik dari 11.172 deteksi mentah — tingkat retensi 0,51%.

#### Analisis Kritis

> Retensi 0,51% terlihat sangat rendah, tetapi ini adalah desain yang disengaja. Mayoritas penyaringan terjadi di tahap 1 (memilih `NO_HELMET` dari semua kelas) dan tahap 5 (deduplikasi per track). Angka kritis yang perlu divalidasi adalah: **berapa banyak dari 57 kejadian ini adalah true positive?** Dokumen tidak menyertakan ground truth manual untuk video uji, sehingga *precision* pipeline secara keseluruhan tidak dapat dihitung secara definitif.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa IoA (Intersection over Area) digunakan bukan IoU (Intersection over Union) standar?**  
> **A:** IoU mengukur irisan relatif terhadap gabungan dua bounding box. Untuk mendeteksi "apakah pengendara berada di atas motor", bounding box pengendara (kecil) akan selalu menghasilkan IoU rendah dengan bounding box motor (besar) meskipun pengendara benar-benar di atas motor. IoA mengukur irisan relatif terhadap area bounding box yang lebih kecil (pengendara) — jauh lebih sensitif untuk relasi "contained within" antara objek kecil dan besar.

**Q2: Apakah N=3 frame sebagai threshold konfirmasi temporal sudah optimal?**  
> **A:** N=3 pada ~18 FPS ≈ 0,17 detik adalah window yang sangat singkat. Ini cukup untuk memfilter noise visual sesaat (kilatan cahaya, bayangan), namun mungkin tidak cukup untuk mengkonfirmasi pelanggaran nyata secara konsisten. N=5–10 mungkin lebih robust, dengan trade-off sedikit lebih lambat dalam merekam pelanggaran yang sangat singkat.

**Q3: Apa implikasi jika 57 kejadian yang tercatat ternyata masih mengandung false positive?**  
> **A:** Sistem ini adalah *Decision Support System*, bukan *Decision Making System* — artinya operator manusia masih menjadi validator akhir sebelum tindakan diambil. Beberapa false positive tetap dapat diterima. Namun jika digunakan untuk laporan statistik pelanggaran kampus, false positive akan menggelembungkan angka pelanggaran dan dapat mengarah pada keputusan alokasi sumber daya yang tidak tepat.

---

### §4.2.4 Karakterisasi Throughput dan Latensi Infrastruktur

#### Poin-Poin Kunci

- **Hardware:** CPU-only (tanpa GPU).
- **Throughput rata-rata:** **18,9 FPS** (stabil sepanjang 3.001 frame, tidak ada degradasi).
- **Dekomposisi latensi per komponen:**

| Komponen | Rerata (ms) | P95 (ms) | Porsi Komputasi |
|----------|-------------|----------|-----------------|
| Inferensi YOLOv8 | 51,39 | 55,48 | **96,8%** |
| ByteTrack | 1,62 | 2,80 | 3,1% |
| Logika Filtering | 0,05 | 0,07 | 0,1% |
| **Total** | **53,06** | **57,52** | 100% |

- **Bottleneck jelas:** YOLOv8 mengonsumsi 96,8% waktu total.
- **Perbandingan CCTV kampus:** Target CCTV operasional umumnya 10–15 FPS → 18,9 FPS sudah melampaui.
- **Tidak ada memory leak:** Performa awal dan akhir tidak menurun, menunjukkan manajemen memori stabil.

#### Analisis Kritis

> 18,9 FPS pada CPU memang memadai untuk kamera 10–15 FPS, tetapi margin-nya tipis. Jika di masa depan ada multi-kamera (2–4 stream simultan), pipeline ini akan langsung *bottleneck*. Dokumen juga tidak menguji skenario multi-kamera simultan, yang merupakan skenario deployment nyata yang relevan untuk kampus dengan banyak gerbang.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa inferensi YOLOv8 menjadi bottleneck utama (96,8%) dan bagaimana cara mengatasinya?**  
> **A:** YOLOv8 melakukan *forward pass* melalui neural network untuk setiap frame — operasi matriks besar yang dioptimalkan untuk GPU. Di CPU, setiap frame butuh ~51ms. Solusi utama: (1) **GPU acceleration** (RTX 3060 bisa mencapai >100 FPS); (2) **model pruning/quantization** ke INT8 atau FP16; (3) **frame skipping** (proses setiap N frame, bukan semua frame).

**Q2: Apa arti P95 = 57,52ms dibandingkan rata-rata 53,06ms?**  
> **A:** P95 adalah latensi yang tidak terlampaui oleh 95% request. Selisih P95 – mean = ~4,5ms menunjukkan distribusi latensi relatif sempit dan stabil. Tidak ada "spike" latensi ekstrem yang bisa menyebabkan frame drop massal — ini bukti pipeline deterministic yang baik untuk real-time processing.

**Q3: Apakah 18,9 FPS sudah aman untuk tidak melewatkan pelanggaran yang bergerak cepat?**  
> **A:** Pada 18,9 FPS, interval antar-frame adalah ~53ms. Sepeda motor yang melintas dengan kecepatan ~20 km/jam di area gerbang kampus akan menempuh ~0,29 meter per frame — masih cukup untuk tracking yang akurat. Namun untuk kendaraan yang melaju >40 km/jam, motion blur dan displacement besar bisa mempersulit tracking.

---

### §4.2.5 Reliabilitas Apache Kafka

#### Poin-Poin Kunci

- **Konfigurasi Kafka:** Topik `video.violations`, 3 partisi logis, `acks=all`.
- **Kunci partisi:** `camera_id:track_id` — menjaga urutan pesan per kamera konsisten.
- **Hasil pengujian 500 event JSON simultan:**

| Parameter | Hasil |
|-----------|-------|
| Tingkat keberhasilan | **100,0%** (0 gagal) |
| Producer throughput | **11.485 pesan/detik** |
| Bandwidth | 3,76 MB/detik |
| Rata-rata ukuran payload | 335,6 Byte/pesan |
| Median latency transmisi | **2,65 milidetik** |

- **Kapasitas vs kebutuhan:** 11.485 msg/detik >> kebutuhan operasional harian (hanya puluhan event/menit).
- **Buffer overflow prevention:** Kafka menyerap data lebih dulu sebelum Spark memprosesnya — decoupling yang mencegah bottleneck.

#### Analisis Kritis

> Pengujian 500 event adalah *synthetic benchmark* yang tidak merepresentasikan kondisi operasional berkelanjutan (24/7). Tidak ada pengujian ketahanan saat broker Kafka restart atau partisi gagal (`acks=all` melindungi dari kehilangan data, tetapi recovery time setelah kegagalan broker tidak diukur). Selain itu, 3 partisi mungkin menjadi bottleneck jika jumlah kamera bertambah signifikan.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa `acks=all` dipilih meskipun menambah latensi pengiriman?**  
> **A:** `acks=all` memastikan pesan hanya dianggap "diterima" setelah **semua replica** (bukan hanya leader) mengonfirmasi penerimaan. Ini menjamin tidak ada data hilang meskipun broker leader crash sesaat setelah menerima pesan. Untuk data pelanggaran yang akan menjadi bukti, konsistensi data lebih penting daripada beberapa milidetik latensi tambahan.

**Q2: Mengapa jumlah partisi Kafka dipilih 3?**  
> **A:** 3 partisi memungkinkan konsumsi paralel oleh 3 consumer (misalnya 3 Spark executor). Untuk sistem dengan satu kamera dan satu consumer Spark, ini sudah lebih dari cukup. Dengan skema partisi `camera_id:track_id`, setiap kamera memiliki aliran terpisah yang konsisten urutannya.

**Q3: Apakah throughput 11.485 msg/detik masih relevan jika sistem diexpand ke 10+ kamera?**  
> **A:** Satu kamera menghasilkan paling banyak beberapa event per detik (57 event dalam 3.001 frame ≈ 0,019 event/frame). Bahkan 100 kamera simultan hanya akan menghasilkan ~100 event/detik — masih jauh di bawah kapasitas 11.485 msg/detik. Kafka bukan bottleneck dalam skala ini.

---

### §4.2.6 Dinamika Micro-Batch Apache Spark

#### Poin-Poin Kunci

- **Mode:** Spark Structured Streaming dengan trigger interval **10 detik**.
- **Fungsi Spark dalam pipeline:** Konsumsi dari Kafka → deduplikasi berbasis `event_id` (watermark 30 detik) → enrichment dimensi waktu → load ke PostgreSQL via upsert idempotent.
- **Dinamika micro-batch terukur:**

| Batch | Sifat | Volume | Waktu Proses |
|-------|-------|--------|--------------|
| Batch 0 | Idle | 0 baris | 0 ms |
| **Batch 1** | **Spike** | **50 baris** | **3.779 ms** |
| Batch 2–7 | Idle | 0 baris | 0 ms |
| Batch 8 | Aktif | 20 baris | 1.706 ms |
| Batch 10 | Aktif | 30 baris | 1.705 ms |

- **Kesimpulan stabilitas:** Semua batch aktif selesai **di bawah 10 detik** → tidak ada akumulasi antrean antar-batch.
- **Latensi end-to-end CCTV → data mart:** Di bawah 10 detik (near real-time).

#### Analisis Kritis

> Pengujian dilakukan pada dataset kecil (50–100 baris per batch aktif). Spark dikenal memiliki JVM startup overhead yang signifikan pada micro-batch kecil. Pada skala operasional nyata dengan volume data jauh lebih besar, waktu pemrosesan akan linear meningkat dan perlu diuji apakah tetap di bawah 10 detik. Pengujian stress test dengan volume >1000 baris per batch tidak dilakukan.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa Spark menggunakan micro-batch (10 detik) alih-alih continuous streaming?**  
> **A:** Untuk use case analitik pelanggaran, *near real-time* dengan latensi 10 detik sudah memadai — tidak perlu millisecond precision. Micro-batch jauh lebih mudah dikelola dan di-recover saat kegagalan dibanding continuous streaming. Spark Structured Streaming dengan micro-batch juga menjamin *exactly-once* semantics via checkpointing.

**Q2: Mengapa deduplikasi `event_id` dilakukan di Spark, bukan di producer?**  
> **A:** Producer sudah melakukan deduplikasi per Track ID sebelum publish ke Kafka. Deduplikasi di Spark adalah *safety net* level kedua untuk kasus di mana network retry menyebabkan event yang sama dipublish dua kali ke Kafka. Deduplikasi berlapis (N-Frame di producer + watermark di Spark) adalah praktik *exactly-once delivery* yang robust.

**Q3: Apa risiko jika Spark gagal di tengah micro-batch?**  
> **A:** Spark Structured Streaming menggunakan *checkpointing* untuk menyimpan progress offset Kafka. Jika Spark crash di tengah batch, saat restart ia akan membaca ulang dari checkpoint terakhir dan memproses ulang batch tersebut. Kombinasi dengan `event_id` deduplikasi di PostgreSQL (upsert idempotent) memastikan tidak ada data ganda meskipun batch diproses ulang.

---

## §4.3 Implementasi Data Mart Analitik Pelanggaran Helm

### Ringkasan Umum

Lapisan hilir sistem: data pelanggaran dari Spark dimuat ke PostgreSQL dengan skema bintang, kemudian divisualisasikan melalui Grafana dashboard. Bagian ini menganalisis 113 kejadian pelanggaran dari 11 jam operasional nyata untuk memvalidasi fungsi sistem sebagai Decision Support System kampus.

---

### §4.3.1 Star Schema pada PostgreSQL

#### Poin-Poin Kunci

- **Arsitektur:** Star schema — satu tabel fakta (`fact_violations`) + tiga tabel dimensi.
- **Tabel dimensi:** `dim_camera`, `dim_violation_type`, `dim_time`.
- **Metrik utama di tabel fakta:** probabilitas deteksi (confidence) + latensi pemrosesan.
- **Data operasional yang dimuat:** 113 insiden pelanggaran dari 11 jam aktif (07.00–17.59 WIB), satu kamera (Gerbang Utama 01).
- **Fitur unik:** 12 rekaman dengan *evidence image* (tautan screenshot kejadian) — mendukung verifikasi manual.
- **Kualitas data:** Semua atribut kontekstual terekam tanpa anomali struktural — *join* relasional berjalan sesuai desain.

#### Analisis Kritis

> Star schema adalah pilihan klasik dan tepat untuk OLAP analitik. Namun dengan satu kamera dan 113 events, volume data ini masih sangat kecil untuk mengetes skalabilitas skema. Tabel `dim_time` perlu evaluasi lebih lanjut: apakah sudah mengandung atribut yang cukup (hari libur nasional, jadwal kuliah) untuk mendukung analisis yang lebih kaya? Dokumen tidak menjelaskan granularitas `dim_time`.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa star schema dipilih dibanding pendekatan NoSQL (misal: MongoDB)?**  
> **A:** Star schema dioptimalkan untuk kueri agregasi analitik (*GROUP BY*, *JOIN*, *SUM*) yang merupakan operasi dominan di dashboard BI. PostgreSQL dengan star schema memungkinkan query seperti "berapa total pelanggaran per jam per kamera" dalam satu SQL sederhana. MongoDB lebih cocok untuk skema yang sangat dinamis dan kueri dokumen — kurang optimal untuk aggregation berskala besar dengan join multi-tabel.

**Q2: Apa fungsi khusus evidence image dalam 12 rekaman, dan mengapa tidak semua rekaman memilikinya?**  
> **A:** Evidence image memberikan dokumentasi visual untuk verifikasi manual operator — sangat penting untuk kasus yang akan ditindaklanjuti secara prosedural (misal: teguran tertulis). Tidak semua rekaman memilikinya kemungkinan karena fitur capture otomatis memerlukan kondisi tambahan (confidence di atas threshold tertentu) atau karena ini adalah fitur yang masih dalam pengembangan.

**Q3: Bagaimana skema ini akan berubah jika ditambahkan deteksi pelanggaran lain (misalnya: kendaraan berboncengan tiga)?**  
> **A:** Star schema sangat fleksibel untuk ekstensi. Tabel `dim_violation_type` cukup ditambahkan baris baru. Tabel fakta tidak perlu diubah strukturnya. Ini adalah keunggulan utama pendekatan dimensional dibanding skema relasional yang ter-normalisasi penuh — ekstensi dilakukan dengan *additive changes*, bukan *schema migration*.

---

### §4.3.2 Visualisasi Dasbor Grafana

#### Poin-Poin Kunci

- **Platform:** Grafana dengan koneksi langsung ke PostgreSQL.
- **Empat kategori panel utama:**

| Kategori | Isi |
|----------|-----|
| **KPI (Indikator Kinerja Utama)** | Total pelanggaran, jam paling ramai, periode tersibuk, rata-rata jeda antar-pelanggaran |
| **Dinamika & Tren Waktu** | Time-series 15 menit, bar chart akumulasi per jam, komposisi waktu (Pagi/Siang/Sore) |
| **Evaluasi Performa AI** | Distribusi confidence level, distribusi system latency |
| **Analisis Spasial & Temporal** | Heatmap temporal (jam × kuartal), geospatial hotspot, Top 5 jam tersibuk |

- **Sinkronisasi data:** Pembaruan dari star schema tersinkronisasi konsisten dengan rendering visual Grafana.
- **Peran dasbor:** Lapisan observasi — membaca pola; keputusan operasional tetap di tangan manusia.

#### Analisis Kritis

> Panel "geospatial hotspot" disebutkan tetapi tidak didetailkan dalam dokumen — apakah ini peta gerbang kampus, atau peta koordinat GPS actual? Jika hanya satu kamera, "geospatial" kurang bermakna. Fitur ini baru akan berguna ketika sistem di-scale ke multi-kamera. Dokumen sebaiknya mengklarifikasi batasan panel ini dalam skenario single-camera saat ini.

#### Pertanyaan Kritis & Jawaban

**Q1: Mengapa Grafana dipilih sebagai alat visualisasi dibanding alternatif seperti Power BI atau Metabase?**  
> **A:** Grafana adalah tools de-facto untuk monitoring infrastruktur dan time-series data karena: (1) native support untuk PostgreSQL dan banyak datasource lain; (2) kuat untuk visualisasi real-time dengan auto-refresh; (3) open-source tanpa lisensi; (4) mudah di-deploy berdampingan dengan stack Kafka/Spark di environment Docker. Power BI lebih kuat untuk corporate reporting statis; Grafana lebih kuat untuk live operational monitoring.

**Q2: Bagaimana mekanisme refresh data Grafana dan berapa latensi yang bisa dicapai dari pelanggaran terjadi hingga terlihat di dashboard?**  
> **A:** Latensi end-to-end: ~53ms (edge processing) + ~2,65ms (Kafka) + <10.000ms (Spark micro-batch) + refresh interval Grafana (dapat dikonfigurasi minimal 5 detik). Total estimasi: **10–20 detik** dari pelanggaran terjadi hingga terlihat di dashboard — sesuai klaim "near real-time" sistem.

**Q3: Apakah sistem ini sudah memenuhi kriteria Decision Support System (DSS)?**  
> **A:** Ya, dengan catatan. DSS yang baik harus memiliki tiga komponen: (1) **database** — terpenuhi via star schema PostgreSQL; (2) **model/analitik** — terpenuhi via YOLOv8 + agregasi SQL; (3) **user interface** — terpenuhi via Grafana dashboard. Namun DSS yang mature juga harus memiliki fitur *alerting* (notifikasi otomatis ke petugas) yang belum dieksplisitkan dalam dokumen ini.

---

### §4.3.3 Analisis Wawasan Lapangan

#### §4.3.3.1 Dinamika Fluktuasi Interval Singkat (Deret Waktu 15 Menit)

##### Poin-Poin Kunci

- **Resolusi temporal:** Panel time-series 15 menit dari `fact_violations`.
- **Pola:** Fluktuatif, mengikuti ritme aktivitas kampus.
- **Level rendah:** 09.00–10.00 WIB (jam kuliah aktif, mobilitas rendah).
- **Lonjakan tertinggi:** ~14.45 WIB — melampaui 15 kejadian dalam jendela 15 menit.
- **Penyebab lonjakan 15.00 WIB:** Dua kondisi bersamaan:
  1. Mobilitas pasca-hujan (orang terburu-buru).
  2. Pertemuan dua arus: mahasiswa keluar + masuk kelas.
- **Implikasi sistem:** Data ingestion berjalan sinkron, cukup mendukung skema *early warning* berbasis real-time.

##### Pertanyaan Kritis & Jawaban

**Q1: Mengapa resolusi 15 menit dipilih sebagai granularitas utama dashboard, bukan 5 menit atau 1 jam?**  
> **A:** 15 menit adalah granularitas yang seimbang: cukup halus untuk mendeteksi lonjakan mendadak (seperti lonjakan pasca-hujan), namun cukup kasar untuk mengurangi noise visual dari fluktuasi detik-ke-detik. 1 jam terlalu agregat untuk respon cepat; 5 menit terlalu "noisy" untuk identifikasi tren yang bermakna.

**Q2: Apakah lonjakan pada 14.45 murni pelanggaran nyata atau ada kontribusi dari false positive model?**  
> **A:** Tidak dapat dipastikan tanpa validasi ground truth. Namun filter berlapis (IoA + N-Frame + deduplikasi) yang sudah mereduksi 11.172 → 57 deteksi membuat kemungkinan false positive masif sangat rendah. Lonjakan yang berkorelasi dengan kondisi lapangan (hujan + pergantian kelas) juga mendukung bahwa ini adalah pelanggaran nyata.

---

#### §4.3.3.2 Pola Akumulasi Harian dan Identifikasi Jam Tersibuk

##### Poin-Poin Kunci

- **Total pelanggaran tercatat:** 113 kejadian dalam 11 jam operasional.
- **Pola distribusi: Bimodal** — dua puncak utama (pagi dan sore), minim di tengah hari.
- **Top 5 jam tersibuk:**

| Rank | Jam | Jumlah | % dari Total |
|------|-----|--------|--------------|
| 1 | **15.00 WIB** | **23 kejadian** | **20,4%** |
| 2 | 14.00 WIB | 19 kejadian | 16,8% |
| 3 | 08.00 WIB | 18 kejadian | 15,9% |
| 4–5 | (sore lain) | < 10 | < 9% |

- **Pukul 14.00–15.00 WIB** menyumbang 37,2% total pelanggaran harian — dalam hanya 2 jam dari 11 jam operasional.
- **Faktor situasional teridentifikasi:** Hujan lebat + transisi kelas sore.
- **Implikasi operasional:** Unit pengamanan dapat memfokuskan patroli pada rentang 14.00–15.30 WIB.

##### Pertanyaan Kritis & Jawaban

**Q1: Apakah distribusi bimodal ini konsisten setiap hari atau hanya pada hari pengujian?**  
> **A:** Data hanya dari satu hari pengujian — belum bisa diklaim sebagai pola yang konsisten. Agar klaim tentang distribusi bimodal valid secara statistik, diperlukan data minimal 2–4 minggu operasional untuk mengontrol efek hari dalam seminggu, cuaca, dan jadwal perkuliahan. Ini adalah keterbatasan generalisasi yang perlu diakui eksplisit dalam laporan.

**Q2: Bagaimana sistem ini dapat digunakan untuk alokasi patroli yang lebih efisien?**  
> **A:** Data jam tersibuk dapat dijadikan basis **jadwal patroli berbasis risiko** (*risk-based patrol scheduling*): alokasi personel terbanyak pada 14.00–15.30 WIB. Pada jam-jam sepi (09.00–12.00), patroli otomatis berbasis CCTV dapat berjalan tanpa intervensi manusia. Ini menggeser paradigma dari *reactive* (setelah pelanggaran) ke *predictive prevention*.

---

#### §4.3.3.3 Matriks Temporal dan Pemetaan Anomali Kepadatan

##### Poin-Poin Kunci

- **Panel:** Heatmap "Jam × Kuartal 15 Menit" — resolusi paling granular dalam sistem.
- **Temuan heatmap:**
  - Warna merah pekat pada **14:45–15:15 WIB** (area kerawanan ekstrem / *blind spot*).
  - **17 kejadian** pada 14:45–15:00 WIB.
  - **16 kejadian** pada 15:00–15:15 WIB.
  - Total **33 kejadian dalam 30 menit** = ~29% total pelanggaran harian.
- **Area aman:** Jam 11.00 dan 16.00 WIB — intensitas mendekati nol.
- **Korelasi cuaca:** Puncak 14:45–15:15 bersamaan dengan hujan reda + keluarnya mahasiswa kelas sore.

##### Pertanyaan Kritis & Jawaban

**Q1: Apa keunggulan heatmap temporal dibanding bar chart per jam biasa?**  
> **A:** Heatmap temporal memberikan dimensi kedua (kuartal 15 menit) yang tidak terlihat dari aggregasi per jam. Dari bar chart, pukul 14.00 dan 15.00 terlihat sebagai dua jam yang "ramai secara keseluruhan". Dari heatmap, terlihat bahwa risiko sebenarnya terkonsentrasi pada **kuartal :45 dan :00** — informasi presisi tinggi ini tidak dapat diperoleh dari bar chart jam-an.

**Q2: Bagaimana temuan 33 kejadian dalam 30 menit dapat dimanfaatkan untuk sistem early warning?**  
> **A:** Sistem dapat dikonfigurasi dengan **threshold alert**: jika dalam 15 menit terakhir kejadian >10, kirim notifikasi ke grup WhatsApp/Telegram petugas. Berdasarkan pola heatmap, threshold ini akan aktif secara prediktif pada rentang 14:30–15:30 WIB — memberikan waktu bagi petugas untuk bersiap sebelum puncak terjadi.

---

#### §4.3.3.4 Evaluasi Stabilitas Inferensi AI dan Infrastruktur Komputasi

##### Poin-Poin Kunci

- **Durasi pemantauan:** 11 jam operasional real-world.
- **Stabilitas model AI (confidence):**
  - Rata-rata confidence sepanjang hari: **79,9%**
  - Minimum confidence: **51,2%** (tidak ada drop-off ekstrem)
  - Tidak ada *model drift* saat kepadatan tinggi (jam 14.00–15.00).
- **Stabilitas infrastruktur (latency):**
  - Rata-rata latency pemrosesan: **49 ms**
  - Maksimum latency: **124 ms** (pada beban puncak 23 kejadian/jam)
  - Tidak ada *bottleneck* yang berarti selama lonjakan data.
- **Kesimpulan:** Pipeline Kafka + Spark mampu menangani data spike secara asinkron tanpa sistem failure.

##### Pertanyaan Kritis & Jawaban

**Q1: Mengapa rata-rata confidence (79,9%) lebih rendah dari precision model (87,5%) yang dilaporkan di §4.1.4?**  
> **A:** Metrik yang berbeda mengukur hal yang berbeda. Precision 87,5% adalah evaluasi **set-level** — berapa persentase prediksi yang benar di seluruh test set. Confidence 79,9% adalah **per-detection score** — rata-rata keyakinan model pada setiap deteksi individual dalam kondisi operasional real. Dalam kondisi lapangan (variasi cahaya, oklusi, hujan), confidence per-deteksi memang lebih rendah dari kondisi test set yang terstandar.

**Q2: Apakah latensi maksimum 124ms pada beban puncak masih dapat diterima untuk operasional near real-time?**  
> **A:** Ya. 124ms adalah latensi per-frame processing, bukan latensi end-to-end dari event ke dashboard. Pada skenario 23 kejadian/jam (0,38 kejadian/menit), sistem tidak dalam tekanan komputasi tinggi — lonjakan latensi ini lebih disebabkan oleh variasi sistem operasi (memory pressure, CPU scheduling) daripada bottleneck pipeline murni.

**Q3: Apa yang dimaksud dengan "tidak ada model drift" dan bagaimana cara memverifikasinya secara lebih formal?**  
> **A:** Model drift terjadi ketika distribusi input berubah jauh dari distribusi training, menyebabkan akurasi turun secara gradual. Verifikasi informal dilakukan dengan mengamati confidence tidak turun signifikan sepanjang hari. Verifikasi formal memerlukan *ground truth labeling* pada sampel frame dari setiap jam dan menghitung precision/recall per jam — yang belum dilakukan dalam studi ini.

---

## Ringkasan Eksekutif Seluruh Bab IV

| Aspek | Capaian Kunci | Status |
|-------|--------------|--------|
| Model YOLOv8 | mAP@50 = 91,4% (val), 90,0% (test) | ✅ Operasional |
| Dataset | 390 citra → 856 sampel (3× augmentasi) | ✅ Memadai untuk purwarupa |
| Pipeline | 18,9 FPS, 53ms latency, CPU-only | ✅ Memenuhi target CCTV kampus |
| ByteTrack | 134 objek unik, stabil hingga 11 simultaneous | ✅ Stabil |
| Filter funnel | 11.172 → 57 events (retensi 0,51%) | ✅ Efektif menekan false positive |
| Kafka | 100% delivery, 11.485 msg/s, 2,65ms latency | ✅ Kapasitas jauh di atas kebutuhan |
| Spark Streaming | Semua batch <10s, near real-time | ✅ Sesuai spesifikasi |
| Data Mart | 113 pelanggaran/11 jam, star schema PostgreSQL | ✅ Siap sebagai DSS |
| Temuan utama lapangan | Puncak risiko 14:45–15:15 WIB (33 kejadian/30 menit) | 🎯 Actionable insight |

### Gap & Rekomendasi untuk Iterasi Berikutnya

1. **Laporkan mAP@50-95** — melengkapi metrik evaluasi dengan standar COCO yang lebih ketat.
2. **Evaluasi MOT formal** (MOTA/HOTA/IDF1) untuk klaim kualitas ByteTrack yang terverifikasi.
3. **Uji multi-kamera simultan** — validasi skalabilitas pipeline di skenario real deployment.
4. **Augmentasi kondisi hujan** — tambahkan rain streak/fog overlay untuk meningkatkan robustness di kondisi cuaca yang terbukti jadi trigger lonjakan pelanggaran.
5. **Pengujian durasi lebih panjang** (minimal 2 minggu) untuk memvalidasi pola bimodal distribusi pelanggaran.
6. **Implementasi alerting otomatis** — Grafana + Telegram/WhatsApp webhook untuk mewujudkan fungsi DSS yang lebih proaktif.

---

*Dibuat secara otomatis dari `docs/DRAFT/4-hasil-pembahasan.tex` — diperkuat dengan sitasi Aboah et al. (2023), Zhang et al. ECCV (2022), Oksuz et al. (2020), Zaharia et al. (2018), Kleppmann (2017).*
