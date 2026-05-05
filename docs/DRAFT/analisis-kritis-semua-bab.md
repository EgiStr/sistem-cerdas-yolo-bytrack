# Analisis Kritis & Pertanyaan Penguji — Semua Bab Draft
**Proyek:** ITERA Smart Sentinel  
**Cakupan:** BAB 1–4  
**Legenda:** 🔴 KRITIS · 🟡 SEDANG · 🟢 MINOR

---

## BAB 1 — Pendahuluan: Masalah Penulisan

| # | Tingkat | Lokasi | Masalah |
|---|---------|--------|---------|
| 1 | 🔴 | Batasan poin 4 | Tulis "periode 5 Februari" tanpa tahun. Bab 3 menyebut 2025. Harus konsisten. |
| 2 | 🔴 | Batasan poin 2 | Klaim "analisis historis" bertentangan dengan dasbor Grafana yang menampilkan data real-time (<10 detik). |
| 3 | 🟡 | Latar Belakang §4 | Sitasi `liu2025vehicle` (UA-DETRAC, kendaraan kecil) digeneralisasi untuk kasus deteksi helm gerbang kampus — konteks berbeda. |
| 4 | 🟡 | Rumusan vs Tujuan poin 3 | Rumusan: "data mart". Tujuan: "data mart sebagai bagian dari data warehouse". Framing tidak konsisten. |
| 5 | 🟢 | Struktur | `\section{Manfaat Penelitian}` dikomentari — umumnya wajib dalam skripsi formal. |

### Pertanyaan Kritis BAB 1

**Q1.1 🔴 — Batasan poin 2 menyebut "analisis historis", tapi Grafana menampilkan data real-time. Mana yang benar?**
> Keduanya benar dalam konteks berbeda. Sistem memiliki dua mode: *(a) real-time monitoring* via Grafana (latensi <20 detik) dan *(b) analisis historis* via query agregat. Batasan yang lebih tepat: "Sistem tidak dirancang sebagai enforcement otomatis, melainkan sebagai Decision Support System yang menggabungkan pemantauan real-time dan analisis historis."

**Q1.2 🔴 — Hanya satu hari data (5 Feb). Seberapa valid generalisasi "pola pelanggaran kampus"?**
> Tidak valid secara statistik sebagai pola representatif. Satu hari menghasilkan *snapshot* kondisi spesifik (cuaca, jadwal, hari dalam seminggu). Temuan Bab 4 adalah **studi kasus satu hari**, bukan generalisasi pola. Minimal 2–4 minggu data diperlukan untuk mengklaim distribusi bimodal sebagai pola konsisten.

**Q1.3 🟡 — Rumusan masalah tidak mencantumkan evaluasi throughput/latency. Mengapa metrik ini muncul di Bab 4?**
> Gap antara rumusan masalah dan cakupan aktual. Evaluasi performa pipeline seharusnya masuk sebagai sub-poin Rumusan Masalah ke-2: *"...dan bagaimana mengukur efisiensi pipeline melalui throughput dan latensi?"*

**Q1.4 🟡 — Mengapa YOLOv8, bukan YOLOv9/v11 yang lebih baru?**
> YOLOv8 (Ultralytics, Jan 2023) dipilih karena: (1) ekosistem Python matang, (2) dukungan fine-tuning dataset kustom tanpa konfigurasi kompleks, (3) sudah teruji pada helmet detection sejenis [Aboah et al., 2023], (4) kompatibel langsung dengan ByteTrack via library `supervision`. YOLOv11 muncul setelah penelitian dirancang. Perbandingan versi YOLO sudah dibatasi secara eksplisit di Batasan poin 3.

**Q1.5 🟡 — Apa kontribusi konkret penelitian ini untuk "smart campus" ITERA?**
> Penelitian memberikan **satu komponen** dari ekosistem smart campus: sistem deteksi helm berbasis computer vision dengan pipeline analitik data. Kontribusinya spesifik: menghasilkan data kuantitatif pelanggaran helm (waktu, lokasi, frekuensi) yang sebelumnya tidak tersedia, untuk mendukung keputusan berbasis data oleh UPT K3L.

---

## BAB 2 — Tinjauan Pustaka: Masalah Penulisan

| # | Tingkat | Lokasi | Masalah |
|---|---------|--------|---------|
| 1 | 🔴 | §2.1 kalimat 1 | Teks: "lima penelitian". Tabel hanya berisi **4 baris**. Faktual salah. |
| 2 | 🔴 | §2.1 kalimat 2–3 | "evaluasi kinerja simpang" — tidak relevan dengan topik helm. Sisa copy-paste. |
| 3 | 🟡 | §2.2.1 `\cite{marz2015big}` | Marz (2015) membahas Lambda Architecture, bukan mendefinisikan 5V Big Data. Sitasi mismatch. |
| 4 | 🟡 | §2.2.1 Velocity | "target latensi ≤ 2 detik" tidak ada di Bab 3/4. Spark micro-batch = 10 detik. Klaim tidak terverifikasi. |
| 5 | 🟡 | §2.2.3 YOLO | Hanya menjelaskan YOLO v1. Penjelasan YOLOv8 (C2f, anchor-free, DFL, decoupled head) semua **dikomentari**. |
| 6 | 🟡 | §2.2.4 ByteTrack | Metrik evaluasi MOT (MOTA, HOTA, IDF1) dikomentari → Bab 4 tidak mengukurnya → klaim "stabil" tidak terukur formal. |
| 7 | 🟢 | §2.2.9 | "Idealnya sub-second" — Spark micro-batch 10 detik jauh di atas sub-second. Kontradiksi teori vs implementasi. |

### Pertanyaan Kritis BAB 2

**Q2.1 🔴 — Tabel penelitian terdahulu hanya 4 baris tapi teks menyebut "lima penelitian". Mana yang benar?**
> Kesalahan penulisan. Tabel berisi 4 penelitian. "lima" harus diubah ke "empat". Atau, tambahkan satu penelitian kelima yang relevan — misalnya Deshpande et al. (2025) tentang helmet detection YOLOv8 di skenario lalu lintas kompleks (sudah disitasi di Bab 4 sebagai `deshpande2025helmetcv`).

**Q2.2 🔴 — Bab 2 hanya menjelaskan YOLO v1, tapi sistem menggunakan YOLOv8. Apa bedanya?**
> Perbedaan fundamental: (1) **Loss** — v1 sum-squared error; v8 Distribution Focal Loss (DFL) untuk distribusi probabilitas koordinat bbox; (2) **Anchor** — v1/v3/v5 anchor-based; v8 anchor-free; (3) **Backbone** — v8 modul C2f menggantikan C3; (4) **Head** — v8 decoupled head (cabang terpisah klasifikasi, regresi, confidence) mengurangi interferensi gradien. Penjelasan v1 hanya memberi intuisi dasar, bukan fondasi arsitektur yang benar-benar digunakan.

**Q2.3 🟡 — Mengapa ByteTrack dipilih vs SORT atau DeepSORT?**
> SORT: hanya asosiasikan high-confidence detection, rentan ID switch saat oklusi. DeepSORT: tambahkan ReID CNN (appearance features) — lebih akurat tapi overhead komputasi tinggi, tidak cocok CPU. ByteTrack [Zhang et al., ECCV 2022]: asosiasi dua tahap (high + low confidence) tanpa ReID → stabilitas oklusi tanpa overhead. Untuk sistem CPU-only dengan target real-time, ByteTrack adalah trade-off terbaik.

**Q2.4 🟡 — Target latensi "≤ 2 detik" disebutkan di Bab 2, tapi Spark micro-batch = 10 detik. Apakah sistem gagal memenuhi target?**
> Target 2 detik tidak pernah diformalisasikan sebagai spesifikasi desain di Bab 3. Latensi yang dicapai perlu dibedakan: edge processing (53ms) ✅, Kafka (2.65ms) ✅, Spark micro-batch (≤10 detik) ❌ jika dibandingkan target 2 detik. Sistem mencapai *near real-time* (10–20 detik end-to-end). Framing "near real-time" lebih akurat dan harus konsisten digunakan, bukan "real-time".

**Q2.5 🟡 — Kappa vs Lambda Architecture — mengapa Kappa lebih tepat untuk kasus ini?**
> Kappa menghapus batch layer; semua data diproses satu stream pipeline. Tepat untuk kasus ini karena: (1) volume data tidak masif (satu kamera, event sedikit/detik), (2) analitik utama berbasis event stream, (3) tim kecil — satu codebase lebih maintainable. Lambda lebih cocok jika diperlukan batch analytics kompleks atas data historis multi-tahun dari banyak kamera.

**Q2.6 🟢 — Apa perbedaan data mart dan data warehouse? Yang dibangun di sini yang mana?**
> Data warehouse: repositori multi-sumber, multi-subjek, untuk seluruh organisasi. Data mart: subset satu domain/departemen. Yang dibangun adalah **data mart** (bukan warehouse penuh): satu domain (helm), satu kamera, tiga tabel dimensi. Menyebutnya "bagian dari data warehouse" di Tujuan Penelitian BAB 1 adalah aspirasi jangka panjang, bukan deskripsi implementasi saat ini.

---

## BAB 3 — Metodologi: Masalah Penulisan

| # | Tingkat | Lokasi | Masalah |
|---|---------|--------|---------|
| 1 | 🔴 | §3.3.c vs §4.2.3 | **IoA threshold 0.3 (Bab 3) ≠ 0.2 (Bab 4)**. Inkonsistensi parameter faktual. |
| 2 | 🔴 | §3.1 Hardware | GPU: "AMD Radeon Integrated" → training 300 epoch dilakukan CPU-only. Tidak dijelaskan durasi training atau alasan tidak pakai GPU cloud. |
| 3 | 🟡 | §3.3.b ByteTrack | Buffer "60 frame ≈2.4 detik pada **25 FPS**" — sistem berjalan 18.9 FPS. Pada 18.9 FPS, 60 frame = 3.17 detik. |
| 4 | 🟡 | §3.4.1 | Hanya 1 kalimat untuk metodologi pelatihan. Tidak ada: learning rate, batch size, optimizer, warmup, early stopping. |
| 5 | 🟡 | §3.4 kalimat 1 | "**Section** ini menjelaskan..." — kata Inggris dalam kalimat Bahasa Indonesia. |
| 6 | 🟡 | §3.3 / §3.5 | Tidak ada protokol verifikasi ground truth untuk 57 events yang tercatat. |
| 7 | 🟢 | §3.2 | Data training dan data evaluasi operasional bersumber dari rekaman hari yang sama — risiko data leakage tidak dibahas. |

### Pertanyaan Kritis BAB 3

**Q3.1 🔴 — IoA threshold di Bab 3 adalah 0.3, di Bab 4 adalah 0.2. Nilai mana yang benar-benar dipakai?**
> Harus dicek di kode sumber `producer.py`. Nilai yang ada di kode adalah yang benar. Threshold lebih rendah (0.2) lebih permisif — meloloskan lebih banyak deteksi. Threshold 0.3 lebih ketat. Perbedaan ini berdampak langsung pada jumlah events yang tercatat (57 events bisa berbeda jika threshold berubah). Inkonsistensi ini harus dikoreksi sebelum sidang.

**Q3.2 🔴 — Training 300 epoch menggunakan CPU-only. Berapa lama? Mengapa tidak pakai GPU cloud?**
> Training YOLOv8s pada ~699 gambar × 300 epoch di CPU: estimasi **8–24 jam**. GPU cloud gratis tersedia (Google Colab T4: ~15–30 menit; Kaggle P100: 30 jam/minggu). Keterbatasan ini harus dijelaskan secara transparan sebagai keterbatasan penelitian. Jika training memang dilakukan CPU, hasilnya valid tapi ini adalah bottleneck yang perlu diakui.

**Q3.3 🟡 — Mengapa YOLOv8s (small), bukan nano atau medium?**
> YOLOv8s adalah kompromi akurasi-kecepatan yang tepat untuk deployment CPU-only: lebih akurat dari nano (terutama untuk objek kecil seperti kepala pengendara), lebih cepat dari medium/large. Pilihan ini logis tapi seharusnya ada justifikasi eksplisit di metodologi, bukan hanya menyebut "YOLOv8s" tanpa alasan.

**Q3.4 🟡 — Data training dan data evaluasi berasal dari rekaman yang sama (5 Feb). Apakah ada risiko data leakage?**
> Ada risiko potensial. Mitigasi yang harus dilakukan: (1) pastikan frame dalam train/val/test set tidak tumpang tindih secara temporal dengan segmen video untuk evaluasi pipeline; (2) idealnya, evaluasi pipeline menggunakan rekaman dari hari berbeda. Tanpa klarifikasi ini, performa Bab 4 mungkin lebih optimistis dari kondisi deployment nyata.

**Q3.5 🟡 — Confidence threshold YOLOv8 = 0.25. Mengapa dipilih nilai ini, bukan 0.5?**
> 0.25 adalah default Ultralytics, dipilih agar ByteTrack menerima lebih banyak deteksi (termasuk low-confidence) untuk asosiasi dua tahap. Filter downstream (IoA + N-Frame) bertugas menyaring false positive. Namun tidak ada ablation study yang menunjukkan sensitivitas sistem terhadap perubahan nilai ini — kelemahan metodologi yang perlu diakui.

**Q3.6 🟢 — Bagaimana protokol verifikasi 57 events yang tercatat sebagai pelanggaran?**
> Tidak ada protokol yang dijelaskan. Seharusnya: ambil sampel acak 10–20% dari 57 events, tonton segmen video aslinya, dan hitung berapa yang benar-benar adalah pelanggaran helm (true positive rate pipeline). Tanpa ini, sistem hanya dapat melaporkan "57 events yang memenuhi semua kriteria filter", bukan "57 pelanggaran yang terverifikasi."

---

## BAB 4 — Hasil & Pembahasan: Masalah Penulisan

| # | Tingkat | Lokasi | Masalah |
|---|---------|--------|---------|
| 1 | 🔴 | §4.1.4 | **mAP@50-95 tidak dilaporkan** meski Bab 2 menyatakan standar COCO menggunakan mAP@[0.50:0.95]. |
| 2 | 🔴 | §4.2.3 | IoA threshold 0.2 di tabel — inkonsistensi dengan Bab 3 (0.3). |
| 3 | 🟡 | §4.2.2 | Klaim "stabil" hanya didukung statistik deskriptif (134 entitas, 419 frame). Tidak ada MOTA/HOTA/IDF1. |
| 4 | 🟡 | §4.2.3 + §4.3.1 | 57 events tidak diverifikasi manual → precision pipeline keseluruhan tidak terukur. |
| 5 | 🟡 | §4.3.3.4 | "Tidak ada model drift" diklaim dari 11 jam satu hari. Model drift memerlukan data multi-periode untuk dideteksi. |
| 6 | 🟡 | §4.3.3.2 | "Distribusi bimodal" diklaim dari satu hari data. Overgeneralisasi statistik. |
| 7 | 🟢 | §4.3.3.4 | "Batas kegagalan sistem" disebutkan tapi tidak pernah didefinisikan nilainya di Bab 3. |

### Pertanyaan Kritis BAB 4

**Q4.1 🔴 — Mengapa mAP@50-95 tidak dilaporkan padahal standar COCO (yang dikutip di Bab 2) menggunakannya?**
> Gap pelaporan yang harus diakui. mAP@50-95 tidak dilaporkan kemungkinan karena nilainya jauh lebih rendah dari mAP@50 (biasanya ~40–55% dari nilai mAP@50). Estimasi: jika mAP@50 = 90%, maka mAP@50-95 mungkin ~50–60%. Metrik ini harus dihitung dan dilaporkan untuk konsistensi dengan standar yang dideklarasikan di tinjauan pustaka.

**Q4.2 🔴 — Bagaimana bisa mengklaim 57 events adalah pelanggaran nyata tanpa verifikasi ground truth?**
> Klaim yang lebih akurat: "57 events memenuhi semua kriteria filter yang ditetapkan." Kebenaran aktualnya tidak diketahui tanpa validasi manual. Harus dilakukan: tonton sampel video, hitung true positive rate pipeline. Ini adalah evaluasi kritis yang hilang dari Bab 4.

**Q4.3 🟡 — AP DRIVER_HELMET (87%) lebih rendah dari DRIVER_NO_HELMET (90%). Mengapa helm yang lebih visual justru lebih sulit dideteksi?**
> Helm memiliki variasi visual ekstrem: ratusan model, warna, material, visor/non-visor, full-face/half-face, glare dari permukaan polos. Sebaliknya "tanpa helm" lebih konsisten: kepala/rambut dengan variasi terbatas. Ini mendukung temuan: fitur "tidak berhelm" lebih mudah dipelajari meski distribusi data training hampir sama (730 vs 718 sampel).

**Q4.4 🟡 — 18.9 FPS di CPU. Cukupkah untuk deployment nyata?**
> Untuk CCTV 15 FPS: sudah cukup. Untuk CCTV 30 FPS: ada frame drop ~37% → beberapa frame tidak dianalisis → potensi tracking gap kendaraan cepat. Untuk deployment produksi, GPU entry-level (GTX 1650) direkomendasikan untuk mencapai >100 FPS. CPU-only adalah batasan prototype, bukan standar deployment.

**Q4.5 🟡 — Lonjakan 14:45–15:15 dikaitkan dengan "hujan" dan "pergantian kelas". Adakah data yang memverifikasi ini?**
> Tidak ada data cuaca (BMKG) atau jadwal kuliah yang dikutip. Ini adalah inferensi kualitatif berbasis observasi lapangan — hipotesis yang masuk akal, bukan temuan terverifikasi. Untuk memperkuat klaim: (1) data curah hujan BMKG tanggal 5 Feb 2025 pukul 14–15, (2) jadwal kuliah ITERA yang menunjukkan kelas berakhir ~15.00 WIB.

**Q4.6 🟡 — Kafka mencapai 11.485 pesan/detik saat pengujian 500 events simultan. Apakah ini representatif untuk beban operasional nyata?**
> Tidak sepenuhnya. 500 events simultan adalah stress test sintetis. Beban operasional nyata: ~57 events dalam 3.001 frame ≈ 0.019 events/frame — jauh lebih ringan. Throughput 11.485 msg/detik membuktikan kapasitas Kafka jauh melebihi kebutuhan, tapi bukan representasi beban nyata. Pengujian endurance (24 jam kontinu, 4+ kamera simultan) lebih relevan untuk validasi produksi.

**Q4.7 🟡 — Mengapa N=3 untuk filter temporal? Adakah justifikasi empiris?**
> Tidak ada justifikasi empiris. N=3 adalah pilihan heuristik. Pada 18.9 FPS, N=3 ≈ 0.16 detik — window sangat singkat. Idealnya ada ablation study: bandingkan N=3, N=5, N=10 dan ukur trade-off antara jumlah events yang dikonfirmasi vs. false positive rate. Tanpa eksperimen ini, N=3 tidak dapat diklaim optimal.

**Q4.8 🟢 — Confidence rata-rata 79.9% selama 11 jam diklaim sebagai "tidak ada model drift". Apa sebenarnya yang dibuktikan metrik ini?**
> Hanya membuktikan **stabilitas intra-sesi**: model berperilaku konsisten selama 11 jam kondisi yang relatif sama. Yang TIDAK dibuktikan: drift jangka panjang (minggu/bulan), generalisasi ke kamera berbeda, atau performa pada kondisi yang belum dilihat (malam hari, hujan lebat). Frasa yang lebih akurat: "Model menunjukkan stabilitas inferensi selama sesi pengujian 11 jam."

---

## Inkonsistensi Lintas Bab

| # | Inkonsistensi | Bab 1 | Bab 2 | Bab 3 | Bab 4 |
|---|---------------|-------|-------|-------|-------|
| 1 | **IoA Threshold** | — | — | ≥ **0.3** | ≥ **0.2** |
| 2 | **Tanggal Data** | "5 Februari" | — | "5 Feb **2025**" | — |
| 3 | **FPS Referensi** | — | — | **25 FPS** (buffer calc) | **18.9 FPS** (aktual) |
| 4 | **Jumlah Penelitian Terdahulu** | — | "**lima**" (teks) | — | — (tabel: **4**) |
| 5 | **Target Latensi** | — | "≤ **2 detik**" | tidak disebutkan | **10–20 detik** end-to-end |
| 6 | **Framing sistem** | "analisis **historis**" | — | — | **real-time dashboard** |
| 7 | **Evaluasi MOT** | — | MOTA dikomentari | tidak ada | tidak dilakukan |
| 8 | **mAP standar** | — | "mAP@[0.50:0.95]" | — | hanya mAP@**50** |

---

## Ringkasan: 10 Perbaikan Paling Mendesak Sebelum Sidang

1. 🔴 **Koreksi IoA threshold** — pilih 0.2 atau 0.3, konsisten di semua bab dan kode.
2. 🔴 **Perbaiki "lima penelitian"** di §2.1 menjadi "empat" atau tambahkan penelitian kelima.
3. 🔴 **Hapus "evaluasi kinerja simpang"** dari §2.1 — tidak relevan dengan topik helm.
4. 🔴 **Laporkan mAP@50-95** di §4.1.4 untuk memenuhi standar COCO yang dideklarasikan di Bab 2.
5. 🔴 **Lengkapi tanggal** di Batasan Penelitian poin 4 — tambahkan "2025".
6. 🟡 **Tambahkan penjelasan YOLOv8** di Bab 2 (aktifkan konten yang dikomentari tentang C2f, anchor-free, DFL).
7. 🟡 **Lengkapi §3.4.1** dengan hyperparameter training: learning rate, batch size, optimizer, durasi training.
8. 🟡 **Klarifikasi framing latensi** — ganti "real-time" dengan "near real-time (10–20 detik end-to-end)" secara konsisten.
9. 🟡 **Akui keterbatasan satu hari data** secara eksplisit di §4.3.3 — hindari klaim "pola bimodal" sebagai representasi umum.
10. 🟡 **Verifikasi ground truth** untuk sampel events yang tercatat — sertakan true positive rate pipeline di Bab 4.

---

*Dibuat dari analisis lintas bab: 1-pendahuluan.tex · 2-tinjauan-pustaka.tex · 3-metodologi-penelitian.tex · 4-hasil-pembahasan.tex*
