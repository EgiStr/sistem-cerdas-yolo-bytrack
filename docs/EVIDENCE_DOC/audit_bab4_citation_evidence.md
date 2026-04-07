# Audit Sitasi Bab 4 (Hasil dan Pembahasan) - Revisi Pasca Remediasi

## 1) Ringkasan eksekutif
- Scope audit: Bab 4 pada [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex).
- Jumlah key sitasi yang dipakai di Bab 4 (unik): 6 key.
- Integritas key Bab 4: `missing_in_bib = 0`, `duplicate_keys = 0`.
- Perbaikan utama telah diterapkan:
  - sitasi lemah pada klaim tracking (sekitar baris 411) sudah diganti ke paper ByteTrack ECCV,
  - klaim augmentasi kini mengacu ke survey augmentasi yang memiliki full-text OA,
  - klaim performa YOLOv8 pada konteks pelanggaran helm kini mengacu ke studi yang evidencenya tersedia,
  - klaster semantic duplicate global terpilih sudah dibersihkan dari `.bib` sesuai konfirmasi pengguna.
- Risiko residual: tidak ada klaim prioritas Bab 4 yang tersisa pada status `unsupported` atau `unverifiable`, namun validasi lintas-akses publisher tetap diperlukan bila menambah sumber baru di luar daftar aktif.

## 2) Temuan (urut severity)

### Rendah
1. **MCP `download_with_fallback` sedang tidak stabil untuk sebagian DOI**
- Lokasi dampak: proses penambahan referensi penguat klaim latensi edge.
- Penjelasan: beberapa percobaan retrieval DOI edge analytics mengembalikan error internal (`'int' object has no attribute 'strip'`) atau blok akses publisher (403/418).
- Dampak: penguatan Bab 4 difokuskan ke klaim yang bisa diverifikasi penuh terlebih dahulu.

### Rendah
2. **Masih ada entry metadata-only di bibliografi global, tetapi tidak lagi menjadi sitasi aktif utama Bab 4**
- Key global yang pernah bermasalah akses publisher: `amin2022traffic`, `zheng2023improved`, `doriausta2025intelligent`, `alghamdi2023vehicle`.
- Status terbaru: keempat key tersebut tidak lagi dipakai pada klaim inti Bab 4 yang diaudit dalam revisi ini.

## 3) Tabel audit integritas sitasi

| Metrik | Nilai | Catatan |
|---|---:|---|
| Sitasi unik di Bab 4 (`cited_in_text`) | 6 | `oksuz2020imbalance`, `johnson2019imbalance`, `shorten2019survey`, `aboah2023helmet`, `redmon2016you`, `zhang2022bytetrack_eccv` |
| Kemunculan `\\cite{...}` di Bab 4 | 8 | Beberapa key dipakai berulang lintas paragraf |
| Entry di `pustaka.bib` (`present_in_bib`) | 136 | setelah cleanup semantic duplicate terpilih |
| Ghost citation A (dipakai di teks tapi tidak ada di bib) | 0 | Lolos gate minimum |
| Duplicate key persis | 0 | Tidak ditemukan key duplikat persis |
| Semantic duplicate (global, klaster terpilih) | dibersihkan | sesuai konfirmasi pengguna |

## 4) Tabel evidence (Bab 4, kondisi terbaru)

| Key | Lokasi Klaim di Bab 4 | Evidence Source | Status | Catatan |
|---|---|---|---|---|
| oksuz2020imbalance | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L37), [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L78), [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L138) | [evidence/mcp_markdown/oksuz2020imbalance.md](evidence/mcp_markdown/oksuz2020imbalance.md#L49) | supported | Sumber mendukung dampak imbalance dan scale imbalance terhadap performa deteksi. |
| johnson2019imbalance | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L37) | [evidence/mcp_markdown/johnson2019imbalance.md](evidence/mcp_markdown/johnson2019imbalance.md#L24) | supported | Survey menjelaskan model cenderung bias ke kelas mayoritas dan dapat mengabaikan kelas minoritas pada imbalance ekstrem. |
| shorten2019survey | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L67) | [evidence/mcp_markdown/shorten2019survey.md](evidence/mcp_markdown/shorten2019survey.md#L26) | supported | Survey menegaskan augmentasi sebagai solusi data-space untuk mengurangi overfitting serta memuat teknik transformasi geometris/fotometrik. |
| aboah2023helmet | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L116) | [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md#L5) | supported | Studi spesifik YOLOv8 untuk deteksi pelanggaran helm real-time dan melaporkan metrik kinerja. |
| redmon2016you | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L260) | [evidence/mcp_markdown/redmon2016you.md](evidence/mcp_markdown/redmon2016you.md#L10) | supported | Mendukung formulasi deteksi sebagai regresi dan karakter real-time YOLO. |
| zhang2022bytetrack_eccv | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L411), [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L510) | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15) | supported | Didukung kuat untuk klaim asosiasi lintas frame dan bahwa penambahan tracking tidak menambah beban komputasi signifikan di pipeline. |

## 5) Log alur PDF -> Markdown (tambahan/remediasi)

| Key | Discovery/DOI | Download Result | Convert Result | Output |
|---|---|---|---|---|
| shorten2019survey | OA ditemukan | sukses | sukses | [evidence/pdfs/shorten2019survey.pdf](evidence/pdfs/shorten2019survey.pdf), [evidence/mcp_markdown/shorten2019survey.md](evidence/mcp_markdown/shorten2019survey.md) |
| johnson2019imbalance | Discovery via MCP (`search_papers` + DOI) | sukses (`download_semantic`) | sukses | [evidence/pdfs/semantic_DOI:10.1186_s40537-019-0192-5.pdf](evidence/pdfs/semantic_DOI:10.1186_s40537-019-0192-5.pdf), [evidence/mcp_markdown/johnson2019imbalance.md](evidence/mcp_markdown/johnson2019imbalance.md) |
| aboah2023helmet | tersedia evidence markdown | sudah tersedia | sudah tersedia | [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md) |
| zhang2022bytetrack_eccv | tersedia evidence markdown | sudah tersedia | sudah tersedia | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md) |
| amin2022traffic (legacy) | DOI terdeteksi | gagal validasi final (403 + mismatch artifact) | tidak dipakai untuk klaim final Bab 4 | [evidence/mcp_markdown/amin2022traffic.md](evidence/mcp_markdown/amin2022traffic.md) |

## 6) Claim table manual (line-evidence)

| Klaim di Bab 4 | Key | Evidence Verbatim (manual) | Line Evidence | Status |
|---|---|---|---|---|
| Augmentasi membantu mengurangi overfitting dan meningkatkan robustness data visual. | shorten2019survey | "...Data Augmentation, a data-space solution..." dan pembahasan "avoid overfitting" serta teknik geometris/fotometrik. | [evidence/mcp_markdown/shorten2019survey.md](evidence/mcp_markdown/shorten2019survey.md#L26), [evidence/mcp_markdown/shorten2019survey.md](evidence/mcp_markdown/shorten2019survey.md#L33) | supported |
| Ketidakseimbangan (termasuk variasi skala) berdampak buruk pada performa deteksi jika tidak ditangani. | oksuz2020imbalance | "...an imbalance problem has adverse effects on the final detection performance..." dan definisi scale imbalance saat objek punya variasi skala. | [evidence/mcp_markdown/oksuz2020imbalance.md](evidence/mcp_markdown/oksuz2020imbalance.md#L49), [evidence/mcp_markdown/oksuz2020imbalance.md](evidence/mcp_markdown/oksuz2020imbalance.md#L72) | supported |
| Pada imbalance tinggi, model cenderung bias ke kelas mayoritas dan dapat mengabaikan kelas minoritas. | johnson2019imbalance | "...most learners will exhibit bias towards the majority class, and in extreme cases, may ignore the minority class altogether." | [evidence/mcp_markdown/johnson2019imbalance.md](evidence/mcp_markdown/johnson2019imbalance.md#L24), [evidence/mcp_markdown/johnson2019imbalance.md](evidence/mcp_markdown/johnson2019imbalance.md#L25) | supported |
| Studi YOLOv8 untuk pelanggaran helm menunjukkan efektivitas pada skenario real-time. | aboah2023helmet | Judul dan abstrak menegaskan "Real-time ... Helmet Violation Detection ... YOLOv8" disertai mAP pada validasi. | [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md#L5), [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md#L37) | supported |
| Tanpa asosiasi identitas lintas frame, deteksi rendah-score dapat dibuang; asosiasi hampir semua box meningkatkan tracking identity. | zhang2022bytetrack_eccv | "...low detection scores ... are simply thrown away..." dan solusi "associating almost every detection box..." dengan peningkatan IDF1/MOTA. | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15), [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L24) | supported |
| YOLO sebagai one-stage detector mendukung pemrosesan real-time dengan formulasi regresi end-to-end. | redmon2016you | Pernyataan framing deteksi sebagai regresi dan pelaporan FPS real-time pada model dasar. | [evidence/mcp_markdown/redmon2016you.md](evidence/mcp_markdown/redmon2016you.md#L10) | supported |

## 7) Aksi perapihan `.bib` yang diterapkan
- Cleanup semantic duplicate global yang telah diaplikasikan (sesuai konfirmasi pengguna):
  - `ultralyticsYolov5`
  - `zhang2022bytetrack`
  - `zhang2021bytetrackarxiv`
  - `zhang2021bytetrack`
  - `zhang2021bytetrack_arxiv`
  - `ayae2017video_ieee`
  - `zaharia2018structured_sigmod`
  - `kreps2014iheartlogs_book`
- Dampak pada Bab 4:
  - sitasi tracking kini konsisten menggunakan `zhang2022bytetrack_eccv`,
  - ditambahkan key baru `johnson2019imbalance` untuk memperkuat klaim class imbalance pada analisis distribusi data,
  - tidak ada referensi Bab 4 ke key yang dihapus.

## 8) Status akhir Bab 4 pasca-remediasi
- `unsupported` pada klaim tracking di sekitar baris 411: **terselesaikan** (sudah ganti sumber ke ByteTrack ECCV).
- `unverifiable` pada 4 key lama (MDPI, metadata-only): **tidak lagi menjadi referensi inti klaim Bab 4**.
- Status keseluruhan klaim Bab 4 (berdasarkan key aktif):
  - supported: 6 key,
  - partially-supported: 0 key,
  - unsupported: 0 key,
  - unverifiable (aktif di Bab 4): 0 key.

## 9) Update Penguatan Bab 4 (ArXiv/Scopus, 2026-04-07)

Penambahan sitasi penguat dilakukan untuk mempertegas temuan analisis Bab 4 dengan prioritas sumber ArXiv dan jurnal terindeks (Scopus).

Metrik terbaru Bab 4 pasca-update ini:
- total kemunculan `\cite{...}`: 15
- total key unik: 13
- key aktif: `aboah2023helmet`, `ayae2017video`, `cao2017edgeanalytics`, `deshpande2025helmetcv`, `johnson2019imbalance`, `kleppmann2017designing`, `kreps2014questioning`, `ma2023adaptivebytetrack`, `oksuz2020imbalance`, `redmon2016you`, `shorten2019survey`, `zaharia2018structured`, `zhang2022bytetrack_eccv`

### 9.1 Key baru yang ditambahkan ke Bab 4

| Key | Tipe sumber | Target klaim Bab 4 | Status |
|---|---|---|---|
| `cao2017edgeanalytics` | ArXiv + IEEE BigData | Arsitektur edge-streaming latensi rendah dan actionable analytics | supported |
| `ma2023adaptivebytetrack` | ArXiv | Stabilitas tracking ByteTrack saat ambiguity/occlusion dan keterbatasan threshold statis | supported |
| `deshpande2025helmetcv` | Frontiers in AI (DOI: 10.3389/frai.2025.1582257) | Robustness YOLOv8 untuk deteksi pelanggaran helm pada skenario lalu lintas kompleks real-time | supported |

### 9.2 Log alur download/read -> markdown (MCP-first)

| Key | Discovery | Download | Read/Convert ke Markdown | Output |
|---|---|---|---|---|
| `ma2023adaptivebytetrack` | `search_papers` (arxiv, semantic, crossref) | `download_with_fallback(source=arxiv, paper_id=2312.01650v2)` sukses | `convert_to_markdown(file://...)` sukses | `evidence/pdfs/2312.01650v2.pdf`, `evidence/mcp_markdown/ma2023adaptivebytetrack.md` |
| `cao2017edgeanalytics` | `search_papers` (arxiv, semantic, crossref) | `download_with_fallback(source=arxiv, paper_id=1705.08449v4)` sukses | `convert_to_markdown(file://...)` sukses | `evidence/pdfs/1705.08449v4.pdf`, `evidence/mcp_markdown/cao2017edgeanalytics.md` |
| `deshpande2025helmetcv` | `search_papers` + DOI lookup | `download_with_fallback(source=crossref, doi=10.3389/frai.2025.1582257)` sukses | `convert_to_markdown(file://...)` sukses | `evidence/pdfs/unpaywall_10.3389_frai.2025.1582257.pdf`, `evidence/mcp_markdown/deshpande2025helmetcv.md` |

### 9.3 Claim table manual tambahan (line-evidence)

| Klaim Bab 4 | Key | Evidence (verbatim ringkas) | Line evidence | Status |
|---|---|---|---|---|
| Arsitektur edge terdistribusi membantu pemrosesan stream real-time dan menghasilkan informasi operasional yang dapat ditindaklanjuti. | `cao2017edgeanalytics` | "Edge computing ... decentralizes ... resources ... to the edge" dan "analyze massive data streams ... and deliver actionable information". | `evidence/mcp_markdown/cao2017edgeanalytics.md:12`, `evidence/mcp_markdown/cao2017edgeanalytics.md:15` | supported |
| Asosiasi low-confidence pada ByteTrack relevan untuk menjaga kontinuitas tracking saat ambiguity/occlusion; threshold statis memiliki keterbatasan. | `ma2023adaptivebytetrack` | "extends the association to lower confidence threshold detections" dan "fixed threshold ... drawback" serta adaptive threshold menjaga runtime. | `evidence/mcp_markdown/ma2023adaptivebytetrack.md:12`, `evidence/mcp_markdown/ma2023adaptivebytetrack.md:14` | supported |
| YOLOv8 tetap relevan untuk enforcement pelanggaran helm real-time pada kondisi lalu lintas kompleks. | `deshpande2025helmetcv` | Paper melaporkan penggunaan YOLOv8 untuk deteksi real-time dan akurasi helmet detection 98.56\%. | `evidence/mcp_markdown/deshpande2025helmetcv.md:13`, `evidence/mcp_markdown/deshpande2025helmetcv.md:15` | supported |
