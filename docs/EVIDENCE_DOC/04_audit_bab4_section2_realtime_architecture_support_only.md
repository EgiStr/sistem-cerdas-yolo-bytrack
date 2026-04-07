# Audit Sitasi Bab 4 Section 2 (Real-time Architecture) - Support-Only

## 1) Ringkasan eksekutif
- Scope audit: Section 2 Bab 4 pada [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex).
- Kebijakan audit: hanya sitasi dengan dukungan bukti eksplisit line-level dari markdown evidence MCP.
- Jumlah key sitasi unik pada scope Section 2: 6 key.
- Integritas key pada scope Section 2: missing_in_bib = 0, duplicate_keys = 0.
- Perubahan utama yang diterapkan:
  - penguatan klaim arsitektur stream video dengan sitasi Kafka + Spark Streaming,
  - penguatan klaim asosiasi/oklusi ByteTrack,
  - penguatan klaim model pesan terdistribusi,
  - penguatan klaim Spark Structured Streaming untuk trigger/micro-batch.

## 2) Temuan (urut severity)

### Rendah
1. noise ekstraksi pada sumber web-style
- Lokasi dampak: evidence key `kreps2014questioning`.
- Penjelasan: markdown evidence memuat elemen navigasi halaman web, tetapi paragraf substansi tentang low-latency asynchronous processing masih tersedia dan dapat dirujuk.
- Dampak: tidak mengubah status dukungan klaim, namun tetap perlu kehati-hatian saat mengutip verbatim.

### Rendah
2. cakupan audit dibatasi ke section 2
- Lokasi dampak: hanya klaim di subbagian real-time architecture yang diaudit support-only.
- Penjelasan: status ini tidak otomatis mewakili seluruh Bab 4.
- Dampak: bagian lain tetap perlu audit terpisah bila ada perubahan sitasi baru.

## 3) Tabel audit integritas sitasi

| Metrik | Nilai | Catatan |
|---|---:|---|
| Sitasi unik di scope Section 2 | 6 | ayae2017video, kleppmann2017designing, kreps2014questioning, redmon2016you, zaharia2018structured, zhang2022bytetrack_eccv |
| Kemunculan \cite{...} pada scope | 11 | termasuk sitasi yang sudah ada sebelum remediasi |
| Missing key di pustaka.bib | 0 | lolos gate minimum |
| Duplicate key global di pustaka.bib | 0 | tidak ditemukan key duplikat persis |
| Sitasi baru support-only yang ditambahkan | 6 lokasi | line 233, 268, 361, 537, 561, 586 |

## 4) Tabel evidence (Section 2, kondisi terbaru)

| Key | Lokasi Klaim di Section 2 | Evidence Source | Status | Catatan |
|---|---|---|---|---|
| ayae2017video | line 233, line 361, line 537 | evidence/mcp_markdown/ayae2017video.md:6,29,66,70-71 | supported | Mendukung arsitektur video analytics berbasis Kafka + Spark Streaming serta karakter throughput/cluster. |
| kreps2014questioning | line 233 | evidence/mcp_markdown/kreps2014questioning.md:384,388,420 | supported | Mendukung argumen asynchronous stream processing dan fokus low-latency. |
| zhang2022bytetrack_eccv | line 268 | evidence/mcp_markdown/zhang2022bytetrack_eccv.md:15,50-57,69-72 | supported | Mendukung asosiasi box termasuk low-score saat oklusi dan pemulihan tracklet. |
| kleppmann2017designing | line 361, line 537 | evidence/mcp_markdown/kleppmann2017designing.md:605,641-642 | supported | Mendukung konsep message passing asynchronous dan durability-like guarantees pada Kafka. |
| zaharia2018structured | line 561, line 586 | evidence/mcp_markdown/zaharia2018structured.md:63,73-74,320-356 | supported | Mendukung trigger, micro-batch execution, dan konteks state/watermark pada Structured Streaming. |

## 5) Log alur PDF -> Markdown

| Key | Discovery/DOI | Download Result | Convert Result | Output |
|---|---|---|---|---|
| ayae2017video | tersedia evidence markdown | sudah tersedia | sudah tersedia | evidence/mcp_markdown/ayae2017video.md |
| kreps2014questioning | html-source | tidak dilakukan pada langkah ini | sudah tersedia | evidence/mcp_markdown/kreps2014questioning.md |
| zhang2022bytetrack_eccv | tersedia evidence markdown | sudah tersedia | sudah tersedia | evidence/mcp_markdown/zhang2022bytetrack_eccv.md |
| kleppmann2017designing | tersedia evidence markdown | sudah tersedia | sudah tersedia | evidence/mcp_markdown/kleppmann2017designing.md |
| zaharia2018structured | tersedia evidence markdown | sudah tersedia | sudah tersedia | evidence/mcp_markdown/zaharia2018structured.md |

## 6) Claim table manual (line-evidence)

| Klaim di Section 2 | Key | Evidence Verbatim (manual) | Line Evidence | Status |
|---|---|---|---|---|
| Arsitektur stream video terdistribusi mendukung near real-time dan latensi rendah pada pipeline edge-to-stream. | ayae2017video, kreps2014questioning | "Using Kafka and Spark Streaming" serta deskripsi arsitektur asynchronous transformation untuk low-latency. | ayae2017video.md:6; kreps2014questioning.md:388 | supported |
| ByteTrack mempertahankan identitas objek saat oklusi dengan asosiasi hampir semua detection box termasuk low-score. | zhang2022bytetrack_eccv | "associating almost every detection box" dan masalah "occluded objects" pada low score boxes. | zhang2022bytetrack_eccv.md:15; zhang2022bytetrack_eccv.md:50 | supported |
| Skema event konsisten membantu konsumsi/distribusi data melalui model pesan terdistribusi yang andal. | ayae2017video, kleppmann2017designing | Kafka sebagai distributed messaging system serta "Send a message ... asynchronously" dan durability-like guarantees. | ayae2017video.md:71; kleppmann2017designing.md:605; kleppmann2017designing.md:641 | supported |
| Kafka queue membantu menyerap lonjakan trafik dan mengurangi bottleneck antar komponen pipeline. | ayae2017video, kleppmann2017designing | Evaluasi transfer Kafka throughput/cluster + peran queue/message system terpisah untuk komposisi data systems. | ayae2017video.md:29; ayae2017video.md:74; kleppmann2017designing.md:642 | supported |
| Spark Structured Streaming menjaga kontinuitas aliran melalui trigger/micro-batch yang stabil pada beban berubah. | zaharia2018structured | Trigger control, microbatch execution default, dan konteks operational rollback/recovery. | zaharia2018structured.md:63; zaharia2018structured.md:320; zaharia2018structured.md:340 | supported |

## 7) Aksi perapihan .bib yang diterapkan
- Tidak ada perubahan baru pada pustaka.bib dalam batch audit Section 2 ini.
- Validasi hanya memastikan seluruh key yang dipakai pada scope Section 2 sudah tersedia dan tidak duplikat.

## 8) Status akhir Section 2 pasca-remediasi
- Sitasi tambahan pada line 233, 268, 361, 537, 561, 586: terselesaikan dengan bukti support line-level.
- Status keseluruhan klaim yang ditambah pada Section 2:
  - supported: 5 klaim utama,
  - partially-supported: 0,
  - unsupported: 0,
  - unverifiable: 0.
