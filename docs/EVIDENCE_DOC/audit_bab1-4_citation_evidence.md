# Audit Sitasi Bab 1-4 (Rinci, Line-Evidence, Non-Halusinasi)

## 1) Ringkasan eksekutif
- Scope audit: Bab 1 sampai Bab 4 pada [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex), [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex), [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex), dan [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex).
- Jumlah kemunculan sitasi `cite` aktual lintas Bab 1-4: 76 kemunculan.
- Jumlah key sitasi unik aktif lintas Bab 1-4: 34 key.
- Integritas bibliografi (checker deterministik): missing_in_bib = 0, duplicate_keys = 0, bib_keys = 139, unused_in_text = 105.
- Validasi line-evidence: seluruh 34 key aktif memiliki file evidence markdown, line reference valid, dan line tidak kosong.
- Ringkasan status key aktif:
  - supported: 30 key
  - partially-supported: 4 key
  - unsupported: 0 key
  - unverifiable: 0 key

## 2) Temuan (urut severity)

### Sedang
1. Empat key aktif bertumpu pada evidence metadata-fallback (bukan ekstrak full-text publisher)
- Key: Polin2023SmartCampus, liu2025vehicle, rachmadian2024kesadaran, zaharia2016apachespark.
- Dampak: masih bisa ditelusuri untuk klaim terkait, tetapi kualitas dukungan ditandai partially-supported.

### Rendah
2. Masih ada 105 entry unused pada pustaka global
- Lokasi: [docs/DRAFT/pustaka.bib](docs/DRAFT/pustaka.bib).
- Dampak: tidak memengaruhi validitas sitasi Bab 1-4, namun tetap menjadi backlog housekeeping bibliografi global.

### Rendah
3. Riwayat retrieval MCP untuk beberapa DOI eksternal tidak selalu stabil
- Dampak: tidak menjadi blocker audit ini karena evidence markdown untuk key aktif sudah tersedia pada folder evidence.

## 3) Tabel audit integritas sitasi

| Metrik | Nilai | Catatan |
|---|---:|---|
| Sitasi unik aktif lintas Bab 1-4 | 34 | Ekstraksi dari 4 draft bab terbaru |
| Kemunculan sitasi total | 76 | Bab 1: 13, Bab 2: 40, Bab 3: 2, Bab 4: 21 |
| Entry di pustaka.bib | 139 | Basis bibliografi global |
| Ghost citation A (dipakai di teks, tidak ada di bib) | 0 | Lolos gate minimum |
| Duplicate key persis | 0 | Lolos gate minimum |
| Unused bibliography (global) | 105 | Tidak memblokir klaim aktif Bab 1-4 |

## 4) Tabel evidence (ringkasan per bab)

| Bab | File Draft | Kemunculan Sitasi | Key Unik | Status Dominan | Catatan |
|---|---|---:|---:|---|---|
| 1 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex) | 13 | 11 | supported + partially-supported | 3 key metadata-fallback |
| 2 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex) | 40 | 18 | supported + partially-supported | 2 kemunculan partially-supported |
| 3 | [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex) | 2 | 2 | supported | Seluruh key full evidence |
| 4 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex) | 21 | 13 | supported | Seluruh key aktif Bab 4 memiliki line-evidence |

## 5) Log alur verifikasi

| Langkah | Output | Status |
|---|---|---|
| Hitung ulang statistik sitasi aktual dari draft terbaru | 76 kemunculan, 34 key unik | selesai |
| Jalankan checker integritas gabungan Bab 1-4 | [reports/thesis-bibliography-audit-bab1-4.md](reports/thesis-bibliography-audit-bab1-4.md), [reports/thesis-bibliography-audit-bab1-4.json](reports/thesis-bibliography-audit-bab1-4.json) | selesai |
| Sinkronisasi line-evidence dari audit bab terdahulu | [docs/AUDIT/audit_dapus_bab1.md](docs/AUDIT/audit_dapus_bab1.md), [docs/AUDIT/audit_dapus_bab2.md](docs/AUDIT/audit_dapus_bab2.md), [docs/AUDIT/audit_dapus_bab3.md](docs/AUDIT/audit_dapus_bab3.md), [docs/AUDIT/audit_dapus_bab4.md](docs/AUDIT/audit_dapus_bab4.md), [docs/EVIDENCE_DOC/audit_bab4_citation_evidence.md](docs/EVIDENCE_DOC/audit_bab4_citation_evidence.md) | selesai |
| Validasi teknis line-evidence | 34/34 key valid (file ada, line ada, line non-empty) | selesai |

## 6) Claim table manual (detail line-evidence)

### Bab 1

| No | Lokasi Klaim di Draft | Key | Line Evidence | Status | Catatan |
|---|---|---|---|---|---|
| 1 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L10) | itera2019renstra | [evidence/mcp_markdown/itera2019renstra.md](evidence/mcp_markdown/itera2019renstra.md#L475) | supported | full evidence |
| 2 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L17) | Polin2023SmartCampus | [evidence/mcp_markdown/Polin2023SmartCampus.md](evidence/mcp_markdown/Polin2023SmartCampus.md#L7) | partially-supported | metadata fallback |
| 3 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L23) | itera2025dashboard | [evidence/mcp_markdown/itera2025dashboard.md](evidence/mcp_markdown/itera2025dashboard.md#L5) | supported | html evidence |
| 4 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L26) | purwanti2018analisisitenas | [evidence/mcp_markdown/purwanti2018analisisitenas.md](evidence/mcp_markdown/purwanti2018analisisitenas.md#L38) | supported | pdf evidence |
| 5 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L28) | rachmadian2024kesadaran | [evidence/mcp_markdown/rachmadian2024kesadaran.md](evidence/mcp_markdown/rachmadian2024kesadaran.md#L4) | partially-supported | metadata fallback |
| 6 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L31) | antaranews2025brt | [evidence/mcp_markdown/antaranews2025brt.md](evidence/mcp_markdown/antaranews2025brt.md#L3) | supported | html evidence |
| 7 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L36) | safitri2020gambaran | [evidence/mcp_markdown/safitri2020gambaran.md](evidence/mcp_markdown/safitri2020gambaran.md#L61) | supported | html evidence |
| 8 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L38) | nobrihas2023kepatuhan | [evidence/mcp_markdown/nobrihas2023kepatuhan.md](evidence/mcp_markdown/nobrihas2023kepatuhan.md#L42) | supported | html evidence |
| 9 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L42) | iteranews2024kolaborasi | [evidence/mcp_markdown/iteranews2024kolaborasi.md](evidence/mcp_markdown/iteranews2024kolaborasi.md#L188) | supported | html evidence |
| 10 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L42) | its2025pedoman | [evidence/mcp_markdown/its2025pedoman.md](evidence/mcp_markdown/its2025pedoman.md#L252) | supported | pdf evidence |
| 11 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex#L59) | liu2025vehicle | [evidence/mcp_markdown/liu2025vehicle.md](evidence/mcp_markdown/liu2025vehicle.md#L7) | partially-supported | metadata fallback |

### Bab 2

| No | Lokasi Klaim di Draft | Key | Line Evidence | Status | Catatan |
|---|---|---|---|---|---|
| 12 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L39) | alunjati2025intersection | [evidence/mcp_markdown/alunjati2025intersection.md](evidence/mcp_markdown/alunjati2025intersection.md#L107) | supported | html evidence |
| 13 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L45) | liu2025vehicle | [evidence/mcp_markdown/liu2025vehicle.md](evidence/mcp_markdown/liu2025vehicle.md#L7) | partially-supported | metadata fallback |
| 14 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L51) | aboah2023helmet | [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md#L5) | supported | pdf evidence |
| 15 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L57) | do2025ramots | [evidence/mcp_markdown/do2025ramots.md](evidence/mcp_markdown/do2025ramots.md#L3) | supported | html evidence |
| 16 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L72) | marz2015big | [evidence/mcp_markdown/marz2015big.md](evidence/mcp_markdown/marz2015big.md#L3) | supported | html evidence |
| 17 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L101) | kreps2014iheartlogs | [evidence/mcp_markdown/kreps2014iheartlogs.md](evidence/mcp_markdown/kreps2014iheartlogs.md#L91) | supported | html evidence |
| 18 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L111) | kreps2014questioning | [evidence/mcp_markdown/kreps2014questioning.md](evidence/mcp_markdown/kreps2014questioning.md#L376) | supported | alt html recovery evidence |
| 19 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L138) | ayae2017video | [evidence/mcp_markdown/ayae2017video.md](evidence/mcp_markdown/ayae2017video.md#L6) | supported | pdf evidence |
| 20 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L169) | zaharia2016apachespark | [evidence/mcp_markdown/zaharia2016apachespark.md](evidence/mcp_markdown/zaharia2016apachespark.md#L4) | partially-supported | metadata fallback |
| 21 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L172) | zaharia2018structured | [evidence/mcp_markdown/zaharia2018structured.md](evidence/mcp_markdown/zaharia2018structured.md#L3) | supported | pdf evidence |
| 22 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L215) | redmon2016you | [evidence/mcp_markdown/redmon2016you.md](evidence/mcp_markdown/redmon2016you.md#L13) | supported | pdf evidence |
| 23 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L338) | zhang2022bytetrack_eccv | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15) | supported | pdf evidence |
| 24 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L388) | vyas2025demystifying | [evidence/mcp_markdown/vyas2025demystifying.md](evidence/mcp_markdown/vyas2025demystifying.md#L6) | supported | html evidence |
| 25 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L396) | golfarelli2024bigdata | [evidence/mcp_markdown/golfarelli2024bigdata.md](evidence/mcp_markdown/golfarelli2024bigdata.md#L444) | supported | html evidence |
| 26 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L444) | sutanto2025wazuhgrafana | [evidence/mcp_markdown/sutanto2025wazuhgrafana.md](evidence/mcp_markdown/sutanto2025wazuhgrafana.md#L11) | supported | pdf evidence |
| 27 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L455) | devireddy2020realtimewarehouse | [evidence/mcp_markdown/devireddy2020realtimewarehouse.md](evidence/mcp_markdown/devireddy2020realtimewarehouse.md#L8) | supported | pdf evidence |
| 28 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L461) | lin2014microsoft | [evidence/mcp_markdown/lin2014microsoft.md](evidence/mcp_markdown/lin2014microsoft.md#L6) | supported | pdf evidence |
| 29 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex#L602) | kleppmann2017designing | [evidence/mcp_markdown/kleppmann2017designing.md](evidence/mcp_markdown/kleppmann2017designing.md#L16700) | supported | pdf evidence |

### Bab 3

| No | Lokasi Klaim di Draft | Key | Line Evidence | Status | Catatan |
|---|---|---|---|---|---|
| 30 | [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex#L71) | kreps2014questioning | [evidence/mcp_markdown/kreps2014questioning.md](evidence/mcp_markdown/kreps2014questioning.md#L376) | supported | alt html recovery evidence |
| 31 | [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex#L106) | zhang2022bytetrack_eccv | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15) | supported | pdf evidence |

### Bab 4

| No | Lokasi Klaim di Draft | Key | Line Evidence | Status | Catatan |
|---|---|---|---|---|---|
| 32 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L37) | oksuz2020imbalance | [evidence/mcp_markdown/oksuz2020imbalance.md](evidence/mcp_markdown/oksuz2020imbalance.md#L49) | supported | pdf evidence |
| 33 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L37) | johnson2019imbalance | [evidence/mcp_markdown/johnson2019imbalance.md](evidence/mcp_markdown/johnson2019imbalance.md#L24) | supported | pdf evidence |
| 34 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L67) | shorten2019survey | [evidence/mcp_markdown/shorten2019survey.md](evidence/mcp_markdown/shorten2019survey.md#L26) | supported | pdf evidence |
| 35 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L116) | aboah2023helmet | [evidence/mcp_markdown/aboah2023helmet.md](evidence/mcp_markdown/aboah2023helmet.md#L5) | supported | pdf evidence |
| 36 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L233) | ayae2017video | [evidence/mcp_markdown/ayae2017video.md](evidence/mcp_markdown/ayae2017video.md#L6) | supported | pdf evidence |
| 37 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L233) | kreps2014questioning | [evidence/mcp_markdown/kreps2014questioning.md](evidence/mcp_markdown/kreps2014questioning.md#L376) | supported | alt html recovery evidence |
| 38 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L233) | cao2017edgeanalytics | [evidence/mcp_markdown/cao2017edgeanalytics.md](evidence/mcp_markdown/cao2017edgeanalytics.md#L14) | supported | markdown evidence tersedia |
| 39 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L260) | redmon2016you | [evidence/mcp_markdown/redmon2016you.md](evidence/mcp_markdown/redmon2016you.md#L13) | supported | pdf evidence |
| 40 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L268) | zhang2022bytetrack_eccv | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15) | supported | pdf evidence |
| 41 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L268) | ma2023adaptivebytetrack | [evidence/mcp_markdown/ma2023adaptivebytetrack.md](evidence/mcp_markdown/ma2023adaptivebytetrack.md#L12) | supported | markdown evidence tersedia |
| 42 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L361) | kleppmann2017designing | [evidence/mcp_markdown/kleppmann2017designing.md](evidence/mcp_markdown/kleppmann2017designing.md#L16700) | supported | pdf evidence |
| 43 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L561) | zaharia2018structured | [evidence/mcp_markdown/zaharia2018structured.md](evidence/mcp_markdown/zaharia2018structured.md#L3) | supported | pdf evidence |
| 44 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex#L738) | deshpande2025helmetcv | [evidence/mcp_markdown/deshpande2025helmetcv.md](evidence/mcp_markdown/deshpande2025helmetcv.md#L13) | supported | markdown evidence tersedia |

## 7) Aksi perapihan pustaka yang sudah relevan untuk audit ini
- Integritas aktif Bab 1-4 sudah memenuhi gate minimum: tidak ada missing key dan tidak ada duplicate key persis.
- Referensi tracking pada Bab 4 sudah konsisten menggunakan zhang2022bytetrack_eccv.
- Beberapa cleanup semantic duplicate global telah diterapkan pada iterasi sebelumnya dan tidak merusak key aktif Bab 1-4.

## 8) Status akhir Bab 1-4 pasca-audit rinci
- Berdasarkan key aktif unik (34 key):
  - supported: 30
  - partially-supported: 4
  - unsupported: 0
  - unverifiable: 0
- Berdasarkan baris claim table per-bab (44 baris):
  - supported: 39
  - partially-supported: 5
  - unsupported: 0
  - unverifiable: 0
- Kesimpulan: klaim aktif Bab 1-4 sudah memiliki jejak evidence line yang dapat diaudit; tidak ada klaim aktif tanpa rujukan baris evidence.

## 9) Lampiran key aktif per bab (draft terbaru)

| Bab | File | Kemunculan Sitasi | Key Unik |
|---|---|---:|---:|
| 1 | [docs/DRAFT/1-pendahuluan.tex](docs/DRAFT/1-pendahuluan.tex) | 13 | 11 |
| 2 | [docs/DRAFT/2-tinjauan-pustaka.tex](docs/DRAFT/2-tinjauan-pustaka.tex) | 40 | 18 |
| 3 | [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex) | 2 | 2 |
| 4 | [docs/DRAFT/4-hasil-pembahasan.tex](docs/DRAFT/4-hasil-pembahasan.tex) | 21 | 13 |
