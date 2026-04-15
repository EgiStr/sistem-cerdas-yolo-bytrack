# Template Laporan Audit Sitasi dan Evidence (Claim Table Manual - Line Evidence)

## Ringkasan Eksekutif
- Ruang lingkup:
- Total kalimat klaim yang direview:
- Total key sitasi yang direview:
- Key hilang di .bib (ghost A):
- Entri .bib tidak terpakai (ghost B):
- Duplikasi entri exact (sebelum -> sesudah):
- Duplikasi entri semantic high-confidence (sebelum -> sesudah):
- Total perbaikan duplicate/ghost yang diterapkan:
- Sumber tidak dapat diverifikasi:

## Hard Rules (Wajib)
- Semua klaim faktual wajib punya status evidence.
- Jika evidence markdown tersedia, line evidence wajib ditulis.
- Dilarang menulis kutipan, halaman, atau kesimpulan yang tidak ada di evidence.
- Jika retrieval gagal atau bukti tidak cukup, status harus `unverifiable`.
- Dilarang menandai `supported` tanpa line evidence yang valid.

## Temuan (Urut Severity)
- Kritis:
- Mayor:
- Minor:

## Tabel Audit Integritas Sitasi

| No | Jenis Isu | Key/Pair Key | Lokasi | Severity | Status Sebelum | Aksi Perbaikan | Status Sesudah | Catatan |
|---|---|---|---|---|---|---|---|---|
| 1 | ghost-A | contohKey | docs/DRAFT/1-pendahuluan.tex:L120 | kritis | tidak ada di .bib | mapping ke keyValid2024 | terselesaikan | mapping deterministik |

## Tabel Evidence Kutipan (Ringkas)

| No | Lokasi Klaim | Kalimat Klaim (Cuplikan) | Key Sitasi | Key Ada di .bib | Status URL/DOI | Status Korelasi | Evidence Ringkas | Halaman/Bagian | Jenis Isu | Rekomendasi |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | docs/DRAFT/1-pendahuluan.tex:L123 | Institut Teknologi Sumatera memiliki visi kampus aman dan nyaman... | itera2019renstra | ya | dapat diakses | supported | Dokumen Renstra menyebut visi institusi terkait kampus unggul dan berwawasan lingkungan. | Hal. 7 (jika tersedia), jika tidak: ringkasan kesimpulan | tidak ada | pertahankan |

Aturan status korelasi:
- `supported`: klaim didukung langsung oleh evidence.
- `partially-supported`: evidence terkait, tetapi klaim lebih kuat dari bukti.
- `unsupported`: evidence bertentangan atau tidak mendukung klaim.
- `unverifiable`: sumber tidak dapat diakses atau bukti tidak memadai.

## Log Alur Download/Read (MCP Paper-Search)

| No | Key Sitasi | Discovery (MCP) | Download Result | Read Result | Path Artifact | Path Evidence Markdown | Status Akhir | Catatan |
|---|---|---|---|---|---|---|---|---|
| 1 | itera2019renstra | ditemukan via search_papers | berhasil | berhasil | evidence/pdfs/itera2019renstra.pdf | evidence/mcp_markdown/itera2019renstra.md | siap-audit | - |

## Claim table manual (line-evidence)

| Klaim di Draft | Key | Evidence Verbatim (manual) | Line Evidence | Status |
|---|---|---|---|---|
| Augmentasi membantu mengurangi overfitting dan meningkatkan robustness data visual. | shorten2019survey | "...Data Augmentation, a data-space solution..." dan pembahasan "avoid overfitting" serta teknik geometris/fotometrik. | evidence/mcp_markdown/shorten2019survey.md:L26; evidence/mcp_markdown/shorten2019survey.md:L33 | supported |

Aturan pengisian claim table manual:
- Ringkasan harus ditulis manual dari isi markdown evidence, bukan dari metadata BibTeX semata.
- Cuplikan evidence harus verbatim dari markdown dan menyertakan line reference.
- Jika tidak ada bukti yang cukup pada markdown evidence, isi status `unverifiable` dan jelaskan alasannya.
- Dilarang mengarang halaman, kutipan, atau kesimpulan yang tidak ada di evidence.
- Jika satu klaim memakai lebih dari satu key, tulis semua key dan minimal satu line evidence per key.
- Gunakan path file relatif repo agar mudah diaudit ulang.

## Ringkasan Duplikasi dan Ghost Citation
- Exact duplicate keys:
- Semantic duplicates (konservatif):
- Ghost citations (ada di teks, tidak ada di .bib):
- Entri .bib tidak terpakai:

## Aksi Perapihan .bib yang Diterapkan
1.
2.
3.

## Pertanyaan Terbuka
1.
2.