---
name: thesis-bibliography-audit
description: 'Review and clean thesis bibliography quality. Use when user asks to audit tesis, cek daftar pustaka BibTeX, perbaikan duplicate dan ghost citation, validasi URL/DOI, riset evidence via MCP, alur download/read paper-research, dan penyusunan claim table manual berbasis line evidence.'
argument-hint: 'Masukkan path naskah (.tex/.md), path .bib, dan scope bab atau section.'
---

# Thesis Bibliography Audit (Enriched)

## Default Profile
This skill uses the following fixed defaults:
- sumber news/institusi boleh dipakai untuk klaim konteks institusional
- bukti minimal wajib nomor halaman jika tersedia dari PDF; jika tidak tersedia, gunakan ringkasan abstrak/kesimpulan
- mode eksekusi default adalah audit + auto-rapikan `.bib`
- bahasa report default adalah Indonesia
- ambang semantic duplicate konservatif (minim false positive)
- jalur riset evidence default menggunakan MCP skill `paper-search` (MCP-first, web sebagai fallback)
- alur validasi prioritas wajib: search -> download/read -> claim table manual berbasis line evidence

## Purpose
Produce a repeatable, evidence-based citation audit for thesis drafts by:
- checking citation integrity between manuscript and `.bib`
- validating DOI/URL accessibility and metadata quality
- verifying whether cited sources support the quoted claim
- detecting duplicate or suspicious (ghost) citations
- generating a markdown report table with actionable fixes
- applying safe bibliography cleanup automatically after audit

## Feature Pack

### Feature 1 - Citation Integrity Repair (Duplicate + Ghost)
Fitur pertama wajib menyelesaikan audit integritas sitasi sampai tahap perbaikan aman:
1. Deteksi isu:
- duplicate key persis
- semantic duplicate (high/medium/low confidence)
- ghost citation A: key di naskah tidak ada di `.bib`
- ghost citation B: entry di `.bib` tidak pernah dipakai
2. Perbaikan aman otomatis:
- hapus duplicate key persis
- merge hanya semantic duplicate `high` (contoh: DOI sama)
- rapikan field kosong (`month = {}` dan placeholder serupa)
- normalisasi DOI canonical jika valid
3. Perbaikan bersyarat konfirmasi:
- merge semantic duplicate `medium/low`
- penggantian key lintas banyak file jika ambigu
4. Gate validitas minimum:
- `missing_in_bib = 0` untuk scope yang diaudit
- `duplicate_keys = 0`
- semua perubahan punya log before/after di report

### Feature 2 - MCP Paper-Research Download/Read Pipeline
Untuk sitasi prioritas (kritis/mayor), jalankan pipeline ini:
1. Discovery:
- `mcp_paper-search-_search_papers` berdasarkan `title + author + year` atau DOI
2. DOI resolution:
- `mcp_paper-search-_get_crossref_paper_by_doi`
- `mcp_paper-search-_search_unpaywall` untuk cek OA
3. Download evidence:
- `mcp_paper-search-_download_with_fallback` (native -> OA repo -> fallback non-Sci-Hub)
4. Read evidence text:
- gunakan alur `paper-search read` dari skill `paper-research` untuk ekstraksi teks sumber
- bila tersedia file markdown hasil ekstraksi/read di repo, gunakan file itu sebagai sumber line-evidence
5. Simpan evidence terstruktur:
- PDF/raw artifact: `evidence/pdfs/<citation_key>.pdf`
- text/markdown evidence: `evidence/mcp_markdown/<citation_key>.md`
6. Wajib log per key:
- metode retrieval, status download/read, path output, dan catatan kegagalan jika ada

### Feature 3 - Manual Claim Table from Markdown
Ringkasan claim table harus manual dari konten Markdown hasil ekstraksi read, bukan hanya metadata BibTeX:
1. Untuk setiap klaim yang disitasi, ambil cuplikan evidence verbatim dari file Markdown.
2. Cantumkan line reference yang dapat ditelusuri (contoh: `file.md:120`).
3. Buat ringkasan manual singkat yang tetap setia pada evidence.
4. Tetapkan status dukungan:
- `supported`
- `partially-supported`
- `unsupported`
- `unverifiable`
5. Jika tidak ada bukti teks yang cukup, jangan menyimpulkan; tandai `unverifiable`.
6. Dilarang mengarang halaman, kutipan, atau kesimpulan yang tidak ada di markdown evidence.

## When to Use
Use this skill when the user asks for:
- thesis literature review audit
- bibliography cleanup in BibTeX
- citation relevance and evidence checks
- duplicate citation detection
- ghost citation detection
- URL/DOI validation for references
- report table for claims and supporting evidence

## Inputs
Ask for or detect these inputs first:
1. Manuscript file(s): `.tex`, `.md`, or text extract from `.docx`
2. Bibliography file: usually `pustaka.bib`
3. Scope: full manuscript or selected chapter/section
4. Optional policy override (only if user wants to change defaults)

If manuscript text is not provided, run in `bibliography-only mode`, then continue metadata audit and auto-cleanup on `.bib`.

Untuk mode penuh (non bibliography-only), prioritaskan claim penting dulu: klaim metode, metrik, hasil numerik, dan dasar regulasi institusional.

## MCP Evidence Retrieval (paper-search)
Gunakan MCP skill `paper-search` sebagai jalur utama untuk validasi sumber dan evidence:
1. Discovery paper:
- gunakan `mcp_paper-search-_search_papers` dengan query dari `title + author + year` atau `doi`
2. DOI-centric lookup:
- jika DOI tersedia, prioritaskan `mcp_paper-search-_get_crossref_paper_by_doi`
- tambahkan `mcp_paper-search-_search_unpaywall` untuk cek ketersediaan open-access
3. Download/read retrieval:
- gunakan `mcp_paper-search-_download_with_fallback` untuk mencoba sumber native, OA repository, lalu fallback yang tersedia tanpa Sci-Hub
- lanjutkan langkah `read` sesuai workflow skill `paper-research` untuk mengekstrak teks evidence
3b. Auto MCP rescue loop (wajib untuk fallback):
- jika download awal gagal/restricted, jalankan otomatis loop berikut per key:
  - `mcp_paper-search-_search_papers` (query `title + author + year`)
  - jika DOI tersedia: `mcp_paper-search-_search_unpaywall` untuk OA URL
  - lalu `mcp_paper-search-_download_with_fallback` dengan `use_scihub=false`
  - opsional tambahan: `mcp_paper-search-_download_semantic` dengan format `DOI:<doi>`
  - lanjutkan `read` pada sumber alternatif yang berhasil
- dilarang menggunakan Sci-Hub pada workflow ini
- jika semua langkah gagal, tandai `fallback_class = non-mcp-metadata` dan catat alasan error (403/no-pdf-url/dll)
4. Metadata-only handling:
- jika sumber hanya mengembalikan metadata, tandai sebagai `unverifiable` untuk page-level evidence, lalu lanjutkan verifikasi klaim via abstrak/kesimpulan yang tersedia
5. Web fallback:
- jika MCP gagal total atau tidak menemukan dokumen relevan, gunakan web fetch sebagai fallback dan catat alasan fallback di report
6. Read output normalization:
- jika read menghasilkan teks mentah, normalisasikan ke markdown evidence yang bisa ditelusuri line-by-line
- simpan output markdown dengan nama key sitasi agar traceable

## Audit Workflow
1. Build Citation Map
- Extract all citation keys from manuscript text (for LaTeX include patterns like `\\cite{}`, `\\parencite{}`, `\\textcite{}` and multi-key forms).
- Extract all BibTeX entry keys from `.bib`.
- Produce 2 sets:
  - `cited_in_text`
  - `present_in_bib`

2. Detect Integrity Issues
- Ghost citation A (missing entry): key appears in text but not in `.bib`.
- Ghost citation B (unused entry): key exists in `.bib` but never cited.
- Broken key pattern: malformed or inconsistent key naming.

2b. Repair Integrity Issues (safe default)
- Untuk ghost citation A:
  - cari key kandidat paling relevan dari `.bib` berdasarkan title/author/year
  - jika mapping deterministik, lakukan perbaikan key di naskah
  - jika tidak deterministik, masukkan ke pertanyaan terbuka
- Untuk ghost citation B:
  - jika entry tidak dipakai pada scope dan status link buruk (dead/unverifiable), pindahkan ke cleanup queue
  - jika potensial dipakai bab lain, tandai review manual

3. Detect Duplicates and Near-Duplicates
- Exact duplicate key: same key declared more than once.
- Semantic duplicate entry: different keys but likely same source based on normalized fields:
  - title (casefolded, punctuation-stripped)
  - year
  - first author or institution
  - DOI or URL overlap
- Mark confidence as `high`, `medium`, or `low`.
- Use conservative threshold by default:
  - auto-merge only `high`
  - keep `medium/low` as review candidates

4. Validate Reference Quality
- Validate required fields by type (`@article`, `@inproceedings`, `@book`, `@techreport`, `@misc`, etc.).
- Validate DOI format and canonical link where available.
- Validate URL reachability (HTTP response or accessible content).
- Flag suspicious items:
  - missing author/institution and missing title
  - dead URL / unresolved DOI
  - non-scholarly source used for scientific-method claim
- Allow news/institutional sources for context claims (campus policy, institutional roadmap, public announcements).

5. Correlate Claim-to-Evidence
For each sentence/claim with citation in manuscript scope:
- capture the claim sentence (or short excerpt)
- map citation key(s)
- fetch source evidence via MCP `paper-search` first, then web fallback only if needed
- recommended MCP sequence per citation:
  - `search_papers` -> `get_crossref_paper_by_doi` (if DOI exists) -> `search_unpaywall` -> `download_with_fallback` -> `read`
- determine support status:
  - `supported`: source clearly supports claim
  - `partially-supported`: source related but claim is stronger than evidence
  - `unsupported`: no backing for claim
  - `unverifiable`: source inaccessible or insufficient content
- jika download/read tersedia, gunakan evidence markdown hasil ekstraksi read sebagai sumber utama claim mapping manual
- evidence minimum:
  - if page extraction is available from PDF, include page number
  - if page extraction is unavailable, include section/abstract/conclusion summary

Never fabricate page numbers, quotes, or conclusions. If unavailable, explicitly state `not found`.

6. Auto-Cleanup `.bib` (Default)
- Apply safe edits directly after audit:
  - remove exact duplicate entries with identical key+content
  - merge `high` confidence semantic duplicates (same DOI, or same normalized title+year+author/institution with same canonical URL)
  - repair deterministic ghost citation key mismatch in manuscript
  - remove unused entries that are confirmed obsolete in current scope (especially dead/unverifiable)
  - remove empty placeholder fields (example: `month = {}`)
  - normalize DOI format to canonical value if clearly valid
  - keep original content for unresolved `medium/low` duplicate candidates
- Record every change in the report under cleanup actions.

7. Generate Markdown Report
Use [report template](./assets/report-template.md) and fill all rows from findings.
- Report language must be Indonesian by default.
- Claim table wajib memuat ringkasan manual dari markdown evidence (bukan hanya judul/abstrak bib).

## Decision Rules
- If only `.bib` is available: run structure and metadata audit only.
- If URL/DOI is inaccessible: mark `unverifiable` and recommend alternative source.
- If source is policy/news page: allow for institutional context claims, but flag for scientific-method claims.
- If duplicate confidence is `medium` or `low`: do not auto-merge; include in review queue.
- If cleanup changes are destructive or ambiguous: present edit plan first and ask confirmation.
- Jika MCP `paper-search` tidak dapat digunakan sementara, lanjutkan dengan fallback web dan tulis keterbatasan ini pada ringkasan audit.
- Jika bukti full text tidak tersedia tetapi metadata ada: tetap buat row claim table dan tandai `unverifiable` untuk line evidence.

## Completion Checks
A complete audit should include:
1. Citation integrity summary counts:
- missing-in-bib
- unused-in-text
- duplicate-keys
- semantic-duplicates
2. Evidence correlation table for reviewed claim sentences.
3. List of high-priority fixes and applied safe cleanup actions for `.bib`.
4. Explicit note of unverifiable sources and assumptions.
5. Conservative duplicate handling log (`high` merged, `medium/low` pending).
6. Log jalur evidence retrieval (MCP-first vs fallback) untuk setiap klaim penting.
7. Log alur download/read per key prioritas (path file + status).
8. Manual claim table dari markdown evidence dengan line references.
9. Laporan khusus fallback non-MCP tersedia (contoh: `evidence/fallback_non_mcp_research.md`) berisi key + error reason + path markdown fallback.

## Output Contract
Always return:
1. `Ringkasan eksekutif` (singkat)
2. `Temuan` (urut berdasarkan severity)
3. `Tabel audit integritas sitasi` (duplicate/ghost + aksi perbaikan)
4. `Tabel evidence` (markdown, bahasa Indonesia)
5. `Log alur download/read`
6. `Claim table manual dari markdown` (dengan line evidence)
7. `Aksi perapihan .bib yang diterapkan`
8. `Pertanyaan terbuka` untuk merge yang belum pasti atau korelasi lemah

## Definition of Done (Strict)
Skill dianggap selesai jika:
1. Duplicate key persis pada scope audit bernilai 0.
2. Ghost citation A pada scope audit bernilai 0, atau seluruh sisa kasus terdokumentasi sebagai open question.
3. Semua claim prioritas punya row di claim table manual.
4. Untuk setiap claim prioritas, ada salah satu:
- evidence line dari markdown hasil download/read, atau
- status `unverifiable` dengan alasan yang eksplisit.
5. Semua perubahan `.bib` yang dilakukan tercatat jelas (before -> after).

## Example Trigger Prompts
- "Audit Bab 1 dan cek apakah semua sitasi di kalimat punya evidence yang relevan dari sumbernya."
- "Rapikan pustaka.bib, temukan duplikasi, ghost citation, dan URL/DOI mati."
- "Buat tabel markdown audit kutipan: klaim, key sitasi, bukti, halaman, dan rekomendasi perbaikan."
- "Lakukan download/read sumber utama via paper-research, lalu isi claim table manual dengan line evidence."