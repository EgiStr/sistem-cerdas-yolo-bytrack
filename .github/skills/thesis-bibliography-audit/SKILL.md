---
name: thesis-bibliography-audit
description: 'Review and clean thesis bibliography quality. Use when user asks to audit tesis, cek daftar pustaka BibTeX, validasi korelasi kalimat-kutipan, deteksi duplikasi/ghost citation, validasi URL/DOI, melakukan research evidence via MCP paper-search-mcp-local, dan membuat tabel laporan markdown berbasis evidence.'
argument-hint: 'Masukkan path naskah (.tex/.md), path .bib, dan scope bab atau section.'
---

# Thesis Bibliography Audit

## Default Profile
This skill uses the following fixed defaults:
- sumber news/institusi boleh dipakai untuk klaim konteks institusional
- bukti minimal wajib nomor halaman jika tersedia dari PDF; jika tidak tersedia, gunakan ringkasan abstrak/kesimpulan
- mode eksekusi default adalah audit + auto-rapikan `.bib`
- bahasa report default adalah Indonesia
- ambang semantic duplicate konservatif (minim false positive)
- jalur riset evidence default menggunakan MCP `paper-search-mcp-local` (MCP-first, web sebagai fallback)

## Purpose
Produce a repeatable, evidence-based citation audit for thesis drafts by:
- checking citation integrity between manuscript and `.bib`
- validating DOI/URL accessibility and metadata quality
- verifying whether cited sources support the quoted claim
- detecting duplicate or suspicious (ghost) citations
- generating a markdown report table with actionable fixes
- applying safe bibliography cleanup automatically after audit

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

## MCP Evidence Retrieval (paper-search-mcp-local)
Gunakan MCP `paper-search-mcp-local` sebagai jalur utama untuk validasi sumber dan evidence:
1. Discovery paper:
- Gunakan `mcp_paper-search-_search_papers` dengan query dari `title + author + year` atau `doi`.
2. DOI-centric lookup:
- Jika DOI tersedia, prioritaskan `mcp_paper-search-_get_crossref_paper_by_doi`.
- Tambahkan `mcp_paper-search-_search_unpaywall` untuk cek ketersediaan open-access.
3. PDF/evidence retrieval:
- Gunakan `mcp_paper-search-_download_with_fallback` untuk mencoba sumber native, OA repository, lalu fallback yang tersedia.
4. Metadata-only handling:
- Jika sumber hanya mengembalikan metadata, tandai sebagai `unverifiable` untuk page-level evidence, lalu lanjutkan verifikasi klaim via abstrak/kesimpulan yang tersedia.
5. Web fallback:
- Jika MCP gagal total atau tidak menemukan dokumen relevan, gunakan web fetch sebagai fallback dan catat alasan fallback di report.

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
- fetch source evidence via MCP `paper-search-mcp-local` first, then web fallback only if needed
- recommended MCP sequence per citation:
  - `search_papers` -> `get_crossref_paper_by_doi` (if DOI exists) -> `search_unpaywall` -> `download_with_fallback`
- determine support status:
  - `supported`: source clearly supports claim
  - `partially-supported`: source related but claim is stronger than evidence
  - `unsupported`: no backing for claim
  - `unverifiable`: source inaccessible or insufficient content
- evidence minimum:
  - if page extraction is available from PDF, include page number
  - if page extraction is unavailable, include section/abstract/conclusion summary

Never fabricate page numbers, quotes, or conclusions. If unavailable, explicitly state `not found`.

6. Auto-Cleanup `.bib` (Default)
- Apply safe edits directly after audit:
  - remove exact duplicate entries with identical key+content
  - merge `high` confidence semantic duplicates (same DOI, or same normalized title+year+author/institution with same canonical URL)
  - remove empty placeholder fields (example: `month = {}`)
  - normalize DOI format to canonical value if clearly valid
  - keep original content for unresolved `medium/low` duplicate candidates
- Record every change in the report under cleanup actions.

7. Generate Markdown Report
Use [report template](./assets/report-template.md) and fill all rows from findings.
- Report language must be Indonesian by default.

## Decision Rules
- If only `.bib` is available: run structure and metadata audit only.
- If URL/DOI is inaccessible: mark `unverifiable` and recommend alternative source.
- If source is policy/news page: allow for institutional context claims, but flag for scientific-method claims.
- If duplicate confidence is `medium` or `low`: do not auto-merge; include in review queue.
- If cleanup changes are destructive or ambiguous: present edit plan first and ask confirmation.
- If `paper-search-mcp-local` tidak dapat digunakan sementara, lanjutkan dengan fallback web dan tulis keterbatasan ini pada ringkasan audit.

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

## Output Contract
Always return:
1. `Ringkasan eksekutif` (singkat)
2. `Temuan` (urut berdasarkan severity)
3. `Tabel evidence` (markdown, bahasa Indonesia)
4. `Aksi perapihan .bib yang diterapkan`
5. `Pertanyaan terbuka` untuk merge yang belum pasti atau korelasi lemah

## Example Trigger Prompts
- "Audit Bab 1 dan cek apakah semua sitasi di kalimat punya evidence yang relevan dari sumbernya."
- "Rapikan pustaka.bib, temukan duplikasi, ghost citation, dan URL/DOI mati."
- "Buat tabel markdown audit kutipan: klaim, key sitasi, bukti, halaman, dan rekomendasi perbaikan."
