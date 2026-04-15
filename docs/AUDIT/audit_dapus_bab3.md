# Audit Dapus Bab 3 - Line Evidence

Sumber draft: [docs/DRAFT/3-metodologi-penelitian.tex](docs/DRAFT/3-metodologi-penelitian.tex).

| Klaim di Bab | Key | Evidence Verbatim (manual) | Line Evidence | Kenapa Ini Bukti Kuat | Status |
|---|---|---|---|---|---|
| Sistem dibangun menggunakan Kappa Architecture dengan alur stream-first untuk pemrosesan real-time dan historis. | kreps2014questioning | "The Lambda Architecture is an approach to building stream processing applications..." | [evidence/mcp_markdown/kreps2014questioning.md](evidence/mcp_markdown/kreps2014questioning.md#L376) | Cuplikan membahas langsung fondasi arsitektur stream processing yang menjadi basis justifikasi desain metodologi Bab 3. | supported |
| Integrasi ByteTrack dipakai untuk menjaga identitas objek antarframe pada kondisi deteksi sulit/oklusi. | zhang2022bytetrack_eccv | "...identities of objects in videos..." dan "...associating almost every detection box..." | [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L15), [evidence/mcp_markdown/zhang2022bytetrack_eccv.md](evidence/mcp_markdown/zhang2022bytetrack_eccv.md#L19) | Evidence menjelaskan langsung masalah kehilangan identitas dan mekanisme asosiasi yang dipakai dalam rancangan pipeline Bab 3. | supported |
