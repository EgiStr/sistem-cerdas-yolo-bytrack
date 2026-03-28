# EVIDENCE_DOC

Dokumen ini menyimpan hasil audit konsistensi antara naskah DRAFT, implementasi resmi, dan artefak evidence/benchmark.

## Isi Folder

1. [01_audit_mapping_draft_vs_implementasi.md](01_audit_mapping_draft_vs_implementasi.md)
	- Matriks audit klaim teknis Bab III-V dengan status VALID/DRIFT/BELUM TERBUKTI/KONTRADIKTIF.
	- Sudah diperbarui pasca sinkronisasi DRAFT terhadap implementasi resmi.
2. [02_rencana_rekonsiliasi_klaim_draft.md](02_rencana_rekonsiliasi_klaim_draft.md)
	- Rencana aksi rekonsiliasi beserta status progres per prioritas.
	- Menandai item yang sudah selesai di DRAFT dan item yang masih tertinggal pada layer evidence.

## Ringkasan Status Audit Ulang (2026-03-28)

1. DRAFT sudah sinkron untuk trigger Spark 10 detik, dedup event_id, partition key camera_id:track_id, dan penamaan tabel fact_violations.
2. Script evidence inti sudah disinkronkan dengan runtime resmi (partition key camera_id:track_id, trigger 10 detik, dedup event_id).
3. Drift tersisa terutama pada artefak benchmark historis yang belum diregenerasi.
4. Klaim mAP/precision/recall serta narasi data riil dipertahankan sesuai keputusan penulis.
