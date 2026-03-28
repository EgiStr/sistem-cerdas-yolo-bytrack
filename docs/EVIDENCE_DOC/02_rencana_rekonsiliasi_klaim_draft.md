# Rencana Rekonsiliasi Klaim DRAFT

Tanggal: 2026-03-28
Tujuan: menutup gap antara narasi DRAFT dan source of truth implementasi resmi.

Status audit ulang: aksi sinkronisasi DRAFT dan script evidence inti sudah selesai; gap tersisa dominan pada artefak benchmark historis serta penguatan akademik (mAP dan narasi data riil dipertahankan sesuai keputusan penulis).

## Prioritas P0 (wajib sebelum finalisasi naskah)

### P0-1. Sinkronkan narasi Spark trigger interval

Status: SELESAI pada DRAFT

Hasil audit ulang:

1. DRAFT sekarang menyebut trigger 10 detik.
2. Implementasi resmi juga 10 detik.
3. Drift tersisa hanya pada artefak benchmark historis.

Bukti:

1. Implementasi resmi: [spark/stream_processor.py#L383](../../spark/stream_processor.py#L383)
2. Narasi DRAFT terbaru: [docs/DRAFT/4-hasil-pembahasan.tex#L561](../DRAFT/4-hasil-pembahasan.tex#L561), [docs/DRAFT/4-hasil-pembahasan.tex#L563](../DRAFT/4-hasil-pembahasan.tex#L563), [docs/DRAFT/4-hasil-pembahasan.tex#L569](../DRAFT/4-hasil-pembahasan.tex#L569)
3. Evidence historis 5 detik: [benchmark/spark_streaming_metrics.json#L8](../../benchmark/spark_streaming_metrics.json#L8)

Tindak lanjut:

1. Regenerasi artefak benchmark Spark agar profil trigger konsisten.

### P0-2. Sinkronkan dedup key Spark

Status: SELESAI pada DRAFT dan script evidence

Hasil audit ulang:

1. DRAFT dan implementasi resmi sudah sinkron pada dedup event_id.
2. Script evidence juga sudah sinkron dan menulis dedup key event_id.

Bukti:

1. DRAFT terbaru: [docs/DRAFT/4-hasil-pembahasan.tex#L561](../DRAFT/4-hasil-pembahasan.tex#L561)
2. Implementasi resmi: [spark/stream_processor.py#L174](../../spark/stream_processor.py#L174)
3. Script evidence terbaru: [scripts/evidence_streaming.py#L746](../../scripts/evidence_streaming.py#L746)

Tindak lanjut:

1. Regenerasi artefak benchmark Spark agar metadata sinkron terserialisasi ke file output baru.

### P0-3. Klarifikasi status data 113 kejadian

Status: DIPERTAHANKAN SESUAI KEPUTUSAN PENULIS

Catatan:

1. Narasi data riil 113 kejadian dibiarkan tetap untuk menjaga konsistensi naskah.
2. Audit tetap menandai bahwa bukti paling eksplisit saat ini berasal dari skenario seed.

Bukti:

1. Klaim data riil: [docs/DRAFT/4-hasil-pembahasan.tex#L673](../DRAFT/4-hasil-pembahasan.tex#L673)
2. Seed target 113: [sql/005_seed_feb5_real.sql#L333](../../sql/005_seed_feb5_real.sql#L333)

## Prioritas P1 (sangat disarankan)

### P1-1. Rebuild evidence script agar mengikuti implementasi terbaru

Status: SELESAI

Masalah (sebelumnya):

1. Evidence producer masih pakai key track_id saja.
2. Trigger interval dan dedup metadata masih model lama.

Bukti:

1. Partition key camera-aware: [scripts/evidence_streaming.py#L183](../../scripts/evidence_streaming.py#L183), [scripts/evidence_streaming.py#L240](../../scripts/evidence_streaming.py#L240), [scripts/evidence_streaming.py#L672](../../scripts/evidence_streaming.py#L672)
2. Trigger interval metadata 10 detik: [scripts/evidence_streaming.py#L744](../../scripts/evidence_streaming.py#L744)
3. Dedup key metadata event_id: [scripts/evidence_streaming.py#L746](../../scripts/evidence_streaming.py#L746)

Aksi selesai:

1. Key benchmarking sudah diubah menjadi camera_id:track_id agar konsisten dengan producer resmi.
2. Metadata trigger dan dedup pada script evidence sudah disamakan dengan implementasi resmi.

### P1-2. Revisi evidence benchmark class mapping

Status: SELESAI

Masalah (sebelumnya):

1. Script evidence benchmark memakai NO_HELMET_CLS = 0 (mode testing swapped).

Bukti:

1. IoA threshold mengikuti settings runtime: [scripts/evidence_benchmark.py#L68](../../scripts/evidence_benchmark.py#L68)
2. Class ID mengikuti ViolationDetector resmi: [scripts/evidence_benchmark.py#L69](../../scripts/evidence_benchmark.py#L69)
3. Penerapan IoA check memakai threshold runtime: [scripts/evidence_benchmark.py#L198](../../scripts/evidence_benchmark.py#L198)
4. Kelas resmi: [src/detector/violation.py#L88](../../src/detector/violation.py#L88)

Aksi selesai:

1. Benchmark sudah memakai class id resmi dari ViolationDetector.
2. Benchmark sudah memakai IoA threshold dari konfigurasi runtime.

## Prioritas P2 (penguatan kualitas akademik)

### P2-1. Tambahkan artefak mentah metrik model

Masalah:

1. Angka mAP/precision/recall pada DRAFT belum punya bukti machine-readable terpisah.

Aksi:

1. Simpan hasil evaluasi model ke berkas json/csv reproducible di folder benchmark.
2. Rujuk file tersebut langsung dari teks DRAFT.

### P2-2. Tambahkan unit test aturan inti

Masalah:

1. File unit test detector kosong.

Bukti:

1. [tests/test_detector.py](../../tests/test_detector.py)

Aksi:

1. Tambahkan test untuk IoA threshold, N-frame confirm, patience decay, dan dedup per-track.

## Teks Rekomendasi Siap Pakai untuk DRAFT

### Rekomendasi kalimat Spark (aman terhadap perubahan config)

Gunakan formulasi:

"Apache Spark Structured Streaming mengonsumsi event dari Kafka dalam mode micro-batch dengan interval trigger berbasis konfigurasi eksperimen, menerapkan deduplikasi berbasis event_id, lalu memuat hasil ke PostgreSQL secara idempotent melalui mekanisme upsert."

### Rekomendasi kalimat data 113

Gunakan salah satu:

1. Versi seeded:
"Evaluasi operasional pada subbab ini menggunakan skenario data terjadwal yang mereplikasi pola lalu lintas kampus selama 11 jam dengan total 113 kejadian, termasuk puncak 14:45-15:15."

2. Versi riil (hanya jika ada bukti raw):
"Evaluasi operasional pada subbab ini menggunakan data riil hasil inferensi lapangan selama 11 jam dengan total 113 kejadian, sebagaimana ditunjukkan pada lampiran query ekstraksi data mentah."

## Checklist Final Sebelum Sidang/Publikasi

1. Semua angka performa di DRAFT punya satu sumber file evidence yang dapat direproduksi.
2. Trigger Spark, dedup key, dan key partition Kafka konsisten di kode, script evidence, dan narasi.
3. Klaim data riil vs seeded ditulis eksplisit tanpa ambiguitas.
4. Semua tabel angka penting menyebut tanggal eksperimen dan command yang dipakai.
5. Folder evidence menyimpan artefak mentah, bukan hanya ringkasan naratif.
