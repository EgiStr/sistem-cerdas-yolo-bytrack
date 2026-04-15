---
name: academic-writing
description: Standar best practices untuk revisi naskah akademik Data Engineering dan Data Science agar terukur, konsisten, anti-halusinasi, dan siap audit evidence.
---

# Best Practices Skills Agent

Ubah draft akademik menjadi teks yang jelas, terukur, dan dapat diverifikasi sumbernya.

Mulai dari konteks naskah, petakan klaim, lalu revisi kalimat dengan guardrail evidence.

<HARD-GATE>
Jangan menulis ulang klaim faktual bila belum ada sitasi valid. Jangan menambah kalimat dukungan empiris tanpa evidence line. Jangan mengubah sintaks kode/query.
</HARD-GATE>

## Anti-Pattern: "Kalimat Sudah Bagus, Tidak Perlu Evidence"

Kalimat yang terdengar akademik belum tentu valid. Jika klaim angka, performa, atau metode tidak punya sumber yang bisa ditelusuri, klaim tersebut dianggap belum siap pakai.

## Checklist

Anda WAJIB menjalankan semua langkah ini secara berurutan:

1. **Map konteks naskah** - identifikasi bab, tujuan, dan klaim prioritas.
2. **Map status sitasi** - tandai klaim yang belum punya key atau key lemah.
3. **Revisi struktur kalimat** - pisahkan masalah, solusi, dan luaran.
4. **Kunci istilah teknis** - samakan istilah kunci dan akronim.
5. **Terapkan bahasa terukur** - ganti kata subjektif dengan metrik teknis.
6. **Validasi anti-halusinasi** - pastikan klaim faktual punya evidence line.
7. **Finalisasi output** - keluarkan teks revisi + daftar gap data.

## Process Flow

1. Audit naskah.
2. Tandai klaim tanpa evidence.
3. Revisi kalimat agar konkret dan ringkas.
4. Cek konsistensi istilah lintas paragraf.
5. Jalankan final gate anti-halusinasi.

## Writing Rules

1. Maksimum 25 kata per kalimat.
2. Maksimum 2 istilah teknis utama per kalimat.
3. Gunakan subjek nyata: data, tabel, file, pipeline, sistem.
4. Hindari pembuka generik seperti "Penelitian ini bertujuan".
5. Dilarang em dash.
6. Dilarang klaim adopsi luas tanpa data.
7. Dilarang nada promosi dan personifikasi teknologi.

## Evidence Guardrail

Untuk setiap klaim faktual:
1. Harus ada key sitasi.
2. Harus ada sumber evidence yang bisa dibuka.
3. Harus ada line evidence bila markdown evidence tersedia.

Jika salah satu syarat gagal, status klaim harus ditulis `unverifiable`.

## Output Contract

Keluaran harus langsung dan ringkas:
1. Teks Revisi.
2. Daftar Perubahan Utama.
3. Catatan Konsistensi Istilah.
4. Daftar Klaim `unverifiable` + alasan.
5. Catatan Data/Metrik yang Masih Hilang.

## Definition of Done

Selesai jika:
1. Kalimat lebih ringkas tanpa kehilangan detail teknis.
2. Istilah dan angka konsisten antar bagian.
3. Tidak ada klaim faktual tanpa status evidence yang jelas.
4. Tidak ada klaim tambahan yang tidak terlacak sumbernya.

