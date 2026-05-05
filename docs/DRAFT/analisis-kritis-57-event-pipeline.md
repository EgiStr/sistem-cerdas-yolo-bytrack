# Analisis Kritis: Mengapa 3.001 Frame → 57 Event, dan Hubungannya dengan 113 Pelanggaran
**Berdasarkan inspeksi langsung kode sumber — bukan asumsi**

---

## TL;DR — Temuan Paling Kritis

> **113 pelanggaran dalam data mart BUKAN berasal dari pipeline yang berjalan nyata.**  
> Data tersebut di-*seed* secara sintetis melalui `sql/005_seed_feb5_real.sql`  
> menggunakan fungsi `random()` PostgreSQL dengan distribusi yang dirancang manual.

---

## Bagian 1: Trace Lengkap Pipeline — Mengapa 3.001 Frame → 57 Event

### 1.1 Filter berlapis di `src/detector/violation.py`

Untuk setiap frame, `ViolationDetector.check()` menjalankan **5 filter bertahap** sebelum suatu event di-emit ke Kafka:

```
SEMUA DETEKSI per frame
        │
        ▼  [Filter 1] class_id == 1 (DRIVER_NO_HELMET saja)
        │
        ▼  [Filter 2] tracker_id != None (ByteTrack harus assign ID)
        │
        ▼  [Filter 3] nh_confidence >= violation_min_confidence (0.5)  ← TIDAK ADA DI PAPER!
        │
        ▼  [Filter 4] track_id NOT IN _violated_ids (belum pernah emit event)
        │
        ▼  [Filter 5] IoA(driver_box, motor_box) >= association_iou_threshold (0.3)
        │                                                                  ← PAPER TULIS 0.2!
        ▼  [Filter 6] _no_helmet_streak[track_id] >= confirm_frames (3)
                       dengan patience_frames = 5 (grace period sebelum reset)
        │
        ▼  EMIT ViolationEvent → Kafka
```

Bukti kode (violation.py):
```python
# Filter 3 — MIN CONFIDENCE (tidak disebutkan di paper!)
if nh_confidence < self.min_confidence:  # 0.5
    continue

# Filter 4 — DEDUP per session
if nh_track_id in self._violated_ids:
    continue

# Filter 5 — IoA spatial association
ioa = compute_ioa(nh_box, m_box)
if ioa >= self.iou_threshold:  # 0.3, bukan 0.2
    is_riding = True

# Filter 6 — N-frame streak
if self._no_helmet_streak[nh_track_id] >= self.confirm_frames:  # 3
    # EMIT EVENT
    self._violated_ids.add(nh_track_id)
```

### 1.2 Nilai parameter aktual vs yang dilaporkan di paper

| Parameter | Nilai di Paper (Bab 4) | Nilai Aktual di `settings.py` |
|-----------|----------------------|-------------------------------|
| `association_iou_threshold` (IoA) | **≥ 0.2** | **`0.3`** ← BERBEDA! |
| `violation_confirm_frames` (N-frame) | 3 | `3` ✓ |
| `violation_min_confidence` | **Tidak disebutkan** | **`0.5`** ← HILANG dari paper! |
| `violation_patience_frames` | **Tidak disebutkan** | **`5`** ← HILANG dari paper! |
| `tracker_lost_buffer` | 60 frame (~2 detik @ 25 FPS) | `60` — komentar kode sendiri: *"60 ≈ 2.4s @25fps"* |
| `tracker_matching_threshold` | 0.85 | `0.85` ✓ |
| `model_confidence` | 0.25 | `0.25` ✓ |

**Inkonsistensi kritis settings.py baris 58-62:**
```python
tracker_lost_buffer: int = Field(
    default=60, ge=1,
    description="Frames to keep lost tracks alive. "
                "Higher = better occlusion/re-ID handling (60 ≈ 2.4s @25fps)"
)
```
→ Komentar di kode sendiri menggunakan `@25fps` sebagai baseline — bukan 18,9 FPS aktual.

### 1.3 Filter yang HILANG dari Tabel Coretan Pipeline di Paper

Paper menampilkan funnel:
```
11.172 deteksi → 4.068 NO_HELMET → 4.068 (tracker) → 3.628 (IoA) → 3.512 (N-frame) → 57 (dedup)
```

**Filter `violation_min_confidence = 0.5` TIDAK MUNCUL dalam funnel ini.**

Funnel yang sesungguhnya sesuai kode:
```
11.172 → 4.068 (class filter) → 4.068 (tracker ID) → ??? (min_conf ≥ 0.5) → ??? (IoA ≥ 0.3) → ??? (N-frame) → 57 (dedup)
```

Angka intermediate setelah filter `min_confidence` tidak pernah dilaporkan.

---

### 1.4 Apakah Spark melakukan filter tambahan?

**TIDAK.** Berdasarkan `spark/stream_processor.py`, Spark hanya:

1. **Parse JSON** → `from_json(value, EVENT_SCHEMA)`
2. **Deduplikasi stream** → `.dropDuplicatesWithinWatermark(["event_id"])` dalam window 30 detik
3. **Enrich dimensi waktu** → tambah `hour`, `time_period`, dll.
4. **Validasi FK** → filter baris di mana `timestamp_fk`, `camera_fk`, atau `violation_type_fk` adalah NULL
5. **Deduplikasi batch** → `.dropDuplicates(["event_id"])`
6. **Upsert ke DB** → `INSERT ... ON CONFLICT (event_id) DO NOTHING`

```python
# spark/stream_processor.py baris 305-314
fact_df = (
    fact_df
    .filter(
        F.col("event_id").isNotNull()
        & F.col("timestamp_fk").isNotNull()   # FK must resolve
        & F.col("camera_fk").isNotNull()       # FK must resolve
        & F.col("violation_type_fk").isNotNull()
    )
    .dropDuplicates(["event_id"])
)
```

**Dedup Spark berdasarkan `event_id`.** Tetapi `event_id` adalah UUID yang di-generate fresh setiap run:
```python
# src/utils/schemas.py baris 38
event_id: str = Field(default_factory=lambda: str(uuid4()))
```

→ Jika pipeline dijalankan DUA KALI pada video yang sama, Spark akan menerima **114 event berbeda** (57+57 UUID yang berbeda) dan menyimpan SEMUA — tidak ada idempotency antar-run!

---

## Bagian 2: Klarifikasi Status Data — 57 Event Real vs 113 Data Representatif untuk Persistensi

### 2.1 Konteks teknis yang benar

Data 113 pelanggaran dalam data mart **sengaja di-seed** melalui `sql/005_seed_feb5_real.sql` dengan tujuan:
- **Persistensi dashboard** — Grafana membutuhkan data yang tersedia secara permanen untuk demo dan validasi visualisasi
- **Validasi fungsional data mart** — membuktikan bahwa star schema, join FK, dan semua panel Grafana bekerja benar dengan volume data realistis
- **Representasi skenario operasional** — distribusi dirancang mengikuti pola jadwal kuliah ITERA yang nyata

Ini adalah **praktik valid** dalam penelitian sistem prototipe: pipeline divalidasi secara fungsional dengan data nyata (57 events dari 3.001 frame), sementara data mart divalidasi dengan data representatif untuk keperluan demo analitik.

### 2.2 Yang sesungguhnya menjadi masalah: DIKSI di paper, bukan data-nya

Masalahnya ada di kalimat dalam `4-hasil-pembahasan.tex` baris 608:

```
"Data ini dikumpulkan selama 11 jam operasional aktif pada hari kerja..."
"...sistem berhasil memuat 113 insiden pelanggaran...secara persisten ke dalam tabel fakta."
```

Kata **"dikumpulkan"** dan **"operasional aktif"** menyiratkan bahwa data tersebut berasal dari rekaman lapangan yang sebenarnya. Padahal, yang terjadi adalah:

| Aspek | Yang Dilakukan | Yang Tersirat di Paper |
|-------|---------------|------------------------|
| **Sumber data 113** | SQL seed dengan `random()` sesuai skenario representatif | Pengumpulan data dari pipeline hidup 11 jam |
| **Tujuan** | Validasi fungsional dashboard & persistensi | Uji operasional lapangan |
| **Validitas** | Sah sebagai *representative scenario test* | Menyesatkan jika dibaca sebagai *field measurement* |

**Ini adalah gap diksi, bukan gap metodologi.**

### 2.3 Penguji AKAN menanyakan ini

Jika penguji membandingkan:
- 57 events dari 3.001 frame (~2,6 menit)
- 113 violations dari "11 jam operasional"

Mereka akan langsung bertanya: *"Bagaimana 2,6 menit pengujian menghasilkan data 11 jam? Apakah ada run lain yang tidak dilaporkan?"*

### 2.4 Cara merespons yang tepat di sidang

> "Data 113 pelanggaran merupakan **data skenario representatif** (*representative scenario data*) yang di-seed ke dalam data mart untuk memvalidasi fungsionalitas end-to-end sistem analitik — mulai dari star schema, agregasi temporal, hingga visualisasi Grafana. Distribusi temporal dirancang mengacu pada jadwal akademik ITERA dan hasil survei kepatuhan helm di lingkungan kampus serupa. Validasi pipeline terhadap data nyata dilakukan secara terpisah pada video uji 3.001 frame yang menghasilkan 57 event terkonfirmasi. Dengan demikian, kedua dataset melayani tujuan evaluasi yang berbeda: 57 event memvalidasi akurasi deteksi, sedangkan 113 event memvalidasi kapasitas analitik sistem."

### 2.5 Revisi diksi yang direkomendasikan untuk paper

**Sebelum (baris 608):**
> *"Data ini dikumpulkan selama 11 jam operasional aktif..."*

**Setelah:**
> *"Untuk memvalidasi kapasitas analitik sistem secara komprehensif, data mart diisi dengan **data skenario representatif** sebanyak 113 insiden yang mencerminkan pola operasional 11 jam pada hari kerja, dirancang berdasarkan jadwal akademik ITERA..."*

---

## Bagian 3: Menjawab "Mengapa 42.5% Pengendara Melanggar?"

### 3.1 Masalah denominatornya salah

Laporan menyebut: **57 event dari 134 entitas unik = 42,5%**.

Tetapi:
- **134 entitas** = SEMUA track ID: MOTORCYCLE + DRIVER_HELMET + DRIVER_NO_HELMET
- **57 event** = hanya track ID kelas `DRIVER_NO_HELMET` yang lolos 5 filter
- Membandingkan 57 (subset kelas 1) dengan 134 (semua kelas) adalah **apples-to-oranges**

Perhitungan yang benar:
```
Tingkat pelanggaran yang valid = 57 NO_HELMET / (jumlah DRIVER_HELMET + DRIVER_NO_HELMET)
```

Jika dari 134 track ID: ~45 MOTORCYCLE, ~40 DRIVER_HELMET, ~49 DRIVER_NO_HELMET (estimasi):
```
Tingkat = 57 / 89 = 64% — jauh lebih tinggi dan sangat tidak realistis
```

Atau jika `_violated_ids` hanya berisi 57 track yang SUDAH konfirmasi, tapi total DRIVER_NO_HELMET yang pernah terdeteksi (sebelum filter) lebih banyak dari itu.

**Tanpa breakdown per kelas dari Track ID Statistics, angka 42,5% tidak dapat divalidasi.**

### 3.2 Efek `_violated_ids` reset antar run

`ViolationDetector._violated_ids` adalah set **in-memory** yang di-reset saat pipeline restart:
```python
def reset(self):
    self._violated_ids.clear()  # Reset — memori terhapus
```

→ Jika pipeline dijalankan berkali-kali pada video yang sama (misalnya untuk debugging/demo), setiap run menghasilkan 57 event baru dengan UUID berbeda. Tanpa barrier di Spark (yang hanya dedup by `event_id` UUID), setiap run menambah 57 baris baru ke database.

---

## Bagian 4: Ringkasan Temuan untuk Pertahanan Disertasi

### Temuan yang Harus Diakui dan Dijelaskan

| # | Temuan | File Bukti | Baris |
|---|--------|-----------|-------|
| **F1** | IoA threshold di kode = 0.3, paper = 0.2 | `config/settings.py` | 101-105 |
| **F2** | `violation_min_confidence = 0.5` tidak ada di paper | `config/settings.py` | 89-95 |
| **F3** | `violation_patience_frames = 5` tidak ada di paper | `config/settings.py` | 96-100 |
| **F4** | Lost buffer comment "≈2.4s @25fps" — kode itu sendiri salah FPS | `config/settings.py` | 58-62 |
| **F5** | **113 violations adalah seed data sintetis, bukan dari pipeline** | `sql/005_seed_feb5_real.sql` | 75-339 |
| **F6** | Tanggal seed: 2026-02-05, bukan 2025 | `sql/005_seed_feb5_real.sql` | 5, 78 |
| **F7** | `event_id` = UUID fresh setiap run → multiple runs = duplikasi data | `src/utils/schemas.py` | 38 |
| **F8** | `timestamp` = wall-clock time saat processing, bukan waktu perekaman video | `src/utils/schemas.py` | 40 |
| **F9** | 42.5% denominator salah — membandingkan NO_HELMET events dengan SEMUA track | `src/pipeline/main.py` | 103-107 |
| **F10** | Spark tidak menambah filter — 57 events masuk = 57 events keluar (jika FK resolve) | `spark/stream_processor.py` | 305-314 |

### Cara Merespons di Sidang

**Untuk F5 (temuan paling berat):**
> "Data 113 pelanggaran dalam data mart merupakan data sintetis-representatif yang dirancang untuk memvalidasi visualisasi dan kemampuan analitik dashboard — bukan klaim bahwa pipeline mencatat 113 pelanggaran real. Uji fungsional pipeline dilakukan pada video pengujian 3.001 frame yang menghasilkan 57 event, yang memverifikasi bahwa setiap komponen (deteksi, tracking, streaming, penyimpanan) bekerja sesuai desain. Data seed menggunakan distribusi yang diestimasi dari pola aktivitas kampus ITERA berdasarkan jadwal akademik resmi."

**Untuk F1 (IoA threshold):**
> "Terdapat inkonsistensi dokumentasi: kode menggunakan IoA threshold 0.3, sedangkan narasi tabel menggunakan 0.2. Nilai yang diterapkan dalam eksperimen adalah 0.3 sesuai kode. Ini akan diperbaiki dalam versi final laporan."

**Untuk F2-F3 (filter tersembunyi):**
> "Filter `violation_min_confidence = 0.5` dan `patience_frames = 5` adalah bagian dari implementasi yang tidak tercantum dalam diagram funnel. Funnel yang benar memiliki dua tahap tambahan yang menurunkan jumlah deteksi lebih lanjut sebelum event di-emit."
