-- ============================================================
-- ITERA Smart Sentinel - Seed Data Historis (90 Hari)
-- ============================================================
-- Data dummy realistis untuk pengujian dashboard Grafana.
-- Pola didasarkan pada jadwal aktivitas kampus ITERA:
--
--   HARI KERJA (Senin-Kamis):
--     • Pagi masuk    : 06:30–09:00  (puncak tertinggi)
--     • Istirahat      : 11:30–13:00
--     • Pulang sore    : 15:30–18:00
--     • Total/hari     : 55–100 pelanggaran
--
--   JUMAT:
--     • Pagi + Jum'at  : 06:30–08:30, 11:00–13:30
--     • Lebih ramai    : 65–105 pelanggaran
--
--   AKHIR PEKAN (Sabtu-Minggu):
--     • Hanya mahasiswa tertentu
--     • Total/hari     : 5–25 pelanggaran
--
--   PERIODE UJIAN (7 hari terakhir sebelum hari ini):
--     • +20% pelanggaran (kulap masuk ujian)
--
-- Camera split  : gate_utama_01 (50%), gate_utama_02 (30%), gate_belakang_01 (20%)
-- Tipe          : no_helmet (Tanpa Helm) — satu tipe pelanggaran
-- Confidence    : beta-like dist centered ~0.78
-- Latency       : 45–100ms (CPU normal), 8–20ms (warm), 105–155ms (spike)
-- ============================================================

-- ╔══════════════════════════════════════════════════════════╗
-- ║ IMPORTANT: Jalankan setelah 001, 002, 003, dan 005.    ║
-- ║ Script ini TRUNCATE fact_violations & dim_time.          ║
-- ╚══════════════════════════════════════════════════════════╝

-- Bersihkan data lama
TRUNCATE TABLE fact_violations RESTART IDENTITY CASCADE;
TRUNCATE TABLE dim_time RESTART IDENTITY CASCADE;

-- Re-seed dimension jika belum ada
INSERT INTO dim_camera (camera_id, camera_name, location_description, gps_latitude, gps_longitude)
VALUES
    ('gate_utama_01',    'Kamera Gerbang Utama 1',  'Jalan Terusan Ryacudu, Gerbang Utama ITERA',  -5.35783000, 105.31446000),
    ('gate_utama_02',    'Kamera Gerbang Utama 2',  'Jalan Terusan Ryacudu, Gerbang Utama ITERA',  -5.35795000, 105.31465000),
    ('gate_belakang_01', 'Kamera Gerbang Belakang', 'Gerbang Belakang ITERA',                      -5.36170000, 105.31800000)
ON CONFLICT (camera_id) DO NOTHING;

INSERT INTO dim_violation_type (type_code, type_name, description, severity_level)
VALUES
    ('no_helmet', 'Tanpa Helm', 'Pengendara motor tanpa helm di area kampus', 3)
ON CONFLICT (type_code) DO NOTHING;


-- ════════════════════════════════════════════════════════════
-- MAIN SEED PROCEDURE
-- ════════════════════════════════════════════════════════════

DO $$
DECLARE
    -- ── Config ────────────────────────────────────────────
    v_total_days   INT := 90;          -- 90 hari ke belakang
    v_start_date   DATE := CURRENT_DATE - (v_total_days - 1);

    -- ── Loop variables ────────────────────────────────────
    v_day          DATE;
    v_dow          INT;       -- 0=Minggu .. 6=Sabtu (PostgreSQL DOW)
    v_is_weekend   BOOLEAN;
    v_is_exam      BOOLEAN;
    v_n            INT;       -- jumlah pelanggaran hari ini
    i              INT;

    -- ── Timestamp & dimensi waktu ─────────────────────────
    v_hour         INT;
    v_minute       INT;
    v_second       INT;
    v_ts           TIMESTAMP;
    v_time_name    VARCHAR(20);
    v_time_id      INT;

    -- ── Dimensi kamera & tipe ─────────────────────────────
    v_rand         FLOAT;
    v_camera_id    VARCHAR(50);
    v_camera_pk    INT;
    v_type_code    VARCHAR(50);
    v_type_pk      INT;

    -- ── Metrik deteksi ────────────────────────────────────
    v_confidence   FLOAT;
    v_latency      FLOAT;
    v_track_id     INT;
    v_frame        INT;
    v_bbox_x1      INT;
    v_bbox_y1      INT;
    v_bbox_x2      INT;
    v_bbox_y2      INT;
    v_evidence_url TEXT;

    -- ── Distribusi jam berbobot (Weekday) ─────────────────
    -- Index 1–24 mewakili jam 00–23.
    -- Bobot mencerminkan pola keluar-masuk kampus ITERA.
    v_weights  INT[] := ARRAY[
    --  00  01  02  03  04  05  06  07  08  09  10  11
         0,  0,  0,  0,  0,  1,  8, 20, 24, 14,  5,  6,
    --  12  13  14  15  16  17  18  19  20  21  22  23
        10,  9,  3,  6, 12, 10,  5,  2,  1,  0,  0,  0
    ];
    v_total_w  INT := 136;  -- SUM di atas

    -- ── Weekend hourly weights (flatter distribution) ─────
    v_weights_we INT[] := ARRAY[
    --  00  01  02  03  04  05  06  07  08  09  10  11
         0,  0,  0,  0,  0,  0,  1,  3,  5,  7,  8,  6,
    --  12  13  14  15  16  17  18  19  20  21  22  23
         5,  4,  3,  4,  6,  5,  3,  1,  0,  0,  0,  0
    ];
    v_total_w_we INT := 61;

    -- ── Weighted hour selection helpers ───────────────────
    v_rw       INT;
    v_idx      INT;
    v_active_weights INT[];
    v_active_total   INT;

    -- ── Counters ──────────────────────────────────────────
    v_total_inserted INT := 0;
    v_day_count      INT := 0;

BEGIN
    v_day := v_start_date;

    WHILE v_day <= CURRENT_DATE LOOP

        v_dow        := EXTRACT(DOW FROM v_day)::INT;
        v_is_weekend := v_dow IN (0, 6);

        -- Periode ujian = 14–7 hari sebelum hari ini (simulasi UTS/UAS)
        v_is_exam := v_day >= (CURRENT_DATE - INTERVAL '14 days')
                 AND v_day <  (CURRENT_DATE - INTERVAL '7 days');

        -- ── Tentukan jumlah pelanggaran harian ────────────
        IF v_is_weekend THEN
            v_n := 5 + (random() * 20)::INT;           -- 5–25
        ELSIF v_dow = 5 THEN   -- Jumat
            v_n := 65 + (random() * 40)::INT;          -- 65–105
        ELSE                    -- Senin–Kamis
            v_n := 55 + (random() * 45)::INT;          -- 55–100
        END IF;

        -- Exam boost +20%
        IF v_is_exam AND NOT v_is_weekend THEN
            v_n := (v_n * 1.20)::INT;
        END IF;

        -- Hari ini belum selesai → hanya sebagian
        IF v_day = CURRENT_DATE THEN
            v_n := GREATEST(v_n / 3, 1);
        END IF;

        -- Pilih distribusi jam aktif
        IF v_is_weekend THEN
            v_active_weights := v_weights_we;
            v_active_total   := v_total_w_we;
        ELSE
            v_active_weights := v_weights;
            v_active_total   := v_total_w;
        END IF;

        FOR i IN 1..v_n LOOP

            -- ── Pilih jam berbobot ────────────────────────
            v_rw  := (random() * v_active_total)::INT + 1;
            v_idx := 1;
            v_hour := 7;  -- fallback
            LOOP
                v_rw := v_rw - v_active_weights[v_idx];
                IF v_rw <= 0 THEN
                    v_hour := v_idx - 1;  -- jam 0–23
                    EXIT;
                END IF;
                v_idx := v_idx + 1;
                IF v_idx > 24 THEN EXIT; END IF;
            END LOOP;

            -- Hari ini: batasi jam ≤ sekarang
            IF v_day = CURRENT_DATE AND v_hour > EXTRACT(HOUR FROM NOW())::INT THEN
                v_hour := GREATEST(EXTRACT(HOUR FROM NOW())::INT - 1, 6);
            END IF;

            v_minute := (random() * 59)::INT;
            v_second := (random() * 59)::INT;
            v_ts     := v_day
                        + make_interval(hours => v_hour)
                        + make_interval(mins  => v_minute)
                        + make_interval(secs  => v_second);

            -- ── Periode waktu ─────────────────────────────
            v_time_name := CASE
                WHEN v_hour BETWEEN 5  AND 10 THEN 'pagi'
                WHEN v_hour BETWEEN 11 AND 14 THEN 'siang'
                WHEN v_hour BETWEEN 15 AND 17 THEN 'sore'
                ELSE 'malam'
            END;

            -- ── Insert dim_time (idempoten) ───────────────
            INSERT INTO dim_time (
                full_timestamp, date, year, month,
                day_of_week, hour_of_day, time_name,
                is_weekend, is_exam_period
            ) VALUES (
                v_ts,
                v_day,
                EXTRACT(YEAR  FROM v_ts)::INT,
                EXTRACT(MONTH FROM v_ts)::INT,
                CASE v_dow
                    WHEN 0 THEN 1   -- Minggu
                    ELSE v_dow + 1  -- Senin=2 .. Sabtu=7
                END,
                v_hour,
                v_time_name,
                v_is_weekend,
                v_is_exam
            ) ON CONFLICT (full_timestamp) DO NOTHING;

            SELECT time_id INTO v_time_id
            FROM   dim_time
            WHERE  full_timestamp = v_ts;

            -- ── Pilih kamera (bervariasi per jam) ─────────
            -- Gate utama lebih ramai pagi; belakang lebih sore
            v_rand := random();
            IF v_hour <= 10 THEN
                v_camera_id := CASE
                    WHEN v_rand < 0.55 THEN 'gate_utama_01'
                    WHEN v_rand < 0.85 THEN 'gate_utama_02'
                    ELSE                    'gate_belakang_01'
                END;
            ELSIF v_hour >= 15 THEN
                v_camera_id := CASE
                    WHEN v_rand < 0.40 THEN 'gate_utama_01'
                    WHEN v_rand < 0.70 THEN 'gate_utama_02'
                    ELSE                    'gate_belakang_01'
                END;
            ELSE
                v_camera_id := CASE
                    WHEN v_rand < 0.50 THEN 'gate_utama_01'
                    WHEN v_rand < 0.80 THEN 'gate_utama_02'
                    ELSE                    'gate_belakang_01'
                END;
            END IF;

            SELECT camera_pk INTO v_camera_pk
            FROM   dim_camera
            WHERE  camera_id = v_camera_id;

            -- ── Tipe pelanggaran (satu saja) ──────────────
            v_type_code := 'no_helmet';

            SELECT type_pk INTO v_type_pk
            FROM   dim_violation_type
            WHERE  type_code = v_type_code;

            -- ── Confidence (pseudo-beta, peak ~0.78) ──────
            v_confidence := CASE
                WHEN random() < 0.10 THEN 0.50 + random() * 0.15  -- 0.50–0.65
                WHEN random() < 0.25 THEN 0.65 + random() * 0.12  -- 0.65–0.77
                WHEN random() < 0.80 THEN 0.75 + random() * 0.17  -- 0.75–0.92
                ELSE                       0.90 + random() * 0.08  -- 0.90–0.98
            END;

            -- ── Processing latency (ms) ───────────────────
            -- YOLOv8s on CPU: 45–100ms normal, occasional spike/fast
            v_latency := CASE
                WHEN random() < 0.05 THEN 105 + random() * 50     -- spike: 105–155ms
                WHEN random() < 0.15 THEN  8  + random() * 12     -- fast:    8–20ms
                ELSE                       45  + random() * 55     -- normal: 45–100ms
            END;

            -- ── Track ID: per camera session ──────────────
            v_track_id := 1 + (random() * 999)::INT;

            -- ── Frame number ──────────────────────────────
            v_frame := 100 + i * 30 + (random() * 600)::INT;

            -- ── Bounding box realistis (1280×720) ─────────
            v_bbox_x1 := (200 + random() * 800)::INT;
            v_bbox_y1 := (150 + random() * 350)::INT;
            v_bbox_x2 := v_bbox_x1 + (70 + random() * 100)::INT;
            v_bbox_y2 := v_bbox_y1 + (80 + random() * 140)::INT;
            IF v_bbox_x2 > 1280 THEN v_bbox_x2 := 1280; END IF;
            IF v_bbox_y2 > 720  THEN v_bbox_y2 := 720;  END IF;

            -- ── Evidence URL (40% punya screenshot) ───────
            IF random() < 0.40 THEN
                v_evidence_url := format(
                    '/evidence/%s/%s/track_%s_%s.jpg',
                    to_char(v_day, 'YYYY-MM-DD'),
                    v_camera_id,
                    v_track_id,
                    to_char(v_ts, 'HH24MISS')
                );
            ELSE
                v_evidence_url := NULL;
            END IF;

            -- ── Insert fact ───────────────────────────────
            INSERT INTO fact_violations (
                timestamp_fk, camera_fk, violation_type_fk,
                track_id, confidence,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                frame_number, processing_latency_ms, violation_count,
                hour, minute, day_of_week, date, week_of_year,
                month, year, time_period,
                evidence_image_url,
                created_at
            ) VALUES (
                v_time_id, v_camera_pk, v_type_pk,
                v_track_id, ROUND(v_confidence::numeric, 4),
                v_bbox_x1, v_bbox_y1, v_bbox_x2, v_bbox_y2,
                v_frame, ROUND(v_latency::numeric, 2), 1,
                v_hour,
                v_minute,
                CASE v_dow WHEN 0 THEN 1 ELSE v_dow + 1 END,
                v_day,
                EXTRACT(WEEK  FROM v_ts)::INT,
                EXTRACT(MONTH FROM v_ts)::INT,
                EXTRACT(YEAR  FROM v_ts)::INT,
                v_time_name,
                v_evidence_url,
                v_ts
            );

            v_total_inserted := v_total_inserted + 1;

        END LOOP; -- per violation

        v_day_count := v_day_count + 1;
        v_day := v_day + INTERVAL '1 day';

    END LOOP; -- per day

    RAISE NOTICE '═══════════════════════════════════════════════';
    RAISE NOTICE '✅  Seeding selesai!';
    RAISE NOTICE '    Hari  : % hari', v_day_count;
    RAISE NOTICE '    Baris : % pelanggaran', v_total_inserted;
    RAISE NOTICE '═══════════════════════════════════════════════';

END $$;


-- ══════════════════════════════════════════════════════════════
-- VERIFIKASI HASIL
-- ══════════════════════════════════════════════════════════════

-- ── Ringkasan umum ───────────────────────────────────────────
SELECT
    MIN(date)                                         AS tanggal_mulai,
    MAX(date)                                         AS tanggal_akhir,
    COUNT(*)                                          AS total_pelanggaran,
    COUNT(DISTINCT date)                              AS total_hari,
    ROUND(COUNT(*)::numeric
        / NULLIF(COUNT(DISTINCT date), 0), 1)         AS rata2_per_hari,
    ROUND(AVG(confidence)::numeric, 3)                AS avg_confidence,
    ROUND(AVG(processing_latency_ms)::numeric, 1)     AS avg_latency_ms,
    COUNT(evidence_image_url)                         AS total_with_evidence
FROM fact_violations;

-- ── Distribusi per kamera ────────────────────────────────────
SELECT
    c.camera_id,
    c.camera_name,
    COUNT(*)                                          AS total,
    ROUND(COUNT(*) * 100.0
        / (SELECT COUNT(*) FROM fact_violations), 1)  AS pct
FROM fact_violations f
JOIN dim_camera c ON f.camera_fk = c.camera_pk
GROUP BY c.camera_id, c.camera_name
ORDER BY total DESC;

-- ── Distribusi per periode waktu ─────────────────────────────
SELECT
    time_period,
    COUNT(*)                                          AS total,
    ROUND(COUNT(*) * 100.0
        / (SELECT COUNT(*) FROM fact_violations), 1)  AS pct
FROM fact_violations
GROUP BY time_period
ORDER BY CASE time_period
    WHEN 'pagi'   THEN 1
    WHEN 'siang'  THEN 2
    WHEN 'sore'   THEN 3
    WHEN 'malam'  THEN 4
END;

-- ── Distribusi per tipe pelanggaran ──────────────────────────
SELECT
    vt.type_code,
    vt.type_name,
    COUNT(*)                                          AS total,
    ROUND(COUNT(*) * 100.0
        / (SELECT COUNT(*) FROM fact_violations), 1)  AS pct
FROM fact_violations f
JOIN dim_violation_type vt ON f.violation_type_fk = vt.type_pk
GROUP BY vt.type_code, vt.type_name
ORDER BY total DESC;

-- ── Weekday vs Weekend ───────────────────────────────────────
SELECT
    CASE WHEN EXTRACT(DOW FROM date) IN (0,6)
         THEN 'Weekend' ELSE 'Weekday' END           AS day_type,
    COUNT(*)                                          AS total,
    ROUND(AVG(confidence)::numeric, 3)                AS avg_confidence,
    ROUND(AVG(processing_latency_ms)::numeric, 1)     AS avg_latency_ms,
    COUNT(DISTINCT date)                              AS num_days,
    ROUND(COUNT(*)::numeric
        / NULLIF(COUNT(DISTINCT date), 0), 1)         AS avg_per_day
FROM fact_violations
GROUP BY 1
ORDER BY 1;

-- ── Top 10 hari paling ramai ─────────────────────────────────
SELECT
    date,
    to_char(date, 'Day')                              AS hari,
    COUNT(*)                                          AS total_pelanggaran,
    ROUND(AVG(confidence)::numeric, 3)                AS avg_confidence
FROM fact_violations
GROUP BY date
ORDER BY total_pelanggaran DESC
LIMIT 10;

-- ── Confidence distribution ──────────────────────────────────
SELECT
    CASE
        WHEN confidence >= 0.90 THEN '0.90-1.00'
        WHEN confidence >= 0.80 THEN '0.80-0.89'
        WHEN confidence >= 0.70 THEN '0.70-0.79'
        WHEN confidence >= 0.60 THEN '0.60-0.69'
        ELSE '0.50-0.59'
    END                                               AS confidence_range,
    COUNT(*)                                          AS total,
    ROUND(COUNT(*) * 100.0
        / (SELECT COUNT(*) FROM fact_violations), 1)  AS pct
FROM fact_violations
GROUP BY 1
ORDER BY 1;

-- ── Exam period impact ───────────────────────────────────────
SELECT
    CASE WHEN dt.is_exam_period THEN 'Exam Period' ELSE 'Normal' END AS period,
    COUNT(*)                                          AS total,
    COUNT(DISTINCT f.date)                            AS num_days,
    ROUND(COUNT(*)::numeric
        / NULLIF(COUNT(DISTINCT f.date), 0), 1)       AS avg_per_day
FROM fact_violations f
JOIN dim_time dt ON f.timestamp_fk = dt.time_id
WHERE f.date >= CURRENT_DATE - INTERVAL '21 days'
GROUP BY 1
ORDER BY 1;
