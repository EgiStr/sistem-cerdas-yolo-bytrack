-- ============================================================
-- ITERA Smart Sentinel - Seed Data Historis (30 Hari)
-- ============================================================
-- Data dummy realistis untuk pengujian dashboard Grafana.
-- Pola didasarkan pada jadwal aktivitas kampus ITERA:
--   • Pagi masuk: 06:30–09:00  (puncak tertinggi)
--   • Istirahat siang: 11:30–13:00
--   • Pulang sore: 15:30–18:00
--   • Hari kerja: 50–95 pelanggaran/hari
--   • Akhir pekan: 8–22 pelanggaran/hari
-- Camera split: gate_utama_01 (50%), gate_utama_02 (30%), gate_belakang_01 (20%)
-- Tipe pelanggaran: no_helmet (72%), no_helmet_passenger (28%)
-- ============================================================

DO $$
DECLARE
    v_start_date   DATE      := CURRENT_DATE - INTERVAL '29 days';
    v_day          DATE;
    v_dow          INT;       -- 0=Minggu, 6=Sabtu (PostgreSQL DOW)
    v_is_weekend   BOOLEAN;
    v_n            INT;       -- jumlah pelanggaran hari ini
    i              INT;

    -- Timestamp & dimensi waktu
    v_hour         INT;
    v_minute       INT;
    v_second       INT;
    v_ts           TIMESTAMP;
    v_time_name    VARCHAR(20);
    v_time_id      INT;

    -- Dimensi kamera & tipe
    v_rand         FLOAT;
    v_camera_id    VARCHAR(50);
    v_camera_pk    INT;
    v_type_code    VARCHAR(50);
    v_type_pk      INT;

    -- Metrik
    v_confidence   FLOAT;
    v_latency      FLOAT;
    v_track_id     INT;
    v_frame        INT;
    v_bbox_x1      INT;
    v_bbox_y1      INT;
    v_bbox_x2      INT;
    v_bbox_y2      INT;

    -- Distribusi jam (index 1-24 mewakili jam 0-23)
    -- Bobot mencerminkan pola keluar-masuk kampus ITERA
    v_weights  INT[] := ARRAY[
    --  00  01  02  03  04  05  06  07  08  09  10  11
        0,  0,  0,  0,  0,  1,  6, 18, 22, 13,  4,  5,
    --  12  13  14  15  16  17  18  19  20  21  22  23
        9,  8,  3,  5,  10,  8,  4,  2,  1,  0,  0,  0
    ];
    v_total_w  INT := 119;  -- SUM of weights above
    v_rw       INT;
    v_idx      INT;

BEGIN
    -- ── Hapus data dummy lama jika ada (opsional, komentari jika ingin append) ──
    -- DELETE FROM fact_violations WHERE track_id < 10000;

    v_day := v_start_date;

    WHILE v_day <= CURRENT_DATE LOOP

        v_dow       := EXTRACT(DOW FROM v_day)::INT;
        v_is_weekend := v_dow IN (0, 6);

        -- Jumlah pelanggaran hari ini (realistis per hari kampus)
        IF v_is_weekend THEN
            v_n := 8 + (random() * 14)::INT;
        ELSIF v_dow = 5 THEN   -- Jumat (lebih ramai)
            v_n := 60 + (random() * 35)::INT;
        ELSE
            v_n := 50 + (random() * 45)::INT;
        END IF;

        -- Kurangi pelanggaran untuk hari ini (belum selesai)
        IF v_day = CURRENT_DATE THEN
            v_n := v_n / 3;
        END IF;

        FOR i IN 1..v_n LOOP

            -- ── Pilih jam berbobot ──────────────────────────────
            v_rw  := (random() * v_total_w)::INT + 1;
            v_idx := 1;
            v_hour := 0;
            LOOP
                v_rw := v_rw - v_weights[v_idx];
                IF v_rw <= 0 THEN
                    v_hour := v_idx - 1;  -- jam 0-23
                    EXIT;
                END IF;
                v_idx := v_idx + 1;
                IF v_idx > 24 THEN
                    v_hour := 7;  -- fallback
                    EXIT;
                END IF;
            END LOOP;

            -- Untuk hari ini, batasi pada jam saat ini
            IF v_day = CURRENT_DATE AND v_hour > EXTRACT(HOUR FROM NOW())::INT THEN
                v_hour := EXTRACT(HOUR FROM NOW())::INT;
            END IF;

            v_minute := (random() * 59)::INT;
            v_second := (random() * 59)::INT;
            v_ts     := v_day
                        + (v_hour  || ' hours')::INTERVAL
                        + (v_minute || ' minutes')::INTERVAL
                        + (v_second || ' seconds')::INTERVAL;

            -- ── Periode waktu ───────────────────────────────────
            v_time_name := CASE
                WHEN v_hour BETWEEN 5  AND 10 THEN 'pagi'
                WHEN v_hour BETWEEN 11 AND 14 THEN 'siang'
                WHEN v_hour BETWEEN 15 AND 17 THEN 'sore'
                ELSE 'malam'
            END;

            -- ── Insert dim_time (idempoten) ──────────────────────
            INSERT INTO dim_time (
                full_timestamp, date, year, month,
                day_of_week, hour_of_day, time_name,
                is_weekend, is_exam_period
            ) VALUES (
                v_ts,
                v_day,
                EXTRACT(YEAR  FROM v_ts)::INT,
                EXTRACT(MONTH FROM v_ts)::INT,
                v_dow + 1,   -- simpan 1=Minggu .. 7=Sabtu
                v_hour,
                v_time_name,
                v_is_weekend,
                FALSE
            ) ON CONFLICT (full_timestamp) DO NOTHING;

            SELECT time_id INTO v_time_id
            FROM   dim_time
            WHERE  full_timestamp = v_ts;

            -- ── Pilih kamera ─────────────────────────────────────
            v_rand := random();
            v_camera_id := CASE
                WHEN v_rand < 0.50 THEN 'gate_utama_01'
                WHEN v_rand < 0.80 THEN 'gate_utama_02'
                ELSE                    'gate_belakang_01'
            END;
            SELECT camera_pk INTO v_camera_pk
            FROM   dim_camera
            WHERE  camera_id = v_camera_id;

            -- ── Pilih tipe pelanggaran ────────────────────────────
            v_type_code := CASE WHEN random() < 0.72
                           THEN 'no_helmet'
                           ELSE 'no_helmet_passenger' END;
            SELECT type_pk INTO v_type_pk
            FROM   dim_violation_type
            WHERE  type_code = v_type_code;

            -- ── Metrik deteksi realistis ──────────────────────────
            -- Confidence: mayoritas 0.68-0.92 (distribusi normal miring)
            v_confidence := CASE
                WHEN random() < 0.15 THEN 0.52 + random() * 0.15  -- 0.52-0.67
                WHEN random() < 0.30 THEN 0.67 + random() * 0.13  -- 0.67-0.80
                ELSE                       0.75 + random() * 0.20  -- 0.75-0.95
            END;

            -- Latency: inferensi GPU YOLOv8 (ms)
            v_latency  := 8.0 + random() * 37.0;   -- 8-45 ms

            -- Track ID: per session kamera (reset per video)
            v_track_id := 1 + (random() * 499)::INT;

            -- Frame: kelipatan ~30fps × detik dalam video
            v_frame := 100 + i * 30 + (random() * 300)::INT;

            -- Bounding box realistis untuk video 1280×720
            v_bbox_x1 := (100 + random() * 900)::INT;
            v_bbox_y1 := ( 50 + random() * 450)::INT;
            v_bbox_x2 := v_bbox_x1 + (60 + random() * 120)::INT;
            v_bbox_y2 := v_bbox_y1 + (60 + random() * 120)::INT;

            -- ── Insert fact ───────────────────────────────────────
            INSERT INTO fact_violations (
                timestamp_fk, camera_fk, violation_type_fk,
                track_id, confidence,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                frame_number, processing_latency_ms, violation_count,
                hour, minute, day_of_week, date, week_of_year,
                month, year, time_period, created_at
            ) VALUES (
                v_time_id, v_camera_pk, v_type_pk,
                v_track_id, v_confidence,
                v_bbox_x1, v_bbox_y1, v_bbox_x2, v_bbox_y2,
                v_frame, v_latency, 1,
                v_hour,
                v_minute,
                v_dow + 1,
                v_day,
                EXTRACT(WEEK  FROM v_ts)::INT,
                EXTRACT(MONTH FROM v_ts)::INT,
                EXTRACT(YEAR  FROM v_ts)::INT,
                v_time_name,
                v_ts
            );

        END LOOP; -- per violation

        v_day := v_day + INTERVAL '1 day';

    END LOOP; -- per day

    RAISE NOTICE '✅ Seeding selesai. Total pelanggaran: %',
        (SELECT COUNT(*) FROM fact_violations);

END $$;

-- ── Verifikasi hasil ─────────────────────────────────────────
SELECT
    MIN(date)                    AS tanggal_mulai,
    MAX(date)                    AS tanggal_akhir,
    COUNT(*)                     AS total_pelanggaran,
    COUNT(DISTINCT date)         AS total_hari,
    ROUND(COUNT(*)::numeric
        / NULLIF(COUNT(DISTINCT date), 0), 1) AS rata2_per_hari,
    ROUND(AVG(confidence)::numeric, 3)        AS avg_confidence,
    ROUND(AVG(processing_latency_ms)::numeric, 1) AS avg_latency_ms
FROM fact_violations;

-- ── Distribusi per kamera ────────────────────────────────────
SELECT
    c.camera_id,
    COUNT(*)                     AS total,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM fact_violations), 1) AS pct
FROM fact_violations f
JOIN dim_camera c ON f.camera_fk = c.camera_pk
GROUP BY c.camera_id
ORDER BY total DESC;

-- ── Distribusi per periode ───────────────────────────────────
SELECT
    time_period,
    COUNT(*) AS total,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM fact_violations), 1) AS pct
FROM fact_violations
GROUP BY time_period
ORDER BY total DESC;
