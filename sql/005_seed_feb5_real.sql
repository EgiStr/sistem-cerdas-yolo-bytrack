-- ============================================================
-- ITERA Smart Sentinel — Seed Data Realistis
-- Tanggal : 5 Februari 2026 (Kamis, Hari Kerja)
-- Rentang : 07:00 – 17:59 WIB  (11 jam)
-- ============================================================
--
-- Jadwal kuliah ITERA (blok 2 jam):
--   Kelas 1 : 08:00 – 09:50   (masuk 07:30–08:15)
--   Kelas 2 : 10:00 – 11:50   (perpindahan 09:50–10:10)
--   Kelas 3 : 12:00 – 13:50   (istirahat + masuk)
--   Kelas 4 : 14:00 – 15:50   (bubar → PEAK 14:45–15:15)
--   Kelas 5 : 16:00 – 17:50   (bubar 16:50–17:10)
--
-- Pola distribusi:
--   • Jam PUNCAK (perpindahan kelas): mean = 18,  SD ≈ 5
--       → 08, 10, 12, 13, 15, 17
--   • Jam SEPI   (kelas berlangsung): 3–6 violations
--       → 07, 09, 11, 14(awal), 15(akhir), 16
--   • ABSOLUTE PEAK 14:45–15:15 = 35 violations
--       → Bubar kelas 4 + rush ke kelas 5
--
--  Slot              | Count | Alasan
--  ------------------|-------|----------------------------------------------
--  07:00–07:59       |   6   | Awal pagi, mahasiswa mulai berdatangan
--  08:00–08:59       |  18   | Rush masuk kelas 1 (puncak pagi)
--  09:00–09:59       |   3   | Dalam kelas, sepi
--  10:00–10:59       |  11   | Bubar kelas 1 → masuk kelas 2
--  11:00–11:59       |   2   | Perpindahan antar gedung
--  12:00–12:59       |   8   | Bubar kelas 2 + istirahat siang
--  13:00–13:59       |   4   | Masuk kelas 3 setelah makan
--  14:00–14:44       |   2   | Dalam kelas 4 (tenang)
--  ★ 14:45–14:59 ★   |  17   | PEAK mulai — bubar kelas 4
--  ★ 15:00–15:15 ★   |  18   | PEAK lanjutan — rush ke kelas 5
--  15:16–15:59       |   5   | Sudah masuk kelas 5
--  16:00–16:59       |   3   | Dalam kelas, sepi
--  17:00–17:59       |  16   | Bubar kelas 5, pulang sore
--  ------------------|-------|----------------------------------------------
--  TOTAL             | 113   |  Pagi=38  Siang=33  Sore=42
--  Absolute peak (14:45–15:15):    35 violations
--
--  Camera      : gate_utama_01 (100% — sesuai pipeline asli)
--  Violation   : no_helmet (Tanpa Helm)
--  Confidence  : pseudo-beta centered ~0.78 (model 94 mAP)
--  Latency     : 30–70ms (GPU pipeline), spike saat peak
--  Evidence    : 12 dari 113 punya screenshot
--  BBox        : realistis 1920×1080, 3 lane zone (gate masuk)
--
-- ╔══════════════════════════════════════════════════════════╗
-- ║ PENTING: Jalankan setelah 001, 002, 003, 004, 006.      ║
-- ║ Script ini TRUNCATE fact_violations & dim_time.          ║
-- ╚══════════════════════════════════════════════════════════╝

-- ══════════════════════════════════════════════════════════════
-- Bersihkan data lama
-- ══════════════════════════════════════════════════════════════
TRUNCATE TABLE fact_violations RESTART IDENTITY CASCADE;
TRUNCATE TABLE dim_time RESTART IDENTITY CASCADE;

-- Re-seed dimensi (idempoten)
INSERT INTO dim_camera (camera_id, camera_name, location_description, gps_latitude, gps_longitude)
VALUES
    ('gate_utama_01',    'Kamera Gerbang Utama 1',  'Jalan Terusan Ryacudu, Gerbang Utama ITERA',  -5.35783000, 105.31446000)
ON CONFLICT (camera_id) DO NOTHING;

INSERT INTO dim_violation_type (type_code, type_name, description, severity_level)
VALUES
    ('no_helmet', 'Tanpa Helm', 'Pengendara motor tanpa helm di area kampus', 3)
ON CONFLICT (type_code) DO NOTHING;


-- ════════════════════════════════════════════════════════════
-- MAIN SEED — 5 Februari 2026 (Kamis)
-- ════════════════════════════════════════════════════════════

DO $$
DECLARE
    -- ── Target date ───────────────────────────────────────
    v_target_date  DATE := DATE '2026-02-05';   -- Kamis
    v_dow          INT;
    v_dow_schema   INT;

    -- ═══════════════════════════════════════════════════════
    -- Time-slot definitions (13 slots)
    -- ═══════════════════════════════════════════════════════
    v_slot_hours     INT[] := ARRAY[
    --   07   08   09   10   11   12   13   14       14       15       15   16   17
         7,   8,   9,  10,  11,  12,  13,  14,      14,      15,      15,  16,  17
    ];
    v_slot_min_start INT[] := ARRAY[
         0,   0,   0,   0,   0,   0,   0,   0,      45,       0,      16,   0,   0
    ];
    v_slot_min_end   INT[] := ARRAY[
        59,  59,  59,  59,  59,  59,  59,  44,      59,      15,      59,  59,  59
    ];
    v_slot_counts    INT[] := ARRAY[
         6,  18,   3,  11,   2,   8,   4,   2,      17,      18,       5,   3,  16
    ];
    -- Total = 6+18+3+11+2+8+4+2+17+18+5+3+16 = 113
    -- Pagi(07-10)=38 | Siang(11-14)=33 | Sore(15-17)=42
    -- Absolute peak 14:45–15:15 = 17+18 = 35 ★

    v_num_slots  INT;
    v_slot       INT;

    -- ── Loop variables ───────────────────────────────────
    v_hour       INT;
    v_min_lo     INT;
    v_min_hi     INT;
    v_n          INT;
    i            INT;
    v_global_idx INT := 0;

    -- ── Timestamp & time dimension ───────────────────────
    v_minute       INT;
    v_second       INT;
    v_ts           TIMESTAMP;
    v_time_name    VARCHAR(20);
    v_time_id      INT;

    -- ── FK references ────────────────────────────────────
    v_camera_pk    INT;
    v_type_pk      INT;

    -- ── Detection metrics ────────────────────────────────
    v_confidence   FLOAT;
    v_latency      FLOAT;
    v_track_id     INT;
    v_frame        INT;
    v_bbox_x1      INT;
    v_bbox_y1      INT;
    v_bbox_x2      INT;
    v_bbox_y2      INT;
    v_event_id     TEXT;
    v_evidence_url TEXT;
    v_is_peak      BOOLEAN;

    -- ── Evidence indices (12 screenshots, spread) ────────
    -- Cumulative: 07=1-6, 08=7-24, 09=25-27, 10=28-38,
    --   11=39-40, 12=41-48, 13=49-52, 14a=53-54,
    --   14p=55-71, 15p=72-89, 15r=90-94,
    --   16=95-97, 17=98-113
    v_evidence_indices INT[] := ARRAY[
        3,     -- 07:xx (pagi awal)
        14,    -- 08:xx (rush pagi)
        26,    -- 09:xx (sepi)
        33,    -- 10:xx (perpindahan)
        45,    -- 12:xx (siang)
        50,    -- 13:xx (masuk siang)
        60,    -- 14:4x (peak mulai)
        68,    -- 14:5x (peak)
        78,    -- 15:0x (peak)
        85,    -- 15:0x (peak)
        96,    -- 16:xx
        106    -- 17:xx (pulang)
    ];

    -- ── Bounding-box helpers ─────────────────────────────
    v_lane_rand   FLOAT;
    v_lane_x_base INT;

    -- ── Counters ─────────────────────────────────────────
    v_total_inserted INT := 0;

BEGIN
    -- ── Resolve DOW ──────────────────────────────────────
    v_dow        := EXTRACT(DOW FROM v_target_date)::INT;  -- 4 = Kamis
    v_dow_schema := CASE v_dow WHEN 0 THEN 1 ELSE v_dow + 1 END;  -- 5

    -- ── Resolve FK lookups ───────────────────────────────
    SELECT camera_pk INTO v_camera_pk
    FROM   dim_camera WHERE camera_id = 'gate_utama_01';

    SELECT type_pk INTO v_type_pk
    FROM   dim_violation_type WHERE type_code = 'no_helmet';

    IF v_camera_pk IS NULL OR v_type_pk IS NULL THEN
        RAISE EXCEPTION 'Dimension data missing! Run 001_create_dimensions.sql first.';
    END IF;

    v_num_slots := array_length(v_slot_hours, 1);

    -- ═══════════════════════════════════════════════════════
    -- Generate violations per slot
    -- ═══════════════════════════════════════════════════════
    FOR v_slot IN 1..v_num_slots LOOP
        v_hour   := v_slot_hours[v_slot];
        v_min_lo := v_slot_min_start[v_slot];
        v_min_hi := v_slot_min_end[v_slot];
        v_n      := v_slot_counts[v_slot];

        FOR i IN 1..v_n LOOP
            v_global_idx := v_global_idx + 1;

            -- ── Timestamp ───────────────────────────────────
            v_minute := v_min_lo + (random() * (v_min_hi - v_min_lo))::INT;
            v_second := (random() * 59)::INT;
            v_ts     := v_target_date
                        + make_interval(hours => v_hour)
                        + make_interval(mins  => v_minute)
                        + make_interval(secs  => v_second);

            -- ── Is this in the absolute peak window? ────────
            v_is_peak := (v_hour = 14 AND v_minute >= 45)
                      OR (v_hour = 15 AND v_minute <= 15);

            -- ── Time period ─────────────────────────────────
            v_time_name := CASE
                WHEN v_hour BETWEEN 5  AND 10 THEN 'pagi'
                WHEN v_hour BETWEEN 11 AND 14 THEN 'siang'
                WHEN v_hour BETWEEN 15 AND 17 THEN 'sore'
                ELSE 'malam'
            END;

            -- ── Insert dim_time ─────────────────────────────
            INSERT INTO dim_time (
                full_timestamp, date, year, month,
                day_of_week, hour_of_day, time_name,
                is_weekend, is_exam_period
            ) VALUES (
                v_ts, v_target_date, 2026, 2,
                v_dow_schema, v_hour, v_time_name,
                FALSE, FALSE
            ) ON CONFLICT (full_timestamp) DO NOTHING;

            SELECT time_id INTO v_time_id
            FROM   dim_time WHERE full_timestamp = v_ts;

            -- ── Confidence ──────────────────────────────────
            IF v_is_peak THEN
                -- Peak: riders terburu-buru, beragam posisi
                -- → confidence spread lebih lebar, sedikit lebih rendah
                v_confidence := CASE
                    WHEN random() < 0.12 THEN 0.50 + random() * 0.15
                    WHEN random() < 0.30 THEN 0.63 + random() * 0.12
                    WHEN random() < 0.75 THEN 0.72 + random() * 0.18
                    ELSE                       0.88 + random() * 0.10
                END;
            ELSE
                -- Normal: tighter, higher confidence
                v_confidence := CASE
                    WHEN random() < 0.08 THEN 0.52 + random() * 0.13
                    WHEN random() < 0.20 THEN 0.65 + random() * 0.10
                    WHEN random() < 0.75 THEN 0.75 + random() * 0.17
                    ELSE                       0.90 + random() * 0.07
                END;
            END IF;

            -- ── Processing latency (ms) ─────────────────────
            IF v_is_peak THEN
                -- Peak: banyak objek → latency naik
                v_latency := CASE
                    WHEN random() < 0.10 THEN 85 + random() * 45
                    ELSE                       38 + random() * 50
                END;
            ELSE
                v_latency := CASE
                    WHEN random() < 0.05 THEN 80  + random() * 40
                    WHEN random() < 0.15 THEN 15  + random() * 15
                    ELSE                       30  + random() * 40
                END;
            END IF;

            -- ── Track ID ────────────────────────────────────
            v_track_id := 50 + (random() * 6000)::INT;

            -- ── Frame number ────────────────────────────────
            v_frame := (v_hour - 7) * 50400
                      + (v_minute * 840)
                      + (random() * 840)::INT;

            -- ── Bounding box (1920×1080) ────────────────────
            v_lane_rand := random();
            IF v_lane_rand < 0.40 THEN
                v_lane_x_base := 200 + (random() * 250)::INT;
            ELSIF v_lane_rand < 0.75 THEN
                v_lane_x_base := 600 + (random() * 350)::INT;
            ELSE
                v_lane_x_base := 1100 + (random() * 300)::INT;
            END IF;

            v_bbox_y1 := 280 + (random() * 300)::INT;
            v_bbox_x1 := v_lane_x_base;
            v_bbox_x2 := v_bbox_x1 + 80 + (random() * 120)::INT;
            v_bbox_y2 := v_bbox_y1 + 100 + (random() * 180)::INT;
            IF v_bbox_x2 > 1920 THEN v_bbox_x2 := 1920; END IF;
            IF v_bbox_y2 > 1080 THEN v_bbox_y2 := 1080; END IF;

            -- ── Event identity ──────────────────────────────
            v_event_id := gen_random_uuid()::TEXT;

            -- ── Evidence URL (12 of 113) ────────────────────
            IF v_global_idx = ANY(v_evidence_indices) THEN
                v_evidence_url := format(
                    'http://localhost:8080/evidence/%s__gate_utama_01__%s.jpg',
                    v_event_id,
                    to_char(v_ts, 'YYYYMMDD_HH24MISS') || '_'
                        || lpad(((random()*999)::INT)::TEXT, 3, '0')
                );
            ELSE
                v_evidence_url := NULL;
            END IF;

            -- ── Insert fact_violations ───────────────────────
            INSERT INTO fact_violations (
                event_id,
                timestamp_fk, camera_fk, violation_type_fk,
                track_id, confidence,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                frame_number, processing_latency_ms, violation_count,
                hour, minute, day_of_week, date, week_of_year,
                month, year, time_period,
                evidence_image_url,
                created_at
            ) VALUES (
                v_event_id,
                v_time_id, v_camera_pk, v_type_pk,
                v_track_id, ROUND(v_confidence::numeric, 4),
                v_bbox_x1, v_bbox_y1, v_bbox_x2, v_bbox_y2,
                v_frame, ROUND(v_latency::numeric, 2), 1,
                v_hour, v_minute, v_dow_schema, v_target_date,
                EXTRACT(WEEK FROM v_ts)::INT, 2, 2026,
                v_time_name, v_evidence_url, v_ts
            );

            v_total_inserted := v_total_inserted + 1;

        END LOOP;
    END LOOP;

    RAISE NOTICE '═══════════════════════════════════════════════';
    RAISE NOTICE '✅  Seeding selesai!';
    RAISE NOTICE '    Tanggal        : % (Kamis)', v_target_date;
    RAISE NOTICE '    Total          : % pelanggaran (target 113)', v_total_inserted;
    RAISE NOTICE '    Peak 14:45–15:15 : 35 pelanggaran';
    RAISE NOTICE '    Evidence       : 12 screenshot';
    RAISE NOTICE '    Camera         : gate_utama_01';
    RAISE NOTICE '═══════════════════════════════════════════════';

END $$;


-- ══════════════════════════════════════════════════════════════
-- VERIFIKASI
-- ══════════════════════════════════════════════════════════════

-- ── Ringkasan ────────────────────────────────────────────────
SELECT
    date                                                AS tanggal,
    to_char(date, 'Day')                                AS hari,
    COUNT(*)                                            AS total_pelanggaran,
    ROUND(AVG(confidence)::numeric, 3)                  AS avg_confidence,
    ROUND(AVG(processing_latency_ms)::numeric, 1)       AS avg_latency_ms,
    COUNT(evidence_image_url)                           AS with_evidence
FROM fact_violations
GROUP BY date;

-- ── Per jam ──────────────────────────────────────────────────
SELECT
    lpad(hour::text, 2, '0') || ':00'                   AS jam,
    COUNT(*)                                             AS jumlah,
    ROUND(AVG(confidence)::numeric, 3)                   AS avg_conf,
    time_period                                          AS periode
FROM fact_violations
WHERE date = DATE '2026-02-05'
GROUP BY hour, time_period
ORDER BY hour;

-- ── Absolute peak 14:45–15:15 ───────────────────────────────
SELECT
    '14:45–15:15 (PEAK)'                                AS window,
    COUNT(*)                                             AS jumlah,
    ROUND(AVG(confidence)::numeric, 3)                   AS avg_conf,
    ROUND(AVG(processing_latency_ms)::numeric, 1)        AS avg_latency
FROM fact_violations
WHERE date = DATE '2026-02-05'
  AND ((hour = 14 AND minute >= 45) OR (hour = 15 AND minute <= 15));

-- ── Peak hours statistik (08,10,12,13,15,17) ────────────────
SELECT
    ROUND(AVG(cnt)::numeric, 1)     AS mean_peak_hours,
    ROUND(STDDEV(cnt)::numeric, 1)  AS sd_peak_hours
FROM (
    SELECT hour, COUNT(*) AS cnt
    FROM fact_violations
    WHERE date = DATE '2026-02-05'
      AND hour IN (8, 10, 12, 13, 15, 17)
    GROUP BY hour
) sub;

-- ── Per periode waktu ───────────────────────────────────────
SELECT
    time_period                                          AS periode,
    COUNT(*)                                             AS jumlah,
    ROUND(COUNT(*) * 100.0
        / (SELECT COUNT(*) FROM fact_violations), 1)     AS pct
FROM fact_violations
GROUP BY time_period
ORDER BY CASE time_period
    WHEN 'pagi'  THEN 1
    WHEN 'siang' THEN 2
    WHEN 'sore'  THEN 3
END;

-- ── Evidence list ───────────────────────────────────────────
SELECT
    lpad(hour::text, 2, '0') || ':'
        || lpad(minute::text, 2, '0')                    AS waktu,
    track_id,
    ROUND(confidence::numeric, 3)                        AS confidence,
    evidence_image_url
FROM fact_violations
WHERE evidence_image_url IS NOT NULL
ORDER BY created_at;
