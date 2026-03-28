-- ============================================
-- Migration: Add staging table + DB-native upsert helper
-- Purpose: scalable idempotent sink writes from Spark
-- Safe to run multiple times (idempotent).
-- ============================================

CREATE TABLE IF NOT EXISTS fact_violations_stage (
    event_id VARCHAR(64),
    timestamp_fk INT,
    camera_fk INT,
    violation_type_fk INT,
    track_id INT,
    confidence FLOAT,
    bbox_x1 INT,
    bbox_y1 INT,
    bbox_x2 INT,
    bbox_y2 INT,
    frame_number INT,
    processing_latency_ms FLOAT,
    violation_count INT,
    hour INT,
    minute INT,
    day_of_week INT,
    date DATE,
    week_of_year INT,
    month INT,
    year INT,
    time_period VARCHAR(20),
    evidence_image_url TEXT,
    created_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_fvs_event_id
    ON fact_violations_stage (event_id);

CREATE OR REPLACE FUNCTION upsert_fact_violations_stage()
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    inserted_count INTEGER := 0;
BEGIN
    WITH ins AS (
        INSERT INTO fact_violations (
            event_id,
            timestamp_fk,
            camera_fk,
            violation_type_fk,
            track_id,
            confidence,
            bbox_x1,
            bbox_y1,
            bbox_x2,
            bbox_y2,
            frame_number,
            processing_latency_ms,
            violation_count,
            hour,
            minute,
            day_of_week,
            date,
            week_of_year,
            month,
            year,
            time_period,
            evidence_image_url,
            created_at
        )
        SELECT
            event_id,
            timestamp_fk,
            camera_fk,
            violation_type_fk,
            track_id,
            confidence,
            bbox_x1,
            bbox_y1,
            bbox_x2,
            bbox_y2,
            frame_number,
            processing_latency_ms,
            COALESCE(violation_count, 1),
            hour,
            minute,
            day_of_week,
            date,
            week_of_year,
            month,
            year,
            time_period,
            evidence_image_url,
            created_at
        FROM fact_violations_stage
        WHERE event_id IS NOT NULL
        ON CONFLICT (event_id) WHERE event_id IS NOT NULL DO NOTHING
        RETURNING 1
    )
    SELECT COUNT(*) INTO inserted_count FROM ins;

    TRUNCATE TABLE fact_violations_stage;

    RETURN inserted_count;
END;
$$;

COMMENT ON FUNCTION upsert_fact_violations_stage()
    IS 'Moves rows from fact_violations_stage into fact_violations with idempotent ON CONFLICT(event_id) and truncates stage table.';
