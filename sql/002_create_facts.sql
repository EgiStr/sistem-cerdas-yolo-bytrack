-- ============================================
-- ITERA Smart Sentinel - Fact Table
-- Central fact table for violation events
-- Sesuai proposal Gambar 3.2 dengan tambahan
-- denormalized time fields untuk optimasi Grafana
-- ============================================

CREATE TABLE IF NOT EXISTS fact_violations (
    violation_pk BIGSERIAL PRIMARY KEY,

    -- Event identity (idempotent sink key)
    event_id VARCHAR(64),

    -- Foreign keys (Star Schema sesuai Gambar 3.2)
    timestamp_fk INT REFERENCES dim_time(time_id),
    camera_fk INT REFERENCES dim_camera(camera_pk),
    violation_type_fk INT REFERENCES dim_violation_type(type_pk),

    -- Degenerate dimensions
    track_id INT NOT NULL,
    confidence FLOAT NOT NULL,

    -- Bounding box
    bbox_x1 INT,
    bbox_y1 INT,
    bbox_x2 INT,
    bbox_y2 INT,

    -- Measures
    frame_number INT,
    processing_latency_ms FLOAT,
    violation_count INT DEFAULT 1,

    -- Denormalized time fields (optimasi: menghindari JOIN untuk Grafana)
    hour INT,
    minute INT,
    day_of_week INT,
    date DATE,
    week_of_year INT,
    month INT,
    year INT,
    time_period VARCHAR(20),

    -- Evidence screenshot
    evidence_image_url TEXT,

    -- Metadata
    created_at TIMESTAMP DEFAULT NOW()
);

ALTER TABLE fact_violations
    ADD COLUMN IF NOT EXISTS event_id VARCHAR(64);

-- ============================================
-- Indexes for Grafana dashboard queries
-- ============================================

CREATE INDEX IF NOT EXISTS idx_fv_created_at
    ON fact_violations (created_at);

CREATE INDEX IF NOT EXISTS idx_fv_date
    ON fact_violations (date);

CREATE INDEX IF NOT EXISTS idx_fv_hour
    ON fact_violations (hour);

CREATE INDEX IF NOT EXISTS idx_fv_camera_fk
    ON fact_violations (camera_fk);

CREATE INDEX IF NOT EXISTS idx_fv_time_period
    ON fact_violations (time_period);

CREATE INDEX IF NOT EXISTS idx_fv_timestamp_fk
    ON fact_violations (timestamp_fk);

CREATE UNIQUE INDEX IF NOT EXISTS uq_fv_event_id
    ON fact_violations (event_id)
    WHERE event_id IS NOT NULL;

-- Composite index for common dashboard queries
CREATE INDEX IF NOT EXISTS idx_fv_date_hour_camera
    ON fact_violations (date, hour, camera_fk);

-- ============================================
-- Staging table + DB-native upsert helper
-- Used by Spark foreachBatch to avoid driver-side IN-list dedup.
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
