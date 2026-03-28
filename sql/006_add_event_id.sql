-- ============================================
-- Migration: Add event_id idempotency key
-- Run this on existing databases created before
-- event_id was introduced in fact_violations.
-- Safe to run multiple times (idempotent).
-- ============================================

ALTER TABLE fact_violations
    ADD COLUMN IF NOT EXISTS event_id VARCHAR(64);

CREATE UNIQUE INDEX IF NOT EXISTS uq_fv_event_id
    ON fact_violations (event_id)
    WHERE event_id IS NOT NULL;

COMMENT ON COLUMN fact_violations.event_id
    IS 'Unique event ID from detector pipeline for idempotent sink writes';
