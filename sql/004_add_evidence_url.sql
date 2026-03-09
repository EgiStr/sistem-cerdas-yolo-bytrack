-- ============================================
-- Migration: Add evidence_image_url to fact_violations
-- Run this ONLY on existing databases that were
-- initialized before 005 was added.
-- Safe to run multiple times (idempotent).
-- ============================================

ALTER TABLE fact_violations
    ADD COLUMN IF NOT EXISTS evidence_image_url TEXT;

COMMENT ON COLUMN fact_violations.evidence_image_url
    IS 'HTTP URL of the saved JPEG screenshot taken at the moment of violation';
