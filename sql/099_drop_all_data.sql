-- ============================================================
-- ITERA Smart Sentinel — Drop All Data
-- ============================================================
-- Menghapus semua data dari fact table dan dimension tables.
-- Schema (tabel) TIDAK dihapus, hanya isinya saja.
-- Aman dijalankan berulang kali (idempoten).
--
-- Usage:
--   psql -U postgres -d sentinel_db -f sql/099_drop_all_data.sql
-- ============================================================

-- ── 1. Truncate fact table (CASCADE ke FK references) ────────
TRUNCATE TABLE fact_violations RESTART IDENTITY CASCADE;

-- ── 2. Truncate dimension tables ─────────────────────────────
TRUNCATE TABLE dim_time RESTART IDENTITY CASCADE;

-- Note: dim_camera dan dim_violation_type TIDAK di-truncate
-- karena berisi referensi master statis (kamera, tipe pelanggaran).
-- Uncomment baris di bawah jika ingin menghapus juga:
-- TRUNCATE TABLE dim_camera RESTART IDENTITY CASCADE;
-- TRUNCATE TABLE dim_violation_type RESTART IDENTITY CASCADE;

-- ── 3. Verifikasi ────────────────────────────────────────────
SELECT 'fact_violations'    AS tabel, COUNT(*) AS rows FROM fact_violations
UNION ALL
SELECT 'dim_time',                    COUNT(*)         FROM dim_time
UNION ALL
SELECT 'dim_camera',                  COUNT(*)         FROM dim_camera
UNION ALL
SELECT 'dim_violation_type',          COUNT(*)         FROM dim_violation_type
ORDER BY tabel;

-- ══════════════════════════════════════════════════════════════
DO $$
BEGIN
    RAISE NOTICE '═══════════════════════════════════════════════';
    RAISE NOTICE '🗑️  Drop selesai!';
    RAISE NOTICE '    fact_violations  : TRUNCATED';
    RAISE NOTICE '    dim_time         : TRUNCATED';
    RAISE NOTICE '    dim_camera       : PRESERVED';
    RAISE NOTICE '    dim_violation_type: PRESERVED';
    RAISE NOTICE '═══════════════════════════════════════════════';
END $$;
