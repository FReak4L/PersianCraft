-- Paired Migration 0002 (UNDO): Cleanly roll back disclosure_records index and table.
DROP INDEX IF EXISTS idx_disclosure_records_updated;
DROP TABLE IF EXISTS disclosure_records;
