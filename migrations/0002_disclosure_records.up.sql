-- Paired Migration 0002 (UP): Persist YouTube 2026 write-only synthetic media disclosures,
-- C2PA opt-in status, and EU AI Act Art. 50 compliance records in SQLite.
CREATE TABLE IF NOT EXISTS disclosure_records (
    project_id TEXT PRIMARY KEY,
    youtube_contains_synthetic_media INTEGER NOT NULL,
    c2pa_applied INTEGER NOT NULL DEFAULT 0,
    eu_ai_act_art50 INTEGER NOT NULL DEFAULT 0,
    external_video_id TEXT,
    submitted_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_disclosure_records_updated
    ON disclosure_records(updated_at);
