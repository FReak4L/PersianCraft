-- Paired Migration 0003 (UP): Normalize legacy video_gen:* provider casing and add
-- composite, partial, and covering indexes for job_steps WAI reconciliation and credit_ledger.
UPDATE credit_ledger
SET provider = 'video_gen:' || lower(trim(substr(trim(provider), 11)))
WHERE lower(trim(provider)) GLOB 'video_gen:*'
  AND provider != ('video_gen:' || lower(trim(substr(trim(provider), 11))));

CREATE INDEX IF NOT EXISTS idx_job_steps_stage_updated
    ON job_steps(stage, updated_at, job_id, step_key);

CREATE INDEX IF NOT EXISTS idx_job_steps_job_stage
    ON job_steps(job_id, stage);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_unknown_updated
    ON credit_ledger(status, updated_at)
    WHERE status = 'UNKNOWN_OUTCOME';

CREATE INDEX IF NOT EXISTS idx_credit_ledger_reserved_created
    ON credit_ledger(status, created_at)
    WHERE status = 'RESERVED';

CREATE INDEX IF NOT EXISTS idx_credit_ledger_proj_status_provider_cov
    ON credit_ledger(project_id, status, provider, created_at, est_credits, actual_credits);
