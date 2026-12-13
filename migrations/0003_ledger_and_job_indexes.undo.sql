-- Paired Migration 0003 (UNDO): Cleanly roll back migration 0003 ledger and job_steps indexes.
DROP INDEX IF EXISTS idx_credit_ledger_proj_status_provider_cov;
DROP INDEX IF EXISTS idx_credit_ledger_reserved_created;
DROP INDEX IF EXISTS idx_credit_ledger_unknown_updated;
DROP INDEX IF EXISTS idx_job_steps_job_stage;
DROP INDEX IF EXISTS idx_job_steps_stage_updated;
