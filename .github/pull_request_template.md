## Summary

- What modular contract / plugin / overlay / workflow does this PR touch?

## Verification Checklist

- [ ] `pytest -v` passes with 0 failures
- [ ] `ruff check persiancraft tests` passes with 0 errors
- [ ] `gitleaks detect --source . --redact` passes with 0 leaks
- [ ] No core coupling introduced (extensions wired via `PluginRegistry` or `HookBus`)
