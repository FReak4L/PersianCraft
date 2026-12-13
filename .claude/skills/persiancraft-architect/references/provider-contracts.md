# VideoGen Provider Contracts & Resilience (Verified Dec 2026)

## 1. Cross-Provider Core Invariants (`persiancraft/providers/video_gen/`)
- **Fail-Closed Allowlist**: Empty `base_url_allowlist` on any `paid_cloud` provider raises `SecurityViolationError`. Validate `base_url`, `extra.*_url` (incl. `queue_base_url`), and allowlist hosts; pass `follow_redirects=False` explicitly; reject `%`, standalone `.`/`..` path segments, and `0x7F` in model IDs.
- **Epoch-Safe Circuit Breaker**: Monotonic `_generation` counter incremented on every state transition; stale completions discarded; `half_open` fails closed when `probe_token is None` or mismatched (preserve `int` probe tokens); `open` ignores `record_failure()` without extending cooldown.
- **RFC 8785 (JCS) CAS Key**: Stdlib JCS (UTF-16-BE key sort, `allow_nan=False`, `-0.0 -> 0`, integral finite float -> `int`) binding `aspect_ratio`, `generate_audio`, NFC `audio_prompt`, and non-workflow `provider_params` (excluding `"workflow"` to preserve hash-only lookup).
- **Download Lease**: Single outer `asyncio.timeout(180.0)` across retries + `heartbeat_lease` 30 s ticker (`TTL/4`) verifying `RESERVED` ownership and cancelling cleanly in `finally`. Container-scoped singleton `VideoGenBulkheads`.

## 2. Verified Dec-2026 Provider Contracts
- **Fal.ai** (`api.fal.ai`, `queue.fal.run`):
  - `GET /v1/models/pricing?endpoint_id=...` requires `Authorization: Key $FAL_KEY`.
  - `GET .../requests/{id}/status` returns **HTTP 202** while `IN_QUEUE`/`IN_PROGRESS` and **200** when `COMPLETED`. MUST accept both `200` and `202`.
  - Always use returned `status_url`/`response_url`/`cancel_url`; fallback uses base `{owner}/{app}` only (never subpath). Kling v2.1 `duration` in `{"5", "10"}`; `first_frame` outranks `reference_image`.
- **WaveSpeed.ai** (`api.wavespeed.ai/api/v3/`):
  - `Authorization: Bearer`; poll `GET /api/v3/predictions/{id}/result`; terminal states: `completed`, `failed`, `cancelled`, `timeout`, `deleted`.
  - `wan-2.2/t2v-720p`: `size` strictly `"1280*720"` or `"720*1280"` (orientation-normalized), `duration` `5` or `8`. `wan-2.2/i2v-720p`: NO `size` param (maps `last_frame -> last_image`). Handle `str` or `dict` in `data.outputs[0]`.
- **Higgsfield** (`https://api.higgsfield.ai`):
  - Auth is **`Authorization: Key KEY_ID:KEY_SECRET`** (NOT `Bearer` / `x-higgsfield-key`).
  - Submit `POST /{model_path}` (supports `Idempotency-Key`); poll returned `status_url`; cancel via `cancel_url`; parse `video.url` / `payload.video.url` + nested `jobs[]`; map `"canceled"` and `"nsfw"` (unbilled); guard `actual_cost_usd` with `is_finite() and >= 0`.
- **RunPod Serverless `worker-comfyui`** (`api.runpod.ai/v2/{endpoint_id}`):
  - `policy` fields (`executionTimeout`, `ttl`) are in **milliseconds**; `base_url` is `null` in catalog (requires explicit operator endpoint URL).
  - Reject empty `{}` or omitted workflow on `submit_job`; enforce `type(v) is int and v == 1` (excluding `bool` and graph-linked `[node_id, idx]` values) across **ALL** nodes for batch-specific keys (`batch_size`, `num_samples`, `num_videos`, `batch_count`), and scope generic keys (`amount`, `repeat`, `count`, `batch`) to latent/image/video/batch/repeat node classes or nodes referencing `samples`/`images`/`latent`.
  - Validate ALL media URLs (`source_video`, `image_url`, `tail_image_url`) with `validate_external_url`. Support v5.0+ `output.images[{filename, type, data}]` alongside `videos`/`video_url`. Enforce `execution_deadline_s` in `plate_bridge.py` poller.
- **Jenca**: **UNVERIFIED / PRIVATE CONTRACT** (zero public Dec-2026 docs). Keep `default_cloud_provider` on `"fal"` and gate live Jenca dispatch behind explicit `extra.allow_unverified_contract` opt-in until operator supplies verified OpenAPI spec. Run local image upload via `asyncio.to_thread` in pre-dispatch `prepare_submission()` *before* `dispatch_started = True`.
