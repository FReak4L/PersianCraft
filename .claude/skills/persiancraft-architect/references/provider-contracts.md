# VideoGen Provider Contracts & Resilience (Verified Dec 2026)

## 1. Cross-Provider Core Invariants (`persiancraft/providers/video_gen/`)
- **Fail-Closed Allowlist**: Empty `base_url_allowlist` on any `paid_cloud` provider raises `SecurityViolationError`. Validate `base_url`, `extra.*_url` (incl. `queue_base_url`), and allowlist hosts; pass `follow_redirects=False` explicitly; reject `%`, standalone `.`/`..` path segments, and `0x7F` in model IDs.
- **Epoch-Safe Circuit Breaker**: Monotonic `_generation` counter incremented on every state transition; stale completions discarded; `half_open` fails closed when `probe_token is None` or mismatched (preserve `int` probe tokens); `open` ignores `record_failure()` without extending cooldown.
- **Provider-Effective Raw Video CAS + Normalized Rec. 709 Plate CAS**: RFC 8785 (JCS) canonical hashing with NFC + collapsed whitespace prompt normalization, quantized billed duration (`<= 5.5s -> 5s` on discrete `{5, 8}`/`{5, 10}` buckets), excluding provider-ignored `width`/`height`/`fps` from raw CAS keys, plus secondary Normalized Rec. 709 Plate + QA Receipt CAS (`compute_normalized_plate_key`, `lookup_normalized_plate`, `put_normalized_plate`, `materialize_plate`) compatible with `gc_lru_ttl`.
- **Download Lease & Client Reuse**: Single outer `asyncio.timeout(180.0)` and ONE isolated `httpx.AsyncClient` reused across CDN retries (with per-hop cookie clearing) + `heartbeat_lease` 30 s ticker (`TTL/4`) verifying `RESERVED` ownership and cancelling cleanly in `finally`. Container-scoped singleton `VideoGenBulkheads`.
- **Dynamic Cheapest-Qualifying Router**: Routes uncached implicit beats across configured, healthy (`circuit_breaker != open`) cloud providers enforcing `generate_audio: False` on silent plates, clamping `<= 5.5s` beats to `5s`, deduplicating identical `cas_key` beats prior to `max_ai_beats_per_project`, and supporting FLUX Schnell (`$0.003`) Keyframe -> I2V arbitrage.

## 2. Verified Dec-2026 Provider Contracts
- **WaveSpeed.ai** (`api.wavespeed.ai/api/v3/`):
  - `Authorization: Bearer`; poll `GET /api/v3/predictions/{id}/result`; terminal states: `completed`, `failed`, `cancelled`, `timeout`, `deleted`.
  - Default silent 5s/8s: `wavespeed-ai/wan-2.2/t2v-720p-ultra-fast` (`$0.02/s`, `size` strictly `"1280*720"` or `"720*1280"`) & `wavespeed-ai/wan-2.2/i2v-720p-ultra-fast` (`$0.02/s`, NO `size` param). Discrete `{5, 8}` buckets with `<= 5.5s -> 5s` clamping.
  - Default odd durations (`2–4s`, `6–7s`, `9s`): `alibaba/wan-2.6/image-to-video-flash` (`$0.025/s` audio-off, continuous `2–15s`, NO `size` param, ALWAYS explicitly sends `"generate_audio": False` on silent plates).
  - Keyframe support via `generate_keyframe()` (`$0.003/keyframe`). Handle `str` or `dict` in `data.outputs[0]`.
- **Fal.ai** (`api.fal.ai`, `queue.fal.run`):
  - `GET /v1/models/pricing?endpoint_id=...` requires `Authorization: Key $FAL_KEY`.
  - `GET .../requests/{id}/status` returns **HTTP 202** while `IN_QUEUE`/`IN_PROGRESS` and **200** when `COMPLETED`. MUST accept both `200` and `202`.
  - Always use returned `status_url`/`response_url`/`cancel_url`; fallback uses base `{owner}/{app}` only (never subpath). `first_frame` outranks `reference_image`.
  - Tiers: `fal-ai/kling-video/v2.5-turbo/standard/image-to-video` (`$0.042/s`, `{5, 10}`), `fal-ai/kling-video/v2.6/pro/{text-to-video,image-to-video}` (`$0.07/s` audio-off, `{5, 10}`, ALWAYS explicitly sends `"generate_audio": False` on silent plates), and `fal-ai/flux/schnell` (`$0.003/keyframe` via `generate_keyframe()`). Discrete `{5, 10}` buckets clamp `<= 5.5s -> 5s`.
- **Higgsfield** (`https://api.higgsfield.ai`):
  - Auth is **`Authorization: Key KEY_ID:KEY_SECRET`** (NOT `Bearer` / `x-higgsfield-key`).
  - `higgsfield-dop-standard` (`$0.125/gen` ≈ `$0.025/s` for 5s). Submit `POST /{model_path}` (supports `Idempotency-Key`); poll returned `status_url`; cancel via `cancel_url`; parse `video.url` / `payload.video.url` + nested `jobs[]`; map `"canceled"` and `"nsfw"` (unbilled); guard `actual_cost_usd` with `is_finite() and >= 0`.
- **RunPod Serverless `worker-comfyui`** (`api.runpod.ai/v2/{endpoint_id}`):
  - `policy` fields (`executionTimeout`, `ttl`) are in **milliseconds**; `base_url` is `null` in catalog (requires explicit operator endpoint URL).
  - L40S (`$0.000525/s` GPU billing): routed automatically ONLY when warm or batched (`runpod_warm=True` or batch size >= `warm_batch_min_beats`) to amortize cold-start billing.
  - Reject empty `{}` or omitted workflow on `submit_job`; enforce `type(v) is int and v == 1` (excluding `bool` and graph-linked `[node_id, idx]` values) across **ALL** nodes for batch-specific keys (`batch_size`, `num_samples`, `num_videos`, `batch_count`), and scope generic keys (`amount`, `repeat`, `count`, `batch`) to latent/image/video/batch/repeat node classes or nodes referencing `samples`/`images`/`latent`.
  - Validate ALL media URLs (`source_video`, `image_url`, `tail_image_url`) with `validate_external_url`. Support v5.0+ `output.images[{filename, type, data}]` alongside `videos`/`video_url`. Enforce `execution_deadline_s` in `plate_bridge.py` poller.
