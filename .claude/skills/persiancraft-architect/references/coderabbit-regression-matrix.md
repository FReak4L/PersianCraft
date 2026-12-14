# V6 CodeRabbit Regression Matrix Across PRs #27–#37 (Baseline: `v2.1.0`)

> All V6 Track A–D items below were closed across PRs `#38`–`#40`, release `v2.1.0`, and Track D (`df773df`). Keep as a regression-guard ledger when modifying these modules.

| PR | Item | Module Scope | Status (`v2.1.0`) | Resolution Reference |
|---|---|---|---|---|
| #27 | R23 unselected `hook_variants` & `split_compare` `metric`/`value` | `persiancraft/compositor/linter.py`, `persiancraft/compositor/scene_content.py` | RESOLVED | Closed in V6 Track C (`#40`) |
| #29 | R19/R20 skip `hook_variants` | `persiancraft/compositor/linter.py` | RESOLVED | Closed in V6 Track C (`#40`) |
| #29 | `studio_health` unbounded read + symlinked `renders/` | `persiancraft/mcp_server.py`, `persiancraft/pipeline/media_qa.py` | RESOLVED | Closed in V6 Track A (`#38`) |
| #30 | `video_plate` delegation skips `validateBundle()` & contact sheets; `sponsor_banner` | `renderer/engine/cdp_pipe.mjs`, `persiancraft/providers/render/cdp_ffmpeg.py` | RESOLVED | Closed in V6 Track B (`#39`) |
| #31 | `#18` `uv.lock` extras; `#26` PLS `str` encode; `#27` RO OAuth dir; `#32` `bgm_id`/`sfx_id` preflight | `persiancraft/providers/persian_nlp/adapters.py`, `persiancraft/providers/voice/elevenlabs_rest.py`, `persiancraft/pipeline/runner.py`, `uv.lock` | RESOLVED | Code items closed in Track C (`#40`); `uv.lock` synced post-`v2.1.0` in Track D (`df773df`) |
| #33 | `#8b` imported `.glb`/`.obj` never gets `apply_cutaway_boolean` | `scripts/blender_cutaway/render_cutaway_manifest.py` | RESOLVED | Closed in V6 Track B (`#39`) |
| #34 | `#1` NBSP beat-ID drift | `persiancraft/pipeline/runner.py` | RESOLVED | Closed in V6 Track C (`#40`) |
| #35 | `#1b` R24 ZWNJ; `#2` crosswalk beat shift; `#7` `preview_queue` graph precedence; `#8/#9/#12/#13` ASS/CDP | `persiancraft/compositor/linter.py`, `persiancraft/pipeline/preview_queue.py`, `persiancraft/providers/render/ass_captions.py`, `persiancraft/providers/render/cdp_ffmpeg.py` | RESOLVED | Closed in V6 Track B (`#39`) & Track C (`#40`) |
| #36 | `#6` linear cutaway telemetry; colliding `Body.001`; deterministic tmp race | `scripts/blender_cutaway/render_cutaway_manifest.py` | RESOLVED | Closed in V6 Track B (`#39`) |
| #37 | `#2` Pre-dispatch asset prep before `dispatch_started=True`; `#6` no download-phase heartbeat | `persiancraft/providers/video_gen/base.py`, `persiancraft/providers/video_gen/plate_bridge.py` | RESOLVED | Closed in V6 Track A (`#38`) via pre-dispatch `prepare_submission()` & `heartbeat_lease` (legacy unverified private provider pruned in V7 Wave 4) |
