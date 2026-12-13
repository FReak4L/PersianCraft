# Blender 4.3–5.3, libass 0.17.4 Persian Captions & Gate 4 QA (Dec 2026)

## 1. Persian RTL ASS Captions (`persiancraft/providers/render/ass_captions.py`)
- When `captions.style == "bold_outline"`, emit `BorderStyle=1` (`Outline=6`, `Shadow=3`, `BackColour=&H80000000`) with a single leading `{\blur0.8}` and **zero** mid-line `{...}` tags (preserving HarfBuzz/FriBidi single-run RTL shaping + unmirrored `<1 ms`, `35,000 PSI`). Never emit `Style: BackPlate` (`BorderStyle=3`). Gate strictly on `captions.style == "bold_outline"` so legacy non-bold styles remain intact.
- Optional bottom gradient scrim: cached static RGBA PNG via `overlay=0:H-h:format=auto:shortest=1` (never per-frame `geq`).
- Verify with 100ms headless pytest (`tests/test_ass_visual_qa.py`): `ffmpeg -f lavfi -i "color=c=black@0.0:s=1080x1920:d=1.0,format=rgba,ass=...:shaping=complex:alpha=1"` -> assert safe-zone bbox `[48..932, 220..1460]` and `bbox_fill_ratio < 0.78`.

## 2. Hardened FFmpeg & Audio Mastering (`plate_mux.py`, `cdp_ffmpeg.py`, `master.py`, `sfx_bus.py`)
- Global `-max_alloc 67108864` BEFORE `-i`; per-input `-protocol_whitelist file,pipe -probesize 2000000 -analyzeduration 2000000 -f <sniffed_demuxer>` (+ `-enable_drefs 0` on MP4 only).
- Audio Pass 2 order: `loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:dual_mono=true` -> `aresample=48000` -> `alimiter=limit=0.841395:attack=5:release=50:level=disabled:latency=1` (`-1.5 dBFS`, retaining `>= 0.5 dB` ISP headroom for AAC-LC below Gate 4's `-1.0 dBTP`) -> `aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo` + `-ac 2` (even for mono solo voice).
- `sfx_bus.py`: 0 dB center-compensated stereo balance (`cos(max(0,±pan)*π/2)`), vectorized NumPy mix, NaN scrubbing, odd-sample WAV rejection, 64 MiB LRU decode cache.

## 3. Blender 4.3–5.3 Cutaway Studio (`scripts/blender_cutaway/`)
- Resolve `BLENDER_EEVEE` (`>=5.0`) vs `BLENDER_EEVEE_NEXT`; check `world.node_tree` directly (drop deprecated `world.use_nodes` gate); read F-curves via `bpy_extras.anim_utils.action_get_channelbag_for_slot` (`>=4.4`) with `action.fcurves` fallback.
- Stack zero-dep Geometry Nodes **Screen-Space Stroke Thickness** modifier after `LineArt` on `Studio_LineArt`.
- Aim `Studio_Rim_Light` via `TRACK_TO` -> `Camera_Target`; enable `use_shadows=True` with `use_raytracing=False`; use explicit `ShaderNodeEmission`.
- Replace `use_auto_smooth` / Essentials `.blend` with `bmesh` sharp-edge marking: `edge.smooth = edge.calc_face_angle(0.0) < radians(35.0)` (marks edges sharp when dihedral angle `>= 35°`).
- Attach `apply_cutaway_boolean` to imported `.glb`/`.obj` (`MANIFOLD` if watertight on `>=4.5`, else `EXACT`); evaluate `cutaway_plane_pct` via `depsgraph`.

## 4. Gate 4 MediaQA & Disclosure (`persiancraft/pipeline/media_qa.py`, `runner.py`, `core/db.py`, `providers/export/adapters.py`)
- `ffprobe`: `h264`, `yuv420p`, `bt709` (space/primaries/transfer), `aac` `48000` Hz stereo, file size bounds.
- `ffmpeg`: `silencedetect=n=-50dB:d=1.20` (zero `>=1.20s` dead air), `ebur128=peak=true` (`<= -1.0 dBTP`), A/V duration delta `<= 0.25s`.
- `verify_receipt()` MUST assert `verdict == "PASS"` + canonical SHA-256 (`hmac.compare_digest`); `UNVERIFIED` hard-blocks `JobStage.EXPORTED` and keeps `disclosure_persisted=False`.
- Synthetic media disclosure: `Database.mark_youtube_synthetic_media()` (`persiancraft/core/db.py:623-644`) persists the local SQLite `disclosure_records` flag, and `providers/export/adapters.py:342-412` generates offline publish-sheet payloads (preserving `api_v3_status_patch`; any future live YouTube Data API `videos.update(part="status")` client MUST use read-modify-write preserving `privacyStatus`, `embeddable`, `publicStatsViewable`, `license`). Persist C2PA `>= 2.1` `c2pa.actions` (`trainedAlgorithmicMedia`) + EU AI Act Art. 50 compliance (in force 2026-08-02).
