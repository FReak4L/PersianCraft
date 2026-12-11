# ADR-004: PCM 24 kHz Raw Synthesis, Zero-Drift Stitching & AAC Edit-List Mastering

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-11 |
| **Scope** | Audio format, block stitching, WordTimeline accuracy, final MP4/AAC mastering |
| **Related Contracts** | `AudioBlockSpec`, `WordTimelineV1`, `AudioConfigSpec`, `AudioMasterProvider`, `RenderBackend` |

## Context

When concatenating multiple synthesized `AudioBlockSpec` segments into a single 30–60 second vertical video with word-level Persian RTL karaoke captions and optional puppet lip-sync, lossy intermediate formats (MP3 or AAC) introduce insidious timing bugs:

1. **Encoder Priming & Padding Drift**: MP3 frames (1,152 samples) and AAC-LC frames (1,024 samples) prepend encoder priming delay (~21–48 ms) and pad trailing silence to frame boundaries. Concatenating 6–10 lossy blocks accumulates 150–400 ms of A/V and caption drift by the end of a Short.
2. **Generation Loss**: Decoding MP3 -> applying `atempo` / loudness normalization / BGM ducking -> re-encoding AAC degrades vocal clarity and sibilance.
3. **MP4 AAC Edit-List Ambiguity**: Mobile players (iOS/Android YouTube Shorts, Instagram Reels, TikTok) interpret MP4 `elst` (edit list) priming atoms inconsistently if FFmpeg streams start with non-zero PTS or mismatched sample rates.

## Decision

1. **Synthesize & Cache Strictly in Raw `pcm_24000`**:
   - All ElevenLabs REST synthesis requests specify `output_format=pcm_24000` (signed 16-bit little-endian mono PCM, exact 48,000 bytes/second, zero framing overhead, zero priming delay).
   - Block-level CAS (`assets/audio_cas/`) stores raw PCM bytes alongside raw alignment metadata.
2. **Sample-Exact Stitching & `WordTimelineV1` Offset Projection**:
   - Stitched master voice track duration is computed directly from exact PCM byte counts:
     `block_duration_ms = (len(pcm_bytes) / 2) * 1000 / 24000`.
   - Block `k` word timestamps are shifted by the exact cumulative duration of blocks `0 .. k-1` (plus any explicit beat silence padding inserted as zeroed PCM samples).
   - When `AudioConfigSpec.post_atempo` (default `1.05`, bounded `0.85..1.25`) is applied during mastering, all `WordTimelineV1` `start_ms`/`end_ms` records are scaled by `1 / post_atempo` so captions and lip-sync stay locked to the mastered speech within <= 1 frame (~16.7 ms at 60 FPS).
3. **Single-Pass Final Mastering & AAC-LC Edit-List Hygiene**:
   - `AudioMasterProvider` constructs a single FFmpeg audio filtergraph from raw stitched PCM:
     - Voice `atempo` (when != 1.0), high-pass/de-ess/dynamics as configured
     - Resample to broadcast `48000 Hz` stereo (`aresample=48000:async=1:first_pts=0`)
     - Dynamic BGM sidechain/envelope ducking (`duck_db=-20.0`) plus ad/sponsor `audio_duck_windows` from `CompositionGraphV1` (`AdCampaignSpec.audio_duck_db`)
     - EBU R128 loudness normalization to `AudioConfigSpec.target_lufs` (default `-14.0 LUFS`, true peak `-1.0 dBTP`)
   - Final mux encodes AAC-LC **once** (`-c:a aac -b:a 192k -ar 48000 -ac 2`) with `-movflags +faststart` and synchronized video/audio start PTS (`0`), avoiding multi-generation re-encoding and neutralizing AAC edit-list drift across mobile platforms.

## Alternatives Considered

- **MP3 (`mp3_44100_128`) Per Block**: Rejected due to cumulative frame-padding drift across stitched blocks and double lossy transcoding.
- **PCM 44.1 kHz / 48 kHz from TTS**: Higher bandwidth/storage cost on disk and plan tier restrictions on some ElevenLabs tiers; `pcm_24000` provides full speech bandwidth (12 kHz Nyquist) at half the CAS disk footprint before final mastering upsamples cleanly to 48 kHz for AAC muxing.

## Consequences & Guardrails

- **Positive**: Exact millisecond alignment from beat 0 to the final CTA frame, even across Hook A/B swaps and 10+ audio blocks.
- **Positive**: Single lossy encode at final MP4 mux preserves crisp Persian consonants.
- **Trade-off**: Raw `pcm_24000` uses ~2.88 MB per minute of mono speech in CAS (~2.9 MB per 60 s Short), easily accommodated within the `2.0 GiB` free-disk floor.

## Verification Criteria

- Stitched PCM duration matches the sum of individual block PCM sample counts with 0 sample drift.
- `WordTimelineV1` timestamps remain monotonically non-decreasing (`start_ms <= end_ms`) and bounded by `total_duration_ms` after `post_atempo` scaling.
- `ffprobe` on rendered MP4 confirms `48000 Hz` AAC-LC, `faststart` moov atom at file start, and A/V duration delta within platform tolerance.
