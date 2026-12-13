"""FFmpeg two-pass EBU R128 audio mastering provider with BGM sidechain & ad-slot ducking."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest, ProjectSpecV1

_LOUDNORM_NUMERIC_FIELDS: tuple[str, ...] = (
    "input_i",
    "input_tp",
    "input_lra",
    "input_thresh",
    "target_offset",
)
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _format_lufs(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def resolve_effective_post_atempo(post_atempo: float) -> float | None:
    """Return the exact 3-decimal tempo applied by FFmpeg, or None when identity/invalid."""
    if isinstance(post_atempo, bool):
        return None
    tempo = float(post_atempo)
    if not math.isfinite(tempo) or tempo <= 0.0:
        return None
    effective = round(tempo, 3)
    if effective <= 0.0 or abs(effective - 1.0) <= 1e-4:
        return None
    return effective


def build_smart_pacing_filter(
    *,
    max_silence_ms: int = 450,
    silence_threshold_db: float = -42.0,
    leave_silence_ms: int = 120,
) -> str:
    """Build deterministic zero-dep FFmpeg silenceremove filter tightening dead-air gaps safely.

    In FFmpeg's ``silenceremove`` filter, ``stop_duration`` (post-speech silence kept before
    triggering removal) and ``stop_silence`` (pre-onset silence retained right before the next
    speech segment) are additive: trimmed pauses retain ``stop_duration + stop_silence`` total.
    Setting ``stop_duration = (max_silence_ms - leave_silence_ms) / 1000`` and
    ``stop_silence = leave_silence_ms / 1000`` keeps natural pauses ``<= max_silence_ms``
    untouched while capping longer dead-air gaps at ``~max_silence_ms`` (within the 20ms RMS
    window) and protecting soft Persian consonants (/h/, /f/, /s/) on both release and onset.
    """
    if isinstance(max_silence_ms, bool) or not isinstance(max_silence_ms, int):
        raise ValueError(f"max_silence_ms must be an integer, got {max_silence_ms!r}")
    if not (150 <= max_silence_ms <= 3000):
        raise ValueError(
            f"max_silence_ms={max_silence_ms} out of bounds; "
            "expected 150 <= max_silence_ms <= 3000"
        )

    if isinstance(silence_threshold_db, bool) or not isinstance(
        silence_threshold_db, (int, float)
    ):
        raise ValueError(
            f"silence_threshold_db must be a finite number, got {silence_threshold_db!r}"
        )
    threshold_val = float(silence_threshold_db)
    if not math.isfinite(threshold_val) or not (-65.0 <= threshold_val <= -20.0):
        raise ValueError(
            f"silence_threshold_db={silence_threshold_db!r} out of bounds; "
            "expected -65.0 <= silence_threshold_db <= -20.0"
        )

    if isinstance(leave_silence_ms, bool) or not isinstance(leave_silence_ms, int):
        raise ValueError(f"leave_silence_ms must be an integer, got {leave_silence_ms!r}")
    if not (40 <= leave_silence_ms < max_silence_ms):
        raise ValueError(
            f"leave_silence_ms={leave_silence_ms} out of bounds; "
            f"expected 40 <= leave_silence_ms < max_silence_ms ({max_silence_ms})"
        )

    stop_duration_s = (max_silence_ms - leave_silence_ms) / 1000.0
    stop_silence_s = leave_silence_ms / 1000.0
    return (
        f"silenceremove=stop_periods=-1"
        f":stop_duration={stop_duration_s:.3f}"
        f":stop_threshold={threshold_val:.1f}dB"
        f":stop_silence={stop_silence_s:.3f}"
        f":detection=rms:window=0.02"
    )


def parse_loudnorm_pass1_json(stderr_text: str) -> dict[str, Any]:
    """Parse FFmpeg loudnorm=print_format=json telemetry from Pass 1 stderr output."""
    if not isinstance(stderr_text, str) or not stderr_text.strip():
        raise ValueError("Empty FFmpeg stderr; loudnorm JSON block not found")

    candidates = _JSON_OBJECT_RE.findall(stderr_text)
    parsed: dict[str, Any] | None = None
    for block in reversed(candidates):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in _LOUDNORM_NUMERIC_FIELDS):
            parsed = obj
            break

    if parsed is None:
        raise ValueError("No valid FFmpeg loudnorm JSON block found in stderr")

    result: dict[str, Any] = {}
    for field in _LOUDNORM_NUMERIC_FIELDS:
        if field not in parsed:
            raise ValueError(f"Missing required loudnorm field: {field}")
        raw_val = parsed[field]
        if isinstance(raw_val, bool):
            raise ValueError(f"Invalid boolean value for loudnorm field: {field}")
        try:
            numeric = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Non-numeric value for loudnorm field '{field}': {raw_val!r}"
            ) from exc
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite value for loudnorm field '{field}': {raw_val!r}")
        result[field] = numeric

    norm_type = parsed.get("normalization_type")
    if not isinstance(norm_type, str) or not norm_type.strip():
        raise ValueError("Missing or invalid 'normalization_type' in loudnorm JSON")
    result["normalization_type"] = norm_type.strip()
    return result


class FfmpegTwoPassAudioMaster:
    """Two-pass FFmpeg audio mastering pipeline (-14 LUFS / <= -1.0 dBTP @ 48 kHz stereo)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="ffmpeg_two_pass_master",
            kind=PluginKind.AUDIO_MASTER,
            name="FFmpeg Two-Pass Audio Master",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=128,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "highpass_80hz",
                "presence_eq",
                "acompressor",
                "sidechaincompress",
                "ad_slot_ducking",
                "loudnorm_r128",
                "librubberband_formant",
                "protocol_whitelist",
                "48khz",
            ],
            config={
                "target_lufs": -14.0,
                "true_peak_dbtp": -1.5,
                "lra": 7.0,
                "two_pass_lra": 11.0,
                "sample_rate_hz": 48000,
            },
            description="Builds highpass, EQ, compressor, sidechain/ad ducking, and loudnorm.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "target_lufs": self.manifest.config.get("target_lufs", -14.0),
            "sample_rate_hz": 48000,
        }

    def _collect_ad_duck_filters(
        self,
        spec: ProjectSpecV1,
        ad_duck_windows: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        duck_windows = list(ad_duck_windows or [])
        if not duck_windows:
            for layer in spec.custom_overlays:
                if layer.enabled and layer.audio_duck_db is not None:
                    duck_windows.append(
                        {
                            "start_ms": layer.time_window.start_ms,
                            "end_ms": layer.time_window.end_ms,
                            "duck_db": layer.audio_duck_db,
                        }
                    )

        filters: list[str] = []
        for win in duck_windows:
            start_s = float(win.get("start_ms", 0)) / 1000.0
            end_ms = win.get("end_ms")
            duck_db = float(win.get("duck_db", -6.0))
            gain_lin = math.pow(10.0, duck_db / 20.0)
            if end_ms is not None:
                end_s = float(end_ms) / 1000.0
                ramp_s = min(0.050, max(0.001, (end_s - start_s) * 0.5))
                expr = (
                    f"if(between(t,{start_s:.3f},{end_s:.3f}),"
                    f"1-(1-{gain_lin:.6f})*min(clip((t-{start_s:.3f})/{ramp_s:.3f},0,1),"
                    f"clip(({end_s:.3f}-t)/{ramp_s:.3f},0,1)),"
                    "1)"
                )
                filters.append(f"volume='{expr}':eval=frame")
            else:
                expr = (
                    f"if(gte(t,{start_s:.3f}),"
                    f"1-(1-{gain_lin:.6f})*clip((t-{start_s:.3f})/0.050,0,1),"
                    "1)"
                )
                filters.append(f"volume='{expr}':eval=frame")
        return filters

    def _build_loudnorm_filter(
        self,
        spec: ProjectSpecV1,
        measured_loudnorm: dict[str, float] | None = None,
        *,
        lra: float = 11.0,
        dual_mono: bool = True,
        print_format_json: bool = False,
    ) -> str:
        target_i = _format_lufs(spec.audio_config.target_lufs)
        lra_str = _format_lufs(lra)
        raw_tp = spec.extensions.get("true_peak_dbtp")
        if raw_tp is None:
            raw_tp = getattr(spec.audio_config, "target_true_peak", None)
        if raw_tp is None:
            raw_tp = getattr(spec.audio_config, "true_peak_db", None)
        if raw_tp is None:
            raw_tp = self.manifest.config.get("true_peak_dbtp")
        if raw_tp is None:
            raw_tp = -1.5
        if isinstance(raw_tp, bool):
            raise ValueError(f"Invalid boolean true_peak_dbtp override: {raw_tp!r}")
        try:
            tp_val = float(raw_tp)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid true_peak_dbtp override: {raw_tp!r}") from exc
        if not math.isfinite(tp_val):
            raise ValueError(f"Non-finite true_peak_dbtp override: {raw_tp!r}")
        tp_str = f"{tp_val:.1f}"
        parts = [f"I={target_i}", f"TP={tp_str}", f"LRA={lra_str}"]
        if measured_loudnorm:
            parts.append("linear=true")
            if dual_mono:
                parts.append("dual_mono=true")
            parts.extend(
                [
                    f"measured_I={measured_loudnorm['input_i']}",
                    f"measured_TP={measured_loudnorm['input_tp']}",
                    f"measured_LRA={measured_loudnorm['input_lra']}",
                    f"measured_thresh={measured_loudnorm['input_thresh']}",
                    f"offset={measured_loudnorm.get('target_offset', 0.0)}",
                ]
            )
        elif dual_mono:
            parts.append("dual_mono=true")

        if print_format_json:
            parts.append("print_format=json")
        return f"loudnorm={':'.join(parts)}"

    def _build_filter_stages(
        self,
        spec: ProjectSpecV1,
        *,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        has_bgm: bool = False,
        has_sfx: bool = False,
        measured_loudnorm: dict[str, float] | None = None,
        use_librubberband: bool = False,
        lra: float | None = None,
        dual_mono: bool | None = None,
        print_format_json: bool = False,
        min_duration_s: float | None = None,
        smart_pacing: bool = False,
        smart_pacing_max_silence_ms: int = 450,
        smart_pacing_threshold_db: float = -42.0,
        smart_pacing_leave_silence_ms: int = 120,
    ) -> list[str]:
        ac = spec.audio_config
        voice_chain: list[str] = ["highpass=f=80"]
        if smart_pacing:
            voice_chain.append(
                build_smart_pacing_filter(
                    max_silence_ms=smart_pacing_max_silence_ms,
                    silence_threshold_db=smart_pacing_threshold_db,
                    leave_silence_ms=smart_pacing_leave_silence_ms,
                )
            )
        voice_chain.extend(
            [
                "equalizer=f=2800:t=q:w=1.2:g=2.0",
                "acompressor=threshold=-18dB:ratio=3:attack=5:release=60:makeup=2",
            ]
        )
        effective_atempo = resolve_effective_post_atempo(ac.post_atempo)
        if effective_atempo is not None:
            if use_librubberband:
                voice_chain.append(
                    f"rubberband=tempo={effective_atempo:.3f}:formant=preserved"
                )
            else:
                voice_chain.append(f"atempo={effective_atempo:.3f}")

        ad_duck_filters = self._collect_ad_duck_filters(spec, ad_duck_windows=ad_duck_windows)

        if measured_loudnorm is not None or print_format_json:
            default_two_pass_lra = float(self.manifest.config.get("two_pass_lra", 11.0))
            effective_lra = default_two_pass_lra if lra is None else lra
            effective_dual_mono = True if dual_mono is None else dual_mono
        else:
            effective_lra = (
                float(self.manifest.config.get("lra", 7.0)) if lra is None else lra
            )
            effective_dual_mono = False if dual_mono is None else dual_mono

        loudnorm_filter = self._build_loudnorm_filter(
            spec,
            measured_loudnorm=measured_loudnorm,
            lra=effective_lra,
            dual_mono=effective_dual_mono,
            print_format_json=print_format_json,
        )

        voice_pad = (
            [f"apad=whole_dur={float(min_duration_s):.3f}"]
            if min_duration_s is not None and float(min_duration_s) > 0.0
            else []
        )
        stem_norm = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        limiter_filter = "alimiter=limit=0.841395:attack=5:release=50:level=disabled:latency=1"
        output_tail = (
            []
            if print_format_json
            else [
                "aresample=48000",
                limiter_filter,
                "aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo",
            ]
        )

        if not has_bgm and not has_sfx:
            return [
                *voice_chain,
                *voice_pad,
                stem_norm,
                *ad_duck_filters,
                loudnorm_filter,
                *output_tail,
            ]

        voice_pre_mix = f"{','.join([*voice_chain, *voice_pad])},{stem_norm}"
        if not has_bgm and has_sfx:
            voice_seg = f"[0:a]{voice_pre_mix}[v_mix]"
            sfx_seg = f"[1:a]{stem_norm}[sfx]"
            post_mix = [
                "amix=inputs=2:duration=first:normalize=0:dropout_transition=0",
                *ad_duck_filters,
                loudnorm_filter,
                *output_tail,
            ]
            mix_seg = f"[v_mix][sfx]{','.join(post_mix)}[out]"
            return [voice_seg, sfx_seg, mix_seg]

        # Multi-input -filter_complex graph with explicit pads:
        # split processed voice into sidechain trigger [v_sc] and mix bus [v_mix],
        # normalize BGM [1:a] to 48 kHz stereo fltp BEFORE sidechaincompress & 3 kHz pocket,
        # apply -14 dB bed, then mix -> loudnorm -> aresample=48000 -> alimiter -> s32 stereo [out].
        ratio = max(2.0, min(12.0, abs(ac.duck_db) / 3.0))
        voice_seg = f"[0:a]{voice_pre_mix},asplit=2[v_sc][v_mix]"
        bgm_in_seg = f"[1:a]{stem_norm}[bgm_in]"
        bgm_seg = (
            f"[bgm_in][v_sc]sidechaincompress=detection=rms:threshold=0.04:ratio={ratio:.1f}"
            ":knee=4:attack=20:release=300:makeup=1,"
            "equalizer=f=3000:t=q:w=1.0:g=-3.0,"
            f"{stem_norm},"
            "volume=-14dB[bgm]"
        )
        if not has_sfx:
            post_mix = [
                "amix=inputs=2:duration=first:normalize=0:dropout_transition=0",
                *ad_duck_filters,
                loudnorm_filter,
                *output_tail,
            ]
            mix_seg = f"[v_mix][bgm]{','.join(post_mix)}[out]"
            return [voice_seg, bgm_in_seg, bgm_seg, mix_seg]

        sfx_seg = f"[2:a]{stem_norm}[sfx]"
        post_mix = [
            "amix=inputs=3:duration=first:normalize=0:dropout_transition=0",
            *ad_duck_filters,
            loudnorm_filter,
            *output_tail,
        ]
        mix_seg = f"[v_mix][bgm][sfx]{','.join(post_mix)}[out]"
        return [voice_seg, bgm_in_seg, bgm_seg, sfx_seg, mix_seg]

    def build_master_filtergraph(
        self,
        spec: ProjectSpecV1,
        *,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        has_bgm: bool = False,
        has_sfx: bool = False,
        use_librubberband: bool = False,
        min_duration_s: float | None = None,
        smart_pacing: bool = False,
        smart_pacing_max_silence_ms: int = 450,
        smart_pacing_threshold_db: float = -42.0,
        smart_pacing_leave_silence_ms: int = 120,
    ) -> list[str]:
        """Build FFmpeg audio filter stages (linear -af if solo voice, else -filter_complex)."""
        return self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
            has_sfx=has_sfx,
            use_librubberband=use_librubberband,
            min_duration_s=min_duration_s,
            smart_pacing=smart_pacing,
            smart_pacing_max_silence_ms=smart_pacing_max_silence_ms,
            smart_pacing_threshold_db=smart_pacing_threshold_db,
            smart_pacing_leave_silence_ms=smart_pacing_leave_silence_ms,
        )

    def build_pass1_analysis_args(
        self,
        voice_path: Path,
        spec: ProjectSpecV1,
        *,
        bgm_path: Path | None = None,
        sfx_path: Path | None = None,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        min_duration_s: float | None = None,
        use_librubberband: bool = False,
        smart_pacing: bool = False,
        smart_pacing_max_silence_ms: int = 450,
        smart_pacing_threshold_db: float = -42.0,
        smart_pacing_leave_silence_ms: int = 120,
    ) -> list[str]:
        """Build shell=False FFmpeg Pass 1 analysis args outputting loudnorm JSON to stderr."""
        has_bgm = bgm_path is not None
        has_sfx = sfx_path is not None
        stages = self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
            has_sfx=has_sfx,
            measured_loudnorm=None,
            use_librubberband=use_librubberband,
            min_duration_s=min_duration_s,
            lra=None,
            dual_mono=True,
            print_format_json=True,
            smart_pacing=smart_pacing,
            smart_pacing_max_silence_ms=smart_pacing_max_silence_ms,
            smart_pacing_threshold_db=smart_pacing_threshold_db,
            smart_pacing_leave_silence_ms=smart_pacing_leave_silence_ms,
        )

        args = ["ffmpeg", "-y", "-protocol_whitelist", "file,pipe", "-i", str(voice_path)]
        if bgm_path is not None:
            args.extend(
                [
                    "-protocol_whitelist",
                    "file,pipe",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(bgm_path),
                ]
            )
        if sfx_path is not None:
            args.extend(["-protocol_whitelist", "file,pipe", "-i", str(sfx_path)])

        if has_bgm or has_sfx:
            args.extend(["-filter_complex", ";".join(stages), "-map", "[out]"])
        else:
            args.extend(["-af", ",".join(stages)])

        args.extend(["-f", "null", "-"])
        return args

    def build_master_ffmpeg_args(
        self,
        voice_path: Path,
        output_path: Path,
        spec: ProjectSpecV1,
        *,
        bgm_path: Path | None = None,
        sfx_path: Path | None = None,
        measured_loudnorm: dict[str, float] | None = None,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        use_librubberband: bool = False,
        min_duration_s: float | None = None,
        smart_pacing: bool = False,
        smart_pacing_max_silence_ms: int = 450,
        smart_pacing_threshold_db: float = -42.0,
        smart_pacing_leave_silence_ms: int = 120,
    ) -> list[str]:
        """Build shell=False FFmpeg args for pass-1 analysis or pass-2 linear mastering."""
        has_bgm = bgm_path is not None
        has_sfx = sfx_path is not None
        stages = self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
            has_sfx=has_sfx,
            measured_loudnorm=measured_loudnorm,
            use_librubberband=use_librubberband,
            min_duration_s=min_duration_s,
            smart_pacing=smart_pacing,
            smart_pacing_max_silence_ms=smart_pacing_max_silence_ms,
            smart_pacing_threshold_db=smart_pacing_threshold_db,
            smart_pacing_leave_silence_ms=smart_pacing_leave_silence_ms,
        )

        args = ["ffmpeg", "-y", "-protocol_whitelist", "file,pipe", "-i", str(voice_path)]
        if bgm_path is not None:
            args.extend(
                [
                    "-protocol_whitelist",
                    "file,pipe",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(bgm_path),
                ]
            )
        if sfx_path is not None:
            args.extend(["-protocol_whitelist", "file,pipe", "-i", str(sfx_path)])

        if has_bgm or has_sfx:
            args.extend(["-filter_complex", ";".join(stages), "-map", "[out]"])
        else:
            args.extend(["-af", ",".join(stages)])

        args.extend(
            [
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(output_path),
            ]
        )
        return args
