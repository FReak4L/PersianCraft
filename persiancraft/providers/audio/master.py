"""FFmpeg two-pass EBU R128 audio mastering provider with BGM sidechain & ad-slot ducking."""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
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

MASTERING_PROFILES: dict[str, dict[str, float]] = {
    "reels_shorts_competitive": {
        "target_lufs": -14.0,
        "true_peak_dbtp": -1.0,
        "lra": 7.0,
        "bgm_duck_db": -12.0,
    },
    "studio_documentary": {
        "target_lufs": -18.0,
        "true_peak_dbtp": -1.5,
        "lra": 9.0,
        "bgm_duck_db": -12.0,
    },
}


def resolve_mastering_profile(spec: ProjectSpecV1) -> dict[str, float] | None:
    """Resolve optional ``spec.extensions['mastering_profile']`` override, or ``None``."""
    raw = spec.extensions.get("mastering_profile")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(
            f"Invalid mastering_profile {raw!r}; expected one of {sorted(MASTERING_PROFILES)}"
        )
    key = raw.strip().lower()
    if not key:
        return None
    profile = MASTERING_PROFILES.get(key)
    if profile is None:
        raise ValueError(
            f"Unknown mastering_profile {raw!r}; expected one of {sorted(MASTERING_PROFILES)}"
        )
    return dict(profile)


def _resolve_true_peak_dbtp(
    spec: ProjectSpecV1,
    profile: Mapping[str, float] | None = None,
    *,
    default_tp: Any = -1.5,
) -> float:
    """Resolve effective true-peak dBTP ceiling (spec override > profile > default)."""
    raw_tp = spec.extensions.get("true_peak_dbtp")
    if raw_tp is None and profile is not None:
        raw_tp = profile["true_peak_dbtp"]
    if raw_tp is None:
        raw_tp = default_tp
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
    return tp_val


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
                "output_container": "m4a",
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

    def build_4bus_bgm_enhancements(
        self,
        narration_windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]] | None = None,
        voice_pcm16: Sequence[float] | bytes | bytearray | None = None,
        *,
        sample_rate: int = 48000,
        duck_db: float = -12.0,
        attack_ms: int = 80,
        release_ms: int = 220,
        max_carve_bands: int = 5,
        carve_bands: Sequence[tuple[int, float]] | None = None,
    ) -> dict[str, Any]:
        """Build coalesced narration-ducking & dynamic voice-carve EQ filters for the BGM bus."""
        if isinstance(duck_db, bool):
            raise ValueError(f"duck_db must be a finite float <= 0.0, got boolean {duck_db!r}")
        duck_val = float(duck_db)
        if not math.isfinite(duck_val) or duck_val > 0.0:
            raise ValueError(f"duck_db must be a finite float <= 0.0, got {duck_db!r}")

        merged_windows: list[tuple[int, int]] = (
            merge_narration_duck_windows(
                narration_windows_ms,
                attack_ms=attack_ms,
                release_ms=release_ms,
            )
            if narration_windows_ms
            else []
        )
        duck_filters: list[str] = []
        gain_lin = math.pow(10.0, duck_val / 20.0)
        for start_ms, end_ms in merged_windows:
            start_s = float(start_ms) / 1000.0
            end_s = float(end_ms) / 1000.0
            span_s = max(0.002, end_s - start_s)
            atk_s = max(0.001, min(float(attack_ms) / 1000.0, span_s * 0.5))
            rel_s = max(0.001, min(float(release_ms) / 1000.0, span_s * 0.5))
            expr = (
                f"if(between(t,{start_s:.3f},{end_s:.3f}),"
                f"1-(1-{gain_lin:.6f})*min(clip((t-{start_s:.3f})/{atk_s:.3f},0,1),"
                f"clip(({end_s:.3f}-t)/{rel_s:.3f},0,1)),"
                "1)"
            )
            duck_filters.append(f"volume='{expr}':eval=frame")

        if carve_bands is not None:
            resolved_bands: list[tuple[int, float]] = []
            for freq, gain in carve_bands:
                if isinstance(freq, bool) or isinstance(gain, bool):
                    raise ValueError(f"Invalid boolean in carve_bands: {(freq, gain)!r}")
                resolved_bands.append((int(freq), float(gain)))
        elif voice_pcm16 is not None:
            resolved_bands = compute_voice_spectral_carve_bands(
                voice_pcm16,
                sample_rate=sample_rate,
                max_bands=max_carve_bands,
            )
        else:
            resolved_bands = []

        eq_filter = build_spectral_carve_eq_filter(resolved_bands) if resolved_bands else ""
        bgm_filters: list[str] = []
        if eq_filter:
            bgm_filters.append(eq_filter)
        bgm_filters.extend(duck_filters)
        return {
            "merged_duck_windows_ms": merged_windows,
            "duck_db": duck_val,
            "duck_filters": duck_filters,
            "carve_bands": resolved_bands,
            "spectral_carve_eq_filter": eq_filter,
            "bgm_filters": bgm_filters,
        }

    def _build_loudnorm_filter(
        self,
        spec: ProjectSpecV1,
        measured_loudnorm: dict[str, float] | None = None,
        *,
        lra: float | None = None,
        dual_mono: bool = True,
        print_format_json: bool = False,
    ) -> str:
        profile = resolve_mastering_profile(spec)
        target_lufs = (
            profile["target_lufs"] if profile is not None else spec.audio_config.target_lufs
        )
        target_i = _format_lufs(target_lufs)
        effective_lra = (
            lra
            if lra is not None
            else (profile["lra"] if profile is not None else 11.0)
        )
        lra_str = _format_lufs(effective_lra)
        tp_val = _resolve_true_peak_dbtp(
            spec,
            profile,
            default_tp=self.manifest.config.get("true_peak_dbtp"),
        )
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
        narration_windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]] | None = None,
        voice_spectral_carve_bands: Sequence[tuple[int, float]] | None = None,
    ) -> list[str]:
        ac = spec.audio_config
        profile = resolve_mastering_profile(spec)
        voice_chain: list[str] = [
            "highpass=f=80",
            "equalizer=f=2800:t=q:w=1.2:g=2.0",
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=60:makeup=2",
        ]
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
            default_two_pass_lra = (
                float(profile["lra"])
                if profile is not None
                else float(self.manifest.config.get("two_pass_lra", 11.0))
            )
            effective_lra = default_two_pass_lra if lra is None else lra
            effective_dual_mono = True if dual_mono is None else dual_mono
        else:
            default_single_lra = (
                float(profile["lra"])
                if profile is not None
                else float(self.manifest.config.get("lra", 7.0))
            )
            effective_lra = default_single_lra if lra is None else lra
            effective_dual_mono = False if dual_mono is None else dual_mono

        loudnorm_filter = self._build_loudnorm_filter(
            spec,
            measured_loudnorm=measured_loudnorm,
            lra=effective_lra,
            dual_mono=effective_dual_mono,
            print_format_json=print_format_json,
        )

        pad_filter = (
            [f"apad=whole_dur={float(min_duration_s):.3f}"]
            if (
                min_duration_s is not None
                and not isinstance(min_duration_s, bool)
                and math.isfinite(float(min_duration_s))
                and float(min_duration_s) > 0.0
            )
            else []
        )
        stem_norm = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        tp_val = _resolve_true_peak_dbtp(
            spec,
            profile,
            default_tp=self.manifest.config.get("true_peak_dbtp"),
        )
        limit_lin = max(0.0625, min(1.0, math.pow(10.0, tp_val / 20.0)))
        limiter_filter = (
            f"alimiter=limit={limit_lin:.6f}:attack=5:release=50:level=disabled:latency=1"
        )
        # Stay in native fltp (48 kHz stereo) for AAC — zero redundant fltp->s32->fltp round-trip.
        # Place apad=whole_dur AFTER Pass-2 loudnorm so mastered .m4a hits min_duration_s in 1 pass.
        output_tail = (
            []
            if print_format_json
            else [
                "aresample=48000",
                limiter_filter,
                stem_norm,
                *pad_filter,
            ]
        )

        if not has_bgm and not has_sfx:
            solo_tail = [] if print_format_json else output_tail
            return [
                *voice_chain,
                stem_norm,
                *ad_duck_filters,
                loudnorm_filter,
                *solo_tail,
            ]

        # Multi-stem mixes still pad the voice bed before amix(duration=first) so BGM/SFX play
        # across the full min_duration_s, while output_tail ensures post-loudnorm length parity.
        voice_pre_mix = f"{','.join([*voice_chain, *pad_filter])},{stem_norm}"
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
        # split processed voice into sidechain trigger [v_sc] and mix bus [v_mix] when using
        # sidechaincompress (skipped when coalesced narration_windows_ms ducking replaces it),
        # normalize BGM [1:a] once to 48 kHz stereo fltp, apply either dynamic vocal carve EQ
        # or static 3 kHz pocket (never double-notched), apply -14 dB bed, then mix -> loudnorm.
        ratio = max(2.0, min(12.0, abs(ac.duck_db) / 3.0))
        bgm_in_seg = f"[1:a]{stem_norm}[bgm_in]"
        duck_filters: list[str] = []
        carve_eq_filter = ""
        if narration_windows_ms or voice_spectral_carve_bands:
            bgm_duck_db = (
                float(profile.get("bgm_duck_db", -12.0)) if profile is not None else -12.0
            )
            bgm_enh = self.build_4bus_bgm_enhancements(
                narration_windows_ms=narration_windows_ms,
                carve_bands=voice_spectral_carve_bands,
                duck_db=bgm_duck_db,
            )
            duck_filters = list(bgm_enh["duck_filters"])
            carve_eq_filter = str(bgm_enh["spectral_carve_eq_filter"])

        bgm_chain_parts: list[str] = []
        if duck_filters:
            # Coalesced narration envelope ducking replaces sidechaincompress (no double-ducking).
            voice_seg = f"[0:a]{voice_pre_mix}[v_mix]"
            eq_stage = carve_eq_filter if carve_eq_filter else "equalizer=f=3000:t=q:w=1.0:g=-3.0"
            bgm_chain_parts.append(f"[bgm_in]{eq_stage}")
            bgm_chain_parts.extend(duck_filters)
        else:
            voice_seg = f"[0:a]{voice_pre_mix},asplit=2[v_sc][v_mix]"
            bgm_chain_parts.append(
                f"[bgm_in][v_sc]sidechaincompress=detection=rms:threshold=0.04:ratio={ratio:.1f}"
                ":knee=4:attack=20:release=300:makeup=1"
            )
            bgm_chain_parts.append(
                carve_eq_filter if carve_eq_filter else "equalizer=f=3000:t=q:w=1.0:g=-3.0"
            )
        bgm_chain_parts.append("volume=-14dB[bgm]")
        bgm_seg = ",".join(bgm_chain_parts)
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
        narration_windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]] | None = None,
        voice_spectral_carve_bands: Sequence[tuple[int, float]] | None = None,
    ) -> list[str]:
        """Build FFmpeg audio filter stages (linear -af if solo voice, else -filter_complex)."""
        return self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
            has_sfx=has_sfx,
            use_librubberband=use_librubberband,
            min_duration_s=min_duration_s,
            narration_windows_ms=narration_windows_ms,
            voice_spectral_carve_bands=voice_spectral_carve_bands,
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
        narration_windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]] | None = None,
        voice_spectral_carve_bands: Sequence[tuple[int, float]] | None = None,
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
            narration_windows_ms=narration_windows_ms,
            voice_spectral_carve_bands=voice_spectral_carve_bands,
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
        narration_windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]] | None = None,
        voice_spectral_carve_bands: Sequence[tuple[int, float]] | None = None,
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
            narration_windows_ms=narration_windows_ms,
            voice_spectral_carve_bands=voice_spectral_carve_bands,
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
            ]
        )
        if Path(output_path).suffix.lower() in {".m4a", ".mp4"}:
            args.extend(["-movflags", "+faststart"])
        args.append(str(output_path))
        return args


_THIRD_OCTAVE_VOCAL_BANDS_HZ: tuple[int, ...] = (
    250,
    315,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
)


def merge_narration_duck_windows(
    windows_ms: Sequence[tuple[int, int] | Mapping[str, Any]],
    *,
    attack_ms: int = 80,
    release_ms: int = 220,
) -> list[tuple[int, int]]:
    """Coalesce narration ducking gaps ``<= attack_ms + release_ms`` to prevent BGM pumping.

    Adapted from ``reelforge`` ``audio-duck.mjs`` so closely spaced Persian phrases keep BGM
    smoothly ducked instead of oscillating up and down during brief pauses.
    """
    if isinstance(attack_ms, bool) or attack_ms < 0:
        raise ValueError("attack_ms must be non-negative")
    if isinstance(release_ms, bool) or release_ms < 0:
        raise ValueError("release_ms must be non-negative")

    spans: list[tuple[int, int]] = []
    for item in windows_ms:
        if isinstance(item, Mapping):
            raw_s = item.get("start_ms", 0)
            raw_e = item.get("end_ms", raw_s)
        else:
            raw_s = item[0]
            raw_e = item[1]
        if isinstance(raw_s, bool) or isinstance(raw_e, bool):
            raise ValueError(f"Window endpoints must be numeric, not boolean: {item!r}")
        if (isinstance(raw_s, float) and not math.isfinite(raw_s)) or (
            isinstance(raw_e, float) and not math.isfinite(raw_e)
        ):
            raise ValueError(f"Window endpoints must be finite: {item!r}")
        try:
            s = max(0, int(raw_s))
            e = max(s, int(raw_e))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid narration duck window endpoints: {item!r}") from exc
        if e > s:
            spans.append((s, e))

    if not spans:
        return []
    spans.sort(key=lambda pair: (pair[0], pair[1]))
    gap_cap = attack_ms + release_ms
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if (s - pe) <= gap_cap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def compute_voice_spectral_carve_bands(
    voice_samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int = 16000,
    max_cut_db: float = -5.0,
    min_cut_db: float = -1.5,
    max_bands: int = 5,
) -> list[tuple[int, float]]:
    """Compute dominant 3rd-octave vocal frequencies to carve from BGM (hyperframes/audioCarve).

    Uses pure-Python Goertzel energy probing over 13 vocal 3rd-octave centers (250..4000 Hz)
    and returns ``[(freq_hz, cut_db), ...]`` sorted by frequency.
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(max_bands, bool) or max_bands < 1:
        raise ValueError("max_bands must be >= 1")
    if not math.isfinite(max_cut_db) or not math.isfinite(min_cut_db) or max_cut_db > min_cut_db:
        raise ValueError("max_cut_db must be <= min_cut_db and finite")

    if isinstance(voice_samples, (bytes, bytearray)):
        if len(voice_samples) % 2 != 0:
            raise ValueError("PCM16 voice_samples buffer must have even byte length")
        n = len(voice_samples) // 2
        ints = struct.unpack(f"<{n}h", voice_samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in voice_samples]

    if not floats:
        return []

    # Probe up to 150 evenly spaced 20 ms hops across the ENTIRE clip (no tail truncation).
    hop = max(64, round(sample_rate * 0.02))
    total_hops = len(floats) // hop
    max_probes = 150
    if total_hops == 0:
        segments = [floats]
    elif total_hops <= max_probes:
        segments = [floats[idx * hop : (idx + 1) * hop] for idx in range(total_hops)]
    else:
        probe_indices = [
            round(k * (total_hops - 1) / float(max_probes - 1)) for k in range(max_probes)
        ]
        segments = [floats[idx * hop : (idx + 1) * hop] for idx in probe_indices]

    nyquist = sample_rate * 0.5
    eligible_freqs = [f for f in _THIRD_OCTAVE_VOCAL_BANDS_HZ if f < nyquist * 0.92]
    if not eligible_freqs:
        return []

    band_db: list[tuple[int, float]] = []
    for freq in eligible_freqs:
        coeff = 2.0 * math.cos(2.0 * math.pi * float(freq) / float(sample_rate))
        total_power = 0.0
        for seg in segments:
            s1 = 0.0
            s2 = 0.0
            for x in seg:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            total_power += max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)
        mean_power = total_power / max(1, len(segments))
        band_db.append((freq, 10.0 * math.log10(max(1e-12, mean_power))))

    sorted_levels = sorted(lvl for _, lvl in band_db)
    median_db = sorted_levels[len(sorted_levels) // 2]
    peak_db = sorted_levels[-1]
    if peak_db - median_db < 1.0:
        return []

    prominent = [(f, lvl - median_db) for f, lvl in band_db if lvl > median_db]
    prominent.sort(key=lambda item: item[1], reverse=True)
    selected = prominent[:max_bands]
    max_prom = max(p for _, p in selected)

    carve: list[tuple[int, float]] = []
    for freq, prom in selected:
        ratio = prom / max(1e-6, max_prom)
        cut_db = round(min_cut_db + (max_cut_db - min_cut_db) * ratio, 1)
        carve.append((freq, cut_db))
    carve.sort(key=lambda item: item[0])
    return carve


def build_spectral_carve_eq_filter(
    carve_bands: Sequence[tuple[int, float]],
    *,
    q: float = 2.87,
) -> str:
    """Build an FFmpeg 3rd-octave peaking equalizer filter string from ``(freq_hz, gain_db)``."""
    if isinstance(q, bool) or not math.isfinite(q) or q <= 0.0:
        raise ValueError("q must be a positive finite float")
    parts: list[str] = []
    for freq, gain_db in carve_bands:
        if isinstance(freq, bool) or isinstance(gain_db, bool):
            raise ValueError(f"Invalid boolean in spectral carve band: {(freq, gain_db)!r}")
        try:
            f_num = float(freq)
            g_val = float(gain_db)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid spectral carve band: {(freq, gain_db)!r}") from exc
        if not math.isfinite(f_num) or not math.isfinite(g_val):
            raise ValueError(f"Invalid spectral carve band: {(freq, gain_db)!r}")
        f_hz = int(freq)
        if not (20 <= f_hz <= 22000) or not (-24.0 <= g_val <= 0.0):
            raise ValueError(
                f"Spectral carve band out of range (20..22000 Hz, -24..0 dB): {(freq, gain_db)!r}"
            )
        parts.append(f"equalizer=f={f_hz}:t=q:w={q:.2f}:g={g_val:.1f}")
    return ",".join(parts)
