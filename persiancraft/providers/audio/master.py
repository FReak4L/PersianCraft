"""FFmpeg two-pass EBU R128 audio mastering provider with BGM sidechain & ad-slot ducking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest, ProjectSpecV1


def _format_lufs(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


class FfmpegTwoPassAudioMaster:
    """Two-pass FFmpeg audio mastering pipeline targeting -14 LUFS / -1.0 dBTP @ 48 kHz."""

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
                "48khz",
            ],
            config={
                "target_lufs": -14.0,
                "true_peak_dbtp": -1.0,
                "lra": 7.0,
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
            if end_ms is not None:
                end_s = float(end_ms) / 1000.0
                filters.append(
                    f"volume=enable='between(t,{start_s:.3f},{end_s:.3f})':volume={duck_db:g}dB"
                )
            else:
                filters.append(f"volume=enable='gte(t,{start_s:.3f})':volume={duck_db:g}dB")
        return filters

    def _build_loudnorm_filter(
        self,
        spec: ProjectSpecV1,
        measured_loudnorm: dict[str, float] | None = None,
    ) -> str:
        target_i = _format_lufs(spec.audio_config.target_lufs)
        if measured_loudnorm:
            return (
                f"loudnorm=I={target_i}:TP=-1.0:LRA=7:linear=true:"
                f"measured_I={measured_loudnorm['input_i']}:"
                f"measured_TP={measured_loudnorm['input_tp']}:"
                f"measured_LRA={measured_loudnorm['input_lra']}:"
                f"measured_thresh={measured_loudnorm['input_thresh']}:"
                f"offset={measured_loudnorm.get('target_offset', 0.0)}"
            )
        return f"loudnorm=I={target_i}:TP=-1.0:LRA=7"

    def _build_filter_stages(
        self,
        spec: ProjectSpecV1,
        *,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        has_bgm: bool = False,
        measured_loudnorm: dict[str, float] | None = None,
    ) -> list[str]:
        ac = spec.audio_config
        voice_chain: list[str] = [
            "highpass=f=80",
            "equalizer=f=2800:t=q:w=1.2:g=2.0",
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=60:makeup=2",
        ]
        if abs(ac.post_atempo - 1.0) > 1e-4:
            voice_chain.append(f"atempo={ac.post_atempo:.3f}")

        ad_duck_filters = self._collect_ad_duck_filters(spec, ad_duck_windows=ad_duck_windows)
        loudnorm_filter = self._build_loudnorm_filter(spec, measured_loudnorm=measured_loudnorm)

        if not has_bgm:
            return [
                *voice_chain,
                *ad_duck_filters,
                loudnorm_filter,
                "aformat=sample_fmts=s32",
                "aresample=48000",
            ]

        # Multi-input -filter_complex graph with explicit pads:
        # split processed voice into sidechain trigger [v_sc] and mix bus [v_mix],
        # duck BGM [1:a] against [v_sc], then mix + ad-duck + EBU R128 loudnorm -> [out].
        ratio = max(2.0, min(12.0, abs(ac.duck_db) / 3.0))
        voice_seg = f"[0:a]{','.join(voice_chain)},asplit=2[v_sc][v_mix]"
        bgm_seg = (
            f"[1:a][v_sc]sidechaincompress=threshold=0.03:ratio={ratio:.1f}"
            ":attack=15:release=250:makeup=1[bgm]"
        )
        post_mix = [
            "amix=inputs=2:duration=first",
            *ad_duck_filters,
            loudnorm_filter,
            "aformat=sample_fmts=s32",
            "aresample=48000",
        ]
        mix_seg = f"[v_mix][bgm]{','.join(post_mix)}[out]"
        return [voice_seg, bgm_seg, mix_seg]

    def build_master_filtergraph(
        self,
        spec: ProjectSpecV1,
        *,
        ad_duck_windows: list[dict[str, Any]] | None = None,
        has_bgm: bool = False,
    ) -> list[str]:
        """Build FFmpeg audio filter stages (linear -af if has_bgm=False, else -filter_complex)."""
        return self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
        )

    def build_master_ffmpeg_args(
        self,
        voice_path: Path,
        output_path: Path,
        spec: ProjectSpecV1,
        *,
        bgm_path: Path | None = None,
        measured_loudnorm: dict[str, float] | None = None,
        ad_duck_windows: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Build shell=False FFmpeg args for pass-1 analysis or pass-2 linear mastering."""
        has_bgm = bgm_path is not None
        stages = self._build_filter_stages(
            spec,
            ad_duck_windows=ad_duck_windows,
            has_bgm=has_bgm,
            measured_loudnorm=measured_loudnorm,
        )

        args = ["ffmpeg", "-y", "-i", str(voice_path)]
        if bgm_path is not None:
            args.extend(
                [
                    "-i",
                    str(bgm_path),
                    "-filter_complex",
                    ";".join(stages),
                    "-map",
                    "[out]",
                ]
            )
        else:
            args.extend(["-af", ",".join(stages)])

        args.extend(
            [
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(output_path),
            ]
        )
        return args
