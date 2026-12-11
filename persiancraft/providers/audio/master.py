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

    def build_master_filtergraph(
        self,
        spec: ProjectSpecV1,
        *,
        ad_duck_windows: list[dict[str, Any]] | None = None,
    ) -> list[str]:
        """Build ordered FFmpeg audio filter stages for voice, BGM ducking, and loudnorm."""
        ac = spec.audio_config
        filters: list[str] = [
            "highpass=f=80",
            "equalizer=f=2800:t=q:w=1.2:g=2.0",
            "acompressor=threshold=-18dB:ratio=3:attack=5:release=60:makeup=2",
        ]

        if abs(ac.post_atempo - 1.0) > 1e-4:
            filters.append(f"atempo={ac.post_atempo:.3f}")

        if ac.bgm_id:
            # Sidechain ducking BGM underneath narration voice
            ratio = max(2.0, min(12.0, abs(ac.duck_db) / 3.0))
            filters.append(
                f"sidechaincompress=threshold=0.03:ratio={ratio:.1f}:attack=15:release=250:makeup=1"
            )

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

        target_i = _format_lufs(ac.target_lufs)
        filters.append(f"loudnorm=I={target_i}:TP=-1.0:LRA=7")
        filters.append("aresample=48000")
        return filters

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
        filters = self.build_master_filtergraph(spec, ad_duck_windows=ad_duck_windows)
        if measured_loudnorm:
            target_i = _format_lufs(spec.audio_config.target_lufs)
            pass2_ln = (
                f"loudnorm=I={target_i}:TP=-1.0:LRA=7:linear=true:"
                f"measured_I={measured_loudnorm['input_i']}:"
                f"measured_TP={measured_loudnorm['input_tp']}:"
                f"measured_LRA={measured_loudnorm['input_lra']}:"
                f"measured_thresh={measured_loudnorm['input_thresh']}:"
                f"offset={measured_loudnorm.get('target_offset', 0.0)}"
            )
            filters = [pass2_ln if f.startswith("loudnorm=") else f for f in filters]

        args = ["ffmpeg", "-y", "-i", str(voice_path)]
        if bgm_path is not None:
            args.extend(["-i", str(bgm_path)])
        args.extend(
            [
                "-af",
                ",".join(filters),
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
