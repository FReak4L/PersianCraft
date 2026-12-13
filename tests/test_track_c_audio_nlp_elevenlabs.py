"""Track C1 (Domain 8) TDD acceptance tests: audio mastering, SFX bus/vault, ElevenLabs, NLP/G2P."""

from __future__ import annotations

import asyncio
import errno
import importlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
import types
import wave
import weakref
from array import array
from pathlib import Path
from typing import Any

import httpx
import pytest

FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")


def _write_mono_pcm16_wav(
    path: Path,
    *,
    sample_rate: int = 24000,
    duration_s: float = 1.5,
    amp: float = 0.85,
) -> Path:
    """Generate a dynamic mono speech-like + hot-transient PCM16 WAV."""
    n_frames = max(1, int(round(duration_s * sample_rate)))
    samples: list[int] = []
    for idx in range(n_frames):
        t = idx / float(sample_rate)
        # Modulated envelope with sharp transient spikes to stress true-peak limiting.
        burst = 1.0 if (int(t * 5.0) % 2 == 0) else 0.35
        spike = 0.45 if (idx % max(1, sample_rate // 8) < 12) else 0.0
        val = (
            amp
            * burst
            * (
                0.55 * math.sin(2.0 * math.pi * 210.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 780.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 2600.0 * t)
            )
            + spike
        )
        val = max(-0.99, min(0.99, val))
        samples.append(max(-32768, min(32767, int(round(val * 32767.0)))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


def _write_stereo_pcm16_wav(
    path: Path,
    *,
    sample_rate: int = 48000,
    duration_s: float = 0.1,
    amp: float = 0.5,
    freq_hz: float = 440.0,
) -> Path:
    n_frames = max(1, int(round(duration_s * sample_rate)))
    buf = bytearray()
    for idx in range(n_frames):
        val = int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * (idx / sample_rate))))
        val = max(-32768, min(32767, val))
        buf.extend(struct.pack("<hh", val, val))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))
    return path


def _read_f32_wav(path: Path) -> tuple[int, int, int, list[tuple[float, float]]]:
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    pos = 12
    fmt_tag = channels = sr = 0
    raw = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csize = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        cbody = data[pos + 8 : pos + 8 + csize]
        if cid == b"fmt ":
            fmt_tag, channels, sr, _br, _ba, _bits = struct.unpack("<HHIIHH", cbody[:16])
        elif cid == b"data":
            raw = cbody
            break
        pos += 8 + csize + (csize & 1)
    pairs = [(float(l_v), float(r_v)) for l_v, r_v in struct.iter_unpack("<ff", raw)]
    return fmt_tag, channels, sr, pairs


# ---------------------------------------------------------------------------
# 1. Broadcast Loudness & Stereo Guarantee (master.py)
# ---------------------------------------------------------------------------


def test_master_filtergraph_ordering_tp_minus_1_5_stereo_and_pre_sidechain_bgm_norm(
    tmp_path: Path,
) -> None:
    from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="d8_master", title="تست مسترینگ"),
        audio_config=AudioConfigSpec(bgm_id="ambient", target_lufs=-14.0, post_atempo=1.0),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
    )
    master = FfmpegTwoPassAudioMaster()

    # Solo Pass 1: stereo normalization + TP=-1.5 + print_format=json, NO alimiter/s32/aresample
    p1_solo = master.build_pass1_analysis_args(tmp_path / "v.wav", spec)
    af_p1 = p1_solo[p1_solo.index("-af") + 1]
    assert "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo" in af_p1
    assert "loudnorm=I=-14:TP=-1.5:LRA=11:dual_mono=true:print_format=json" in af_p1
    assert "alimiter=" not in af_p1
    assert "aresample=48000" not in af_p1
    assert "sample_fmts=s32" not in af_p1

    # Solo Pass 2: exact ordering loudnorm -> aresample=48000 -> alimiter(0.841395) -> s32 stereo
    measured = {
        "input_i": -18.0,
        "input_tp": -2.0,
        "input_lra": 5.0,
        "input_thresh": -28.0,
        "target_offset": 0.1,
    }
    p2_solo = master.build_master_ffmpeg_args(
        tmp_path / "v.wav", tmp_path / "out.m4a", spec, measured_loudnorm=measured
    )
    assert "-ac" in p2_solo and p2_solo[p2_solo.index("-ac") + 1] == "2"
    assert "-ar" in p2_solo and p2_solo[p2_solo.index("-ar") + 1] == "48000"
    assert "-c:a" in p2_solo and p2_solo[p2_solo.index("-c:a") + 1] == "aac"
    assert "-b:a" in p2_solo and p2_solo[p2_solo.index("-b:a") + 1] == "192k"

    af_p2 = p2_solo[p2_solo.index("-af") + 1]
    assert "loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:dual_mono=true:" in af_p2
    assert "alimiter=limit=0.841395:attack=5:release=50:level=disabled:latency=1" in af_p2
    assert "aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo" in af_p2
    assert (
        af_p2.index("loudnorm=")
        < af_p2.index("aresample=48000")
        < af_p2.index("alimiter=limit=0.841395")
        < af_p2.index("aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo")
    )

    # BGM pre-sidechain normalization before sidechaincompress & 3kHz EQ (both 2-stem and 3-stem)
    for has_sfx in (False, True):
        fg = ";".join(master.build_master_filtergraph(spec, has_bgm=True, has_sfx=has_sfx))
        assert (
            "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[bgm_in];"
            "[bgm_in][v_sc]sidechaincompress="
        ) in fg
        assert (
            fg.index("loudnorm=")
            < fg.index("aresample=48000")
            < fg.index("alimiter=limit=0.841395")
            < fg.index("aformat=sample_fmts=s32:sample_rates=48000:channel_layouts=stereo[out]")
        )


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required for live test"
)
def test_master_live_ffmpeg_mono_24khz_to_48khz_stereo_loudnorm_and_true_peak(
    tmp_path: Path,
) -> None:
    from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.providers.audio.master import (
        FfmpegTwoPassAudioMaster,
        parse_loudnorm_pass1_json,
    )

    assert FFMPEG_BIN is not None and FFPROBE_BIN is not None
    voice_mono_24k = _write_mono_pcm16_wav(
        tmp_path / "voice_mono_24k.wav", sample_rate=24000, duration_s=1.8, amp=0.9
    )
    bgm_mono_22k = _write_mono_pcm16_wav(
        tmp_path / "bgm_mono_22k.wav", sample_rate=22050, duration_s=1.8, amp=0.4
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="live_stereo", title="آزمون استریو زنده"),
        audio_config=AudioConfigSpec(target_lufs=-14.0, post_atempo=1.0),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
    )
    master = FfmpegTwoPassAudioMaster()

    for label, bgm_arg in (("solo", None), ("with_bgm", bgm_mono_22k)):
        p1_cmd = master.build_pass1_analysis_args(voice_mono_24k, spec, bgm_path=bgm_arg)
        p1_cmd[0] = FFMPEG_BIN
        p1 = subprocess.run(p1_cmd, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
        assert p1.returncode == 0, f"{label} Pass 1 failed: {p1.stderr}"
        measured = parse_loudnorm_pass1_json(p1.stderr)

        out_m4a = tmp_path / f"master_{label}.m4a"
        p2_cmd = master.build_master_ffmpeg_args(
            voice_mono_24k,
            out_m4a,
            spec,
            bgm_path=bgm_arg,
            measured_loudnorm=measured,
        )
        p2_cmd[0] = FFMPEG_BIN
        p2 = subprocess.run(p2_cmd, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
        assert p2.returncode == 0, f"{label} Pass 2 failed: {p2.stderr}"
        assert out_m4a.is_file() and out_m4a.stat().st_size > 0

        probe = subprocess.run(  # noqa: S603
            [
                FFPROBE_BIN,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_name,channels,channel_layout,sample_rate",
                "-of",
                "json",
                str(out_m4a),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert probe.returncode == 0, probe.stderr
        stream = json.loads(probe.stdout)["streams"][0]
        assert stream["codec_name"] == "aac"
        assert int(stream["channels"]) == 2
        assert stream["channel_layout"] == "stereo"
        assert int(stream["sample_rate"]) == 48000

        ebur = subprocess.run(  # noqa: S603
            [FFMPEG_BIN, "-i", str(out_m4a), "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert ebur.returncode == 0, ebur.stderr
        summary = ebur.stderr[ebur.stderr.rfind("Summary:") :]
        m_i = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary)
        m_tp = re.search(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", summary)
        assert m_i is not None and -15.5 <= float(m_i.group(1)) <= -12.5, summary
        assert m_tp is not None and float(m_tp.group(1)) <= -1.0, summary


# ---------------------------------------------------------------------------
# 2. Vectorized sfx_bus.py & Hardened sfx_vault.py
# ---------------------------------------------------------------------------


def test_sfx_bus_zero_db_center_constant_power_pan_law(tmp_path: Path) -> None:
    from persiancraft.providers.audio.sfx_bus import compute_stereo_pan_gains, mix_sfx_bus

    # Exact formula checks: L = cos(max(0, pan) * pi/2), R = cos(max(0, -pan) * pi/2)
    assert compute_stereo_pan_gains(0.0) == pytest.approx((1.0, 1.0), abs=1e-9)
    assert compute_stereo_pan_gains(-1.0) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert compute_stereo_pan_gains(1.0) == pytest.approx((0.0, 1.0), abs=1e-9)
    half_cp = math.cos(0.5 * math.pi / 2.0)
    assert compute_stereo_pan_gains(-0.5) == pytest.approx((1.0, half_cp), abs=1e-9)
    assert compute_stereo_pan_gains(0.5) == pytest.approx((half_cp, 1.0), abs=1e-9)

    # End-to-end 0 dB center check (no -3 dB center attenuation!)
    const_wav = tmp_path / "dc_half.wav"
    sr = 48000
    n_frames = 480
    from persiancraft.providers.audio.sfx_bus import write_float32_stereo_wav

    write_float32_stereo_wav(const_wav, [(0.2, 0.2)] * n_frames, sample_rate=sr)
    out_wav = tmp_path / "center_out.wav"
    mix_sfx_bus(
        [{"path": const_wav, "beat_start_ms": 0.0, "offset_ms": 0.0, "gain_db": 0.0, "pan": 0.0}],
        total_duration_ms=10.0,
        output_wav=out_wav,
        sample_rate=sr,
        fade_ms=0.0,
        limiter_ceiling=0.95,
    )
    _ft, _ch, _sr, samples = _read_f32_wav(out_wav)
    expected = 0.95 * math.tanh(0.2 / 0.95)
    assert samples[100][0] == pytest.approx(expected, abs=1e-5)
    assert samples[100][1] == pytest.approx(expected, abs=1e-5)


class _MiniNdArray:
    """Minimal pure-Python stand-in for numpy.ndarray to verify vectorized path parity."""

    def __init__(self, data: list[Any], shape: tuple[int, ...]) -> None:
        self._data = data
        self.shape = shape
        self.ndim = len(shape)
        self.size = 1
        for d in shape:
            self.size *= d

    def reshape(self, *new_shape: int) -> _MiniNdArray:
        flat = self._flatten()
        if len(new_shape) == 1 and isinstance(new_shape[0], tuple):
            new_shape = new_shape[0]
        if new_shape == (-1, 2):
            if len(flat) % 2 != 0:
                raise ValueError(f"cannot reshape array of size {len(flat)} into shape (-1, 2)")
            rows = [[flat[i], flat[i + 1]] for i in range(0, len(flat), 2)]
            return _MiniNdArray(rows, (len(rows), 2))
        raise NotImplementedError(new_shape)

    def _flatten(self) -> list[float]:
        if self.ndim == 1:
            return [float(x) for x in self._data]
        return [float(x) for row in self._data for x in row]

    def astype(self, _dtype: Any, copy: bool = True) -> _MiniNdArray:
        _ = copy
        return self

    def tobytes(self) -> bytes:
        flat = self._flatten()
        return struct.pack(f"<{len(flat)}f", *flat)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and key == (slice(None), None):
            return _MiniNdArray([[x] for x in self._data], (self.shape[0], 1))
        if isinstance(key, slice):
            sub = self._data[key]
            return _MiniNdArray(sub, (len(sub), *self.shape[1:]))
        return self._data[key]

    def __setitem__(self, key: Any, val: Any) -> None:
        if isinstance(key, slice):
            vals = val._data if isinstance(val, _MiniNdArray) else val
            self._data[key] = [list(r) if isinstance(r, list) else r for r in vals]
        else:
            self._data[key] = val

    def __mul__(self, other: Any) -> _MiniNdArray:
        if isinstance(other, (int, float)):
            if self.ndim == 1:
                return _MiniNdArray([x * float(other) for x in self._data], self.shape)
            return _MiniNdArray([[x * float(other) for x in r] for r in self._data], self.shape)
        if isinstance(other, _MiniNdArray):
            if self.ndim == 2 and other.ndim == 2 and other.shape[1] == 1:
                rows = [
                    [r[0] * other._data[i][0], r[1] * other._data[i][0]]
                    for i, r in enumerate(self._data)
                ]
                return _MiniNdArray(rows, self.shape)
            if self.ndim == 2 and other.ndim == 1 and other.shape[0] == 2:
                rows = [[r[0] * other._data[0], r[1] * other._data[1]] for r in self._data]
                return _MiniNdArray(rows, self.shape)
        raise NotImplementedError

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> _MiniNdArray:
        denom = float(other)
        return _MiniNdArray([x / denom for x in self._data], self.shape)

    def __iadd__(self, other: _MiniNdArray) -> _MiniNdArray:
        for i in range(len(self._data)):
            self._data[i] = [
                self._data[i][0] + other._data[i][0],
                self._data[i][1] + other._data[i][1],
            ]
        return self

    def __add__(self, other: _MiniNdArray) -> _MiniNdArray:
        rows = [
            [self._data[i][0] + other._data[i][0], self._data[i][1] + other._data[i][1]]
            for i in range(len(self._data))
        ]
        return _MiniNdArray(rows, self.shape)


def _make_mini_numpy() -> Any:
    def _zeros(shape: tuple[int, ...], dtype: Any = None) -> _MiniNdArray:
        _ = dtype
        if len(shape) == 2:
            return _MiniNdArray([[0.0] * shape[1] for _ in range(shape[0])], shape)
        return _MiniNdArray([0.0] * shape[0], shape)

    def _ones(n: int, dtype: Any = None) -> _MiniNdArray:
        _ = dtype
        return _MiniNdArray([1.0] * int(n), (int(n),))

    def _arange(start: int, stop: int, step: int = 1, dtype: Any = None) -> _MiniNdArray:
        _ = dtype
        vals = [float(x) for x in range(int(start), int(stop), int(step))]
        return _MiniNdArray(vals, (len(vals),))

    def _asarray(obj: Any, dtype: Any = None) -> _MiniNdArray:
        _ = dtype
        if isinstance(obj, _MiniNdArray):
            return obj
        seq = list(obj)
        if seq and isinstance(seq[0], (list, tuple)):
            return _MiniNdArray([[float(x) for x in row] for row in seq], (len(seq), len(seq[0])))
        return _MiniNdArray([float(x) for x in seq], (len(seq),))

    def _nan_to_num(
        arr: _MiniNdArray, nan: float = 0.0, posinf: float = 0.0, neginf: float = 0.0
    ) -> _MiniNdArray:
        def _clean(x: float) -> float:
            if math.isnan(x):
                return nan
            if math.isinf(x):
                return posinf if x > 0 else neginf
            return x

        if arr.ndim == 1:
            return _MiniNdArray([_clean(x) for x in arr._data], arr.shape)
        return _MiniNdArray([[_clean(x) for x in r] for r in arr._data], arr.shape)

    def _tanh(arr: _MiniNdArray) -> _MiniNdArray:
        if arr.ndim == 1:
            return _MiniNdArray([math.tanh(x) for x in arr._data], arr.shape)
        return _MiniNdArray([[math.tanh(x) for x in r] for r in arr._data], arr.shape)

    return types.SimpleNamespace(
        float32=float,
        zeros=_zeros,
        ones=_ones,
        arange=_arange,
        asarray=_asarray,
        nan_to_num=_nan_to_num,
        tanh=_tanh,
    )


def test_sfx_bus_numpy_and_pure_python_parity_and_nan_inf_scrubbing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.audio import sfx_bus

    sfx_bus.clear_sfx_decode_cache()
    cue_wav = tmp_path / "dirty_cue.wav"
    cue_wav.write_bytes(b"placeholder")

    # Inject NaN, +Inf, -Inf alongside valid stereo samples.
    dirty_samples = array(
        "f",
        [
            float("nan"),
            0.4,
            float("inf"),
            float("-inf"),
            0.5,
            -0.5,
            0.8,
            0.6,
            -0.7,
            0.3,
            0.25,
            -0.25,
            0.9,
            -0.9,
            0.1,
            0.2,
        ],
    )
    monkeypatch.setattr(
        sfx_bus, "_decode_audio_interleaved_f32", lambda *_a, **_kw: array("f", dirty_samples)
    )

    cues = [
        {"path": cue_wav, "beat_start_ms": 0.0, "offset_ms": 0.0, "gain_db": 0.0, "pan": -0.4},
        {"path": cue_wav, "beat_start_ms": 0.0, "offset_ms": 0.0, "gain_db": -3.0, "pan": 0.6},
    ]

    # Pure-Python path
    monkeypatch.setattr(sfx_bus, "_np", None)
    py_out = sfx_bus.mix_sfx_bus(
        cues,
        total_duration_ms=0.25,
        output_wav=tmp_path / "py.wav",
        sample_rate=48000,
        fade_ms=0.05,
    )
    _ft1, _ch1, _sr1, py_samples = _read_f32_wav(py_out)
    assert all(math.isfinite(l_v) and math.isfinite(r_v) for l_v, r_v in py_samples)
    assert any(abs(l_v) > 0.05 or abs(r_v) > 0.05 for l_v, r_v in py_samples)

    # Vectorized NumPy path (via pure-Python _MiniNdArray offline smoke test)
    sfx_bus.clear_sfx_decode_cache()
    real_np: Any = None
    try:
        real_np = importlib.import_module("numpy")
    except ImportError:
        real_np = None

    monkeypatch.setattr(sfx_bus, "_np", _make_mini_numpy())
    np_out = sfx_bus.mix_sfx_bus(
        cues,
        total_duration_ms=0.25,
        output_wav=tmp_path / "np.wav",
        sample_rate=48000,
        fade_ms=0.05,
    )
    _ft2, _ch2, _sr2, np_samples = _read_f32_wav(np_out)
    assert len(py_samples) == len(np_samples)
    for (pl, pr), (nl, nr) in zip(py_samples, np_samples, strict=True):
        assert math.isfinite(nl) and math.isfinite(nr)
        assert pl == pytest.approx(nl, abs=1e-6)
        assert pr == pytest.approx(nr, abs=1e-6)

    # Real NumPy backend parity (float32 arithmetic + dtype casts) whenever NumPy is installed
    if real_np is not None:
        for ceiling in (0.95, 10.0):
            sfx_bus.clear_sfx_decode_cache()
            monkeypatch.setattr(sfx_bus, "_np", None)
            py_real_out = sfx_bus.mix_sfx_bus(
                cues,
                total_duration_ms=0.25,
                output_wav=tmp_path / f"py_c{ceiling}.wav",
                sample_rate=48000,
                fade_ms=0.05,
                limiter_ceiling=ceiling,
            )
            _ft_p, _ch_p, _sr_p, py_c_samples = _read_f32_wav(py_real_out)

            sfx_bus.clear_sfx_decode_cache()
            monkeypatch.setattr(sfx_bus, "_np", real_np)
            np_real_out = sfx_bus.mix_sfx_bus(
                cues,
                total_duration_ms=0.25,
                output_wav=tmp_path / f"np_real_c{ceiling}.wav",
                sample_rate=48000,
                fade_ms=0.05,
                limiter_ceiling=ceiling,
            )
            _ft_r, _ch_r, _sr_r, real_samples = _read_f32_wav(np_real_out)
            assert len(py_c_samples) == len(real_samples)
            for (pl, pr), (rl, rr) in zip(py_c_samples, real_samples, strict=True):
                assert math.isfinite(rl) and math.isfinite(rr)
                assert pl == pytest.approx(rl, abs=1e-5)
                assert pr == pytest.approx(rr, abs=1e-5)

        # Float64 wide-intermediate finalizer must never emit NaN/Inf even at huge ceilings
        extreme_bus = real_np.asarray([[0.0, 1.0], [-1.0, 0.5]], dtype=real_np.float32)
        extreme_out = sfx_bus._finalize_sfx_bus_numpy(real_np, extreme_bus, 1e40)
        assert bool(real_np.all(real_np.isfinite(extreme_out)))


def test_sfx_bus_rejects_odd_samples_and_misaligned_stereo_wav(tmp_path: Path) -> None:
    from persiancraft.providers.audio.sfx_bus import (
        decode_audio_to_stereo_f32,
        write_float32_stereo_wav,
    )

    with pytest.raises(ValueError, match="even|stereo|pair"):
        write_float32_stereo_wav(tmp_path / "odd_f.wav", array("f", [0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="even|stereo|pair"):
        write_float32_stereo_wav(tmp_path / "odd_d.wav", array("d", [0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="even|stereo|pair"):
        write_float32_stereo_wav(tmp_path / "odd_list.wav", [0.1, 0.2, 0.3])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even|stereo|pair|2"):
        write_float32_stereo_wav(tmp_path / "ragged.wav", [(0.1, 0.2), (0.3,)])  # type: ignore[list-item]

    # Truncated/misaligned stereo PCM16 WAV (6 bytes = 1.5 stereo frames; frame size = 4 bytes)
    bad_pcm16 = tmp_path / "misaligned_s16.wav"
    bad_data = struct.pack("<hhh", 100, -100, 200)  # 6 bytes, not divisible by 4!
    header16 = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(bad_data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        2,
        48000,
        48000 * 4,
        4,
        16,
        b"data",
        len(bad_data),
    )
    bad_pcm16.write_bytes(header16 + bad_data)
    with pytest.raises(ValueError, match="misaligned|truncated|frame"):
        decode_audio_to_stereo_f32(bad_pcm16, sample_rate=48000)

    # Truncated/misaligned stereo IEEE float32 WAV (12 bytes = 1.5 stereo frames; frame size = 8)
    bad_f32 = tmp_path / "misaligned_f32.wav"
    bad_f32_data = struct.pack("<fff", 0.1, -0.1, 0.2)
    header32 = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(bad_f32_data),
        b"WAVE",
        b"fmt ",
        16,
        3,
        2,
        48000,
        48000 * 8,
        8,
        32,
        b"data",
        len(bad_f32_data),
    )
    bad_f32.write_bytes(header32 + bad_f32_data)
    with pytest.raises(ValueError, match="misaligned|truncated|frame"):
        decode_audio_to_stereo_f32(bad_f32, sample_rate=48000)


def test_sfx_bus_64mib_lru_decode_cache_keying_eviction_and_oversized_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.audio import sfx_bus

    assert sfx_bus.SFX_DECODE_CACHE_MAX_BYTES == 64 * 1024 * 1024
    sfx_bus.clear_sfx_decode_cache()

    wav_a = _write_stereo_pcm16_wav(tmp_path / "a.wav", duration_s=0.01)  # 480 frames = 3840 bytes
    wav_b = _write_stereo_pcm16_wav(tmp_path / "b.wav", duration_s=0.01)  # 3840 bytes
    wav_c = _write_stereo_pcm16_wav(tmp_path / "c.wav", duration_s=0.01)  # 3840 bytes
    wav_big = _write_stereo_pcm16_wav(tmp_path / "big.wav", duration_s=0.05)  # 19200 bytes

    calls: list[Path] = []
    orig_decode = sfx_bus._decode_audio_interleaved_f32

    def _spy(path: str | Path, *, sample_rate: int = 48000, max_frames: int | None = None) -> Any:
        calls.append(Path(path).resolve())
        return orig_decode(path, sample_rate=sample_rate, max_frames=max_frames)

    monkeypatch.setattr(sfx_bus, "_decode_audio_interleaved_f32", _spy)
    # Tight 8000-byte cap fits 2 x 3840-byte cues, evicts LRU on 3rd, never caches 19200-byte cue.
    monkeypatch.setattr(sfx_bus, "SFX_DECODE_CACHE_MAX_BYTES", 8000)

    sfx_bus.mix_sfx_bus(
        [{"path": wav_a}, {"path": wav_b}],
        total_duration_ms=20,
        output_wav=tmp_path / "o1.wav",
    )
    assert len(calls) == 2

    # Touch wav_a so wav_b becomes LRU, then decode wav_c -> evicts wav_b!
    sfx_bus.mix_sfx_bus(
        [{"path": wav_a}, {"path": wav_c}],
        total_duration_ms=20,
        output_wav=tmp_path / "o2.wav",
    )
    assert len(calls) == 3  # wav_a hit, wav_c decoded
    cached_paths = {k[0] for k in sfx_bus._SFX_DECODE_CACHE}
    assert cached_paths == {wav_a.resolve(), wav_c.resolve()}

    # Both wav_c and wav_a stay cached (0 decodes), and touching wav_a makes wav_c LRU.
    sfx_bus.mix_sfx_bus(
        [{"path": wav_c}, {"path": wav_a}],
        total_duration_ms=20,
        output_wav=tmp_path / "o3.wav",
    )
    assert len(calls) == 3

    # Requesting wav_b proves LRU eviction occurred: decoder MUST run again!
    sfx_bus.mix_sfx_bus(
        [{"path": wav_b}],
        total_duration_ms=20,
        output_wav=tmp_path / "o3b.wav",
    )
    assert len(calls) == 4
    assert calls[-1] == wav_b.resolve()
    assert {k[0] for k in sfx_bus._SFX_DECODE_CACHE} == {wav_a.resolve(), wav_b.resolve()}

    # Oversized cue (> 8000 bytes) is NEVER cached and does NOT evict wav_a/wav_b!
    sfx_bus.mix_sfx_bus(
        [{"path": wav_big}],
        total_duration_ms=60,
        output_wav=tmp_path / "o4.wav",
    )
    assert len(calls) == 5
    sfx_bus.mix_sfx_bus(
        [{"path": wav_big}, {"path": wav_a}],
        total_duration_ms=60,
        output_wav=tmp_path / "o5.wav",
    )
    assert len(calls) == 6  # wav_big decoded again, wav_a stayed cached!

    # Mutating wav_a on disk (size/mtime_ns changes) invalidates cache key cleanly!
    _write_stereo_pcm16_wav(wav_a, duration_s=0.015, freq_hz=440.0)
    out_orig_a = sfx_bus.mix_sfx_bus(
        [{"path": wav_a}],
        total_duration_ms=20,
        output_wav=tmp_path / "o6.wav",
    )
    assert len(calls) == 7
    _ft_a1, _ch_a1, _sr_a1, samples_orig_a = _read_f32_wav(out_orig_a)

    # Atomic replacement with IDENTICAL size and preserved mtime_ns MUST still miss cache!
    st_before = wav_a.stat()
    wav_a_repl = _write_stereo_pcm16_wav(
        tmp_path / "a_repl.wav", duration_s=0.015, freq_hz=1320.0, amp=0.8
    )
    os.utime(wav_a_repl, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    os.replace(wav_a_repl, wav_a)
    st_after = wav_a.stat()
    assert st_after.st_size == st_before.st_size
    assert st_after.st_mtime_ns == st_before.st_mtime_ns
    out_repl_a = sfx_bus.mix_sfx_bus(
        [{"path": wav_a}],
        total_duration_ms=20,
        output_wav=tmp_path / "o7.wav",
    )
    assert len(calls) == 8
    _ft_a2, _ch_a2, _sr_a2, samples_repl_a = _read_f32_wav(out_repl_a)
    assert samples_repl_a != samples_orig_a
    sfx_bus.clear_sfx_decode_cache()


def test_sfx_vault_hardening_empty_bytes_pcm_sync_false_positive_and_validation(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.audio.sfx_vault import SfxVault

    vault = SfxVault(tmp_path / "vault")

    with pytest.raises(ValueError, match="non-empty"):
        vault.ingest_to_48k_stereo_wav(b"", vault.root / "sfx" / "empty.wav")

    with pytest.raises(FileNotFoundError):
        vault.ingest_to_48k_stereo_wav(
            tmp_path / "does_not_exist.wav", vault.root / "sfx" / "x.wav"
        )

    with pytest.raises(ValueError, match="input_format"):
        vault.ingest_to_48k_stereo_wav(
            b"\x00\x01" * 100, vault.root / "sfx" / "badfmt.wav", input_format="-evil"
        )

    with pytest.raises(ValueError, match="raw_sample_rate"):
        vault.ingest_to_48k_stereo_wav(
            b"\x00\x01" * 100, vault.root / "sfx" / "badsr.wav", raw_sample_rate=0
        )

    with pytest.raises(ValueError, match="raw_channels"):
        vault.ingest_to_48k_stereo_wav(
            b"\x00\x01" * 100, vault.root / "sfx" / "badch.wav", raw_channels=0
        )

    # Raw s16le PCM starting with -1 (0xFF 0xFF) must NOT be misidentified as MP3 frame sync!
    assert SfxVault._is_self_describing_audio(b"\xff\xff\xff\xff" * 64) is False
    if FFMPEG_BIN is not None:
        raw_neg1_pcm = struct.pack("<" + "h" * 2400, *([-1, -2, 1000, -1000] * 600))
        out_wav = vault.ingest_to_48k_stereo_wav(raw_neg1_pcm, vault.root / "sfx" / "neg1.wav")
        fmt_tag, channels, sr, samples = _read_f32_wav(out_wav)
        assert fmt_tag in (3, 0xFFFE)
        assert (channels, sr) == (2, 48000)
        assert len(samples) > 0


# ---------------------------------------------------------------------------
# 3. ElevenLabs Auth & Redirect Hardening
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_elevenlabs_authenticated_http_calls_disable_redirects(
    tmp_path: Path,
) -> None:
    from persiancraft.core.domain import AudioBlockSpec, AudioConfigSpec
    from persiancraft.providers.voice.elevenlabs_dubbing import ElevenLabsDubbingV2Client
    from persiancraft.providers.voice.elevenlabs_music import ElevenLabsMusicProvider
    from persiancraft.providers.voice.elevenlabs_qa_scribe import ElevenLabsScribeV3Client
    from persiancraft.providers.voice.elevenlabs_rest import (
        ElevenLabsRestVoiceProvider,
        _effects_catalog_cache,
    )

    seen_urls: list[str] = []

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    # Client uses follow_redirects=True so ONLY per-request follow_redirects=False blocks!
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_redirect_handler),
        follow_redirects=True,
    ) as redirecting_client:
        rest = ElevenLabsRestVoiceProvider(http_client=redirecting_client)
        _effects_catalog_cache.clear()
        block = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b1"],
            combined_tts_text="سلام",
            voice_id="voice_fa_01",
            model_id="eleven_v4_turbo",
        )
        cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo")

        calls: list[Any] = [
            lambda: rest.synthesize(
                block, audio_config=cfg, api_key="k", client=redirecting_client
            ),
            lambda: rest.generate_sfx("click", api_key="k", client=redirecting_client),
            lambda: rest.fetch_audio_effects_catalog(
                api_key="k", force_refresh=True, client=redirecting_client
            ),
            lambda: rest.recover_history_audio(["h1"], api_key="k", client=redirecting_client),
            lambda: rest.sync_pronunciation_dictionary(
                "d1",
                [{"term": "AI", "rule_type": "alias", "replacement": "ای آی"}],
                api_key="k",
                client=redirecting_client,
            ),
            lambda: ElevenLabsDubbingV2Client().create_dubbing_job(
                b"MP4", "fa", "en", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsDubbingV2Client().add_target_language(
                "proj_1", "en", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsDubbingV2Client().get_dubbing_status(
                "proj_1", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsDubbingV2Client().download_dubbed_audio(
                "proj_1", "en", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsMusicProvider().compose_music(
                "ambient bed", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsScribeV3Client().transcribe(
                b"WAV", "a.wav", api_key="k", client=redirecting_client
            ),
            lambda: ElevenLabsScribeV3Client().verify_content_provenance(
                b"MP3", "a.mp3", api_key="k", client=redirecting_client
            ),
        ]

        for idx, coro_fn in enumerate(calls):
            seen_urls.clear()
            with pytest.raises(httpx.HTTPStatusError):
                await coro_fn()
            assert len(seen_urls) == 1, f"Call #{idx} followed redirect: {seen_urls}"

        # smoke_test_live does not call raise_for_status; verify it stops on 302 and never follows!
        seen_urls.clear()
        smoke = await rest.smoke_test_live("k", "voice_fa_01")
        assert smoke["status_code"] == 302
        assert smoke["ok"] is False
        assert len(seen_urls) == 1


@pytest.mark.asyncio
async def test_elevenlabs_oauth_readonly_fallback_finite_expires_in_and_v4_case_insensitive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.domain import AudioConfigSpec
    from persiancraft.core.settings import Settings
    from persiancraft.providers.voice.elevenlabs_rest import (
        ElevenLabsRestVoiceProvider,
        supports_request_stitching,
    )

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: None)

    tok_file = tmp_path / "oauth.json"
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        elevenlabs_oauth_token_path=tok_file,
    )
    provider = ElevenLabsRestVoiceProvider(settings=settings)

    # 1. Read-only dir (os.access=False) while token is STILL unexpired (now + 60s < expires_at)
    #    falls back cleanly to cached unexpired access_token without calling refresh endpoint!
    refresh_hits = {"n": 0}

    def _counting_handler(_req: httpx.Request) -> httpx.Response:
        refresh_hits["n"] += 1
        return httpx.Response(200, json={"access_token": "refreshed_mem_tok", "expires_in": 3600})

    tok_file.write_text(
        json.dumps(
            {
                "access_token": "still_valid_tok",
                "refresh_token": "rt_123",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) + 60,  # inside 120s refresh window, still valid!
            }
        ),
        encoding="utf-8",
    )
    with monkeypatch.context() as mp:
        mp.setattr(os, "access", lambda *_a: False)
        hdrs = await provider._build_auth_headers(transport=httpx.MockTransport(_counting_handler))
    assert hdrs == {"Authorization": "Bearer still_valid_tok"}
    assert refresh_hits["n"] == 0

    # 2. Persist raises EROFS/PermissionError while cached token is STILL unexpired -> no crash!
    with monkeypatch.context() as mp:
        mp.setattr(
            provider,
            "_write_json_atomic_0600",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EROFS, "Read-only file system")),
        )
        hdrs2 = await provider._build_auth_headers(transport=httpx.MockTransport(_counting_handler))
    assert hdrs2["Authorization"] in {"Bearer still_valid_tok", "Bearer refreshed_mem_tok"}

    # 3. Finite expires_in guard: NaN, +Inf, -Inf, bool, <=0 never raise OverflowError
    for bad_exp in (float("inf"), float("-inf"), float("nan"), True, False, 0, -30, "inf", "nan"):
        tok_file.write_text(
            json.dumps(
                {
                    "access_token": "expired_tok",
                    "refresh_token": "rt_123",
                    "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                    "expires_at": int(time.time()) - 200,
                }
            ),
            encoding="utf-8",
        )
        # JSON doesn't allow raw NaN/Inf from json.dumps cleanly unless handled via response mock
        def _bad_exp_handler(_req: httpx.Request, exp_val: Any = bad_exp) -> httpx.Response:
            resp = httpx.Response(200, json={"access_token": "ok_tok", "expires_in": 3600})
            resp.json = lambda: {"access_token": "ok_tok", "expires_in": exp_val}  # type: ignore[method-assign]
            return resp

        hdrs_exp = await provider._build_auth_headers(
            transport=httpx.MockTransport(_bad_exp_handler)
        )
        assert hdrs_exp == {"Authorization": "Bearer ok_tok"}
        saved = json.loads(tok_file.read_text(encoding="utf-8"))
        assert saved["expires_in"] == 3600
        assert math.isfinite(saved["expires_at"])

    # Also test _parse_oauth_expiry directly with non-finite/bool fields
    assert provider._parse_oauth_expiry({"expires_at": float("inf")}) == 0.0
    assert provider._parse_oauth_expiry({"expires_at": float("nan")}) == 0.0
    assert provider._parse_oauth_expiry({"expires_at": True}) == 0.0
    assert provider._parse_oauth_expiry({"obtained_at": 1000, "expires_in": float("inf")}) == 4600.0

    # 4. Concurrent refresh barrier lock: 4 parallel callers issue only 1 refresh POST
    tok_file.write_text(
        json.dumps(
            {
                "access_token": "expired_tok",
                "refresh_token": "rt_123",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) - 200,
            }
        ),
        encoding="utf-8",
    )
    barrier_calls = {"n": 0}

    async def _slow_refresh(_req: httpx.Request) -> httpx.Response:
        barrier_calls["n"] += 1
        await asyncio.sleep(0.03)
        return httpx.Response(200, json={"access_token": "shared_fresh_tok", "expires_in": 3600})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_refresh)) as client:
        results = await asyncio.gather(
            *(provider._build_auth_headers(client=client) for _ in range(4))
        )
    assert barrier_calls["n"] == 1
    assert all(r == {"Authorization": "Bearer shared_fresh_tok"} for r in results)

    # 5. Case-insensitive eleven_v4* (and eleven_v3*) matching
    for v4_name in ("ELEVEN_V4_TURBO", "Eleven_V4", "  ELEVEN_V4_Turbo  "):
        assert supports_request_stitching(v4_name) is True
        ws_url = provider.build_websocket_url("voice_fa_01", model_id=v4_name)
        assert "/v1/text-to-dialogue/stream-input" in ws_url
        assert "/text-to-speech/" not in ws_url

        payload = provider.build_tts_payload(
            "[excited] سلام دنیا",
            AudioConfigSpec(model_id=v4_name, voice_id="voice_fa_01", seed=42, clone_strength=0.6),
            previous_request_ids=["p1"],
        )
        assert "seed" not in payload
        assert "[excited]" in payload["text"]
        assert payload["voice_settings"]["clone_strength"] == pytest.approx(0.6)
        assert payload["previous_request_ids"] == ["p1"]

    v3_payload = provider.build_tts_payload(
        "[excited] سلام",
        AudioConfigSpec(model_id="ELEVEN_V3", voice_id="voice_fa_01", stability=0.42),
        previous_request_ids=["drop_me"],
    )
    assert v3_payload["voice_settings"]["stability"] == 0.5
    assert "previous_request_ids" not in v3_payload


# ---------------------------------------------------------------------------
# 4. PLS Lexicon & Optimum ONNX Persian G2P (persian_nlp/adapters.py)
# ---------------------------------------------------------------------------


def test_parse_pls_lexicon_iso8859_str_no_mojibake_and_unified_prefer_ranking() -> None:
    from persiancraft.providers.persian_nlp.adapters import parse_pls_lexicon

    # Passing str directly with encoding="ISO-8859-1" declaration MUST NOT produce mojibake!
    iso_pls = """<?xml version="1.0" encoding="ISO-8859-1"?>
<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="ipa">
  <lexeme>
    <grapheme>تهران</grapheme>
    <alias>تِهران</alias>
  </lexeme>
  <lexeme>
    <grapheme>café</grapheme>
    <alias>kafe</alias>
  </lexeme>
</lexicon>"""
    iso_entries = parse_pls_lexicon(iso_pls)
    assert iso_entries[0] == {"term": "تهران", "rule_type": "alias", "replacement": "تِهران"}
    assert iso_entries[1] == {"term": "café", "rule_type": "alias", "replacement": "kafe"}

    # Unified prefer="true"-first ranking across <alias> AND <phoneme>
    mixed_pls = """<?xml version="1.0" encoding="UTF-8"?>
<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="ipa">
  <lexeme>
    <grapheme>Alpha</grapheme>
    <alias>آلفا-عادی</alias>
    <phoneme prefer="true">ˈælfə</phoneme>
  </lexeme>
  <lexeme>
    <grapheme>Beta</grapheme>
    <phoneme>ˈbeɪtə</phoneme>
    <alias prefer="true">بِتا</alias>
  </lexeme>
</lexicon>"""
    mixed = parse_pls_lexicon(mixed_pls)
    alpha_rules = [e for e in mixed if e["term"] == "Alpha"]
    beta_rules = [e for e in mixed if e["term"] == "Beta"]
    assert [r["rule_type"] for r in alpha_rules] == ["phoneme", "alias"]
    assert alpha_rules[0]["replacement"] == "ˈælfə"
    assert [r["rule_type"] for r in beta_rules] == ["alias", "phoneme"]
    assert beta_rules[0]["replacement"] == "بِتا"

    # XXE/DTD still blocked on str input
    xxe_str = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE lexicon [<!ENTITY x SYSTEM "file:///etc/passwd">]>
<lexicon version="1.0"><lexeme><grapheme>&x;</grapheme><alias>a</alias></lexeme></lexicon>"""
    with pytest.raises(ValueError, match="Unsafe or malformed"):
        parse_pls_lexicon(xxe_str)


def test_g2p_onnx_session_options_mem_pattern_fallback_and_optimum_kv_cache(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.persian_nlp.adapters import (
        PersianG2pTinyAdapter,
        create_onnx_session_options,
    )

    class _FakeOpts:
        def __init__(self) -> None:
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True
            self.intra_op_num_threads = 4
            self.inter_op_num_threads = 4

    # 1. SessionOptions sets BOTH enable_cpu_mem_arena=False AND enable_mem_pattern=False
    opts = create_onnx_session_options(types.SimpleNamespace(SessionOptions=_FakeOpts))
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1

    # 2. Partial init failure (encoder ok, decoder fails) falls back cleanly to pure_python
    enc_path = tmp_path / "encoder_model.onnx"
    dec_path = tmp_path / "decoder_model_merged.onnx"
    enc_path.write_bytes(b"mock-enc")
    dec_path.write_bytes(b"mock-dec")

    class _PartialFailOrt:
        SessionOptions = _FakeOpts

        @staticmethod
        def InferenceSession(path: str, **_kw: Any) -> Any:
            if "decoder" in path:
                raise RuntimeError("Corrupt ONNX protobuf")
            return types.SimpleNamespace(path=path)

    broken = PersianG2pTinyAdapter(
        encoder_path=enc_path, decoder_path=dec_path, ort_module=_PartialFailOrt
    )
    assert broken.backend == "pure_python"
    assert broken.encoder_session is None
    assert broken.decoder_session is None
    assert broken.session is None
    assert broken.predict_phonemes_onnx("سلام") is None

    # 3. Optimum merged ByT5 use_cache_branch KV-cache decoding:
    #    Step 0 runs with use_cache_branch=False -> captures present.0.encoder.{key,value}.
    #    Steps 1..3 run with use_cache_branch=True -> MUST pass frozen Step-0 encoder KV tensors
    #    verbatim even when decoder emits empty/poison encoder outputs on Steps >= 1!
    target_ids = [b + 3 for b in b"abc"] + [1]  # 4 decode steps: 'a', 'b', 'c', EOS
    step0_enc_k = ("FROZEN_STEP0_ENC_KEY",)
    step0_enc_v = ("FROZEN_STEP0_ENC_VAL",)
    recorded_steps: list[dict[str, Any]] = []

    class _Meta:
        def __init__(self, name: str, shape: list[Any] | None = None) -> None:
            self.name = name
            self.shape = shape or [1, 4, "past_seq", 8]
            self.type = "tensor(float)"

    class _OptimumFakeSess:
        def __init__(self, path: str, *, sess_options: Any = None, **_kw: Any) -> None:
            self.is_enc = "encoder" in path
            self.sess_options = sess_options

        def get_inputs(self) -> list[_Meta]:
            if self.is_enc:
                return [_Meta("input_ids", [1, "seq"]), _Meta("attention_mask", [1, "seq"])]
            return [
                _Meta("input_ids", [1, 1]),
                _Meta("encoder_hidden_states", [1, "seq", 16]),
                _Meta("encoder_attention_mask", [1, "seq"]),
                _Meta("use_cache_branch", [1]),
                _Meta("past_key_values.0.decoder.key", [1, 4, "past_dec", 8]),
                _Meta("past_key_values.0.decoder.value", [1, 4, "past_dec", 8]),
                _Meta("past_key_values.0.encoder.key", [1, 4, "enc_seq", 8]),
                _Meta("past_key_values.0.encoder.value", [1, 4, "enc_seq", 8]),
            ]

        def get_outputs(self) -> list[_Meta]:
            if self.is_enc:
                return [_Meta("last_hidden_state")]
            return [
                _Meta("logits"),
                _Meta("present.0.decoder.key"),
                _Meta("present.0.decoder.value"),
                _Meta("present.0.encoder.key"),
                _Meta("present.0.encoder.value"),
            ]

        def run(self, _out: Any, feeds: dict[str, Any]) -> list[Any]:
            if self.is_enc:
                return [[[0.1, 0.2]]]
            step = len(recorded_steps)
            recorded_steps.append(dict(feeds))
            if step >= len(target_ids):
                raise AssertionError(f"Decoder ran past EOS at step {step}")
            next_id = target_ids[step]
            logits = [0.0] * 300
            logits[next_id] = 12.0
            dec_k = (f"DEC_K_STEP_{step}",)
            dec_v = (f"DEC_V_STEP_{step}",)
            if step == 0:
                enc_k, enc_v = step0_enc_k, step0_enc_v
            else:
                # Optimum with-past branch outputs empty/garbage encoder tensors!
                enc_k, enc_v = (f"POISON_EMPTY_ENC_K_{step}",), (f"POISON_EMPTY_ENC_V_{step}",)
            return [[logits], dec_k, dec_v, enc_k, enc_v]

    class _OptimumOrt:
        SessionOptions = _FakeOpts
        InferenceSession = _OptimumFakeSess

    adapter = PersianG2pTinyAdapter(model_path=tmp_path, ort_module=_OptimumOrt)
    assert adapter.backend == "onnx_2graph"
    assert adapter.session_options.enable_cpu_mem_arena is False
    assert adapter.session_options.enable_mem_pattern is False

    out_text = adapter.predict_phonemes_onnx("سلام")
    assert out_text == "abc"
    assert len(recorded_steps) == 4

    # Step 0 checks
    assert recorded_steps[0]["use_cache_branch"] == [False]
    assert recorded_steps[0]["input_ids"] == [[0]]

    # Steps 1, 2, 3 checks: use_cache_branch=True, single token input, FROZEN Step-0 encoder KV,
    # and updated Step-(t-1) decoder KV!
    expected_in_tokens = [ord("a") + 3, ord("b") + 3, ord("c") + 3]
    for step_idx in (1, 2, 3):
        f = recorded_steps[step_idx]
        assert f["use_cache_branch"] == [True]
        assert f["input_ids"] == [[expected_in_tokens[step_idx - 1]]]
        assert f["past_key_values.0.encoder.key"] is step0_enc_k
        assert f["past_key_values.0.encoder.value"] is step0_enc_v
        assert f["past_key_values.0.decoder.key"] == (f"DEC_K_STEP_{step_idx - 1}",)
        assert f["past_key_values.0.decoder.value"] == (f"DEC_V_STEP_{step_idx - 1}",)


# ---------------------------------------------------------------------------
# 5. Stage 4 Independent Falsification Audit Regression Tests (B1-B4 + M1-M5)
# ---------------------------------------------------------------------------


def test_stage4_b1_registry_and_container_preserve_tp_minus_1_5(tmp_path: Path) -> None:
    from persiancraft.core.domain import (
        AudioConfigSpec,
        BeatSpec,
        PluginKind,
        ProjectMeta,
        ProjectSpecV1,
    )
    from persiancraft.core.plugins import PluginRegistry
    from persiancraft.core.settings import Settings
    from persiancraft.providers.builtin import register_builtin_plugins

    repo_config_dir = Path(__file__).resolve().parents[1] / "config"
    isolated_settings = Settings(config_dir=repo_config_dir, _env_file=None)  # type: ignore[call-arg]
    registry = register_builtin_plugins(PluginRegistry(), isolated_settings)
    master: Any = registry.resolve(PluginKind.AUDIO_MASTER)
    assert master.manifest.config["true_peak_dbtp"] == -1.5

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="b1_reg", title="آزمون پلاگین"),
        audio_config=AudioConfigSpec(target_lufs=-14.0, post_atempo=1.0),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
    )
    p1_af = " ".join(master.build_pass1_analysis_args(tmp_path / "v.wav", spec))
    assert "loudnorm=I=-14:TP=-1.5:LRA=11:dual_mono=true:print_format=json" in p1_af

    measured = {
        "input_i": -18.0,
        "input_tp": -2.5,
        "input_lra": 5.0,
        "input_thresh": -28.0,
        "target_offset": 0.1,
    }
    p2_af = " ".join(
        master.build_master_ffmpeg_args(
            tmp_path / "v.wav", tmp_path / "out.m4a", spec, measured_loudnorm=measured
        )
    )
    assert "loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:dual_mono=true:" in p2_af


def test_stage4_b2_m5_sfx_vault_adts_aac_48k_s16le_neg1_zero_allowlist_and_truncated_wav(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.audio.sfx_vault import SfxVault

    vault = SfxVault(tmp_path / "vault")

    # B2(b): Raw s16le PCM starting with [-1, 0, ...] (0xFF 0xFF 0x00 0x00) is NOT MPEG/ADTS!
    raw_neg1_zero = struct.pack("<" + "h" * 2400, *([-1, 0, 1200, -1200] * 600))
    assert raw_neg1_zero[:4] == b"\xff\xff\x00\x00"
    assert SfxVault._is_self_describing_audio(raw_neg1_zero) is False

    # M5(a): Disallow dangerous non-audio FFmpeg demuxers (lavfi, concat, image2)
    for bad_fmt in ("lavfi", "concat", "image2", "rawvideo", "-evil"):
        with pytest.raises(ValueError, match="input_format"):
            vault.ingest_to_48k_stereo_wav(
                raw_neg1_zero, vault.root / "sfx" / "bad.wav", input_format=bad_fmt
            )

    # M5(b): _validate_normalized_wav rejects truncated data chunk (len(cbody) < csize)
    trunc_wav = tmp_path / "trunc_valid_mod8.wav"
    claimed_data_size = 1600
    actual_data = b"\x00" * 800  # Multiple of 8, but shorter than claimed csize!
    trunc_hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + claimed_data_size,
        b"WAVE",
        b"fmt ",
        16,
        3,
        2,
        48000,
        48000 * 8,
        8,
        32,
        b"data",
        claimed_data_size,
    )
    trunc_wav.write_bytes(trunc_hdr + actual_data)
    assert SfxVault._validate_normalized_wav(trunc_wav) is False

    if FFMPEG_BIN is None:
        return

    # B2(b) live ingest of [-1, 0, ...] raw s16le PCM -> 2400 frames @ 48kHz stereo
    out_pcm = vault.ingest_to_48k_stereo_wav(raw_neg1_zero, vault.root / "sfx" / "neg1_zero.wav")
    fmt_p, ch_p, sr_p, samp_p = _read_f32_wav(out_pcm)
    assert fmt_p in (3, 0xFFFE)
    assert (ch_p, sr_p) == (2, 48000)
    assert len(samp_p) == 2400

    # B2(a) live 48 kHz ADTS AAC stream -> detected as self-describing and decodes cleanly (~0.20s)
    adts_proc = subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-t",
            "0.20",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-f",
            "adts",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert adts_proc.returncode == 0, adts_proc.stderr
    adts_bytes = adts_proc.stdout
    assert len(adts_bytes) > 200
    assert SfxVault._is_self_describing_audio(adts_bytes) is True

    out_adts = vault.ingest_to_48k_stereo_wav(adts_bytes, vault.root / "sfx" / "adts_48k.wav")
    fmt_a, ch_a, sr_a, samp_a = _read_f32_wav(out_adts)
    assert fmt_a in (3, 0xFFFE)
    assert (ch_a, sr_a) == (2, 48000)
    # 0.20s @ 48kHz = ~9600 frames (AAC frame padding ~9600..11500), never ~1720 raw-PCM frames!
    assert 8500 <= len(samp_a) <= 13000


@pytest.mark.asyncio
async def test_stage4_b3_m1_oauth_ro_missing_endpoint_mem_cache_rotation_and_huge_int(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.settings import Settings
    from persiancraft.providers.voice.elevenlabs_rest import (
        ElevenLabsRestVoiceProvider,
        _parse_finite_positive_expires_in,
    )

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: None)

    # M1: huge ints (10**400) never raise OverflowError; finite expires_in capped <= 365 days
    assert _parse_finite_positive_expires_in(10**400) == 3600
    assert _parse_finite_positive_expires_in(str(10**400)) == 3600
    assert _parse_finite_positive_expires_in(10**12) == 365 * 86400
    assert ElevenLabsRestVoiceProvider._parse_oauth_expiry({"expires_at": 10**400}) == 0.0
    assert ElevenLabsRestVoiceProvider._parse_oauth_expiry({"obtained_at": 10**400}) == 0.0

    # B3(a): RO filesystem + missing token_endpoint + still-unexpired access_token succeeds cleanly!
    ro_tok = tmp_path / "ro_no_endpoint.json"
    ro_tok.write_text(
        json.dumps(
            {
                "access_token": "valid_cached_no_ep",
                "refresh_token": "rt_old",
                "expires_at": int(time.time()) + 60,  # inside 120s window, still valid
            }
        ),
        encoding="utf-8",
    )
    provider_a = ElevenLabsRestVoiceProvider(
        Settings(
            env="test",
            data_dir=tmp_path / "data_a",
            assets_dir=tmp_path / "assets_a",
            backups_dir=tmp_path / "backups_a",
            elevenlabs_oauth_token_path=ro_tok,
        )
    )
    with monkeypatch.context() as mp:
        mp.setattr(os, "access", lambda *_a: False)
        hdrs_ro = await provider_a._build_auth_headers()
    assert hdrs_ro == {"Authorization": "Bearer valid_cached_no_ep"}

    # Also verify ST_RDONLY via statvfs triggers RO fallback before URL validation!
    st_rdonly = getattr(os, "ST_RDONLY", 0)
    if st_rdonly and hasattr(os, "statvfs"):
        with monkeypatch.context() as mp:
            mp.setattr(os, "statvfs", lambda _p: types.SimpleNamespace(f_flag=st_rdonly))
            hdrs_vfs = await provider_a._build_auth_headers()
        assert hdrs_vfs == {"Authorization": "Bearer valid_cached_no_ep"}

    # B3(b): Rotating refresh token lockout guard on PermissionError persist failure!
    rot_tok = tmp_path / "rotating_ro.json"
    rot_tok.write_text(
        json.dumps(
            {
                "access_token": "expiring_soon_tok",
                "refresh_token": "rt_single_use_1",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) + 60,
            }
        ),
        encoding="utf-8",
    )
    provider_b = ElevenLabsRestVoiceProvider(
        Settings(
            env="test",
            data_dir=tmp_path / "data_b",
            assets_dir=tmp_path / "assets_b",
            backups_dir=tmp_path / "backups_b",
            elevenlabs_oauth_token_path=rot_tok,
        )
    )
    seen_refresh_tokens: list[str] = []

    def _rotating_server(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        seen_refresh_tokens.append(body)
        if len(seen_refresh_tokens) > 1:
            return httpx.Response(400, json={"error": "invalid_grant_revoked_rt"})
        return httpx.Response(
            200,
            json={
                "access_token": "rotated_access_2",
                "refresh_token": "rt_single_use_2",
                "expires_in": 3600,
            },
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            provider_b,
            "_write_json_atomic_0600",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("EROFS persist denied")),
        )
        transport = httpx.MockTransport(_rotating_server)
        hdrs_1 = await provider_b._build_auth_headers(transport=transport)
        hdrs_2 = await provider_b._build_auth_headers(transport=transport)

    assert hdrs_1 == {"Authorization": "Bearer rotated_access_2"}
    assert hdrs_2 == {"Authorization": "Bearer rotated_access_2"}
    assert len(seen_refresh_tokens) == 1  # Call 2 reused rotated token; never re-sent revoked rt_1!


def test_stage4_b4_g2p_optimum_kv_cache_past_prefix(tmp_path: Path) -> None:
    from persiancraft.providers.persian_nlp.adapters import PersianG2pTinyAdapter

    enc_path = tmp_path / "encoder_model.onnx"
    dec_path = tmp_path / "decoder_model_merged.onnx"
    enc_path.write_bytes(b"enc")
    dec_path.write_bytes(b"dec")

    target_ids = [b + 3 for b in b"xyz"] + [1]
    frozen_enc_k = ("PAST_PREFIX_FROZEN_ENC_K",)
    frozen_enc_v = ("PAST_PREFIX_FROZEN_ENC_V",)
    recorded: list[dict[str, Any]] = []

    class _Meta:
        def __init__(self, name: str, shape: list[Any] | None = None) -> None:
            self.name = name
            self.shape = shape or [1, 2, "past_seq", 4]
            self.type = "tensor(float)"

    class _PastPrefixSess:
        def __init__(self, path: str, **_kw: Any) -> None:
            self.is_enc = "encoder" in path

        def get_inputs(self) -> list[_Meta]:
            if self.is_enc:
                return [_Meta("input_ids", [1, "seq"])]
            return [
                _Meta("input_ids", [1, 1]),
                _Meta("encoder_hidden_states", [1, "seq", 8]),
                _Meta("use_cache_branch", [1]),
                _Meta("past.0.decoder.key"),
                _Meta("past.0.decoder.value"),
                _Meta("past.0.encoder.key"),
                _Meta("past.0.encoder.value"),
            ]

        def get_outputs(self) -> list[_Meta]:
            if self.is_enc:
                return [_Meta("last_hidden_state")]
            return [
                _Meta("logits"),
                _Meta("present.0.decoder.key"),
                _Meta("present.0.decoder.value"),
                _Meta("present.0.encoder.key"),
                _Meta("present.0.encoder.value"),
            ]

        def run(self, _out: Any, feeds: dict[str, Any]) -> list[Any]:
            if self.is_enc:
                return [[[0.1, 0.2]]]
            step = len(recorded)
            recorded.append(dict(feeds))
            next_id = target_ids[step]
            logits = [0.0] * 300
            logits[next_id] = 15.0
            enc_k = frozen_enc_k if step == 0 else (f"EMPTY_ENC_K_{step}",)
            enc_v = frozen_enc_v if step == 0 else (f"EMPTY_ENC_V_{step}",)
            return [[logits], (f"DEC_K_{step}",), (f"DEC_V_{step}",), enc_k, enc_v]

    class _Ort:
        class SessionOptions:
            enable_cpu_mem_arena = True
            enable_mem_pattern = True
            intra_op_num_threads = 0
            inter_op_num_threads = 0

        InferenceSession = _PastPrefixSess

    adapter = PersianG2pTinyAdapter(model_path=tmp_path, ort_module=_Ort)
    assert adapter.predict_phonemes_onnx("تست") == "xyz"
    assert len(recorded) == 4
    for step_idx in (1, 2, 3):
        assert recorded[step_idx]["past.0.encoder.key"] is frozen_enc_k
        assert recorded[step_idx]["past.0.encoder.value"] is frozen_enc_v
        assert recorded[step_idx]["past.0.decoder.key"] == (f"DEC_K_{step_idx - 1}",)
        assert recorded[step_idx]["past.0.decoder.value"] == (f"DEC_V_{step_idx - 1}",)


def test_stage4_m2_m3_m4_sfx_bus_cache_preservation_finite_guards_and_numpy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.audio import sfx_bus

    sfx_bus.clear_sfx_decode_cache()
    wav = _write_stereo_pcm16_wav(tmp_path / "cue.wav", duration_s=0.05)  # 2400 frames = 19200 B

    # M2: Oversized decode (> budget) must NOT pop an existing smaller cached entry for same key
    monkeypatch.setattr(sfx_bus, "SFX_DECODE_CACHE_MAX_BYTES", 8000)
    # First cache 480 frames (3840 bytes <= 8000)
    arr_small = sfx_bus._get_cached_cue_f32(wav.resolve(), sample_rate=48000, needed_frames=480)
    assert len(arr_small) // 2 == 480
    assert len(sfx_bus._SFX_DECODE_CACHE) == 1
    # Next request 2000 frames (16000 bytes > 8000): succeeds but preserves the 480-frame entry!
    arr_large = sfx_bus._get_cached_cue_f32(wav.resolve(), sample_rate=48000, needed_frames=2000)
    assert len(arr_large) // 2 == 2000
    assert len(sfx_bus._SFX_DECODE_CACHE) == 1
    cached_arr, _eof, cached_bytes = next(iter(sfx_bus._SFX_DECODE_CACHE.values()))
    assert len(cached_arr) // 2 == 480 and cached_bytes == 3840

    # M3: Non-finite / out-of-range limiter_ceiling & timing args rejected with ValueError
    for bad_kwargs in (
        {"limiter_ceiling": float("inf")},
        {"limiter_ceiling": float("nan")},
        {"limiter_ceiling": 0.0},
        {"limiter_ceiling": 1e40},
        {"post_atempo": float("inf")},
        {"post_atempo": float("nan")},
        {"total_duration_ms": float("inf")},
        {"fade_ms": float("nan")},
    ):
        with pytest.raises(ValueError):
            sfx_bus.mix_sfx_bus(
                [{"path": wav}],
                total_duration_ms=float(bad_kwargs.get("total_duration_ms", 50.0)),
                output_wav=tmp_path / "bad.wav",
                post_atempo=float(bad_kwargs.get("post_atempo", 1.0)),
                fade_ms=float(bad_kwargs.get("fade_ms", 3.0)),
                limiter_ceiling=float(bad_kwargs.get("limiter_ceiling", 0.95)),
            )

    with pytest.raises(ValueError, match="beat_start_ms"):
        sfx_bus.mix_sfx_bus(
            [{"path": wav, "beat_start_ms": float("nan")}],
            total_duration_ms=50.0,
            output_wav=tmp_path / "bad_bs.wav",
        )
    with pytest.raises(ValueError, match="offset_ms"):
        sfx_bus.mix_sfx_bus(
            [{"path": wav, "offset_ms": float("inf")}],
            total_duration_ms=50.0,
            output_wav=tmp_path / "bad_off.wav",
        )

    # Extreme gain_db clamped cleanly to [-120, 60] without OverflowError
    out_loud = sfx_bus.mix_sfx_bus(
        [{"path": wav, "gain_db": 10000.0}],
        total_duration_ms=20.0,
        output_wav=tmp_path / "clamped_gain.wav",
    )
    _ft, _ch, _sr, loud_samples = _read_f32_wav(out_loud)
    assert all(math.isfinite(l_v) and math.isfinite(r_v) for l_v, r_v in loud_samples)

    # M4: _np.asarray ValueError wrapped into consistent domain ValueError
    def _boom_asarray(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("inhomogeneous shape")

    with monkeypatch.context() as mp:
        mp.setattr(sfx_bus, "_np", types.SimpleNamespace(asarray=_boom_asarray))
        with pytest.raises(ValueError, match="Stereo float32 samples"):
            sfx_bus.write_float32_stereo_wav(tmp_path / "ragged_np.wav", [(0.1, 0.2), (0.3,)])  # type: ignore[list-item]

    sfx_bus.clear_sfx_decode_cache()


# ---------------------------------------------------------------------------
# 6. PR #40 Domain 8 CodeRabbit Remediation Regression Tests
# ---------------------------------------------------------------------------


class _TrackableF32Array(array):
    """Weakref-capable float32 array subclass for verifying streaming buffer release."""


def test_pr40_cr_sfx_bus_releases_decoded_buffers_and_shares_longest_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.audio import sfx_bus

    sfx_bus.clear_sfx_decode_cache()
    orig_decode = sfx_bus._decode_audio_interleaved_f32
    refs: list[weakref.ReferenceType[_TrackableF32Array]] = []
    max_live = {"n": 0}

    def _tracking_decode(
        path: str | Path, *, sample_rate: int = 48000, max_frames: int | None = None
    ) -> _TrackableF32Array:
        raw = orig_decode(path, sample_rate=sample_rate, max_frames=max_frames)
        tracked = _TrackableF32Array("f", raw)
        refs.append(weakref.ref(tracked))
        live_now = sum(1 for r in refs if r() is not None)
        if live_now > max_live["n"]:
            max_live["n"] = live_now
        return tracked

    monkeypatch.setattr(sfx_bus, "_decode_audio_interleaved_f32", _tracking_decode)

    # 1. With cache disabled (budget=0), mixing 6 cues never retains previous buffers (max_live==1).
    wavs = [
        _write_stereo_pcm16_wav(tmp_path / f"cue_{i}.wav", duration_s=0.01, freq_hz=300.0 + i * 70)
        for i in range(6)
    ]
    with monkeypatch.context() as mp:
        mp.setattr(sfx_bus, "SFX_DECODE_CACHE_MAX_BYTES", 0)
        sfx_bus.mix_sfx_bus(
            [{"path": w, "beat_start_ms": float(i * 2)} for i, w in enumerate(wavs)],
            total_duration_ms=30.0,
            output_wav=tmp_path / "stream_nocache.wav",
        )
    assert len(refs) == 6
    assert max_live["n"] == 1
    assert sum(1 for r in refs if r() is not None) == 0

    # 2. With tight 8000-byte LRU budget (fits <= 2 x 3840-byte cues), mixing 6 distinct cues
    #    releases evicted buffers during the mix instead of pinning all 6 in prepared_cues.
    refs.clear()
    max_live["n"] = 0
    sfx_bus.clear_sfx_decode_cache()
    with monkeypatch.context() as mp:
        mp.setattr(sfx_bus, "SFX_DECODE_CACHE_MAX_BYTES", 8000)
        sfx_bus.mix_sfx_bus(
            [{"path": w, "beat_start_ms": float(i * 2)} for i, w in enumerate(wavs)],
            total_duration_ms=30.0,
            output_wav=tmp_path / "stream_lru.wav",
        )
    assert len(refs) == 6
    assert max_live["n"] <= 3
    assert sum(1 for r in refs if r() is not None) <= 2

    # 3. Reverse-offset repeated asset (20ms down to 2ms) shares a single decode when fitting cache
    #    and preserves each cue's independent trim/fade bounds identically to ascending order.
    refs.clear()
    max_live["n"] = 0
    sfx_bus.clear_sfx_decode_cache()
    long_cue = _write_stereo_pcm16_wav(tmp_path / "long_rep.wav", duration_s=0.1, freq_hz=520.0)
    desc_cues = [
        {"path": long_cue, "beat_start_ms": 0.0, "offset_ms": float(ms), "gain_db": -6.0}
        for ms in range(20, 0, -2)
    ]
    out_desc = sfx_bus.mix_sfx_bus(
        desc_cues,
        total_duration_ms=100.0,
        output_wav=tmp_path / "desc.wav",
        fade_ms=2.0,
    )
    assert len(refs) == 1
    assert max_live["n"] == 1

    out_asc = sfx_bus.mix_sfx_bus(
        list(reversed(desc_cues)),
        total_duration_ms=100.0,
        output_wav=tmp_path / "asc.wav",
        fade_ms=2.0,
    )
    _ft1, _c1, _s1, samp_desc = _read_f32_wav(out_desc)
    _ft2, _c2, _s2, samp_asc = _read_f32_wav(out_asc)
    assert len(samp_desc) == len(samp_asc)
    for (dl, dr), (al, ar) in zip(samp_desc, samp_asc, strict=True):
        assert dl == pytest.approx(al, abs=1e-5)
        assert dr == pytest.approx(ar, abs=1e-5)
    sfx_bus.clear_sfx_decode_cache()


def test_pr40_cr_sfx_vault_pce_adts_truncated_adts_and_demuxer_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.audio import sfx_vault as sfx_vault_mod
    from persiancraft.providers.audio.sfx_vault import SfxVault

    vault = SfxVault(tmp_path / "vault")

    # 1. Verify demuxer alias mapping in both raw_bytes and file-path source branches via spy
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[-1])
        # Write a valid 1-frame 48kHz stereo f32le WAV so _validate_normalized_wav passes.
        pcm = struct.pack("<ff", 0.1, -0.1)
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(pcm),
            b"WAVE",
            b"fmt ",
            16,
            3,
            2,
            48000,
            48000 * 8,
            8,
            32,
            b"data",
            len(pcm),
        )
        out_path.write_bytes(hdr + pcm)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr(sfx_vault_mod.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
        mp.setattr(sfx_vault_mod.subprocess, "run", _fake_run)
        dummy_src = tmp_path / "dummy.bin"
        dummy_src.write_bytes(b"OggS" + b"\x00" * 32)
        vault.ingest_to_48k_stereo_wav(
            b"\xff\xf1\x4c\x80\x02\x1f\xfc" + b"\x00" * 16,
            vault.root / "sfx" / "alias_adts_bytes.wav",
            input_format="adts",
        )
        vault.ingest_to_48k_stereo_wav(
            dummy_src,
            vault.root / "sfx" / "alias_adts_file.wav",
            input_format="adts",
        )
        vault.ingest_to_48k_stereo_wav(
            b"OggS" + b"\x00" * 32,
            vault.root / "sfx" / "alias_opus_bytes.wav",
            input_format="opus",
        )
        vault.ingest_to_48k_stereo_wav(
            dummy_src,
            vault.root / "sfx" / "alias_opus_file.wav",
            input_format="opus",
        )
    demuxers = [cmd[cmd.index("-f") + 1] for cmd in captured_cmds]
    assert demuxers == ["aac", "aac", "ogg", "ogg"]

    if FFMPEG_BIN is None:
        return

    # 2. Live FFmpeg test: ADTS with Program Config Element (chan_cfg == 0) is recognized & decoded
    pce_proc = subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-t",
            "0.20",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-aac_pce",
            "1",
            "-f",
            "adts",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert pce_proc.returncode == 0, pce_proc.stderr
    pce_adts = pce_proc.stdout
    assert len(pce_adts) > 200
    chan_cfg = ((pce_adts[2] & 0x01) << 2) | ((pce_adts[3] >> 6) & 0x03)
    assert chan_cfg == 0
    assert SfxVault._is_self_describing_audio(pce_adts) is True

    # Auto-detect PCE ADTS -> full ~9600..13000 frames (never ~1734 raw-PCM frames!)
    out_pce = vault.ingest_to_48k_stereo_wav(pce_adts, vault.root / "sfx" / "pce_auto.wav")
    fmt_pce, ch_pce, sr_pce, samp_pce = _read_f32_wav(out_pce)
    assert fmt_pce in (3, 0xFFFE)
    assert (ch_pce, sr_pce) == (2, 48000)
    assert 8500 <= len(samp_pce) <= 13000

    # Explicit input_format="adts" (bytes + file) decodes via -f aac cleanly
    out_adts_exp = vault.ingest_to_48k_stereo_wav(
        pce_adts, vault.root / "sfx" / "pce_explicit_bytes.wav", input_format="adts"
    )
    _ft_e, _ch_e, _sr_e, samp_e = _read_f32_wav(out_adts_exp)
    assert 8500 <= len(samp_e) <= 13000

    adts_file = tmp_path / "sample.adts"
    adts_file.write_bytes(pce_adts)
    out_adts_file = vault.ingest_to_48k_stereo_wav(
        adts_file, vault.root / "sfx" / "pce_explicit_file.wav", input_format="adts"
    )
    _ft_f, _ch_f, _sr_f, samp_f = _read_f32_wav(out_adts_file)
    assert 8500 <= len(samp_f) <= 13000

    # 3. Truncated ADTS (80 bytes < declared first frame length) MUST be rejected before replacing
    #    the destination, NEVER saved as forced s16le PCM!
    sentinel_dest = vault.root / "sfx" / "existing_good.wav"
    sentinel_dest.parent.mkdir(parents=True, exist_ok=True)
    sentinel_dest.write_bytes(b"KEEP_EXISTING_ASSET")
    with pytest.raises(ValueError, match="Truncated ADTS"):
        vault.ingest_to_48k_stereo_wav(pce_adts[:80], sentinel_dest)
    assert sentinel_dest.read_bytes() == b"KEEP_EXISTING_ASSET"

    # Control: raw s16le PCM starting with [-1, 0, ...] STILL decodes as raw PCM (2400 frames).
    raw_neg1_zero = struct.pack("<" + "h" * 2400, *([-1, 0, 1200, -1200] * 600))
    assert SfxVault._is_self_describing_audio(raw_neg1_zero) is False
    out_ctrl = vault.ingest_to_48k_stereo_wav(raw_neg1_zero, vault.root / "sfx" / "ctrl_pcm.wav")
    _ft_c, _ch_c, _sr_c, samp_ctrl = _read_f32_wav(out_ctrl)
    assert len(samp_ctrl) == 2400


@pytest.mark.asyncio
async def test_pr40_cr_elevenlabs_oauth_shorter_rotated_ttl_and_post_response_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.domain import AudioBlockSpec, AudioConfigSpec
    from persiancraft.core.settings import Settings
    from persiancraft.pipeline.runner import _is_ambiguous_tts_failure
    from persiancraft.providers.voice.elevenlabs_rest import (
        ElevenLabsPostResponseError,
        ElevenLabsRestVoiceProvider,
    )

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: None)

    # 1. Shorter-lifetime rotated OAuth credentials (disk expires in 60s, rotated expires in 30s)
    #    MUST still be reused on the next call while disk fingerprint is unchanged!
    tok_path = tmp_path / "short_ttl_oauth.json"
    tok_path.write_text(
        json.dumps(
            {
                "access_token": "disk_tok_60s",
                "refresh_token": "rt_gen_1",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) + 60,
            }
        ),
        encoding="utf-8",
    )
    provider = ElevenLabsRestVoiceProvider(
        Settings(
            env="test",
            data_dir=tmp_path / "data_s",
            assets_dir=tmp_path / "assets_s",
            backups_dir=tmp_path / "backups_s",
            elevenlabs_oauth_token_path=tok_path,
        )
    )
    seen_rt: list[str] = []

    def _short_ttl_rotating_server(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        seen_rt.append(body)
        if "refresh_token=rt_gen_1" in body:
            if seen_rt.count(body) > 1:
                return httpx.Response(400, json={"error": "invalid_grant_revoked_rt_gen_1"})
            return httpx.Response(
                200,
                json={
                    "access_token": "rotated_short_2",
                    "refresh_token": "rt_gen_2",
                    "expires_in": 30,  # Shorter than disk's 60s remaining lifetime!
                },
            )
        if "refresh_token=rt_gen_2" in body:
            return httpx.Response(
                200,
                json={
                    "access_token": "rotated_long_3",
                    "refresh_token": "rt_gen_3",
                    "expires_in": 3600,
                },
            )
        return httpx.Response(400, json={"error": f"unexpected_refresh:{body}"})

    with monkeypatch.context() as mp:
        mp.setattr(
            provider,
            "_write_json_atomic_0600",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("EROFS persist denied")),
        )
        transport = httpx.MockTransport(_short_ttl_rotating_server)
        hdrs_1 = await provider._build_auth_headers(transport=transport)
        hdrs_2 = await provider._build_auth_headers(transport=transport)
        hdrs_3 = await provider._build_auth_headers(transport=transport)

    assert hdrs_1 == {"Authorization": "Bearer rotated_short_2"}
    assert hdrs_2 == {"Authorization": "Bearer rotated_long_3"}
    assert hdrs_3 == {"Authorization": "Bearer rotated_long_3"}
    assert len(seen_rt) == 2
    assert "refresh_token=rt_gen_1" in seen_rt[0]
    assert "refresh_token=rt_gen_2" in seen_rt[1]

    # Updating disk file externally invalidates the cached rotated credentials cleanly.
    tok_path.write_text(
        json.dumps(
            {
                "access_token": "external_fresh_disk_tok",
                "refresh_token": "rt_external_new",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) + 3600,
            }
        ),
        encoding="utf-8",
    )
    hdrs_disk = await provider._build_auth_headers()
    assert hdrs_disk == {"Authorization": "Bearer external_fresh_disk_tok"}

    # 2. HTTP 200 missing audio_base64 raises distinct ElevenLabsPostResponseError (ambiguous ->
    #    keeps ledger reservation), while HTTP 422 stays a definite rejection (releases).
    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام",
        voice_id="voice_fa_01",
        model_id="eleven_v4_turbo",
    )
    cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo")
    missing_audio_transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
    with pytest.raises(ElevenLabsPostResponseError, match="audio_base64") as exc_info:
        await provider.synthesize(
            block, audio_config=cfg, api_key="k", transport=missing_audio_transport
        )
    assert isinstance(exc_info.value, ValueError)
    assert _is_ambiguous_tts_failure(exc_info.value) is True

    rej_422_transport = httpx.MockTransport(
        lambda _req: httpx.Response(422, json={"detail": "bad voice"})
    )
    with pytest.raises(httpx.HTTPStatusError) as rej_info:
        await provider.synthesize(block, audio_config=cfg, api_key="k", transport=rej_422_transport)
    assert _is_ambiguous_tts_failure(rej_info.value) is False


@pytest.mark.asyncio
async def test_pr40_cr_r2_oauth_readonly_file_replace_and_config_edit_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 Minor (elevenlabs_rest:622) & Arch #2: 0400 file refresh + config overlay."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider

    # 1. Mode 0400 token file in writable parent dir MUST be considered replaceable (os.replace)
    ro_tok = tmp_path / "oauth_0400.json"
    ro_tok.write_text(
        json.dumps(
            {
                "access_token": "expired_0400",
                "refresh_token": "rt_0400_1",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "expires_at": int(time.time()) - 60,
            }
        ),
        encoding="utf-8",
    )
    ro_tok.chmod(0o400)
    # Simulate non-root os.access where parent is W_OK but target file is NOT W_OK
    orig_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda p, mode: (
            False
            if Path(p) == ro_tok and (mode & os.W_OK)
            else orig_access(p, mode)
        ),
    )
    assert ElevenLabsRestVoiceProvider._is_oauth_path_writable(ro_tok) is True
    monkeypatch.setattr(os, "access", orig_access)

    # 2. Arch #2: Operator edits token_endpoint/client_id on disk after failed write ->
    #    cached rotated credentials overlay onto fresh disk config so edits take effect!
    ov_tok = tmp_path / "oauth_overlay.json"
    ov_tok.write_text(
        json.dumps(
            {
                "access_token": "disk_tok_1",
                "refresh_token": "rt_disk_1",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "client_id": "old_client_id",
                "expires_at": int(time.time()) + 60,
            }
        ),
        encoding="utf-8",
    )
    provider = ElevenLabsRestVoiceProvider(
        Settings(elevenlabs_oauth_token_path=ov_tok, _env_file=None)  # type: ignore[call-arg]
    )
    ElevenLabsRestVoiceProvider._OAUTH_MEM_TOKEN_CACHE.clear()
    seen_clients: list[str] = []
    call_idx = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        seen_clients.append(req.content.decode("utf-8", errors="ignore"))
        if call_idx == 1:
            return httpx.Response(
                200,
                json={
                    "access_token": "rotated_at_2",
                    "refresh_token": "rt_rotated_2",
                    "expires_in": 30,
                },
            )
        return httpx.Response(
            200,
            json={
                "access_token": "rotated_at_3",
                "refresh_token": "rt_rotated_3",
                "expires_in": 3600,
            },
        )

    transport = httpx.MockTransport(_handler)
    # First refresh rotates tokens in memory but disk write fails
    monkeypatch.setattr(
        ElevenLabsRestVoiceProvider,
        "_write_json_atomic_0600",
        staticmethod(lambda _p, _d: (_ for _ in ()).throw(PermissionError("ro fs"))),
    )
    hdr1 = await provider._build_auth_headers(transport=transport)
    assert hdr1 == {"Authorization": "Bearer rotated_at_2"}

    # Operator edits client_id on disk (keeping disk tokens unchanged) and restores writability
    disk_obj = json.loads(ov_tok.read_text(encoding="utf-8"))
    disk_obj["client_id"] = "corrected_client_id"
    ov_tok.write_text(json.dumps(disk_obj), encoding="utf-8")
    monkeypatch.undo()

    # Next refresh MUST use BOTH rotated refresh_token (rt_rotated_2) AND corrected_client_id!
    hdr2 = await provider._build_auth_headers(transport=transport)
    assert hdr2 == {"Authorization": "Bearer rotated_at_3"}
    assert "refresh_token=rt_rotated_2" in seen_clients[1]
    assert "client_id=corrected_client_id" in seen_clients[1]
    persisted = json.loads(ov_tok.read_text(encoding="utf-8"))
    assert persisted["client_id"] == "corrected_client_id"
    assert persisted["refresh_token"] == "rt_rotated_3"
