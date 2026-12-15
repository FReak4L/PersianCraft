"""Offline zero-spend tests for PersianCraft Studio v8.0 Wave 2 opt-in ONNX CPU upgrades."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import AudioBlockSpec
from persiancraft.pipeline.media_qa import MediaExpectations, run_media_qa
from persiancraft.providers.aligner.adapters import (
    PERSIAN_WHISPER_CT2_PRESETS,
    plan_vad_quiet_chunks,
    trim_alignment_to_speech_energy,
)
from persiancraft.providers.media.reframe import (
    YUNET_DEFAULT_INPUT_SIZE,
    YuNetFaceDetector,
    apply_deadzone_hysteresis,
    build_piecewise_ffmpeg_x_expr,
    build_reframe_ffmpeg_args,
    build_smooth_reframe_ffmpeg_filter,
    cap_pan_velocity,
    check_face_caption_collision,
    compute_punch_in_keyframes,
    plan_smooth_reframe_keyframes,
    rdp_simplify_trajectory,
    select_active_speaker_box,
    smooth_trajectory_median,
)
from persiancraft.providers.persian_nlp.adapters import (
    PersianG2pTinyAdapter,
    build_homograph_span_prompt,
    disambiguate_homograph_onnx,
    score_homograph_context_overlap,
)
from persiancraft.providers.render.ass_captions import (
    compute_hardsub_safe_margin_v,
    detect_hardsub_boxes_onnx,
)
from persiancraft.providers.voice.local_fallbacks import (
    GigaAmVadSegmenter,
    PiperFarsiProvider,
    _text_to_piper_phoneme_ids,
    extract_piper_word_timings_from_ceil_durations,
    plan_piper_alignment_graph_patch,
    split_speech_min_prob_cuts,
)
from persiancraft.workers.sherpa_denoise import (
    SHERPA_DENOISE_PRESETS,
    _irfft_real_imag,
    _rfft_real_imag,
    build_sherpa_denoise_session_options,
    denoise_pcm_samples_onnx,
    denoise_wav_file,
    inspect_sherpa_preset_metadata,
    resolve_sherpa_denoise_preset,
)


def _floats_to_pcm16(samples: list[float]) -> bytes:
    ints = [max(-32768, min(32767, round(max(-1.0, min(1.0, s)) * 32767.0))) for s in samples]
    return struct.pack(f"<{len(ints)}h", *ints)


def _write_pcm16_wav(
    path: Path, samples: list[float], sample_rate: int = 16000, channels: int = 1
) -> Path:
    interleaved = (
        samples if channels == 1 else [s for sample in samples for s in [sample] * channels]
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(_floats_to_pcm16(interleaved))
    return path


# ---------------------------------------------------------------------------
# 1. Active-Speaker 16:9->9:16 Reframing + YuNet ONNX + Face/HUD Collision QA
# ---------------------------------------------------------------------------


def test_reframe_5_stage_trajectory_smoothing_and_validation() -> None:
    # Single-frame outlier spike at t=0.4s rejected by median filter
    raw = [(0.0, 400.0), (0.2, 405.0), (0.4, 980.0), (0.6, 410.0), (0.8, 412.0)]
    med = smooth_trajectory_median(raw, window=3)
    assert med[2][1] < 450.0
    assert smooth_trajectory_median(raw[:2], window=5) == raw[:2]

    # Deadzone holds steady for jitter <= 18px, shifts smoothly beyond 18px
    dz = apply_deadzone_hysteresis([(0.0, 200.0), (0.5, 210.0), (1.0, 250.0)], deadzone_px=18.0)
    assert dz[1][1] == 200.0
    assert dz[2][1] == 232.0

    # Velocity cap limits 1000px jump over 0.5s to 130px at 260 px/s
    vc = cap_pan_velocity([(0.0, 100.0), (0.5, 1100.0)], max_px_per_s=260.0)
    assert vc[1][1] == 230.0

    # Iterative RDP simplifies smooth logistic pan into compact keyframes
    pan_pts = [(i * 0.2, 200.0 + 380.0 / (1.0 + math.exp(-(i - 7) * 0.9))) for i in range(15)]
    kfs = plan_smooth_reframe_keyframes(pan_pts, src_width=1280, crop_width=404, rdp_eps=12.0)
    assert 2 <= len(kfs) < len(pan_pts)
    assert all(0.0 <= x <= (1280 - 404) for _, x in kfs)
    assert plan_smooth_reframe_keyframes([], src_width=1280, crop_width=404) == [(0.0, 438.0)]

    assert build_piecewise_ffmpeg_x_expr([]) == "0.0"
    assert build_piecewise_ffmpeg_x_expr([(0.0, 120.0)]) == "120.0"
    vf = build_smooth_reframe_ffmpeg_filter(
        kfs, src_width=1280, src_height=720, out_width=540, out_height=960
    )
    assert vf.startswith("crop=w=404:h=720:x='clip(")
    assert "scale=540:960:flags=lanczos" in vf

    with pytest.raises(ValueError):
        smooth_trajectory_median(raw, window=0)
    with pytest.raises(ValueError):
        apply_deadzone_hysteresis(raw, deadzone_px=-1.0)
    with pytest.raises(ValueError):
        cap_pan_velocity(raw, max_px_per_s=0.0)
    with pytest.raises(ValueError):
        rdp_simplify_trajectory(raw, eps=-1.0)
    with pytest.raises(ValueError):
        rdp_simplify_trajectory([(0.0, float("nan"))])
    with pytest.raises(ValueError):
        plan_smooth_reframe_keyframes(raw, src_width=0, crop_width=100)
    with pytest.raises(ValueError):
        plan_smooth_reframe_keyframes(raw, src_width=500, crop_width=600)
    with pytest.raises(ValueError):
        build_smooth_reframe_ffmpeg_filter(kfs, src_width=0, src_height=720)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_reframe_single_pass_real_ffmpeg_and_media_qa_face_collision(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    assert ffmpeg_bin is not None and ffprobe_bin is not None

    src_16x9 = tmp_path / "src_16x9.mp4"
    out_9x16 = tmp_path / "out_9x16.mp4"
    subprocess.run(  # noqa: S603 - fixed local fixture generation
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=1.2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(src_16x9),
        ],
        check=True,
        timeout=20,
    )

    kfs = plan_smooth_reframe_keyframes(
        [(0.0, 220.0), (0.6, 360.0), (1.2, 460.0)],
        src_width=640,
        crop_width=202,
    )
    args = build_reframe_ffmpeg_args(
        src_16x9,
        out_9x16,
        kfs,
        src_width=640,
        src_height=360,
        out_width=360,
        out_height=640,
        preset="ultrafast",
        ffmpeg_bin=ffmpeg_bin,
    )
    subprocess.run(args, check=True, timeout=20)  # noqa: S603 - verified argv builder
    assert out_9x16.is_file() and out_9x16.stat().st_size > 1000

    # Verify Gate 4 Media QA opt-in face_caption_collision wiring on real MP4
    fail_rec = run_media_qa(
        out_9x16,
        MediaExpectations(
            width=360,
            height=640,
            fps=25.0,
            duration_s=1.2,
            require_audio=False,
            forbid_audio=True,
            require_bt709=False,
            face_bboxes=[{"id": "speaker", "x0": 80, "y0": 260, "x1": 280, "y1": 490}],
            caption_bboxes=[{"id": "cap1", "x": 40, "y": 500, "width": 280, "height": 80}],
            min_chin_clearance_px=24,
        ),
    )
    by_id = {c["id"]: c for c in fail_rec["checks"]}
    assert by_id["face_caption_collision"]["pass"] is False


def test_yunet_detector_active_speaker_punch_in_and_collision(tmp_path: Path) -> None:
    assert YUNET_DEFAULT_INPUT_SIZE == (320, 320)
    fake_model = tmp_path / "face_detection_yunet.onnx"
    fake_model.write_bytes(b"fake-onnx")

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 8
        inter_op_num_threads = 8

    class _FakeSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input")]

        def run(self, _out: Any, _feeds: dict[str, Any]) -> list[Any]:
            # Two overlapping boxes (NMS suppresses lower-score dup) + one distinct second speaker
            # Format: [x, y, w, h, re_x, re_y, le_x, le_y, n_x, n_y, mr_x, mr_y, ml_x, ml_y, score]
            return [
                [
                    [40, 60, 80, 100, 60, 90, 95, 90, 78, 110, 62, 135, 94, 135, 0.92],
                    [42, 62, 78, 98, 60, 90, 95, 90, 78, 110, 62, 135, 94, 135, 0.71],
                    [200, 70, 70, 90, 218, 98, 250, 98, 234, 115, 220, 138, 248, 138, 0.88],
                    [10, 10, 20, 20, 0.2],  # below score_threshold
                ]
            ]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeOpts,
        InferenceSession=lambda *a, **kw: _FakeSession(),
    )

    det = YuNetFaceDetector(fake_model, score_threshold=0.6, nms_threshold=0.3, ort_module=fake_ort)
    assert det.is_loaded is False
    assert det.detect_faces([], frame_width=1280, frame_height=720) == []
    assert det.load() is True
    assert det.is_loaded is True
    assert det.session_options.enable_cpu_mem_arena is False
    assert det.session_options.intra_op_num_threads <= 2

    faces = det.detect_faces([[[0.0]]], frame_width=1280, frame_height=720)
    assert len(faces) == 2
    assert "mouth_left" in faces[0]["landmarks"]
    det.close()
    assert det.is_loaded is False
    assert YuNetFaceDetector(tmp_path / "missing.onnx", ort_module=fake_ort).load() is False

    # Active speaker selection prefers moving mouth over slightly larger silent face
    faces[0]["mouth_motion"] = 0.05
    faces[1]["mouth_motion"] = 0.85
    chosen = select_active_speaker_box(faces, prev_center_x=900.0, frame_width=1280)
    assert chosen is not None and chosen["center_x"] == faces[1]["center_x"]
    assert select_active_speaker_box([]) is None

    # Punch-in keyframes merge close windows
    kfs = compute_punch_in_keyframes([(1000, 1800), (1900, 2600), (5000, 6200)], zoom_factor=1.12)
    assert len(kfs) == 2
    assert kfs[0]["start_ms"] == 1000 and kfs[0]["end_ms"] == 2600
    assert compute_punch_in_keyframes([]) == []

    # Collision QA detects overlap and recommends safe MarginV
    col = check_face_caption_collision(
        [{"id": "f1", "x": 300, "y": 400, "w": 480, "h": 920}],
        [{"id": "c1", "x0": 100, "y0": 1330, "x1": 980, "y1": 1500}],
        frame_height=1920,
        min_chin_clearance_px=24,
    )
    assert col["ok"] is False
    assert col["recommended_margin_v_px"] is not None
    clean = check_face_caption_collision(
        [{"x0": 300, "y0": 200, "x1": 780, "y1": 800}],
        [{"x": 100, "y": 1500, "width": 880, "height": 140}],
        frame_height=1920,
    )
    assert clean["ok"] is True

    with pytest.raises(ValueError):
        YuNetFaceDetector(score_threshold=0.0)
    with pytest.raises(ValueError):
        YuNetFaceDetector(nms_threshold=1.5)
    with pytest.raises(ValueError):
        compute_punch_in_keyframes([(0, 1000)], zoom_factor=2.0)
    with pytest.raises(ValueError):
        check_face_caption_collision([], [], frame_height=0)


# ---------------------------------------------------------------------------
# 2. Real SentencePiece word_ids() ONNX Ezafe + Homograph + Piper Ceil Timings
# ---------------------------------------------------------------------------


def test_ezafe_word_ids_adapter_and_homograph_disambiguation(tmp_path: Path) -> None:
    fake_onnx = tmp_path / "model_quantized.onnx"
    fake_onnx.write_bytes(b"fake-albert-ezafe")

    captured_feeds: list[dict[str, Any]] = []

    class _FakeEncoding:
        # [CLS], sub1(w0), sub2(w0), sub1(w1), [SEP]
        ids = [2, 101, 102, 205, 3]
        attention_mask = [1, 1, 1, 1, 1]
        type_ids = [0, 0, 0, 0, 0]
        word_ids = [None, 0, 0, 1, None]

    class _FakeHfTokenizer:
        def encode(self, tokens: list[str], *, is_pretokenized: bool = False) -> Any:
            assert is_pretokenized is True
            assert len(tokens) == 2
            return _FakeEncoding()

    class _FakeEzafeSession:
        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="input_ids"),
                types.SimpleNamespace(name="attention_mask"),
                types.SimpleNamespace(name="token_type_ids"),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            captured_feeds.append(feed)
            # First subword of w0 (idx 1) has high Ezafe logit [0.0, 4.0];
            # second subword of w0 (idx 2) has low logit (must be ignored by word_ids()!);
            # first subword of w1 (idx 3) has low logit [3.0, -2.0].
            return [[[[0.0, 0.0], [0.0, 4.0], [4.0, -4.0], [3.0, -2.0], [0.0, 0.0]]]]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _FakeEzafeSession(),
    )

    adapter = PersianG2pTinyAdapter(
        ezafe_onnx_path=fake_onnx,
        ezafe_tokenizer=_FakeHfTokenizer(),
        ort_module=fake_ort,
    )
    scores = adapter._predict_ezafe_onnx_scores(["کتاب", "بزرگ"])
    assert scores is not None and len(scores) == 2
    assert scores[0] is not None and scores[0] > 0.95  # from first subword (idx 1), NOT subword 2
    assert scores[1] is not None and scores[1] < 0.05
    assert "token_type_ids" in captured_feeds[0]

    # Also verify callable HF PreTrainedTokenizerFast interface
    def _callable_tok(tokens: list[str], *, is_split_into_words: bool = False) -> dict[str, Any]:
        assert is_split_into_words is True
        return {
            "input_ids": [[2, 101, 102, 205, 3]],
            "attention_mask": [[1, 1, 1, 1, 1]],
            "word_ids": [None, 0, 0, 1, None],
        }

    adapter2 = PersianG2pTinyAdapter(
        ezafe_onnx_path=fake_onnx,
        ezafe_tokenizer=_callable_tok,
        ort_module=fake_ort,
    )
    scores2 = adapter2._predict_ezafe_onnx_scores(["کتاب", "بزرگ"])
    assert scores2 is not None and scores2[0] is not None and scores2[0] > 0.95

    # RUAccent <w>target</w> homograph prompt + ONNX cross-encoder + HomoRich overlap
    prompt = build_homograph_span_prompt(["یک", "لیوان", "شیر", "تازه"], 2)
    assert prompt == "یک لیوان <w>شیر</w> تازه"

    homo_calls: list[dict[str, Any]] = []

    class _FakeHomoTokenizer:
        def encode(self, text: str) -> Any:
            assert text == "یک لیوان <w>شیر</w> تازه"
            return types.SimpleNamespace(
                ids=[2, 11, 22, 33, 44, 3],
                attention_mask=[1, 1, 1, 1, 1, 1],
                type_ids=[0, 0, 0, 0, 0, 0],
            )

    class _FakeHomoSession:
        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="input_ids"),
                types.SimpleNamespace(name="attention_mask"),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            homo_calls.append(feed)
            return [[[-1.0, 3.2, -0.5]]]

    # Without a tokenizer, homograph ONNX must return None and never invoke the session.
    assert (
        disambiguate_homograph_onnx(
            ["یک", "لیوان", "شیر", "تازه"],
            2,
            ["ʃiːr (lion)", "ʃiːr (milk)", "ʃiːr (faucet)"],
            session=_FakeHomoSession(),
            tokenizer=None,
        )
        is None
    )
    assert homo_calls == []

    res = disambiguate_homograph_onnx(
        ["یک", "لیوان", "شیر", "تازه"],
        2,
        ["ʃiːr (lion)", "ʃiːr (milk)", "ʃiːr (faucet)"],
        session=_FakeHomoSession(),
        tokenizer=_FakeHomoTokenizer(),
    )
    assert res is not None
    assert res["selected_index"] == 1
    assert res["confidence"] > 0.9
    assert len(homo_calls) == 1

    best_idx, ov_scores = score_homograph_context_overlap(
        ["موتور", "دور", "بالا", "می‌چرخد"],
        [
            {"موتور": 4.0, "چرخ": 2.0, "بالا": 3.0},
            {"مسافت": 5.0, "جاده": 3.0},
        ],
    )
    assert best_idx == 0 and ov_scores[0] > ov_scores[1]
    assert score_homograph_context_overlap(["سلام"], [{"ا": 1.0}, {"ا": 1.0}])[0] is None


def test_piper_ceil_patch_plan_and_exact_word_timings(tmp_path: Path) -> None:
    patch_ok = plan_piper_alignment_graph_patch(
        [
            {"op_type": "Conv", "outputs": ["c0"]},
            {"op_type": "Ceil", "outputs": ["dp_ceil_0"]},
        ]
    )
    assert patch_ok["patchable"] is True
    assert patch_ok["alignment_output_name"] == "dp_ceil_0"
    assert (
        plan_piper_alignment_graph_patch([{"op_type": "Conv", "outputs": ["c0"]}])["patchable"]
        is False
    )

    # Direct Ceil duration timing math
    timings = extract_piper_word_timings_from_ceil_durations(
        ["موتور", "جت"],
        [(1, 4), (5, 7)],
        [1.0, 10.0, 10.0, 10.0, 2.0, 5.0, 5.0, 1.0],
        sample_rate_hz=22050,
        hop_length=256,
        total_duration_ms=1000,
    )
    assert len(timings) == 2
    assert timings[0].end_ms > timings[1].end_ms - timings[1].start_ms

    # End-to-end PiperFarsiProvider with patched 2-output ONNX session
    model_path = tmp_path / "fa_IR-mana-medium.onnx"
    cfg_path = tmp_path / "fa_IR-mana-medium.onnx.json"
    model_path.write_bytes(b"fake-piper")
    cfg_path.write_text(
        json.dumps(
            {
                "audio": {"sample_rate": 22050},
                "espeak": {"voice": "fa"},
                "phoneme_type": "text",
                "phoneme_id_map": {
                    "^": [1],
                    "$": [2],
                    "_": [0],
                    " ": [3],
                    "a": [10],
                    "b": [11],
                },
            }
        ),
        encoding="utf-8",
    )

    class _FakePatchedPiperSession:
        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            n_ids = int(feed["input_lengths"][0])
            # 1 second audio @ 22050 Hz + non-uniform Ceil durations (first word 4x longer!)
            durs = [1.0] * n_ids
            durs[1] = 40.0
            durs[-2] = 10.0
            return [[0.1] * 22050, durs]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _FakePatchedPiperSession(),
    )
    provider = PiperFarsiProvider()
    block = AudioBlockSpec(
        block_id="blk_piper",
        block_index=0,
        voice_id="fa_IR-mana-medium",
        model_id="piper_farsi",
        beat_ids=["b1"],
        combined_tts_text="a b",
        combined_display_text="a b",
    )
    out = provider.synthesize(
        block,
        model_path=model_path,
        config_path=cfg_path,
        ort_module=fake_ort,
    )
    tl = out["word_timeline"]
    assert tl.source_aligner == "piper_farsi_ceil_onnx"
    # Verify exact word boundaries separately from full WAV total_duration_ms (EOS preserved).
    # Phoneme IDs for "a b": [^, a, _, ' ', _, b, _, $] -> len=8, durs=[1, 40, 1, 1, 1, 1, 10, 1]
    # Total dur units = 56; w0=[1,3) -> [18, 750], w1=[5,7) -> [786, 982], WAV total = 1000 ms.
    assert tl.total_duration_ms == 1000
    assert tl.words[0].start_ms == 18 and tl.words[0].end_ms == 750
    assert tl.words[1].start_ms == 786 and tl.words[1].end_ms == 982
    assert tl.words[1].end_ms < tl.total_duration_ms

    # Fallback cases: missing, mismatched-length, and all-zero Ceil 2nd outputs must preserve
    # WAV synthesis with proportional spans (500ms each) and source_aligner="piper_farsi_onnx".
    for bad_session_cls in (
        lambda: types.SimpleNamespace(run=lambda _o, _f: [[0.1] * 22050]),
        lambda: types.SimpleNamespace(run=lambda _o, _f: [[0.1] * 22050, [1.0, 2.0]]),
        lambda: types.SimpleNamespace(
            run=lambda _o, f: [[0.1] * 22050, [0.0] * int(f["input_lengths"][0])]
        ),
        lambda: types.SimpleNamespace(
            run=lambda _o, f: [[0.1] * 22050, [-1.0] * int(f["input_lengths"][0])]
        ),
    ):
        fb_ort = types.SimpleNamespace(
            SessionOptions=lambda: types.SimpleNamespace(),
            InferenceSession=lambda *a, _cls=bad_session_cls, **kw: _cls(),
        )
        fb_out = PiperFarsiProvider().synthesize(
            block,
            model_path=model_path,
            config_path=cfg_path,
            ort_module=fb_ort,
        )
        assert fb_out["audio_bytes"] and fb_out["audio_bytes"].startswith(b"RIFF")
        fb_tl = fb_out["word_timeline"]
        assert fb_tl.source_aligner == "piper_farsi_onnx"
        assert [(w.start_ms, w.end_ms) for w in fb_tl.words] == [(0, 500), (500, 1000)]

    # Major #4: when espeak splits "a b" into 3 phoneme groups ("x y z"), do NOT mislabel
    # proportional phoneme splits as piper_farsi_ceil_onnx!
    cfg_espeak = tmp_path / "espeak_split.onnx.json"
    cfg_espeak.write_text(
        json.dumps(
            {
                "audio": {"sample_rate": 22050},
                "espeak": {"voice": "fa"},
                "phoneme_type": "espeak",
                "phoneme_id_map": {
                    "^": [1],
                    "$": [2],
                    "_": [0],
                    " ": [3],
                    "x": [10],
                    "y": [11],
                    "z": [12],
                },
            }
        ),
        encoding="utf-8",
    )
    split_out = PiperFarsiProvider().synthesize(
        block,
        model_path=model_path,
        config_path=cfg_espeak,
        ort_module=fake_ort,
        phonemizer=lambda _txt, _voice: "x y z",
    )
    assert split_out["word_timeline"].source_aligner == "piper_farsi_onnx"
    assert [(w.start_ms, w.end_ms) for w in split_out["word_timeline"].words] == [
        (0, 500),
        (500, 1000),
    ]


# ---------------------------------------------------------------------------
# 3. Sherpa-ONNX Studio Denoiser + GigaAMVAD + Taraneh CT2 + Hardsub MarginV
# ---------------------------------------------------------------------------


def test_sherpa_denoise_worker_presets_streaming_and_wav_guards(tmp_path: Path) -> None:
    assert "gtcrn_simple" in SHERPA_DENOISE_PRESETS
    assert "dpdfnet2_48khz_hr" in SHERPA_DENOISE_PRESETS
    meta = inspect_sherpa_preset_metadata("dpdfnet2_48khz_hr")
    assert meta["sample_rate_hz"] == 48000
    assert resolve_sherpa_denoise_preset("gtcrn_simple")["size_mb"] < 1.0

    opts_dict = build_sherpa_denoise_session_options(None, cpu_threads=8)
    assert opts_dict["enable_cpu_mem_arena"] is False
    assert opts_dict["intra_op_num_threads"] == 2

    class _FakeStatefulDenoiser:
        def __init__(self) -> None:
            self.calls = 0

        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="mix", shape=[1, 256]),
                types.SimpleNamespace(name="cache", shape=[1, 2, 4]),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            self.calls += 1
            chunk = feed["mix"][0]
            # Attenuate noise by 0.5x and advance state
            return [[float(x) * 0.5 for x in chunk], feed["cache"]]

    sess = _FakeStatefulDenoiser()
    raw_sig = [0.6 * math.sin(2 * math.pi * 440 * i / 16000) for i in range(600)]
    clean = denoise_pcm_samples_onnx(_floats_to_pcm16(raw_sig), sample_rate=16000, session=sess)
    assert len(clean) == 600
    assert sess.calls == 3  # 600 samples / 256 frame_samples -> 3 frames
    assert max(abs(x) for x in clean) < 0.35
    assert denoise_pcm_samples_onnx([], sample_rate=16000, session=sess) == []

    # End-to-end WAV file denoising with fake ort_module + allowed_roots containment
    in_wav = _write_pcm16_wav(tmp_path / "noisy.wav", raw_sig, sample_rate=16000, channels=2)
    out_wav = tmp_path / "clean.wav"
    model_file = tmp_path / "gtcrn_simple.onnx"
    model_file.write_bytes(b"fake-gtcrn")

    class _FakeOrtOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeOrtOpts,
        InferenceSession=lambda *a, **kw: _FakeStatefulDenoiser(),
    )
    res = denoise_wav_file(
        in_wav,
        out_wav,
        model_path=model_file,
        preset="gtcrn_simple",
        allowed_roots=[tmp_path],
        ort_module=fake_ort,
    )
    assert res["samples_processed"] == 600
    assert out_wav.is_file() and out_wav.stat().st_size > 44

    # Security & malformed WAV error guards
    with pytest.raises(ValueError, match="allowed_roots"):
        denoise_wav_file(
            in_wav,
            tmp_path.parent / "escape.wav",
            allowed_roots=[tmp_path],
            session=sess,
        )
    trunc = tmp_path / "trunc.wav"
    trunc.write_bytes(b"RIFF\x10\x00\x00\x00WAVE")
    with pytest.raises(ValueError, match="Invalid or truncated WAV"):
        denoise_wav_file(trunc, out_wav, session=sess)
    with pytest.raises(ValueError):
        resolve_sherpa_denoise_preset("nonexistent")
    with pytest.raises(ValueError):
        denoise_pcm_samples_onnx(b"\x00", sample_rate=16000, session=sess)
    with pytest.raises(FileNotFoundError):
        denoise_wav_file(tmp_path / "nope.wav", out_wav, session=sess)
    with pytest.raises(FileNotFoundError):
        denoise_wav_file(in_wav, out_wav, model_path=tmp_path / "missing.onnx")


def test_gigaam_vad_min_prob_cuts_taraneh_preset_and_hardsub_margin_v(tmp_path: Path) -> None:
    # 1. GigaAM _min_prob_cuts cuts 30s timeline cleanly at lowest-prob valley near 14s
    probs = [0.9] * 1500  # 30s @ 20ms
    probs[700] = 0.05  # quiet valley at 14.0s
    cuts = split_speech_min_prob_cuts(probs, frame_ms=20, limit_s=20.0)
    assert len(cuts) == 2
    assert cuts[0] == (0, 14000) and cuts[1] == (14000, 30000)

    # GigaAmVadSegmenter ONNX session + close()
    model_path = tmp_path / "gigaam_vad.onnx"
    model_path.write_bytes(b"fake-gigaam")

    class _FakeGigaSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="audio")]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[Any]:
            # 50 frames across 1.0s: speech frames 5..20 and 30..45
            out = [0.05] * 50
            for i in range(5, 20):
                out[i] = 0.85
            for i in range(30, 45):
                out[i] = 0.90
            return [out]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _FakeGigaSession(),
    )
    giga = GigaAmVadSegmenter(model_path, ort_module=fake_ort)
    assert giga.session is not None
    segs = giga.detect_speech_segments([0.0] * 16000, sample_rate=16000, speech_pad_ms=30)
    assert len(segs) == 2
    assert segs[0]["end_ms"] <= segs[1]["start_ms"]
    giga.close()
    assert giga.session is None

    # 2. Taraneh-WBase CT2 preset + -35 dB trim_to_speech + <=20s VAD quiet chunker
    assert PERSIAN_WHISPER_CT2_PRESETS["taraneh_wbase_int8"]["ram_budget_mb"] <= 300
    sr = 16000
    # 300ms leading silence + 600ms speech + 400ms trailing silence (total 1.3s)
    audio = (
        [0.0] * int(sr * 0.3)
        + [0.4 * math.sin(2 * math.pi * 400 * i / sr) for i in range(int(sr * 0.6))]
        + [0.0] * int(sr * 0.4)
    )
    raw_words = [
        {"word": "اول", "start_ms": 0, "end_ms": 600},
        {"word": "آخر", "start_ms": 600, "end_ms": 1300},
    ]
    trimmed = trim_alignment_to_speech_energy(raw_words, _floats_to_pcm16(audio), sample_rate=sr)
    assert 260 <= trimmed[0]["start_ms"] <= 310
    assert 890 <= trimmed[-1]["end_ms"] <= 940

    chunks = plan_vad_quiet_chunks(
        [(0, 9000), (9400, 18000), (19500, 32000)],
        total_duration_ms=35000,
        max_chunk_s=20.0,
        merge_gap_ms=700,
    )
    assert chunks == [{"start_ms": 0, "end_ms": 18000}, {"start_ms": 19500, "end_ms": 32000}]

    # 3. Opt-in RapidOCR DBNet hardsub detection + MarginV shift (ignores top-band watermark)
    boxes = detect_hardsub_boxes_onnx(
        b"frame",
        detector_fn=lambda _img: [
            [[[120, 1620], [960, 1620], [960, 1740], [120, 1740]], "burned sub", 0.91],
            [[[40, 50], [240, 50], [240, 110], [40, 110]], "top logo", 0.95],
            [[[100, 1700], [300, 1700], [300, 1750], [100, 1750]], "low conf", 0.1],
        ],
    )
    assert len(boxes) == 2  # low-conf filtered out
    shift = compute_hardsub_safe_margin_v(
        boxes, frame_height=1920, default_margin_v=140, clearance_px=24
    )
    assert shift["shifted"] is True
    assert shift["hardsub_box_count"] == 1  # top logo ignored
    assert shift["margin_v"] == (1920 - 1620) + 24

    # Top-only logo causes zero shift
    no_shift = compute_hardsub_safe_margin_v(
        [{"x0": 40, "y0": 50, "x1": 240, "y1": 110}],
        frame_height=1920,
        default_margin_v=140,
    )
    assert no_shift["shifted"] is False and no_shift["margin_v"] == 140


def test_wave2_self_audit_hardening_regressions(tmp_path: Path) -> None:
    # 1. Piecewise FFmpeg x expression clamps before first keyframe when kfs[0][0] > 0
    expr = build_piecewise_ffmpeg_x_expr([(1.0, 100.0), (2.0, 300.0)])
    assert expr.startswith("if(lt(t,1.000),100.0,")

    # 2. Collision MarginV ignores non-colliding background faces
    col = check_face_caption_collision(
        [
            {"id": "bg_low", "x0": 0, "y0": 1700, "x1": 80, "y1": 1850},  # x=[0,80] != caption x
            {"id": "speaker", "x0": 300, "y0": 400, "x1": 780, "y1": 1320},
        ],
        [{"id": "c1", "x0": 200, "y0": 1330, "x1": 880, "y1": 1470}],
        frame_height=1920,
        min_chin_clearance_px=24,
    )
    assert col["ok"] is False
    # 1320 + 24 + 140 = 1484 -> margin_v = 1920 - 1484 = 436 (NOT 40 from bg_low!)
    assert col["recommended_margin_v_px"] == 436

    # 3. 4D zero state tensor has independent (unaliased) nested lists & bool chunk_samples rejected
    class _Fake4dDenoiser:
        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="x", shape=[1, 4]),
                types.SimpleNamespace(name="s4d", shape=[1, 2, 2, 2]),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            st = feed["s4d"]
            st[0][0][0][0] = 99.0
            assert st[0][1][0][0] == 0.0  # proves deep non-aliased tensor
            return [feed["x"], st]

    out_4d = denoise_pcm_samples_onnx(
        [0.1] * 4, sample_rate=16000, session=_Fake4dDenoiser(), chunk_samples=4
    )
    assert len(out_4d) == 4
    with pytest.raises(ValueError, match="chunk_samples"):
        denoise_pcm_samples_onnx(
            [0.1] * 4, sample_rate=16000, session=_Fake4dDenoiser(), chunk_samples=True
        )
    with pytest.raises(ValueError, match="cpu_threads"):
        build_sherpa_denoise_session_options(None, cpu_threads=True)

    # 4. model_path outside allowed_roots is rejected by denoise_wav_file
    in_wav = _write_pcm16_wav(tmp_path / "in.wav", [0.1] * 64, sample_rate=16000)
    with pytest.raises(ValueError, match="allowed_roots"):
        denoise_wav_file(
            in_wav,
            tmp_path / "out.wav",
            model_path=tmp_path.parent / "outside.onnx",
            allowed_roots=[tmp_path],
        )

    # 5. YuNet input_size & GigaAMVAD strict bool/range guards
    with pytest.raises(ValueError, match="input_size"):
        YuNetFaceDetector(input_size=(0, 320))
    with pytest.raises(ValueError, match="neg_threshold"):
        GigaAmVadSegmenter().detect_speech_segments([0.0] * 160, neg_threshold=True)  # type: ignore[arg-type]


def test_coderabbit_pr56_major_and_minor_regressions(tmp_path: Path) -> None:
    # Major #1: 150-keyframe balanced tree expression has O(log2 N) depth (< 12 << 100)
    kfs_150 = [(float(i), 100.0 + 200.0 * (i % 2)) for i in range(150)]
    expr_150 = build_piecewise_ffmpeg_x_expr(kfs_150)
    depth = 0
    max_depth = 0
    for ch in expr_150:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth -= 1
    assert depth == 0
    assert max_depth <= 12  # 150 keyframes -> ~8 if-levels (well below FFmpeg eval.c 100 limit)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        src_150 = tmp_path / "src_150.mp4"
        out_150 = tmp_path / "out_150.mp4"
        subprocess.run(  # noqa: S603 - fixed local fixture
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=0.4",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(src_150),
            ],
            check=True,
            timeout=20,
        )
        args_150 = build_reframe_ffmpeg_args(
            src_150,
            out_150,
            kfs_150,
            src_width=640,
            src_height=360,
            out_width=180,
            out_height=320,
            preset="ultrafast",
            ffmpeg_bin=ffmpeg_bin,
        )
        subprocess.run(args_150, check=True, timeout=20)  # noqa: S603 - verified argv
        assert out_150.is_file() and out_150.stat().st_size > 500

    # Major #2: Native 12-head YuNet (face_detection_yunet_2023mar.onnx) decoding
    yunet_model = tmp_path / "face_detection_yunet_2023mar.onnx"
    yunet_model.write_bytes(b"fake-yunet-12head")

    class _FakeNative12HeadYuNet:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input")]

        def get_outputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name=n)
                for n in (
                    "cls_8", "cls_16", "cls_32",
                    "obj_8", "obj_16", "obj_32",
                    "bbox_8", "bbox_16", "bbox_32",
                    "kps_8", "kps_16", "kps_32",
                )
            ]

        def run(self, _out: Any, _feeds: dict[str, Any]) -> list[Any]:
            # Input 320x320 -> grids: 40x40 (1600), 20x20 (400), 10x10 (100)
            cls_8 = [[[0.0]] * 1600]
            obj_8 = [[[0.0]] * 1600]
            bbox_8 = [[[0.0, 0.0, 0.0, 0.0]] * 1600]
            kps_8 = [[[0.0] * 10] * 1600]

            cls_16_cells = [[0.0] for _ in range(400)]
            obj_16_cells = [[0.0] for _ in range(400)]
            bbox_16_cells = [[0.0, 0.0, 0.0, 0.0] for _ in range(400)]
            kps_16_cells = [[0.0] * 10 for _ in range(400)]
            # Place a high-confidence face at stride-16 cell (row=5, col=10 -> idx=110)
            # cx=(10+0.5)*16=168, cy=(5+0.5)*16=88, bw=exp(log(4))*16=64, bh=exp(log(5))*16=80
            cell_idx = 5 * 20 + 10
            cls_16_cells[cell_idx] = [0.81]
            obj_16_cells[cell_idx] = [1.0]
            bbox_16_cells[cell_idx] = [0.5, 0.5, math.log(4.0), math.log(5.0)]
            kps_16_cells[cell_idx] = [-0.5, -0.5, 1.5, -0.5, 0.5, 0.5, -0.25, 1.5, 1.25, 1.5]

            cls_32 = [[[0.0]] * 100]
            obj_32 = [[[0.0]] * 100]
            bbox_32 = [[[0.0, 0.0, 0.0, 0.0]] * 100]
            kps_32 = [[[0.0] * 10] * 100]
            return [
                cls_8, [cls_16_cells], cls_32,
                obj_8, [obj_16_cells], obj_32,
                bbox_8, [bbox_16_cells], bbox_32,
                kps_8, [kps_16_cells], kps_32,
            ]

    yunet_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _FakeNative12HeadYuNet(),
    )
    native_det = YuNetFaceDetector(
        yunet_model, input_size=(320, 320), score_threshold=0.6, ort_module=yunet_ort
    )
    assert native_det.load() is True
    native_faces = native_det.detect_faces([[[0.0]]], frame_width=640, frame_height=640)
    assert len(native_faces) == 1
    face = native_faces[0]
    assert face["score"] == 0.9  # sqrt(0.81 * 1.0)
    # 2x scaling from 320->640: rx=136->272, ry=48->96, x1=200->400, y1=128->256
    assert (face["x0"], face["y0"], face["x1"], face["y1"]) == (272.0, 96.0, 400.0, 256.0)
    assert len(face["landmarks"]) == 5 and "nose" in face["landmarks"]

    # Reframe minors: _coerce_rect_xyxy null/invalid safety & infeasible bottom placement -> None
    infeasible = check_face_caption_collision(
        [
            {"x0": None, "y0": 0, "x1": 100, "y1": 100},
            {"x": "bad", "y": 0, "width": 100, "height": 100},
            {"x": True, "y": 0, "w": 100, "h": 100},
            {"id": "low_chin", "x0": 200, "y0": 900, "x1": 800, "y1": 1800},
        ],
        [{"id": "c1", "x0": 100, "y0": 1750, "x1": 900, "y1": 1890}],
        frame_height=1920,
        min_chin_clearance_px=24,
    )
    assert infeasible["ok"] is False
    assert infeasible["recommended_margin_v_px"] is None  # 1800 + 24 + 140 = 1964 > 1880

    # Major #3 & Persian NLP minors: 3-input Ezafe without tokenizer falls back to rules;
    # reordered input names bind by name; unscored word returns None -> rules; homograph checks.
    ezafe_3in_file = tmp_path / "ezafe_3in.onnx"
    ezafe_3in_file.write_bytes(b"fake-ezafe-3in")
    ezafe_3in_calls: list[dict[str, Any]] = []

    class _Reordered3InEzafe:
        def get_inputs(self) -> list[Any]:
            # Deliberately put attention_mask at index 0 to test named-before-positional binding!
            return [
                types.SimpleNamespace(name="attention_mask"),
                types.SimpleNamespace(name="token_type_ids"),
                types.SimpleNamespace(name="input_ids"),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            ezafe_3in_calls.append(feed)
            return [[[[0.0, 0.0], [0.0, 4.0], [3.0, -2.0]]]]

    ezafe_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        InferenceSession=lambda *a, **kw: _Reordered3InEzafe(),
    )
    no_tok_adapter = PersianG2pTinyAdapter(
        ezafe_onnx_path=ezafe_3in_file,
        use_onnx=True,
        ort_module=ezafe_ort,
    )
    assert no_tok_adapter._predict_ezafe_onnx_scores(["کتاب", "جدید"]) is None
    assert ezafe_3in_calls == []  # Never called session with hashed IDs!
    rule_cands = no_tok_adapter.predict_ezafe_candidates("کتاب جدید")
    assert rule_cands and rule_cands[0]["backend"] == "pure_python"

    # With tokenizer omitting word 1 (truncation), word 0 uses ONNX and word 1 falls back to rules
    class _TruncatingTok:
        def encode(self, _tokens: list[str], *, is_pretokenized: bool = False) -> Any:
            return types.SimpleNamespace(
                ids=[2, 101, 3],
                attention_mask=[1, 1, 1],
                type_ids=[0, 0, 0],
                word_ids=[None, 0, None],  # word 1 unscored!
            )

    trunc_adapter = PersianG2pTinyAdapter(
        ezafe_onnx_path=ezafe_3in_file,
        ezafe_tokenizer=_TruncatingTok(),
        use_onnx=True,
        ort_module=ezafe_ort,
    )
    trunc_scores = trunc_adapter._predict_ezafe_onnx_scores(["سیاره", "کتاب", "جدید"])
    assert trunc_scores is not None
    assert trunc_scores[0] is not None and trunc_scores[0] > 0.95
    assert trunc_scores[1] is None  # Distinguishable from 0.0!
    assert len(ezafe_3in_calls) == 1
    # Verify attention_mask at idx 0 received mask [1, 1, 1], NOT input_ids [2, 101, 3]
    mask_feed = ezafe_3in_calls[0]["attention_mask"]
    mask_row = mask_feed.tolist()[0] if hasattr(mask_feed, "tolist") else mask_feed[0]
    assert mask_row == [1, 1, 1]
    mixed_cands = trunc_adapter.predict_ezafe_candidates("سیاره کتاب جدید")
    by_tok = {c["token"]: c for c in mixed_cands}
    assert by_tok["سیاره"]["backend"] == "onnx_ezafe"
    assert by_tok["کتاب"]["backend"] == "pure_python"

    # Homograph prompt original-index validation + blank target rejection + key normalization
    assert build_homograph_span_prompt(["", "یک", "شیر", "تازه"], 2) == "یک <w>شیر</w> تازه"
    with pytest.raises(ValueError, match="non-blank"):
        build_homograph_span_prompt(["", "یک"], 0)

    # Arabic 'ك'/'ي' context keys merge & match canonical Persian sentence word
    ov_idx, ov_sc = score_homograph_context_overlap(
        ["کتاب", "جديد"],
        [{"كتاب": 2.0, "کتاب": 2.0}, {"درخت": 4.0}],
    )
    assert ov_idx == 0 and ov_sc[0] == 1.0

    # Homograph ONNX rejects mismatched logit count != len(candidates)
    mismatch_sess = types.SimpleNamespace(
        get_inputs=lambda: [
            types.SimpleNamespace(name="attention_mask"),
            types.SimpleNamespace(name="input_ids"),
        ],
        run=lambda _o, _f: [[[1.0, 2.0]]],  # only 2 logits for 3 candidates!
    )
    ok_tok = types.SimpleNamespace(
        encode=lambda _p: types.SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 1])
    )
    assert (
        disambiguate_homograph_onnx(
            ["یک", "شیر"], 1, ["a", "b", "c"], session=mismatch_sess, tokenizer=ok_tok
        )
        is None
    )

    # Piper minors: repeated spaces preserved + blank Ceil output names rejected
    _, rep_ids = _text_to_piper_phoneme_ids(
        "a b",
        {"^": [1], "$": [2], "_": [0], " ": [3], "a": [10], "b": [11]},
        phoneme_type="espeak",
        phonemizer=lambda _t, _v: "a  b",
    )
    # Must contain TWO space IDs (3, 0, 3, 0) between a and b, matching pre-Wave-2!
    assert rep_ids == [1, 10, 0, 3, 0, 3, 0, 11, 0, 2]
    assert (
        plan_piper_alignment_graph_patch([{"op_type": "Ceil", "outputs": [None]}])["patchable"]
        is False
    )
    assert (
        plan_piper_alignment_graph_patch([{"op_type": "Ceil", "outputs": ["   "]}])["patchable"]
        is False
    )

    # Major #6 & #7 & VAD minors: upstream 2-input GigaAMVAD (features, lengths) -> logits+sigmoid,
    # RMS sample-hop boundary preservation, floor limit_frames, and budget-capped padding.
    giga_2in_path = tmp_path / "gigaam_v2_vad.onnx"
    giga_2in_path.write_bytes(b"fake-gigaam-2in")
    giga_captured: list[dict[str, Any]] = []

    class _FakeUpstreamGigaAMVAD:
        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="features", shape=[1, 64, "T"]),
                types.SimpleNamespace(name="lengths", shape=[1]),
            ]

        def get_outputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="logits")]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            giga_captured.append(feed)
            # 25 subsampled frames (~40ms each across 1.0s): raw logits (neg -> <0.5, pos -> >0.5)
            logits = [-4.0] * 25
            for i in range(5, 18):
                logits[i] = 4.0
            return [[logits]]

    giga_2in = GigaAmVadSegmenter(
        giga_2in_path,
        ort_module=types.SimpleNamespace(
            SessionOptions=lambda: types.SimpleNamespace(),
            InferenceSession=lambda *a, **kw: _FakeUpstreamGigaAMVAD(),
        ),
    )
    segs_2in = giga_2in.detect_speech_segments([0.2] * 16000, sample_rate=16000, speech_pad_ms=0)
    assert len(giga_captured) == 1
    assert "features" in giga_captured[0] and "lengths" in giga_captured[0]
    feat_val = giga_captured[0]["features"]
    feat_shape = getattr(feat_val, "shape", (len(feat_val), len(feat_val[0]), len(feat_val[0][0])))
    assert feat_shape[0] == 1 and feat_shape[1] == 64 and feat_shape[2] >= 90
    assert len(segs_2in) == 1
    assert segs_2in[0]["start_ms"] == 200 and segs_2in[0]["end_ms"] == 720

    # Unsupported 3-input ONNX signature rejected immediately at init
    with pytest.raises(ValueError, match="Unsupported GigaAMVAD"):
        GigaAmVadSegmenter(
            giga_2in_path,
            ort_module=types.SimpleNamespace(
                SessionOptions=lambda: types.SimpleNamespace(),
                InferenceSession=lambda *a, **kw: types.SimpleNamespace(
                    get_inputs=lambda: [
                        types.SimpleNamespace(name="a"),
                        types.SimpleNamespace(name="b"),
                        types.SimpleNamespace(name="c"),
                    ],
                    run=lambda _o, _f: [],
                ),
            ),
        )

    # Major #7: 1600 active samples + 1 silent sample @ 16kHz preserves full 100ms span (>=90ms)
    rms_vad = GigaAmVadSegmenter()
    active_plus_one = [0.25] * 1600 + [0.0]
    rms_segs = rms_vad.detect_speech_segments(
        active_plus_one, sample_rate=16000, frame_ms=20, speech_pad_ms=0, min_speech_ms=90
    )
    assert rms_segs == [{"start_ms": 0, "end_ms": 100}]

    # Minors: floor limit_frames & budget-capped speech_pad_ms (never exceeds max_speech_duration_s)
    assert split_speech_min_prob_cuts([0.9, 0.9, 0.9], frame_ms=20, limit_s=0.039) == [
        (0, 20),
        (20, 40),
        (40, 60),
    ]
    with pytest.raises(ValueError, match="shorter than a single frame"):
        split_speech_min_prob_cuts([0.9], frame_ms=20, limit_s=0.01)

    long_active = [0.0] * 1600 + [0.25] * (16000 * 25) + [0.0] * 1600
    capped_segs = rms_vad.detect_speech_segments(
        long_active,
        sample_rate=16000,
        frame_ms=20,
        speech_pad_ms=200,
        max_speech_duration_s=20.0,
    )
    assert len(capped_segs) >= 2
    assert all((s["end_ms"] - s["start_ms"]) <= 20000 for s in capped_segs)

    # Major #8, #9, #10, #11: Sherpa GTCRN spectral [1, 257, 1, 2] STFT/iSTFT, sample-rate check,
    # multi-block WAV streaming (>4096 frames), and symlink-safe exclusive temp file creation.
    class _FakeSpectralGtcrn:
        def __init__(self) -> None:
            self.calls = 0

        def get_inputs(self) -> list[Any]:
            return [
                types.SimpleNamespace(name="mix", shape=[1, 257, 1, 2]),
                types.SimpleNamespace(name="conv_cache", shape=[2, 1, 16, 16, 33]),
            ]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            self.calls += 1
            mix = feed["mix"]
            shape = getattr(mix, "shape", None)
            if shape is not None:
                assert tuple(shape) == (1, 257, 1, 2)
            # Identity spectral pass-through proves exact COLA STFT -> iSTFT reconstruction!
            return [mix, feed["conv_cache"]]

    spec_sess = _FakeSpectralGtcrn()
    # Major #8: Reject mismatched sample_rate (44100 Hz into 16000 Hz gtcrn_simple)
    with pytest.raises(ValueError, match="requires sample_rate=16000"):
        denoise_pcm_samples_onnx([0.1] * 256, sample_rate=44100, session=spec_sess)
    bad_sr_wav = _write_pcm16_wav(tmp_path / "sr44100.wav", [0.1] * 256, sample_rate=44100)
    with pytest.raises(ValueError, match="requires sample_rate=16000"):
        denoise_wav_file(bad_sr_wav, tmp_path / "sr44100_out.wav", session=spec_sess)

    # Major #9: Exact spectral reconstruction & bad graph shape rejection
    sine_16k = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(1000)]
    recon = denoise_pcm_samples_onnx(sine_16k, sample_rate=16000, session=spec_sess)
    assert len(recon) == len(sine_16k)
    max_err = max(abs(a - b) for a, b in zip(sine_16k, recon, strict=True))
    assert max_err < 1e-4

    # Pure-Python zero-numpy radix-2 FFT/iFFT (power-of-two) and exact DFT (non-power-of-two)
    for n_sig in (16, 12):
        sig = [math.sin(2.0 * math.pi * 3 * k / float(n_sig)) + 0.25 for k in range(n_sig)]
        bins_py = _rfft_real_imag(sig, None)
        rec_py = _irfft_real_imag(bins_py, n_sig, None)
        assert max(abs(a - b) for a, b in zip(sig, rec_py, strict=True)) < 1e-10

    bad_shape_sess = types.SimpleNamespace(
        get_inputs=lambda: [types.SimpleNamespace(name="mix", shape=[1, 129, 1, 2])],
        run=lambda _o, _f: [],
    )
    with pytest.raises(ValueError, match="expects 257 STFT bins"):
        denoise_pcm_samples_onnx([0.1] * 256, sample_rate=16000, session=bad_shape_sess)
    with pytest.raises(ValueError, match="Unsupported ONNX denoiser input shape"):
        denoise_pcm_samples_onnx(
            [0.1] * 256,
            sample_rate=16000,
            session=types.SimpleNamespace(
                get_inputs=lambda: [types.SimpleNamespace(name="mix", shape=[1, 1, 256])],
                run=lambda _o, _f: [],
            ),
        )

    # Major #10 & #11: Multi-block streaming (>4096 frames) + pre-existing .tmp symlink attack guard
    stream_dir = tmp_path / "stream_sandbox"
    stream_dir.mkdir()
    outside_victim = tmp_path / "victim_outside.txt"
    outside_victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    long_sine = [0.4 * math.sin(2.0 * math.pi * 300.0 * i / 16000.0) for i in range(9000)]
    long_in = _write_pcm16_wav(stream_dir / "long.wav", long_sine, sample_rate=16000)
    long_out = stream_dir / "clean.wav"
    poisoned_tmp = stream_dir / "clean.wav.tmp"
    poisoned_tmp.symlink_to(outside_victim)

    stream_res = denoise_wav_file(
        long_in,
        long_out,
        preset="gtcrn_simple",
        allowed_roots=[stream_dir],
        session=_FakeSpectralGtcrn(),
    )
    assert stream_res["samples_processed"] == 9000
    assert outside_victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert long_out.is_file() and not long_out.is_symlink()

    # Aligner minor: millisecond resolution without silently raising 0.5s to 1.0s
    sub_sec_chunks = plan_vad_quiet_chunks(
        [(0, 1200)], total_duration_ms=1200, max_chunk_s=0.5, merge_gap_ms=100
    )
    assert sub_sec_chunks == [
        {"start_ms": 0, "end_ms": 500},
        {"start_ms": 500, "end_ms": 1000},
        {"start_ms": 1000, "end_ms": 1200},
    ]
    with pytest.raises(ValueError, match="0.001 seconds"):
        plan_vad_quiet_chunks([(0, 100)], total_duration_ms=100, max_chunk_s=0.0001)

    # ASS captions minors: RapidOCR per-call use_det=True/use_cls=False/use_rec=False contract
    # + renderer-aligned ceiling & clearance_satisfied / clamped diagnostics.
    ocr_calls: list[tuple[Any, dict[str, Any]]] = []

    class _FakeRapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs == {}  # Must NOT pass legacy constructor flags

        def __call__(self, img: Any, **kwargs: Any) -> tuple[Any, Any]:
            ocr_calls.append((img, kwargs))
            return (
                [[[[100, 1600], [900, 1600], [900, 1720], [100, 1720]], "", 0.88]],
                None,
            )

    ocr_boxes = detect_hardsub_boxes_onnx(
        b"fake_rgb", ocr_module=types.SimpleNamespace(RapidOCR=_FakeRapidOCR)
    )
    assert len(ocr_boxes) == 1
    assert ocr_calls == [(b"fake_rgb", {"use_det": True, "use_cls": False, "use_rec": False})]

    # High hardsub box exceeding _graph_geometry's frame_height // 2 (960px) ceiling reports clamped
    clamped_shift = compute_hardsub_safe_margin_v(
        [{"x0": 100, "y0": 900, "x1": 900, "y1": 1100}],
        frame_height=1920,
        default_margin_v=140,
        clearance_px=24,
        lower_band_ratio=0.5,
    )
    assert clamped_shift["margin_v"] == 960
    assert clamped_shift["clamped"] is True
    assert clamped_shift["clearance_satisfied"] is False
    assert clamped_shift["required_margin_v"] == 1044


