"""plate_bridge & plate_mux hardening: CAS isolation, QA gates, disclosure, and stdlib probe."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.core.security import SecurityViolationError
from persiancraft.pipeline.media_qa import run_silent_plate_qa
from persiancraft.providers.render.plate_mux import normalize_video_plate
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    materialize_shot_manifest_plates,
)

from ._helpers import FFMPEG, FFPROBE, REPO_ROOT, gen_moving_mp4, isolated_settings


@pytest.mark.asyncio
async def test_goal3_coderabbit_hardening_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify conditioning CAS isolation, pre-dispatch zero-credit reject, missing-URL fail-closed,
    local_render_required, QA PASS-only, short-plate reject, and stdlib Blender importability."""
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-cr3-" + "00000000")
    cfg = isolated_settings(tmp_path / "cr3")
    container = build_container(cfg)
    try:
        # 1. Pre-dispatch rejection (local V2V source) MUST NOT reserve credits or UNKNOWN
        local_v2v = tmp_path / "local.mp4"
        local_v2v.write_bytes(b"dummy-local-video")
        with pytest.raises(SecurityViolationError, match="external HTTPS"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "predisp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_bad_v2v",
                            "duration_s": 2.0,
                            "mode": "v2v",
                            "provider_id": "jenca",
                            "prompt": "bad local v2v",
                            "conditioning": [
                                {
                                    "role": "source_video",
                                    "ref": str(local_v2v),
                                    "mime_type": "video/mp4",
                                }
                            ],
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-predisp",
                    output_dir=tmp_path / "out_predisp",
                    run_qa=False,
                ),
            )
        with container.db.read_connection() as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM credit_ledger WHERE project_id = ?",
                    ("proj-predisp",),
                ).fetchone()[0]
                == 0
            )

        # 2. Provider succeeded with NO download_url -> MUST mark UNKNOWN_OUTCOME (not RELEASED)
        c_nourl = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(202, json={"job_id": "jc-nourl"})
                if r.method == "POST"
                else httpx.Response(200, json={"status": "completed"})
            )
        )
        jenca = container.registry.get("jenca")
        jenca.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]
        jenca.set_http_client(c_nourl, allow_in_test=True)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="succeeded without download_url"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "nourl_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_nourl",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "missing url",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-nourl",
                    output_dir=tmp_path / "out_nourl",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
            )
        with container.db.read_connection() as conn:
            st = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-nourl",),
            ).fetchone()["status"]
        assert st == "UNKNOWN_OUTCOME"
        await c_nourl.aclose()

        # 3. blender_local without source_video returns local_render_required & ignores stale files
        stale_dir = tmp_path / "stale_out"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "s_loc.mp4").write_bytes(b"stale")
        (stale_dir / "s_loc.qa.json").write_text("{}", encoding="utf-8")
        loc_res = await materialize_shot_manifest_plates(
            {
                "subject_id": "loc_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_loc",
                        "duration_s": 2.0,
                        "provider_id": "blender_local",
                        "prompt": "unrendered local",
                    }
                ],
            },
            container,
            PlateBridgeOptions(project_id="proj-loc", output_dir=stale_dir, run_qa=False),
        )
        loc_shot = loc_res["shots"][0]
        assert loc_shot["status"] == "local_render_required"
        assert loc_shot["plate_mp4"] is None
        assert loc_shot["qa_receipt"] is None

        # 4. Two otherwise identical I2V shots with DIFFERENT first frames NEVER share a CAS key
        if FFMPEG and FFPROBE:
            moving_src = gen_moving_mp4(tmp_path / "cond_src.mp4", duration_s=2.0)
            moving_bytes = moving_src.read_bytes()
            f1 = tmp_path / "frame1.png"
            f2 = tmp_path / "frame2.png"
            f1.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 32)
            f2.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 32)
            submit_calls = [0]

            def _cond_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/media/upload":
                    return httpx.Response(
                        200, json={"url": f"https://cdn.jenca.ai/u/{submit_calls[0]}.png"}
                    )
                if request.url.path == "/v1/jobs" and request.method == "POST":
                    submit_calls[0] += 1
                    return httpx.Response(202, json={"job_id": f"jc-cond-{submit_calls[0]}"})
                return httpx.Response(
                    200,
                    json={
                        "status": "succeeded",
                        "video_url": "https://cdn.jenca.ai/out.mp4",
                    },
                )

            c_cond = httpx.AsyncClient(transport=httpx.MockTransport(_cond_handler))
            jenca.set_http_client(c_cond, allow_in_test=True)  # type: ignore[attr-defined]
            res_cond = await materialize_shot_manifest_plates(
                {
                    "subject_id": "cond_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_f1",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "jenca",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f1), "mime_type": "image/png"}
                            ],
                        },
                        {
                            "id": "s_f2",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "jenca",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f2), "mime_type": "image/png"}
                            ],
                        },
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-cond",
                    output_dir=tmp_path / "out_cond",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert submit_calls[0] == 2
            assert res_cond["shots"][0]["cas_key"] != res_cond["shots"][1]["cas_key"]
            await c_cond.aclose()

            # 5. Short source (1s = 30 frames) rejected when 2s (60 frames) requested
            short_src = gen_moving_mp4(tmp_path / "short_1s.mp4", duration_s=1.0)
            with pytest.raises(ValueError, match="shorter than requested"):
                normalize_video_plate(
                    short_src,
                    tmp_path / "short_out.mp4",
                    fps=30,
                    width=360,
                    height=640,
                    n_frames=60,
                    profile="4gb_safe",
                )
            assert not (tmp_path / "short_out.mp4").exists()

            # 6. run_qa=True MUST reject UNVERIFIED AND preserve previously passing plate on disk
            unver_dir = tmp_path / "out_unver"
            unver_dir.mkdir(parents=True, exist_ok=True)
            prev_plate = unver_dir / "s_unver.mp4"
            prev_plate.write_bytes(b"previously-passing-plate-bytes")
            real_which = shutil.which
            monkeypatch.setattr(
                shutil,
                "which",
                lambda name, *a, **kw: None if name == "ffprobe" else real_which(name, *a, **kw),
            )
            try:
                with pytest.raises(RuntimeError, match="verdict=UNVERIFIED"):
                    await materialize_shot_manifest_plates(
                        {
                            "subject_id": "unver_sub",
                            "fps": 30,
                            "resolution": [360, 640],
                            "shots": [
                                {
                                    "id": "s_unver",
                                    "duration_s": 2.0,
                                    "provider_id": "blender_local",
                                    "source_video": str(moving_src),
                                    "prompt": "unverified qa",
                                }
                            ],
                        },
                        container,
                        PlateBridgeOptions(
                            project_id="proj-unver",
                            output_dir=unver_dir,
                            run_qa=True,
                        ),
                    )
                assert prev_plate.read_bytes() == b"previously-passing-plate-bytes"
            finally:
                monkeypatch.setattr(shutil, "which", real_which)

            # 6d. Paid clip preserves existing C2PA/EU disclosure flags & recovers after CAS error
            container.db.upsert_disclosure_record(
                "proj-recov",
                youtube_contains_synthetic_media=False,
                c2pa_applied=True,
                eu_ai_act_art50=True,
            )
            recov_submits = [0]

            def _recov_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/jobs" and request.method == "POST":
                    recov_submits[0] += 1
                    return httpx.Response(202, json={"job_id": "jc-recov-1"})
                return httpx.Response(
                    200,
                    json={"status": "succeeded", "video_url": "https://cdn.jenca.ai/recov.mp4"},
                )

            c_recov = httpx.AsyncClient(transport=httpx.MockTransport(_recov_handler))
            jenca.set_http_client(c_recov, allow_in_test=True)  # type: ignore[attr-defined]
            real_put = container.video_cas.put_file
            fail_once = [True]

            def _flaky_put(*args: Any, **kwargs: Any) -> Path:
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("simulated CAS storage outage")
                return real_put(*args, **kwargs)

            monkeypatch.setattr(container.video_cas, "put_file", _flaky_put)
            recov_manifest = {
                "subject_id": "recov_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_recov",
                        "duration_s": 2.0,
                        "provider_id": "jenca",
                        "prompt": "recoverable cas outage test",
                    }
                ],
            }
            recov_opts = PlateBridgeOptions(
                project_id="proj-recov",
                output_dir=tmp_path / "out_recov",
                run_qa=False,
                poll_base_s=0.005,
            )
            with pytest.raises(OSError, match="simulated CAS storage outage"):
                await materialize_shot_manifest_plates(
                    recov_manifest,
                    container,
                    recov_opts,
                    resolver=lambda _h: ["93.184.216.34"],
                    cdn_transport=httpx.MockTransport(
                        lambda _r: httpx.Response(200, content=moving_bytes)
                    ),
                )
            # Second run recovers durable staged download at 0 extra provider submits!
            res_recov = await materialize_shot_manifest_plates(
                recov_manifest,
                container,
                recov_opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert recov_submits[0] == 1
            assert res_recov["shots"][0]["cas_hit"] is True
            disc_recov = container.db.get_disclosure_record("proj-recov")
            assert disc_recov is not None
            assert disc_recov["youtube_contains_synthetic_media"] == 1
            assert disc_recov["c2pa_applied"] == 1
            assert disc_recov["eu_ai_act_art50"] == 1
            await c_recov.aclose()

            # 6b. Stale qa_receipt on disk is NOT returned when a subsequent run uses run_qa=False
            stale_qa_dir = tmp_path / "out_stale_qa"
            stale_qa_dir.mkdir(parents=True, exist_ok=True)
            (stale_qa_dir / "s_noqa.qa.json").write_text('{"verdict":"PASS"}', encoding="utf-8")
            noqa_res = await materialize_shot_manifest_plates(
                {
                    "subject_id": "noqa_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_noqa",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(moving_src),
                            "prompt": "noqa run",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-noqa",
                    output_dir=stale_qa_dir,
                    run_qa=False,
                ),
            )
            assert noqa_res["shots"][0]["qa_receipt"] is None

            # 6c. Terminal failure WITH positive reported cost marks UNKNOWN_OUTCOME (not RELEASED)
            c_billed_fail = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(202, json={"job_id": "jc-bf-1"})
                    if r.method == "POST"
                    else httpx.Response(
                        200, json={"status": "failed", "actual_cost_usd": "0.15", "error": "oom"}
                    )
                )
            )
            jenca.set_http_client(c_billed_fail, allow_in_test=True)  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "bf_sub",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_bf",
                                "duration_s": 2.0,
                                "provider_id": "jenca",
                                "prompt": "billed failure",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-bf",
                        output_dir=tmp_path / "out_bf",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                )
            with container.db.read_connection() as conn:
                bf_st = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?",
                    ("proj-bf",),
                ).fetchone()["status"]
            assert bf_st == "UNKNOWN_OUTCOME"
            await c_billed_fail.aclose()
    finally:
        await container.aclose()

    # 7. Standalone stdlib-only Python (simulating Blender's bundled Python without httpx/argon2)
    # MUST be able to import scripts/blender_cutaway/render_cutaway_manifest.py cleanly.
    repo_root = REPO_ROOT
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import scripts.blender_cutaway.render_cutaway_manifest as m; "
        "assert callable(m.validate_shot_manifest) and callable(m.mux_frames_to_mp4); "
        "print('BLENDER_STDLIB_IMPORT_OK')"
    )
    proc = subprocess.run(  # noqa: S603 - fixed local python probe
        [sys.executable, "-S", "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BLENDER_STDLIB_IMPORT_OK" in proc.stdout

    # 8. Real probe_media() + run_silent_plate_qa() catch audio stream lacking codec_name
    from persiancraft.pipeline import media_qa as mqa

    ffprobe_json_unknown_audio = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 360,
                    "height": 640,
                    "avg_frame_rate": "30/1",
                    "duration": "2.0",
                },
                {
                    "codec_type": "audio",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ],
            "format": {"duration": "2.0"},
        }
    )
    monkeypatch.setattr(
        mqa,
        "_run",
        lambda _cmd, **_kw: subprocess.CompletedProcess(
            args=[], returncode=0, stdout=ffprobe_json_unknown_audio, stderr=""
        ),
    )
    monkeypatch.setattr(
        mqa,
        "measure_video",
        lambda _p, _b, _d, **_kw: {
            "black_longest_s": 0.0,
            "black_ratio": 0.0,
            "freeze_longest_s": 0.0,
        },
    )
    fake_plate = tmp_path / "unknown_acodec.mp4"
    fake_plate.write_bytes(b"0" * 64)
    probed = mqa.probe_media(fake_plate, "/bin/true")
    assert probed["has_audio"] is True and probed["acodec"] is None
    qa_unknown_audio = run_silent_plate_qa(
        fake_plate,
        width=360,
        height=640,
        fps=30.0,
        duration_s=2.0,
        ffmpeg_bin="/bin/true",
        ffprobe_bin="/bin/true",
    )
    assert qa_unknown_audio["verdict"] == "FAIL"
    assert "audio_stream_forbidden" in qa_unknown_audio["failed_ids"]
