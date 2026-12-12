"""Tests for PersianCraft v2.0 Wave 2C: Optional 10-Tool MCP Server & Zero-Trust HTTP Guards."""

from __future__ import annotations

import inspect
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import AudioBlockSpec, PluginKind
from persiancraft.core.security import (
    clear_runtime_secrets,
    hash_password,
    register_runtime_secret,
)
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import (
    TOOL_NAMES,
    LoopbackAuthOriginASGIMiddleware,
    PersianCraftMcpToolset,
    build_guarded_http_app,
    create_fastmcp_server,
    is_loopback_host,
    main,
    verify_mcp_http_request,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_TEST_TOKEN = "pc_mcp_test_bearer_token_0123456789abcdef"


def _make_settings(
    tmp_path: Path,
    *,
    split_render_worker: bool = False,
) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        split_render_worker=split_render_worker,
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _fake_synth(calls: list[int]) -> Any:
    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        calls.append(block.block_index)
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    return _synth


def _persian_finance_video_md(project_id: str = "proj_mcp_finance_01") -> str:
    return (
        "---\n"
        f"id: {project_id}\n"
        "title: گزارش کوتاه شاخص تورم ۱۴۰۵\n"
        "lang: fa\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- scene_type: data_kpi_chart\n"
        "- duration_ms: 2600\n"
        '- scene_props: {"kpi_label": "رشد", "kpi_value": "+۴۲٪"}\n'
        "- display: چرا شاخص امسال ۴۲ درصد جهش کرد؟\n"
        "- tts: چرا شاخص امسال چهل و دو درصد جهش کرد؟\n\n"
        "## Beat b2\n"
        "- scene_type: split_compare\n"
        "- duration_ms: 3000\n"
        '- scene_props: {"left": "۱۴۰۴", "right": "۱۴۰۵"}\n'
        "- display: مقایسه دقیق دو فصل نشان می‌دهد سرعت تغییر بالاست.\n"
        "- tts: مقایسه دقیق دو فصل نشان می‌دهد سرعت تغییر بالاست.\n"
    )


def _ledger_total_spent_or_reserved(container: StudioContainer) -> int:
    return container.ledger.daily_spent_or_reserved()


async def _run_asgi_http(
    app: Any,
    *,
    headers: list[tuple[bytes, bytes]],
    path: str = "/mcp",
    method: str = "POST",
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 51234),
        "server": ("127.0.0.1", 8765),
    }
    sent: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def _send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, _receive, _send)
    start_msg = next(m for m in sent if m["type"] == "http.response.start")
    resp_headers = {
        k.decode("latin-1").lower(): v.decode("latin-1") for k, v in start_msg.get("headers", [])
    }
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return int(start_msg["status"]), resp_headers, body


# ---------------------------------------------------------------------------
# 1. Packaging & 10-Tool Surface Contract
# ---------------------------------------------------------------------------


def test_pyproject_keeps_fastmcp_strictly_optional_and_registers_script() -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject_data["project"]

    core_deps: list[str] = list(project["dependencies"])
    assert len(core_deps) == 7
    assert not any("fastmcp" in dep.lower() for dep in core_deps)

    opt_deps = project["optional-dependencies"]
    assert "mcp" in opt_deps
    assert any(dep.startswith("fastmcp>=2.0.0,<3.0.0") for dep in opt_deps["mcp"])

    scripts = project["scripts"]
    assert scripts["persiancraft"] == "persiancraft.cli:main"
    assert scripts["persiancraft-mcp"] == "persiancraft.mcp_server:main"


def test_tool_names_exact_ten_async_methods(tmp_path: Path) -> None:
    assert len(TOOL_NAMES) == 10
    assert TOOL_NAMES == (
        "project_create_or_update",
        "project_lint",
        "estimate_credits",
        "preview_frame",
        "preview_contact_sheet",
        "approve_and_render",
        "render_multi_aspect",
        "export_nle_and_platforms",
        "catalog_list",
        "studio_health",
    )
    container = build_container(_make_settings(tmp_path))
    try:
        toolset = PersianCraftMcpToolset(container)
        for name in TOOL_NAMES:
            fn = getattr(toolset, name, None)
            assert callable(fn), f"Missing tool method: {name}"
            assert inspect.iscoroutinefunction(fn), f"Tool method must be async: {name}"
    finally:
        container.db.close_all()


# ---------------------------------------------------------------------------
# 2. Full 10-Tool Agentic Workflow (Zero-Network, Deterministic Fake Synth)
# ---------------------------------------------------------------------------


async def test_full_agentic_workflow_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path / "mono", split_render_worker=False))
    synth_calls: list[int] = []
    toolset = PersianCraftMcpToolset(container, synthesizer=_fake_synth(synth_calls))

    # Mock preview frame renderer on active render plugin so test runs fast without Chrome
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _mock_preview(
        _bundle: dict[str, Any],
        output_path: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\xff\xd8\xff\xe0mock-jpg")
        return {
            "output_path": str(output_path),
            "images": [str(output_path)],
            "bytes": output_path.stat().st_size,
            "preview_frames": list(kwargs.get("preview_frames") or []),
            "contact_sheet": kwargs.get("contact_sheet"),
            "elapsed_ms": 9,
        }

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _mock_preview)

    try:
        # Step 1: project_create_or_update(video_md=..., capsule_id="finance_data")
        bad_xor = await toolset.project_create_or_update()
        assert bad_xor["ok"] is False
        assert bad_xor["error"]["code"] == "invalid_input"

        created = await toolset.project_create_or_update(
            video_md=_persian_finance_video_md("proj_mcp_e2e"),
            capsule_id="finance_data",
        )
        assert created["ok"] is True
        assert created["project_id"] == "proj_mcp_e2e"
        assert created["aspect_ratio"] == "16:9"
        assert created["style_pack_id"] == "fintech_terminal"
        assert created["beat_count"] == 2
        assert created["require_hero_approval"] is True
        assert created["hero_approved"] is False
        assert "## Beat b1 [hook]" in created["video_md"]

        # Step 2: project_lint passes
        linted = await toolset.project_lint("proj_mcp_e2e")
        assert linted["ok"] is True
        assert linted["project_id"] == "proj_mcp_e2e"
        assert linted["aspect_ratio"] == "16:9"
        assert linted["qa_report"]["passed"] is True
        assert linted["qa_report"]["error_count"] == 0

        # Step 3: estimate_credits returns credits_estimated > 0, credits_spent == 0
        estimated = await toolset.estimate_credits("proj_mcp_e2e")
        assert estimated["ok"] is True
        assert estimated["dry_run"] is True
        assert estimated["blocks_total"] >= 1
        assert estimated["credits_estimated"] > 0
        assert estimated["credits_spent"] == 0
        assert estimated["qa_passed"] is True
        assert estimated["kill_switch_active"] is False
        assert estimated["ledger_summary"]["daily_used_credits"] == 0

        # Step 4a: preview_contact_sheet (monolithic mocked render) -> 0 credits
        sheet_res = await toolset.preview_contact_sheet("proj_mcp_e2e", cols=3, rows=2)
        assert sheet_res["ok"] is True
        assert sheet_res["mode"] == "rendered"
        assert sheet_res["credits_spent"] == 0
        assert sheet_res["contact_sheet_path"] is not None
        assert Path(sheet_res["contact_sheet_path"]).is_file()

        # Step 5: preview_frame(timestamps_ms="0,1000") -> 0 credits
        frame_res = await toolset.preview_frame("proj_mcp_e2e", timestamps_ms="0,1000")
        assert frame_res["ok"] is True
        assert frame_res["mode"] == "rendered"
        assert frame_res["credits_spent"] == 0
        assert len(frame_res["images"]) == 1

        bad_frame = await toolset.preview_frame("proj_mcp_e2e", timestamps_ms="not_a_number")
        assert bad_frame["ok"] is False

        # Step 6: approve_and_render(approve_hero=False) -> 412 hero_approval_required, 0 cr
        blocked = await toolset.approve_and_render(
            "proj_mcp_e2e",
            approve_hero=False,
            expected_max_credits=500,
        )
        assert blocked["ok"] is False
        assert blocked["error"]["code"] == "hero_approval_required"
        assert blocked["error"]["status_code"] == 412
        assert synth_calls == []
        assert _ledger_total_spent_or_reserved(container) == 0

        # Step 7: approve_and_render(approve_hero=True) -> succeeds, synthesizes once
        rendered = await toolset.approve_and_render(
            "proj_mcp_e2e",
            approve_hero=True,
            contact_sheet_path=sheet_res["contact_sheet_path"],
            note="Hero frames verified cleanly",
            expected_max_credits=500,
        )
        assert rendered["ok"] is True
        assert rendered["project_id"] == "proj_mcp_e2e"
        assert rendered["final_stage"] == "EXPORTED"
        assert rendered["qa_passed"] is True
        assert rendered["blocks_synthesized"] == rendered["blocks_total"]
        assert rendered["credits_spent"] > 0
        first_synth_count = len(synth_calls)
        assert first_synth_count == rendered["blocks_total"]

        # Step 8: render_multi_aspect across all 4 aspects -> 0 EXTRA credits (100% CAS hit!)
        multi = await toolset.render_multi_aspect(
            "proj_mcp_e2e",
            aspect_ratios=["9:16", "16:9", "1:1", "4:5"],
            expected_max_credits=0,
        )
        assert multi["ok"] is True
        assert multi["aspect_ratios"] == ["9:16", "16:9", "1:1", "4:5"]
        assert multi["total_credits_spent"] == 0
        assert multi["total_blocks_synthesized"] == 0
        assert multi["total_blocks_cached"] == 4 * rendered["blocks_total"]
        assert len(synth_calls) == first_synth_count  # ZERO additional TTS calls!
        assert [r["aspect_ratio"] for r in multi["runs"]] == ["9:16", "16:9", "1:1", "4:5"]
        assert [(r["width"], r["height"]) for r in multi["runs"]] == [
            (1080, 1920),
            (1920, 1080),
            (1080, 1080),
            (1080, 1350),
        ]

        bad_multi = await toolset.render_multi_aspect(
            "proj_mcp_e2e",
            aspect_ratios=["21:9"],  # type: ignore[list-item]
        )
        assert bad_multi["ok"] is False
        assert bad_multi["error"]["code"] == "invalid_aspect_ratio"

        # Step 9: export_nle_and_platforms returns valid Shorts/Reels/TikTok manifest + NLE summary
        exported = await toolset.export_nle_and_platforms("proj_mcp_e2e", aspect_ratio="9:16")
        assert exported["ok"] is True
        assert exported["project_id"] == "proj_mcp_e2e"
        assert exported["aspect_ratio"] == "9:16"
        assert exported["export_provider"] == "multi_platform_export"
        manifest = exported["platform_manifest"]
        assert "youtube_shorts" in manifest
        assert "instagram_reels" in manifest
        assert "tiktok" in manifest
        assert manifest["youtube_shorts"]["privacyStatus"] == "private"
        nle = exported["nle_timeline_summary"]
        assert nle["width"] == 1080
        assert nle["height"] == 1920
        assert nle["fps"] == 60
        assert nle["beat_count"] == 2
        assert nle["layer_count"] >= 1

        # Verify spec_json path with project_id override on project_create_or_update
        spec_row = container.db.get_project("proj_mcp_e2e")
        assert spec_row is not None
        cloned = await toolset.project_create_or_update(
            spec_json=spec_row["spec_json"],
            project_id="proj_mcp_json_clone",
        )
        assert cloned["ok"] is True
        assert cloned["project_id"] == "proj_mcp_json_clone"
        assert cloned["beat_count"] == 2

        # Step 10a: catalog_list returns 8 themes, 5 capsules, 6 scenes, 5 tones, and plugins
        catalog = await toolset.catalog_list(kind="all")
        assert catalog["ok"] is True
        assert len(catalog["themes"]) == 8
        assert len(catalog["capsules"]) == 5
        assert len(catalog["scenes"]) == 6
        assert len(catalog["tones"]) == 5
        assert len(catalog["plugins"]) >= 9

        caps_only = await toolset.catalog_list(kind="capsules")
        assert caps_only["ok"] is True
        assert set(caps_only.keys()) == {"ok", "kind", "capsules"}
        assert len(caps_only["capsules"]) == 5

        # Step 10b: studio_health returns ok=True and live telemetry
        health = await toolset.studio_health()
        assert health["ok"] is True
        assert health["runtime_profile"] == "6gb_studio"
        assert health["split_render_worker"] is False
        assert isinstance(health["fastmcp_installed"], bool)
        assert health["kill_switch_active"] is False
        assert health["ledger_summary"]["daily_used_credits"] == rendered["credits_spent"]
        assert "multi_platform_export" in health["plugins_health"]
    finally:
        await container.aclose()

    # Step 4b: Verify split_render_worker=True queues contact sheet cleanly for persiancraft-render
    split_container = build_container(_make_settings(tmp_path / "split", split_render_worker=True))
    try:
        split_toolset = PersianCraftMcpToolset(split_container)
        created_split = await split_toolset.project_create_or_update(
            video_md=_persian_finance_video_md("proj_mcp_split"),
            capsule_id="finance_data",
        )
        assert created_split["ok"] is True

        queued = await split_toolset.preview_contact_sheet(
            "proj_mcp_split",
            cols=3,
            rows=2,
            aspect_ratio="16:9",
        )
        assert queued["ok"] is True
        assert queued["mode"] == "queued"
        assert queued["delegated_to"] == "persiancraft-render"
        assert queued["credits_spent"] == 0
        assert Path(queued["bundle_path"]).is_file()
    finally:
        await split_container.aclose()


# ---------------------------------------------------------------------------
# 3. Kill-Switch & Secret Redaction Tests
# ---------------------------------------------------------------------------


async def test_kill_switch_blocks_approve_and_multi_aspect_with_zero_spend(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    synth_calls: list[int] = []
    toolset = PersianCraftMcpToolset(container, synthesizer=_fake_synth(synth_calls))

    try:
        created = await toolset.project_create_or_update(
            video_md=_persian_finance_video_md("proj_ks_01"),
            capsule_id="finance_data",
        )
        assert created["ok"] is True

        container.ledger.set_kill_switch(True)

        est = await toolset.estimate_credits("proj_ks_01")
        assert est["ok"] is True
        assert est["kill_switch_active"] is True
        assert est["credits_spent"] == 0

        res_approve = await toolset.approve_and_render(
            "proj_ks_01",
            approve_hero=True,
            expected_max_credits=500,
        )
        assert res_approve["ok"] is False
        assert res_approve["error"]["code"] == "kill_switch_active"
        assert res_approve["error"]["status_code"] == 409
        assert res_approve["error"]["details"]["credits_spent"] == 0

        res_multi = await toolset.render_multi_aspect(
            "proj_ks_01",
            aspect_ratios=["9:16", "16:9"],
            expected_max_credits=500,
        )
        assert res_multi["ok"] is False
        assert res_multi["error"]["code"] == "kill_switch_active"
        assert res_multi["error"]["details"]["credits_spent"] == 0

        assert synth_calls == []
        assert _ledger_total_spent_or_reserved(container) == 0
    finally:
        await container.aclose()


async def test_runtime_secrets_are_redacted_in_tool_outputs_and_errors(tmp_path: Path) -> None:
    secret_val = "test_redaction_" + "marker_987654"
    register_runtime_secret(secret_val)
    container = build_container(_make_settings(tmp_path))
    toolset = PersianCraftMcpToolset(container)

    try:
        # 1. Error output when secret appears in invalid project_id
        err_res = await toolset.project_lint(f"missing_{secret_val}")
        assert err_res["ok"] is False
        assert secret_val not in json.dumps(err_res, ensure_ascii=False)
        assert "[REDACTED]" in json.dumps(err_res, ensure_ascii=False)

        # 2. Normal tool output when secret appears in title/note
        md_with_secret = (
            "---\n"
            "id: proj_secret_redact\n"
            f"title: عنوان با کلید {secret_val}\n"
            "lang: fa\n"
            "---\n\n"
            "## Beat b1 [hook]\n"
            f"- display: متن با کلید {secret_val}\n"
            "- tts: متن ساده فارسی\n"
        )
        created = await toolset.project_create_or_update(
            video_md=md_with_secret,
            capsule_id="finance_data",
        )
        assert created["ok"] is True
        dumped_json = json.dumps(created, ensure_ascii=False)
        assert secret_val not in dumped_json
        assert "[REDACTED]" in dumped_json

        health = await toolset.studio_health()
        assert secret_val not in json.dumps(health, ensure_ascii=False)
    finally:
        clear_runtime_secrets()
        await container.aclose()


# ---------------------------------------------------------------------------
# 4. Zero-Trust Loopback, Bearer Token, Host (DNS-Rebinding) & Origin (CSRF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("0.0.0.0", False),
        ("::", False),
        ("[::]", False),
        ("10.0.0.5", False),
        ("192.168.1.10", False),
        ("evil.com", False),
        ("localhost.evil.com", False),
        ("", False),
    ],
)
def test_is_loopback_host_strict_validation(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_verify_mcp_http_request_rules() -> None:
    # Unconfigured / short token
    assert verify_mcp_http_request(
        authorization_header=f"Bearer {VALID_TEST_TOKEN}",
        origin_header=None,
        host_header="127.0.0.1:8765",
        expected_token=None,
    ) == (False, "mcp_auth_token_unconfigured")
    assert verify_mcp_http_request(
        authorization_header="Bearer short",
        origin_header=None,
        host_header="127.0.0.1:8765",
        expected_token="short",
    ) == (False, "mcp_auth_token_unconfigured")

    # Missing or wrong Bearer token
    assert verify_mcp_http_request(
        authorization_header=None,
        origin_header=None,
        host_header="127.0.0.1:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "unauthorized")
    assert verify_mcp_http_request(
        authorization_header="Bearer wrong_token_value_99999",
        origin_header=None,
        host_header="127.0.0.1:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "unauthorized")

    # Non-loopback Host header (DNS rebinding)
    assert verify_mcp_http_request(
        authorization_header=f"Bearer {VALID_TEST_TOKEN}",
        origin_header=None,
        host_header="evil.com:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "forbidden_host")
    assert verify_mcp_http_request(
        authorization_header=f"Bearer {VALID_TEST_TOKEN}",
        origin_header=None,
        host_header="0.0.0.0:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "forbidden_host")

    # Bad Origin header (browser CSRF)
    assert verify_mcp_http_request(
        authorization_header=f"Bearer {VALID_TEST_TOKEN}",
        origin_header="https://evil.com",
        host_header="127.0.0.1:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "forbidden_origin")
    assert verify_mcp_http_request(
        authorization_header=f"Bearer {VALID_TEST_TOKEN}",
        origin_header="null",
        host_header="127.0.0.1:8765",
        expected_token=VALID_TEST_TOKEN,
    ) == (False, "forbidden_origin")

    # Valid IPv4, IPv6, and localhost requests (with and without loopback Origin)
    for valid_host in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765"):
        assert verify_mcp_http_request(
            authorization_header=f"Bearer {VALID_TEST_TOKEN}",
            origin_header=None,
            host_header=valid_host,
            expected_token=VALID_TEST_TOKEN,
        ) == (True, "ok")
        assert verify_mcp_http_request(
            authorization_header=f"Bearer {VALID_TEST_TOKEN}",
            origin_header="http://localhost:3000",
            host_header=valid_host,
            expected_token=VALID_TEST_TOKEN,
        ) == (True, "ok")


async def test_loopback_auth_origin_asgi_middleware_enforcement() -> None:
    downstream_hits = 0

    async def _ok_app(scope: dict[str, Any], _receive: Any, send: Any) -> None:
        nonlocal downstream_hits
        if scope["type"] == "lifespan":
            await send({"type": "lifespan.startup.complete"})
            return
        downstream_hits += 1
        payload = b'{"ok":true}'
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})

    middleware = LoopbackAuthOriginASGIMiddleware(_ok_app, expected_token=VALID_TEST_TOKEN)

    try:
        # 1. Missing token -> 401
        st, hdrs, body = await _run_asgi_http(middleware, headers=[(b"host", b"127.0.0.1:8765")])
        assert st == 401
        assert hdrs.get("www-authenticate") == "Bearer"
        assert json.loads(body) == {"error": "unauthorized"}

        # 2. Wrong token -> 401
        st, _, body = await _run_asgi_http(
            middleware,
            headers=[
                (b"host", b"127.0.0.1:8765"),
                (b"authorization", b"Bearer wrong_secret_value_123456"),
            ],
        )
        assert st == 401
        assert json.loads(body) == {"error": "unauthorized"}

        # 3. Bad Host header (DNS rebinding) -> 403
        st, _, body = await _run_asgi_http(
            middleware,
            headers=[
                (b"host", b"attacker.example:8765"),
                (b"authorization", f"Bearer {VALID_TEST_TOKEN}".encode()),
            ],
        )
        assert st == 403
        assert json.loads(body) == {"error": "forbidden_host"}

        # 4. Bad Origin header (CSRF) -> 403
        st, _, body = await _run_asgi_http(
            middleware,
            headers=[
                (b"host", b"127.0.0.1:8765"),
                (b"origin", b"https://evil.example"),
                (b"authorization", f"Bearer {VALID_TEST_TOKEN}".encode()),
            ],
        )
        assert st == 403
        assert json.loads(body) == {"error": "forbidden_origin"}
        assert downstream_hits == 0

        # 5. Valid loopback Host + Bearer token (+ loopback Origin) -> 200
        st, _, body = await _run_asgi_http(
            middleware,
            headers=[
                (b"host", b"[::1]:8765"),
                (b"origin", b"http://127.0.0.1:5173"),
                (b"authorization", f"Bearer {VALID_TEST_TOKEN}".encode()),
            ],
        )
        assert st == 200
        assert json.loads(body) == {"ok": True}
        assert downstream_hits == 1

        # 6. Lifespan scope passes through untouched
        lifespan_events: list[dict[str, Any]] = []

        async def _send_ls(msg: dict[str, Any]) -> None:
            lifespan_events.append(msg)

        async def _recv_ls() -> dict[str, Any]:
            return {"type": "lifespan.startup"}

        await middleware({"type": "lifespan"}, _recv_ls, _send_ls)
        assert lifespan_events == [{"type": "lifespan.startup.complete"}]
    finally:
        clear_runtime_secrets()


# ---------------------------------------------------------------------------
# 5. Lazy FastMCP Registration, Guarded HTTP App Builder & CLI Guards
# ---------------------------------------------------------------------------


def test_create_fastmcp_server_missing_extra_and_stub_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    toolset = PersianCraftMcpToolset(container)
    try:
        # Simulate fastmcp absent even if installed in some environment
        monkeypatch.setitem(sys.modules, "fastmcp", None)
        with pytest.raises(RuntimeError, match=r"pip install 'persiancraft-studio\[mcp\]'"):
            create_fastmcp_server(toolset)

        # Verify all 10 tools are registered when given a stub FastMCP class
        class _StubFastMCP:
            def __init__(self, name: str) -> None:
                self.name = name
                self.registered: dict[str, Any] = {}
                self.http_path: str | None = None

            def tool(self, *, name: str) -> Any:
                def _decorator(fn: Any) -> Any:
                    self.registered[name] = fn
                    return fn

                return _decorator

            def http_app(self, *, path: str = "/mcp") -> Any:
                self.http_path = path

                async def _inner(_scope: Any, _receive: Any, _send: Any) -> None:
                    return None

                return _inner

        stub = create_fastmcp_server(toolset, name="test-studio", fastmcp_cls=_StubFastMCP)
        assert stub.name == "test-studio"
        assert tuple(stub.registered.keys()) == TOOL_NAMES
        for name in TOOL_NAMES:
            assert stub.registered[name] == getattr(toolset, name)

        # build_guarded_http_app rejects missing/short token and wraps valid token
        monkeypatch.delenv("PERSIANCRAFT_MCP_TOKEN", raising=False)
        with pytest.raises(ValueError, match="PERSIANCRAFT_MCP_TOKEN"):
            build_guarded_http_app(stub)

        guarded = build_guarded_http_app(stub, expected_token=VALID_TEST_TOKEN)
        assert isinstance(guarded, LoopbackAuthOriginASGIMiddleware)
        assert stub.http_path == "/mcp"
    finally:
        clear_runtime_secrets()
        container.db.close_all()


def test_cli_main_rejects_non_loopback_host_and_missing_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_host = main(["--transport", "streamable-http", "--host", "0.0.0.0"])
    assert rc_host == 2
    assert "non-loopback" in capsys.readouterr().err.lower()

    monkeypatch.delenv("PERSIANCRAFT_MCP_TOKEN", raising=False)
    rc_tok = main(["--transport", "streamable-http", "--host", "127.0.0.1"])
    assert rc_tok == 2
    assert "PERSIANCRAFT_MCP_TOKEN" in capsys.readouterr().err
