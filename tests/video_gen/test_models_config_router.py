"""Catalog/config validation, plugin registry allowlist, model resolution, and router policy."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import SecurityViolationError
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.jenca import JencaVideoProvider
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    route_manifest_beats,
)

from ._helpers import isolated_settings, valid_mp4_bytes


def test_override_base_url_ssrf_validation_and_registry_allowlist(tmp_path: Path) -> None:
    cfg = isolated_settings(tmp_path)
    # Valid HTTPS public override passes
    ok_override = json.dumps({"providers": {"jenca": {"base_url": "https://alt.jenca.ai"}}})
    cat = load_video_providers_catalog(
        cfg,
        override_raw=ok_override,
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert cat.providers["jenca"].base_url == "https://alt.jenca.ai"

    # Bad overrides (HTTP, loopback, non-443 port) rejected before attaching credentials
    for bad_url in [
        "http://api.jenca.ai",
        "https://127.0.0.1/v1",
        "https://api.jenca.ai:8443",
    ]:
        bad_override = json.dumps({"providers": {"jenca": {"base_url": bad_url}}})
        with pytest.raises(SecurityViolationError):
            load_video_providers_catalog(
                cfg,
                override_raw=bad_override,
                resolver=lambda _h: ["93.184.216.34"],
            )

    # Registry rejects adapter outside persiancraft.providers.video_gen.providers.*
    evil_cat = tmp_path / "evil_providers.json"
    evil_cat.write_text(
        json.dumps(
            {
                "providers": {
                    "evil": {
                        "id": "evil",
                        "name": "Evil",
                        "adapter_module": "os",
                        "adapter_class": "system",
                        "billing_mode": "free_local",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SecurityViolationError, match="allowlist"):
        load_video_gen_plugins(PluginRegistry(), cfg, catalog_path=evil_cat)


def test_hybrid_cost_routing_policy_and_reconcile_unknown_route(tmp_path: Path) -> None:
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    assert set(cat.providers) == {
        "blender_local",
        "jenca",
        "fal",
        "wavespeed",
        "higgsfield",
        "runpod_comfy",
    }

    cas = VideoContentAddressableStore(tmp_path / "video_cas")
    cached_req = VideoGenRequest(prompt="cached beat prompt", mode="t2v", duration_sec=5.0)
    fal_t2v_model = str(cat.providers["fal"].extra["t2v_default_model"])
    cached_key, _ = compute_video_cas_key(
        provider="fal",
        model_id=fal_t2v_model,
        req=cached_req,
    )
    src = tmp_path / "c.mp4"
    src.write_bytes(valid_mp4_bytes())
    cas.put_file(cached_key, src)

    candidates = [
        BeatRoutingCandidate(
            beat_id="b_body1",
            request=VideoGenRequest(prompt="body 1", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="body",
        ),
        BeatRoutingCandidate(
            beat_id="b_cached",
            request=cached_req,
            requested_provider="fal",
            scene_role="body",
        ),
        BeatRoutingCandidate(
            beat_id="b_hook",
            request=VideoGenRequest(prompt="hook opening", mode="t2v", duration_sec=5.0),
            requested_provider="higgsfield",
            is_hook=True,
        ),
        BeatRoutingCandidate(
            beat_id="b_climax",
            request=VideoGenRequest(prompt="climax cutaway", mode="t2v", duration_sec=5.0),
            requested_provider="wavespeed",
            scene_role="climax",
        ),
        BeatRoutingCandidate(
            beat_id="b_hero",
            request=VideoGenRequest(prompt="hero reveal", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="hero",
        ),
        BeatRoutingCandidate(
            beat_id="b_overflow",
            request=VideoGenRequest(prompt="body 2 overflow", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="body",
        ),
    ]
    decisions = route_manifest_beats(
        candidates,
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas,
    )
    by_id = {d.beat_id: d for d in decisions}

    # CAS hit keeps cloud provider at 0 cr & does NOT consume the 3-beat AI quota
    assert by_id["b_cached"].assigned_provider == "fal"
    assert by_id["b_cached"].cas_hit is True
    assert by_id["b_cached"].consumes_ai_quota is False

    # Priority order: hook (1), climax (2), hero (3) win the 3 AI slots
    assert by_id["b_hook"].assigned_provider == "higgsfield"
    assert by_id["b_climax"].assigned_provider == "wavespeed"
    assert by_id["b_hero"].assigned_provider == "jenca"
    assert sum(1 for d in decisions if d.consumes_ai_quota) == 3

    # Remaining beats route to blender_local (0 cr)
    assert by_id["b_body1"].assigned_provider == "blender_local"
    assert by_id["b_overflow"].assigned_provider == "blender_local"

    # API test: quote-manifest with apply_routing_policy=True + POST /reconcile-unknown
    app = create_app(cfg)
    with TestClient(app) as client:
        # Catalog lists all 6 providers
        cat_resp = client.get("/api/v1/video-providers/catalog")
        assert cat_resp.status_code == 200
        assert cat_resp.json()["count"] == 6

        # Quote-manifest with 5 cloud beats & routing policy caps paid beats at 3
        qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-hybrid",
                "audio_credits": 100,
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": f"b{i}",
                        "provider_id": "jenca",
                        "is_hook": i == 0,
                        "scene_role": "hero" if i in {1, 2} else "body",
                        "request": {"prompt": f"shot {i}", "mode": "t2v", "duration_sec": 5.0},
                    }
                    for i in range(5)
                ],
            },
        )
        assert qm.status_code == 200
        qm_data = qm.json()
        assert qm_data["uncached_paid_beats"] == 3
        local_beats = [b for b in qm_data["beats"] if b["provider_id"] == "blender_local"]
        assert len(local_beats) == 2

        # Reconcile UNKNOWN_OUTCOME via HTTP API
        ledger = app.state.container.ledger
        res_id = ledger.reserve_with_intent("p-op", "h-op", "fal", "m1", 2500)
        ledger.mark_unknown_outcome(res_id, reason="worker_oom")

        rec = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": f"vg:{res_id}",
                "resolution": "release",
                "evidence_ref": "fal-dashboard-empty-2026-12-13",
            },
        )
        assert rec.status_code == 200
        assert rec.json()["status"] == "RELEASED"
        assert rec.json()["actual_credits"] == 0

        # Second attempt on already-released row -> 409 Conflict
        rec2 = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": res_id,
                "resolution": "commit",
                "evidence_ref": "dup",
                "actual_usd": "0.15",
            },
        )
        assert rec2.status_code == 409

        # Unknown reservation -> 404
        rec404 = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": "res_does_not_exist",
                "resolution": "release",
                "evidence_ref": "check",
            },
        )
        assert rec404.status_code == 404


def test_foreman_audit_hardening_quote_manifest_422_url_allowlist_and_model_id(
    tmp_path: Path,
) -> None:
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    fal = FalVideoProvider(cat.providers["fal"], cfg)

    # _validate_base_url_allowlist rejects userinfo, % zone-ID, and non-443 ports
    for bad_url in (
        "https://user:pass@api.fal.ai/v1/models",
        "https://api.fal.ai:8443/v1/models",
        "https://api.fal.ai%2500/v1/models",
    ):
        with pytest.raises(SecurityViolationError):
            fal._validate_base_url_allowlist(bad_url)

    # _validate_url_path_model_id rejects traversal, query/fragment injection, whitespace
    for bad_mid in ("../evil", "fal-ai/kling?x=1", "fal-ai/kling#frag", "fal ai/bad"):
        with pytest.raises(SecurityViolationError):
            fal._validate_url_path_model_id(bad_mid)

    app = create_app(cfg)
    with TestClient(app) as client:
        # Invalid RunPod workflow in /quote-manifest returns 422 (never HTTP 500)
        r422 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-bad-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "request": {
                            "prompt": "bad batch",
                            "mode": "t2v",
                            "duration_sec": 4.0,
                            "provider_params": {
                                "workflow": {
                                    "1": {
                                        "class_type": "EmptyLatentImage",
                                        "inputs": {"batch_size": 4},
                                    }
                                }
                            },
                        },
                    }
                ],
            },
        )
        assert r422.status_code == 422

        # Duplicate beat_id items do not overwrite each other under apply_routing_policy=True
        r_dup = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-dup-id",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "same_id",
                        "provider_id": "jenca",
                        "is_hook": i == 0,
                        "request": {"prompt": f"shot {i}", "mode": "t2v", "duration_sec": 3.0},
                    }
                    for i in range(4)
                ],
            },
        )
        assert r_dup.status_code == 200
        assigned = [b["provider_id"] for b in r_dup.json()["beats"]]
        assert assigned.count("jenca") == 3
        assert assigned.count("blender_local") == 1

    # Routing rejects paid fallback_provider & honors custom priority_order
    bad_policy = cat.routing_policy.model_copy(
        update={"max_ai_beats_per_project": 0, "fallback_provider": "jenca"}
    )
    with pytest.raises(ValueError, match="free_local"):
        route_manifest_beats(
            [
                BeatRoutingCandidate(
                    beat_id="b1",
                    request=VideoGenRequest(prompt="x", mode="t2v", duration_sec=5.0),
                    requested_provider="jenca",
                )
            ],
            policy=bad_policy,
            providers=cat.providers,
        )

    custom_policy = cat.routing_policy.model_copy(
        update={
            "max_ai_beats_per_project": 1,
            "priority_order": ["hero_or_climax", "is_hook", "explicit"],
        }
    )
    custom_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="hook_first",
                request=VideoGenRequest(prompt="h", mode="t2v", duration_sec=5.0),
                requested_provider="jenca",
                is_hook=True,
            ),
            BeatRoutingCandidate(
                beat_id="hero_second",
                request=VideoGenRequest(prompt="c", mode="t2v", duration_sec=5.0),
                requested_provider="jenca",
                scene_role="hero",
            ),
        ],
        policy=custom_policy,
        providers=cat.providers,
    )
    custom_map = {d.beat_id: d for d in custom_decs}
    assert custom_map["hero_second"].assigned_provider == "jenca"
    assert custom_map["hook_first"].assigned_provider == "blender_local"

    # Tiny-duration uncached paid beat still triggers video_budget_enabled=False 402 preflight
    cfg_disabled = isolated_settings(tmp_path / "budget_off", video_budget_enabled=False)
    app_off = create_app(cfg_disabled)
    with TestClient(app_off) as c_off:
        r_tiny = c_off.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-tiny",
                "beats": [
                    {
                        "beat_id": "b_tiny",
                        "provider_id": "jenca",
                        "request": {"prompt": "tiny", "mode": "t2v", "duration_sec": 0.000001},
                    }
                ],
            },
        )
        assert r_tiny.status_code == 402


@pytest.mark.asyncio
async def test_goal1_cas_base_and_router_branch_coverage(tmp_path: Path) -> None:
    """Cover newly added defensive branches in cas.py, base.py, and router_policy.py."""
    from persiancraft.providers.video_gen.cas import compute_conditioning_digests
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing
    from persiancraft.providers.video_gen.router_policy import _resolve_config_model_id

    # 1. compute_conditioning_digests: https URL, HTTP string ref, size cap, missing, unverified
    small_f = tmp_path / "small.png"
    small_f.write_bytes(b"\x89PNG\r\n\x1a\n1234")
    d_url = compute_conditioning_digests(
        [
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example.com/a.png",
                mime_type="image/png",
                weight=0.75,
            )
        ]
    )
    assert ":url:" in d_url[0] and ":w=0.7500" in d_url[0]
    d_ref = compute_conditioning_digests(
        [ConditioningInput(role="first_frame", ref=str(small_f), mime_type="image/png")],
        allow_local_files=False,
    )
    assert ":ref:" in d_ref[0]
    missing_cond = ConditioningInput(
        role="first_frame", ref=str(tmp_path / "no.png"), mime_type="image/png"
    )
    d_unver = compute_conditioning_digests(
        [missing_cond],
        allow_local_files=True,
        require_existing_files=False,
    )
    assert ":unverified:" in d_unver[0]
    with pytest.raises(ValueError, match="local file not found"):
        compute_conditioning_digests(
            [
                ConditioningInput(
                    role="first_frame", ref=str(tmp_path / "no.png"), mime_type="image/png"
                )
            ],
            allow_local_files=True,
            require_existing_files=True,
        )
    with pytest.raises(ValueError, match="byte cap"):
        compute_conditioning_digests(
            [ConditioningInput(role="first_frame", ref=str(small_f), mime_type="image/png")],
            allow_local_files=True,
            max_file_bytes=4,
        )

    # 2. VideoCAS legacy .meta.json (ext only, no filename) & unsupported ext rejection
    cas = VideoContentAddressableStore(tmp_path / "cas_legacy")
    k_leg, _ = compute_video_cas_key(
        provider="jenca",
        model_id="m1",
        req=VideoGenRequest(prompt="legacy meta", mode="t2v", duration_sec=2.0),
    )
    leg_mp4 = cas.target_path(k_leg, ext="mp4")
    leg_mp4.parent.mkdir(parents=True, exist_ok=True)
    leg_mp4.write_bytes(valid_mp4_bytes())
    cas.meta_path(k_leg).write_text(json.dumps({"ext": "mp4"}), encoding="utf-8")
    assert cas.lookup(k_leg) == leg_mp4
    # Traversal in filename metadata is rejected
    cas.meta_path(k_leg).write_text(
        json.dumps({"filename": "../escape.mp4", "ext": "mp4"}), encoding="utf-8"
    )
    assert cas.lookup(k_leg) is None
    with pytest.raises(ValueError, match="Unsupported video CAS extension"):
        cas.put_file(k_leg, small_f, ext="avi")

    # 3. BaseVideoGenAdapter._resolve_model_id & _resolve_config_model_id mode fallbacks
    cfg_s = isolated_settings(tmp_path / "base_cov")
    cat = load_video_providers_catalog(cfg_s)
    j_cfg = cat.providers["jenca"]
    no_def_cfg = j_cfg.model_copy(
        update={
            "default_model": "",
            "pricing": {
                "only-i2v": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.05"), supported_modes=["i2v"]
                )
            },
        }
    )
    j_no_def = JencaVideoProvider(no_def_cfg, cfg_s)
    assert j_no_def._resolve_model_id(
        VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
    ) == "only-i2v"
    assert (
        _resolve_config_model_id(
            no_def_cfg, VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
        )
        == "only-i2v"
    )
    empty_cfg = j_cfg.model_copy(update={"default_model": "", "pricing": {}})
    assert (
        _resolve_config_model_id(
            empty_cfg, VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )
    assert (
        JencaVideoProvider(empty_cfg, cfg_s)._resolve_model_id(
            VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )

    # 4. Control-plane retry transport error + half-open probe cancellation release
    def _boom_transport(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mock connect failure")

    c_boom = httpx.AsyncClient(transport=httpx.MockTransport(_boom_transport))
    try:
        j_boom = JencaVideoProvider(j_cfg, cfg_s, http_client=c_boom)
        j_boom._allow_network_in_test = True
        j_boom._timeout_profile = j_boom._timeout_profile.__class__(
            retry_max_attempts=1, retry_base_s=0.001, retry_cap_s=0.002
        )
        with pytest.raises(RuntimeError):
            await j_boom._request_control_plane("GET", "https://api.jenca.ai/v1/models")
    finally:
        await c_boom.aclose()
