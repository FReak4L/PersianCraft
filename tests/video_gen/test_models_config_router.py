"""Catalog/config validation, registry allowlist, Dec-2026 dynamic cost router & arbitrage."""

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
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter, resolve_config_model_id
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    build_video_cas_input_fingerprint,
    compute_conditioning_digests,
    compute_legacy_video_cas_key_v1,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    RoutingPolicyConfig,
    VideoGenRequest,
    VideoProviderModelPricing,
    clamp_billed_duration_sec,
)
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import RunpodComfyVideoProvider
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    _is_implicit_provider_eligible,
    deduplicate_beat_cas_keys,
    route_manifest_beats,
    select_cheapest_qualifying_route,
)

from ._helpers import isolated_settings, valid_mp4_bytes


def test_override_base_url_ssrf_validation_and_registry_allowlist(tmp_path: Path) -> None:
    cfg = isolated_settings(tmp_path)
    # Valid HTTPS public override passes
    ok_override = json.dumps(
        {"providers": {"wavespeed": {"base_url": "https://alt.wavespeed.ai"}}}
    )
    cat = load_video_providers_catalog(
        cfg,
        override_raw=ok_override,
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert cat.providers["wavespeed"].base_url == "https://alt.wavespeed.ai"

    # Bad overrides (HTTP, loopback, non-443 port) rejected before attaching credentials
    for bad_url in [
        "http://api.wavespeed.ai",
        "https://127.0.0.1/v1",
        "https://api.wavespeed.ai:8443",
    ]:
        bad_override = json.dumps({"providers": {"wavespeed": {"base_url": bad_url}}})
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
            requested_provider="wavespeed",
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
            requested_provider="fal",
            scene_role="hero",
        ),
        BeatRoutingCandidate(
            beat_id="b_overflow",
            request=VideoGenRequest(prompt="body 2 overflow", mode="t2v", duration_sec=5.0),
            requested_provider="wavespeed",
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
    assert by_id["b_hero"].assigned_provider == "fal"
    assert sum(1 for d in decisions if d.consumes_ai_quota) == 3

    # Remaining beats route to blender_local (0 cr)
    assert by_id["b_body1"].assigned_provider == "blender_local"
    assert by_id["b_overflow"].assigned_provider == "blender_local"

    # API test: quote-manifest with apply_routing_policy=True + POST /reconcile-unknown
    app = create_app(cfg)
    with TestClient(app) as client:
        # Catalog lists all 5 active providers (Jenca pruned)
        cat_resp = client.get("/api/v1/video-providers/catalog")
        assert cat_resp.status_code == 200
        assert cat_resp.json()["count"] == 5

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
                        "provider_id": "wavespeed",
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
                "evidence_ref": "fal-dashboard-empty-2026-12-14",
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


def test_dec2026_dynamic_cheapest_router_arbitrage_clamping_health_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Dec-2026 cost-per-second routing, odd durations, FLUX->I2V, RunPod warm & dedup."""
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-key")
    monkeypatch.setenv("FAL_KEY", "fal-id:fal-sec")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-id:hf-sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-key")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    policy = cat.routing_policy.model_copy(update={"max_ai_beats_per_project": 10})

    # 1. Default silent 5s, 5.3s (clamped to 5s!), and 8s T2V/I2V -> WaveSpeed Wan 2.2 ultra-fast
    img_cond = [
        ConditioningInput(
            role="first_frame", ref="https://cdn.example.com/start.png", mime_type="image/png"
        )
    ]
    decs_std = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="t2v_5s",
                request=VideoGenRequest(prompt="5s t2v", mode="t2v", duration_sec=5.0),
            ),
            BeatRoutingCandidate(
                beat_id="t2v_53s",
                request=VideoGenRequest(prompt="5.3s clamp", mode="t2v", duration_sec=5.3),
            ),
            BeatRoutingCandidate(
                beat_id="t2v_8s",
                request=VideoGenRequest(prompt="8s t2v", mode="t2v", duration_sec=8.0),
            ),
            BeatRoutingCandidate(
                beat_id="i2v_5s",
                request=VideoGenRequest(
                    prompt="5s i2v", mode="i2v", duration_sec=5.0, conditioning=img_cond
                ),
            ),
        ],
        policy=policy,
        providers=cat.providers,
    )
    m_std = {d.beat_id: d for d in decs_std}
    assert m_std["t2v_5s"].assigned_provider == "wavespeed"
    assert m_std["t2v_5s"].model_id == "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    assert m_std["t2v_5s"].estimated_usd == Decimal("0.100000")
    assert m_std["t2v_53s"].model_id == "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    assert m_std["t2v_53s"].billed_duration_sec == 5.0
    assert m_std["t2v_53s"].estimated_usd == Decimal("0.100000")
    assert m_std["t2v_8s"].model_id == "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    assert m_std["t2v_8s"].billed_duration_sec == 8.0
    assert m_std["t2v_8s"].estimated_usd == Decimal("0.160000")
    assert m_std["i2v_5s"].model_id == "wavespeed-ai/wan-2.2/i2v-720p-ultra-fast"

    # 2. Odd durations (2s, 3s, 4s, 6s, 7s, 9s) I2V -> alibaba/wan-2.6/image-to-video-flash
    odd_beats = [
        BeatRoutingCandidate(
            beat_id=f"odd_{d}s",
            request=VideoGenRequest(
                prompt=f"odd {d}s", mode="i2v", duration_sec=float(d), conditioning=img_cond
            ),
        )
        for d in (2, 3, 4, 6, 7, 9)
    ]
    odd_decs = route_manifest_beats(odd_beats, policy=policy, providers=cat.providers)
    for d, dec in zip((2, 3, 4, 6, 7, 9), odd_decs, strict=True):
        assert dec.assigned_provider == "wavespeed"
        assert dec.model_id == "alibaba/wan-2.6/image-to-video-flash"
        assert dec.estimated_usd == (Decimal("0.025") * Decimal(d)).quantize(Decimal("0.000001"))

    # 3. Odd duration T2V (3s, 6s, 9s) & hero_consistency=True -> FLUX Schnell Keyframe -> I2V!
    kf_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="odd_t2v_3s",
                request=VideoGenRequest(prompt="3s kinetic", mode="t2v", duration_sec=3.0),
            ),
            BeatRoutingCandidate(
                beat_id="hero_5s",
                request=VideoGenRequest(prompt="hero anchor", mode="t2v", duration_sec=5.0),
                hero_consistency=True,
            ),
        ],
        policy=policy,
        providers=cat.providers,
    )
    m_kf = {d.beat_id: d for d in kf_decs}
    assert m_kf["odd_t2v_3s"].assigned_provider == "wavespeed"
    assert m_kf["odd_t2v_3s"].model_id == "alibaba/wan-2.6/image-to-video-flash"
    assert m_kf["odd_t2v_3s"].effective_mode == "i2v"
    assert m_kf["odd_t2v_3s"].keyframe_provider_id == "fal"
    assert m_kf["odd_t2v_3s"].keyframe_model_id == "fal-ai/flux/schnell"
    assert m_kf["odd_t2v_3s"].keyframe_cost_usd == Decimal("0.003")
    assert m_kf["odd_t2v_3s"].keyframe_estimated_usd == Decimal("0.003")
    assert m_kf["odd_t2v_3s"].estimated_usd == Decimal("0.078000")

    assert m_kf["hero_5s"].keyframe_provider_id == "fal"
    assert m_kf["hero_5s"].keyframe_model_id == "fal-ai/flux/schnell"
    assert m_kf["hero_5s"].model_id == "wavespeed-ai/wan-2.2/i2v-720p-ultra-fast"
    assert m_kf["hero_5s"].estimated_usd == Decimal("0.103000")

    # 4. Fal-only T2V arbitrage: FLUX ($0.003) + Kling 2.5 Turbo ($0.21) < Kling 2.6 Pro ($0.35)
    fal_only = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="fal_arb",
                request=VideoGenRequest(prompt="fal arbitrage", mode="t2v", duration_sec=5.3),
            )
        ],
        policy=policy,
        providers=cat.providers,
        configured_providers={"fal"},
    )
    assert fal_only[0].assigned_provider == "fal"
    assert fal_only[0].model_id == "fal-ai/kling-video/v2.5-turbo/standard/image-to-video"
    assert fal_only[0].keyframe_model_id == "fal-ai/flux/schnell"
    assert fal_only[0].billed_duration_sec == 5.0
    assert fal_only[0].estimated_usd == Decimal("0.213000")

    # 5. Circuit breaker OPEN skips unhealthy WaveSpeed -> routes to next cheapest healthy provider
    ws_ad = WavespeedVideoProvider(cat.providers["wavespeed"], cfg)
    fal_ad = FalVideoProvider(cat.providers["fal"], cfg)
    hf_ad = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg)
    for _ in range(5):
        ws_ad.circuit_breaker.record_failure()
    assert ws_ad.circuit_breaker.state == "open"

    cb_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="cb_failover",
                request=VideoGenRequest(prompt="cb failover", mode="t2v", duration_sec=5.0),
            )
        ],
        policy=policy,
        providers=cat.providers,
        adapters={"wavespeed": ws_ad, "fal": fal_ad, "higgsfield": hf_ad},
    )
    assert cb_decs[0].assigned_provider == "higgsfield"
    assert cb_decs[0].estimated_usd == Decimal("0.125000")

    # All cloud circuit breakers OPEN -> graceful fallback to blender_local
    for ad in (fal_ad, hf_ad):
        for _ in range(5):
            ad.circuit_breaker.record_failure()
    all_open_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="all_down",
                request=VideoGenRequest(prompt="all down", mode="t2v", duration_sec=5.0),
            )
        ],
        policy=policy,
        providers=cat.providers,
        adapters={"wavespeed": ws_ad, "fal": fal_ad, "higgsfield": hf_ad},
    )
    assert all_open_decs[0].assigned_provider == "blender_local"
    assert all_open_decs[0].reason == "no_healthy_cloud_provider_routed_to_local"

    # 6. RunPod L40S ($0.000525/s): cold single beat skipped, warm OR >=3 batch routes to RunPod!
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/l40s-ep"}
    )
    provs_with_rp = {**cat.providers, "runpod_comfy": rp_cfg}
    rp_ad = RunpodComfyVideoProvider(rp_cfg, cfg)
    assert rp_ad.is_configured()

    valid_rp_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    cold_rp = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="cold_1",
                request=VideoGenRequest(
                    prompt="cold single",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_rp_wf},
                ),
            )
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=False,
    )
    assert cold_rp[0].assigned_provider == "wavespeed"  # cold RunPod gated out

    warm_rp = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="warm_1",
                request=VideoGenRequest(
                    prompt="warm single",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_rp_wf},
                ),
            )
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=True,
    )
    assert warm_rp[0].assigned_provider == "runpod_comfy"
    assert warm_rp[0].model_id == "comfyui-wan22-l40s"

    batched_rp = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id=f"batch_{i}",
                request=VideoGenRequest(
                    prompt=f"batch beat {i}",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_rp_wf},
                ),
            )
            for i in range(3)
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=False,
    )
    assert all(d.assigned_provider == "runpod_comfy" for d in batched_rp)

    # 7. Manifest beat deduplication BEFORE counting against max_ai_beats_per_project!
    uniq, dups = deduplicate_beat_cas_keys([("b1", "k1"), ("b2", "k1"), ("b3", "k2")])
    assert uniq == ["b1", "b3"] and dups == {"b2": "b1"}

    dedup_policy = cat.routing_policy.model_copy(update={"max_ai_beats_per_project": 2})
    dup_req = VideoGenRequest(prompt="repeated  hero   shot", mode="t2v", duration_sec=5.0)
    dup_req_ws = VideoGenRequest(prompt="repeated hero shot", mode="t2v", duration_sec=5.3)
    dedup_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(beat_id="rep_1", request=dup_req, is_hook=True),
            BeatRoutingCandidate(beat_id="rep_2", request=dup_req_ws),
            BeatRoutingCandidate(beat_id="rep_3", request=dup_req),
            BeatRoutingCandidate(
                beat_id="uniq_2",
                request=VideoGenRequest(prompt="second unique shot", mode="t2v", duration_sec=5.0),
            ),
            BeatRoutingCandidate(
                beat_id="overflow_3",
                request=VideoGenRequest(prompt="third unique shot", mode="t2v", duration_sec=5.0),
            ),
        ],
        policy=dedup_policy,
        providers=cat.providers,
    )
    m_dup = {d.beat_id: d for d in dedup_decs}
    assert m_dup["rep_1"].consumes_ai_quota is True
    assert m_dup["rep_2"].consumes_ai_quota is False
    assert m_dup["rep_2"].deduplicated_of_beat_id == "rep_1"
    assert m_dup["rep_2"].cas_key == m_dup["rep_1"].cas_key
    assert m_dup["rep_3"].deduplicated_of_beat_id == "rep_1"
    assert m_dup["uniq_2"].consumes_ai_quota is True  # won 2nd slot thanks to dedup!
    assert m_dup["overflow_3"].assigned_provider == "blender_local"
    assert sum(1 for d in dedup_decs if d.consumes_ai_quota) == 2

    # 8. Legacy static default_cloud_provider mode (enable_dynamic_cost_routing=False)
    static_policy = cat.routing_policy.model_copy(
        update={"enable_dynamic_cost_routing": False, "default_cloud_provider": "fal"}
    )
    static_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="s_ok",
                request=VideoGenRequest(prompt="static ok", mode="t2v", duration_sec=5.0),
            ),
            BeatRoutingCandidate(
                beat_id="s_inelig",
                request=VideoGenRequest(prompt="static v2v", mode="v2v", duration_sec=5.0),
            ),
        ],
        policy=static_policy,
        providers=cat.providers,
    )
    assert static_decs[0].assigned_provider == "fal"
    assert static_decs[1].assigned_provider == "blender_local"
    assert static_decs[1].reason == "implicit_default_ineligible_routed_to_local"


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
                        "provider_id": "wavespeed",
                        "is_hook": i == 0,
                        "request": {"prompt": f"shot {i}", "mode": "t2v", "duration_sec": 5.0},
                    }
                    for i in range(4)
                ],
            },
        )
        assert r_dup.status_code == 200
        assigned = [b["provider_id"] for b in r_dup.json()["beats"]]
        assert assigned.count("wavespeed") == 3
        assert assigned.count("blender_local") == 1

    # Routing rejects paid fallback_provider & honors custom priority_order
    bad_policy = cat.routing_policy.model_copy(
        update={"max_ai_beats_per_project": 0, "fallback_provider": "wavespeed"}
    )
    with pytest.raises(ValueError, match="free_local"):
        route_manifest_beats(
            [
                BeatRoutingCandidate(
                    beat_id="b1",
                    request=VideoGenRequest(prompt="x", mode="t2v", duration_sec=5.0),
                    requested_provider="wavespeed",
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
                requested_provider="wavespeed",
                is_hook=True,
            ),
            BeatRoutingCandidate(
                beat_id="hero_second",
                request=VideoGenRequest(prompt="c", mode="t2v", duration_sec=5.0),
                requested_provider="wavespeed",
                scene_role="hero",
            ),
        ],
        policy=custom_policy,
        providers=cat.providers,
    )
    custom_map = {d.beat_id: d for d in custom_decs}
    assert custom_map["hero_second"].assigned_provider == "wavespeed"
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
                        "provider_id": "wavespeed",
                        "request": {"prompt": "tiny", "mode": "t2v", "duration_sec": 0.000001},
                    }
                ],
            },
        )
        assert r_tiny.status_code == 402


@pytest.mark.asyncio
async def test_goal1_cas_base_and_router_branch_coverage(tmp_path: Path) -> None:
    """Cover defensive branches in cas.py, base.py, and router_policy.py."""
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
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
        req=VideoGenRequest(prompt="legacy meta", mode="t2v", duration_sec=5.0),
    )
    leg_mp4 = cas._blob_path(k_leg, ext="mp4")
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

    # 3. BaseVideoGenAdapter._resolve_model_id & resolve_config_model_id mode fallbacks
    cfg_s = isolated_settings(tmp_path / "base_cov")
    cat = load_video_providers_catalog(cfg_s)
    ws_cfg = cat.providers["wavespeed"]
    no_def_cfg = ws_cfg.model_copy(
        update={
            "default_model": "",
            "pricing": {
                "only-i2v": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.05"), supported_modes=["i2v"]
                )
            },
            "extra": {},
        }
    )
    ws_no_def = WavespeedVideoProvider(no_def_cfg, cfg_s)
    assert ws_no_def._resolve_model_id(
        VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
    ) == "only-i2v"
    assert (
        resolve_config_model_id(
            no_def_cfg, VideoGenRequest(prompt="p", mode="i2v", duration_sec=3.0)
        )
        == "only-i2v"
    )
    empty_cfg = ws_cfg.model_copy(update={"default_model": "", "pricing": {}, "extra": {}})
    assert (
        resolve_config_model_id(
            empty_cfg, VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )
    assert (
        WavespeedVideoProvider(empty_cfg, cfg_s)._resolve_model_id(
            VideoGenRequest(prompt="p", mode="t2v", duration_sec=3.0)
        )
        == "default"
    )

    # 4. Control-plane retry transport error + half-open probe cancellation release
    def _boom_transport(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mock connect failure")

    c_boom = httpx.AsyncClient(transport=httpx.MockTransport(_boom_transport))
    try:
        ws_boom = WavespeedVideoProvider(ws_cfg, cfg_s, http_client=c_boom)
        ws_boom._allow_network_in_test = True
        ws_boom._timeout_profile = ws_boom._timeout_profile.__class__(
            retry_max_attempts=1, retry_base_s=0.001, retry_cap_s=0.002
        )
        with pytest.raises(RuntimeError):
            await ws_boom._request_control_plane("GET", "https://api.wavespeed.ai/api/v3/models")
    finally:
        await c_boom.aclose()


def test_r4a_b3_router_never_picks_runpod_without_valid_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3: Dynamic & static implicit routing never pick runpod_comfy without valid workflow."""
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-key")
    monkeypatch.setenv("FAL_KEY", "fal-id:fal-sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-key")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    policy = cat.routing_policy.model_copy(update={"max_ai_beats_per_project": 10})
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/l40s-ep"}
    )
    provs_with_rp = {**cat.providers, "runpod_comfy": rp_cfg}
    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    bad_batch_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 4}}}

    # Workflow-less warm beat MUST NOT route to runpod_comfy
    warm_no_wf = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="warm_no_wf",
                request=VideoGenRequest(prompt="no workflow warm", mode="t2v", duration_sec=5.0),
            )
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=True,
    )
    assert warm_no_wf[0].assigned_provider == "wavespeed"

    # Workflow-less >=3 beat batch MUST NOT route to runpod_comfy
    batch_no_wf = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id=f"batch_no_wf_{i}",
                request=VideoGenRequest(prompt=f"no wf batch {i}", mode="t2v", duration_sec=5.0),
            )
            for i in range(3)
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=False,
    )
    assert all(d.assigned_provider != "runpod_comfy" for d in batch_no_wf)

    # Empty, non-dict, or multi-batch workflows MUST NOT route to runpod_comfy
    for bad_params in ({"workflow": {}}, {"workflow": "invalid"}, {"workflow": bad_batch_wf}):
        bad_decs = route_manifest_beats(
            [
                BeatRoutingCandidate(
                    beat_id="bad_wf",
                    request=VideoGenRequest(
                        prompt="bad wf",
                        mode="t2v",
                        duration_sec=5.0,
                        provider_params=bad_params,
                    ),
                )
            ],
            policy=policy,
            providers=provs_with_rp,
            runpod_warm=True,
        )
        assert bad_decs[0].assigned_provider == "wavespeed"

    # Valid single-batch workflow WITH warm OR >=3 batch DOES route to runpod_comfy
    warm_ok = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="warm_ok",
                request=VideoGenRequest(
                    prompt="valid wf warm",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            )
        ],
        policy=policy,
        providers=provs_with_rp,
        runpod_warm=True,
    )
    assert warm_ok[0].assigned_provider == "runpod_comfy"

    # Static implicit routing with default_cloud_provider="runpod_comfy" rejects workflow-less
    static_rp_policy = policy.model_copy(
        update={"enable_dynamic_cost_routing": False, "default_cloud_provider": "runpod_comfy"}
    )
    static_no_wf = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="static_no_wf",
                request=VideoGenRequest(prompt="static no wf", mode="t2v", duration_sec=5.0),
            )
        ],
        policy=static_rp_policy,
        providers=provs_with_rp,
    )
    assert static_no_wf[0].assigned_provider == "blender_local"


def test_r4a_m2_continuous_duration_uses_ceil_not_bankers_round() -> None:
    """m2: Continuous wan-2.6 duration rounds UP with math.ceil (never shorter than beat)."""
    wan26_pricing = VideoProviderModelPricing(
        usd_per_second=Decimal("0.025"),
        min_duration_sec=2.0,
        max_duration_sec=15.0,
        supported_modes=["i2v"],
        supports_native_audio=True,
    )
    mid = "alibaba/wan-2.6/image-to-video-flash"
    assert clamp_billed_duration_sec(4.5, wan26_pricing, model_id=mid) == (5.0, True)
    assert clamp_billed_duration_sec(3.4, wan26_pricing, model_id=mid) == (4.0, True)
    assert clamp_billed_duration_sec(2.5, wan26_pricing, model_id=mid) == (3.0, True)
    assert clamp_billed_duration_sec(5.0, wan26_pricing, model_id=mid) == (5.0, True)
    assert clamp_billed_duration_sec(2.0, wan26_pricing, model_id=mid) == (2.0, True)
    assert clamp_billed_duration_sec(15.0, wan26_pricing, model_id=mid) == (15.0, True)


def test_r4a_m4_dynamic_router_respects_explicit_model_id_when_provider_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m4: select_cheapest_qualifying_route honors explicit req.model_id when provider is auto."""
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-key")
    monkeypatch.setenv("FAL_KEY", "fal-id:fal-sec")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-id:hf-sec")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    policy = cat.routing_policy.model_copy(update={"max_ai_beats_per_project": 10})

    # Explicit Fal model with requested_provider=None -> picks Fal + exact model
    fal_beat = BeatRoutingCandidate(
        beat_id="exp_fal_model",
        requested_provider=None,
        request=VideoGenRequest(
            prompt="explicit fal model",
            mode="t2v",
            model_id="fal-ai/kling-video/v2.6/pro/text-to-video",
            duration_sec=5.0,
        ),
    )
    opt_fal = select_cheapest_qualifying_route(
        fal_beat, policy=policy, providers=cat.providers
    )
    assert opt_fal is not None
    assert opt_fal.provider_id == "fal"
    assert opt_fal.model_id == "fal-ai/kling-video/v2.6/pro/text-to-video"

    # Explicit Higgsfield model with requested_provider="auto" -> picks Higgsfield + exact model
    hf_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="exp_hf_model",
                requested_provider="auto",
                request=VideoGenRequest(
                    prompt="explicit hf model",
                    mode="t2v",
                    model_id="higgsfield-dop-standard",
                    duration_sec=5.0,
                ),
            )
        ],
        policy=policy,
        providers=cat.providers,
    )
    assert hf_decs[0].assigned_provider == "higgsfield"
    assert hf_decs[0].model_id == "higgsfield-dop-standard"

    # Explicit I2V model requested on T2V beat -> uses keyframe arbitrage to satisfy requested model
    arb_opt = select_cheapest_qualifying_route(
        BeatRoutingCandidate(
            beat_id="exp_wan26_arb",
            requested_provider="auto",
            request=VideoGenRequest(
                prompt="explicit wan26 i2v",
                mode="t2v",
                model_id="alibaba/wan-2.6/image-to-video-flash",
                duration_sec=5.0,
            ),
        ),
        policy=policy,
        providers=cat.providers,
    )
    assert arb_opt is not None
    assert arb_opt.provider_id == "wavespeed"
    assert arb_opt.model_id == "alibaba/wan-2.6/image-to-video-flash"
    assert arb_opt.keyframe_provider_id is not None

    # Unknown model_id with provider="auto" -> returns None & falls back to blender_local
    unknown_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="exp_unknown",
                requested_provider="auto",
                request=VideoGenRequest(
                    prompt="nonexistent",
                    mode="t2v",
                    model_id="no-such-vendor/no-such-model",
                    duration_sec=5.0,
                ),
            )
        ],
        policy=policy,
        providers=cat.providers,
    )
    assert unknown_decs[0].assigned_provider == "blender_local"
    assert unknown_decs[0].reason == "no_healthy_cloud_provider_routed_to_local"


def test_pr47_fix_a_registry_models_and_router_policy_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regressions for MAJOR #19/#4/#6/#8/#12 and models/router_policy/config Minors."""
    import logging

    from pydantic import ValidationError

    from persiancraft.providers.video_gen.cas import compute_legacy_video_cas_key_v2
    from persiancraft.providers.video_gen.registry import get_registered_video_catalog

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-pr47-key")
    monkeypatch.setenv("FAL_KEY", "fal-pr47-id:fal-pr47-sec")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-pr47-id:hf-pr47-sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-pr47-key")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. MAJOR #19: Retained jenca catalog entry is skipped with migration warning (no boot crash),
    #    while missing active adapter module STILL raises ModuleNotFoundError.
    jenca_override = json.dumps(
        {
            "providers": {
                "jenca": {
                    "id": "jenca",
                    "name": "Jenca Legacy",
                    "adapter_module": "persiancraft.providers.video_gen.providers.jenca",
                    "adapter_class": "JencaVideoProvider",
                    "billing_mode": "paid_cloud",
                    "base_url": None,
                    "base_url_allowlist": [],
                    "default_enabled": False,
                }
            }
        }
    )
    monkeypatch.setenv("PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE", jenca_override)
    reg_jenca = PluginRegistry()
    with caplog.at_level(logging.WARNING, logger="persiancraft.providers.video_gen.registry"):
        loaded_adapters = load_video_gen_plugins(reg_jenca, cfg)
    loaded_ids = {a.config.id for a in loaded_adapters}
    assert "jenca" not in loaded_ids
    assert {"blender_local", "wavespeed", "fal", "higgsfield", "runpod_comfy"} <= loaded_ids
    reg_cat = get_registered_video_catalog(reg_jenca)
    assert reg_cat is not None and "jenca" not in reg_cat.providers
    assert any(
        "retired" in rec.message.lower() and "jenca" in rec.message for rec in caplog.records
    )
    monkeypatch.delenv("PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE", raising=False)

    # Retained jenca entry inside a custom catalog file with base_url also boots cleanly
    jenca_cat_file = tmp_path / "catalog_with_jenca.json"
    base_cat_data = json.loads(
        (Path(__file__).resolve().parents[2] / "config" / "video_providers.json").read_text(
            encoding="utf-8"
        )
    )
    base_cat_data["providers"]["jenca"] = {
        "id": "jenca",
        "name": "Jenca Legacy",
        "adapter_module": "persiancraft.providers.video_gen.providers.jenca",
        "adapter_class": "JencaVideoProvider",
        "billing_mode": "paid_cloud",
        "base_url": "https://api.jenca.example.com",
        "base_url_allowlist": ["api.jenca.example.com"],
        "default_enabled": False,
    }
    jenca_cat_file.write_text(json.dumps(base_cat_data), encoding="utf-8")
    loaded_from_file = load_video_gen_plugins(PluginRegistry(), cfg, catalog_path=jenca_cat_file)
    assert "jenca" not in {a.config.id for a in loaded_from_file}
    assert len(loaded_from_file) == 5

    broken_cat = tmp_path / "broken_active.json"
    broken_cat.write_text(
        json.dumps(
            {
                "providers": {
                    "broken_active": {
                        "id": "broken_active",
                        "name": "Broken Active",
                        "adapter_module": (
                            "persiancraft.providers.video_gen.providers.nonexistent_adapter"
                        ),
                        "adapter_class": "NonexistentAdapter",
                        "billing_mode": "free_local",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ModuleNotFoundError):
        load_video_gen_plugins(PluginRegistry(), cfg, catalog_path=broken_cat)

    # 2. Minor models.py:131: Reject nonpositive/bool duration_buckets_sec; keep [] valid
    assert VideoProviderModelPricing(duration_buckets_sec=[]).duration_buckets_sec == []
    assert VideoProviderModelPricing(duration_buckets_sec=[5, 8]).duration_buckets_sec == [5, 8]
    for bad_buckets in ([0], [-5], [5, 0], [True]):
        with pytest.raises(ValidationError):
            VideoProviderModelPricing(duration_buckets_sec=bad_buckets)  # type: ignore[arg-type]

    # 3. Minor models.py:270: Fractional bounds on wan-2.6 reject out-of-range ceil duration
    wan26_frac = VideoProviderModelPricing(
        usd_per_second=Decimal("0.025"),
        min_duration_sec=2.0,
        max_duration_sec=6.5,
        supported_modes=["i2v"],
        supports_native_audio=True,
    )
    mid_w26 = "alibaba/wan-2.6/image-to-video-flash"
    assert clamp_billed_duration_sec(5.8, wan26_frac, model_id=mid_w26) == (6.0, True)
    with pytest.raises(ValueError, match="2-6"):
        clamp_billed_duration_sec(6.2, wan26_frac, model_id=mid_w26)
    wan26_empty_int = VideoProviderModelPricing(
        usd_per_second=Decimal("0.025"),
        min_duration_sec=2.5,
        max_duration_sec=2.8,
        supported_modes=["i2v"],
    )
    with pytest.raises(ValueError, match="whole-second"):
        clamp_billed_duration_sec(2.6, wan26_empty_int, model_id=mid_w26)

    # 4. MAJOR #6: Router passes resolved billed_duration_sec (from rate-card override) to CAS key
    ws_override_cfg = cat.providers["wavespeed"].model_copy(
        update={
            "pricing": {
                **cat.providers["wavespeed"].pricing,
                mid_w26: cat.providers["wavespeed"]
                .pricing[mid_w26]
                .model_copy(update={"duration_buckets_sec": [4, 7]}),
            }
        }
    )
    img_cond = [
        ConditioningInput(
            role="first_frame", ref="https://cdn.example.com/start.png", mime_type="image/png"
        )
    ]
    d6_d7 = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="b6",
                requested_provider="wavespeed",
                request=VideoGenRequest(
                    prompt="same shot",
                    mode="i2v",
                    model_id=mid_w26,
                    duration_sec=6.0,
                    conditioning=img_cond,
                ),
            ),
            BeatRoutingCandidate(
                beat_id="b7",
                requested_provider="wavespeed",
                request=VideoGenRequest(
                    prompt="same shot",
                    mode="i2v",
                    model_id=mid_w26,
                    duration_sec=7.0,
                    conditioning=img_cond,
                ),
            ),
        ],
        policy=cat.routing_policy,
        providers={**cat.providers, "wavespeed": ws_override_cfg},
    )
    assert d6_d7[0].billed_duration_sec == 7.0
    assert d6_d7[0].cas_key == d6_d7[1].cas_key

    # 5. MAJOR #8: Fal-keyframe vs WaveSpeed-keyframe routes produce distinct CAS keys
    hero_beat = BeatRoutingCandidate(
        beat_id="hero_kf_sep",
        request=VideoGenRequest(prompt="hero watch", mode="t2v", duration_sec=5.0),
        hero_consistency=True,
    )
    dec_fal_kf = route_manifest_beats(
        [hero_beat],
        policy=cat.routing_policy,
        providers=cat.providers,
        configured_providers={"fal", "wavespeed"},
    )[0]
    dec_ws_kf = route_manifest_beats(
        [hero_beat],
        policy=cat.routing_policy,
        providers=cat.providers,
        configured_providers={"wavespeed"},
    )[0]
    assert dec_fal_kf.assigned_provider == "wavespeed"
    assert dec_ws_kf.assigned_provider == "wavespeed"
    assert dec_fal_kf.keyframe_provider_id == "fal"
    assert dec_ws_kf.keyframe_provider_id == "wavespeed"
    assert dec_fal_kf.cas_key != dec_ws_kf.cas_key

    # 6. MAJOR #12 + MAJOR #4: Cached clip hits BEFORE excluding open-breaker provider in auto mode
    cas = VideoContentAddressableStore(tmp_path / "cas_cb_open")
    src = tmp_path / "cached.mp4"
    src.write_bytes(valid_mp4_bytes())
    cached_ws_req = VideoGenRequest(prompt="already cached ws", mode="t2v", duration_sec=5.0)
    ws_t2v_mid = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    k_ws_cached, _ = compute_video_cas_key(
        provider="wavespeed", model_id=ws_t2v_mid, req=cached_ws_req, billed_duration_sec=5.0
    )
    cas.put_file(k_ws_cached, src)

    # Also seed a Wave 3 legacy v2 Higgsfield clip to verify auto CAS hit + migration
    hf_w3_req = VideoGenRequest(
        prompt="wave3 higgsfield clip",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
    )
    k_hf_w3, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_w3_req
    )
    cas.put_file(k_hf_w3, src)

    ws_ad = WavespeedVideoProvider(cat.providers["wavespeed"], cfg)
    fal_ad = FalVideoProvider(cat.providers["fal"], cfg)
    hf_ad = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg)
    for _ in range(5):
        ws_ad.circuit_breaker.record_failure()
    assert ws_ad.circuit_breaker.state == "open"

    cb_cas_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(beat_id="hit_despite_cb", request=cached_ws_req),
            BeatRoutingCandidate(beat_id="hit_w3_hf", request=hf_w3_req),
            BeatRoutingCandidate(
                beat_id="miss_uses_breaker",
                request=VideoGenRequest(prompt="uncached beat", mode="t2v", duration_sec=5.0),
            ),
        ],
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas,
        adapters={"wavespeed": ws_ad, "fal": fal_ad, "higgsfield": hf_ad},
    )
    m_cb = {d.beat_id: d for d in cb_cas_decs}
    assert m_cb["hit_despite_cb"].assigned_provider == "wavespeed"
    assert m_cb["hit_despite_cb"].cas_hit is True
    assert m_cb["hit_despite_cb"].estimated_usd == Decimal("0")
    assert m_cb["hit_w3_hf"].assigned_provider == "higgsfield"
    assert m_cb["hit_w3_hf"].cas_hit is True
    assert m_cb["miss_uses_breaker"].assigned_provider == "higgsfield"  # WaveSpeed breaker honored
    assert m_cb["miss_uses_breaker"].cas_hit is False

    # 7. Minor router_policy.py:220-222: NaN / negative keyframe_cost_usd never crashes ranking
    ws_nan_kf = cat.providers["wavespeed"].model_copy(
        update={"extra": {**cat.providers["wavespeed"].extra, "keyframe_cost_usd": "NaN"}}
    )
    opt_nan = select_cheapest_qualifying_route(
        hero_beat,
        policy=cat.routing_policy,
        providers={**cat.providers, "wavespeed": ws_nan_kf},
    )
    assert opt_nan is not None and opt_nan.keyframe_cost_usd == Decimal("0.003")

    # 8. Minor router_policy.py:332: Leading-slash model_id matches catalog in auto mode
    slash_opt = select_cheapest_qualifying_route(
        BeatRoutingCandidate(
            beat_id="slash_auto",
            requested_provider="auto",
            request=VideoGenRequest(
                prompt="slash model",
                mode="t2v",
                model_id="/wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
                duration_sec=5.0,
            ),
        ),
        policy=cat.routing_policy,
        providers=cat.providers,
    )
    assert slash_opt is not None
    assert slash_opt.provider_id == "wavespeed"
    assert slash_opt.model_id == "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    assert (
        select_cheapest_qualifying_route(
            BeatRoutingCandidate(
                beat_id="bad_path_auto",
                requested_provider="auto",
                request=VideoGenRequest(
                    prompt="bad path", mode="t2v", model_id="../evil", duration_sec=5.0
                ),
            ),
            policy=cat.routing_policy,
            providers=cat.providers,
        )
        is None
    )

    # 9. Minors router_policy.py:327, 524-529 & config:254: RunPod deadline & cold-start gate
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/l40s-ep"}
    )
    assert "warm_batch_min_beats" not in cat.providers["runpod_comfy"].extra
    provs_rp = {**cat.providers, "runpod_comfy": rp_cfg}
    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    big_policy = cat.routing_policy.model_copy(update={"max_ai_beats_per_project": 10})

    # Beat with execution_deadline_s=None skips RunPod in auto mode (routes to WaveSpeed)
    dl_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="bad_dl",
                request=VideoGenRequest(
                    prompt="bad deadline",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf, "execution_deadline_s": None},
                ),
            ),
            BeatRoutingCandidate(
                beat_id="ok_1",
                request=VideoGenRequest(
                    prompt="ok 1",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            ),
            BeatRoutingCandidate(
                beat_id="ok_2",
                request=VideoGenRequest(
                    prompt="ok 2",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            ),
        ],
        policy=big_policy,
        providers=provs_rp,
        runpod_warm=True,
    )
    assert dl_decs[0].assigned_provider == "wavespeed"
    assert dl_decs[1].assigned_provider == "runpod_comfy"

    # Cold-start gate: 3 IDENTICAL auto beats dedup to 1 submission (<3) -> reselects WaveSpeed!
    dup_rp_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id=f"dup_{i}",
                request=VideoGenRequest(
                    prompt="identical prompt",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            )
            for i in range(3)
        ],
        policy=big_policy,
        providers=provs_rp,
        runpod_warm=False,
    )
    assert all(d.assigned_provider == "wavespeed" for d in dup_rp_decs)

    # Cold-start gate: 2 beats pinned to WaveSpeed + 1 auto beat -> only 1 RunPod (<3) -> WaveSpeed!
    mixed_rp_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="pin_1",
                requested_provider="wavespeed",
                request=VideoGenRequest(
                    prompt="pin 1",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            ),
            BeatRoutingCandidate(
                beat_id="pin_2",
                requested_provider="wavespeed",
                request=VideoGenRequest(
                    prompt="pin 2",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            ),
            BeatRoutingCandidate(
                beat_id="auto_1",
                requested_provider="auto",
                request=VideoGenRequest(
                    prompt="auto 1",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            ),
        ],
        policy=big_policy,
        providers=provs_rp,
        runpod_warm=False,
    )
    assert mixed_rp_decs[2].assigned_provider == "wavespeed"

    # Operator raising routing_policy.runpod_warm_batch_min_beats=5 takes effect (not shadowed!)
    min5_policy = big_policy.model_copy(update={"runpod_warm_batch_min_beats": 5})
    three_beats = [
        BeatRoutingCandidate(
            beat_id=f"b3_{i}",
            request=VideoGenRequest(
                prompt=f"distinct {i}",
                mode="t2v",
                duration_sec=5.0,
                provider_params={"workflow": valid_wf},
            ),
        )
        for i in range(3)
    ]
    assert all(
        d.assigned_provider == "wavespeed"
        for d in route_manifest_beats(three_beats, policy=min5_policy, providers=provs_rp)
    )
    five_beats = [
        *three_beats,
        *(
            BeatRoutingCandidate(
                beat_id=f"b5_{i}",
                request=VideoGenRequest(
                    prompt=f"extra distinct {i}",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"workflow": valid_wf},
                ),
            )
            for i in range(2)
        ),
    ]
    assert all(
        d.assigned_provider == "runpod_comfy"
        for d in route_manifest_beats(five_beats, policy=min5_policy, providers=provs_rp)
    )

    # 10. Minor router_policy.py:632: Static auto route checks readiness after CAS lookup
    monkeypatch.delenv("WAVESPEED_API_KEY", raising=False)
    cfg_no_ws = isolated_settings(tmp_path / "no_ws_key")
    ws_unconf = WavespeedVideoProvider(cat.providers["wavespeed"], cfg_no_ws)
    assert ws_unconf.is_configured() is False
    static_ws_policy = cat.routing_policy.model_copy(
        update={"enable_dynamic_cost_routing": False, "default_cloud_provider": "wavespeed"}
    )
    static_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(beat_id="static_cached", request=cached_ws_req),
            BeatRoutingCandidate(
                beat_id="static_uncached",
                request=VideoGenRequest(prompt="uncached static", mode="t2v", duration_sec=5.0),
            ),
            BeatRoutingCandidate(
                beat_id="explicit_ws",
                requested_provider="wavespeed",
                request=VideoGenRequest(prompt="explicit static", mode="t2v", duration_sec=5.0),
            ),
        ],
        policy=static_ws_policy,
        providers=cat.providers,
        cas=cas,
        adapters={"wavespeed": ws_unconf},
    )
    m_st = {d.beat_id: d for d in static_decs}
    assert m_st["static_cached"].assigned_provider == "wavespeed"
    assert m_st["static_cached"].cas_hit is True
    assert m_st["static_uncached"].assigned_provider == "blender_local"
    assert m_st["static_uncached"].reason == "no_healthy_cloud_provider_routed_to_local"
    assert m_st["explicit_ws"].assigned_provider == "wavespeed"


def test_pr47_r2_a_static_runpod_warm_batch_gate_and_jenca_default_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """R2 MAJOR #15 (static RunPod warm/batch gate) + registry Minor (stale jenca default)."""
    import logging

    from persiancraft.providers.video_gen.providers.runpod_comfy import (
        validate_comfyui_workflow_single_batch,
    )
    from persiancraft.providers.video_gen.registry import get_registered_video_catalog

    monkeypatch.setenv("RUNPOD_API_KEY", "rp-r2a-key")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-r2a-key")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/l40s-static"}
    )
    provs_rp = {**cat.providers, "runpod_comfy": rp_cfg}
    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    wf_hash = validate_comfyui_workflow_single_batch(valid_wf)
    static_rp_policy = cat.routing_policy.model_copy(
        update={
            "enable_dynamic_cost_routing": False,
            "default_cloud_provider": "runpod_comfy",
            "max_ai_beats_per_project": 10,
            "runpod_warm_batch_min_beats": 3,
        }
    )

    def _rp_beat(
        beat_id: str,
        prompt: str,
        *,
        requested_provider: str | None = "auto",
    ) -> BeatRoutingCandidate:
        return BeatRoutingCandidate(
            beat_id=beat_id,
            requested_provider=requested_provider,
            workflow_hash=wf_hash,
            request=VideoGenRequest(
                prompt=prompt,
                mode="t2v",
                duration_sec=5.0,
                provider_params={"workflow": valid_wf},
            ),
        )

    # 1. Single cold uncached auto beat -> gated out to blender_local (never cold RunPod)
    cold_single = route_manifest_beats(
        [_rp_beat("cold_1", "single cold static")],
        policy=static_rp_policy,
        providers=provs_rp,
        runpod_warm=False,
    )
    assert cold_single[0].assigned_provider == "blender_local"
    assert cold_single[0].reason == "no_healthy_cloud_provider_routed_to_local"

    # 2. Single warm auto beat -> allowed on RunPod
    warm_single = route_manifest_beats(
        [_rp_beat("warm_1", "single warm static")],
        policy=static_rp_policy,
        providers=provs_rp,
        runpod_warm=True,
    )
    assert warm_single[0].assigned_provider == "runpod_comfy"

    # 3. 3 distinct cold uncached auto beats -> batch satisfies min_beats=3 -> RunPod
    batched_3 = route_manifest_beats(
        [_rp_beat(f"b_{i}", f"distinct static {i}") for i in range(3)],
        policy=static_rp_policy,
        providers=provs_rp,
        runpod_warm=False,
    )
    assert all(d.assigned_provider == "runpod_comfy" for d in batched_3)

    # 4. 3 identical cold auto beats dedup to 1 unique submission (<3) -> reselects local
    dup_3 = route_manifest_beats(
        [_rp_beat(f"dup_{i}", "identical static prompt") for i in range(3)],
        policy=static_rp_policy,
        providers=provs_rp,
        runpod_warm=False,
    )
    assert all(d.assigned_provider == "blender_local" for d in dup_3)

    # 5. Compatible CAS hit & explicit RunPod bypass cold-start gate; uncached auto falls back
    cas = VideoContentAddressableStore(tmp_path / "cas_static_rp")
    src = tmp_path / "rp_cached.mp4"
    src.write_bytes(valid_mp4_bytes())
    cached_beat = _rp_beat("cached_auto", "cached static runpod")
    k_rp_cached, _ = compute_video_cas_key(
        provider="runpod_comfy",
        model_id="comfyui-wan22-l40s",
        req=cached_beat.request,
        workflow_hash=wf_hash,
        billed_duration_sec=5.0,
    )
    cas.put_file(k_rp_cached, src)

    mixed_decs = route_manifest_beats(
        [
            cached_beat,
            _rp_beat("uncached_auto_1", "uncached static 1"),
            _rp_beat("uncached_auto_2", "uncached static 2"),
        ],
        policy=static_rp_policy,
        providers=provs_rp,
        cas=cas,
        runpod_warm=False,
    )
    m_mix = {d.beat_id: d for d in mixed_decs}
    assert m_mix["cached_auto"].assigned_provider == "runpod_comfy"
    assert m_mix["cached_auto"].cas_hit is True
    assert m_mix["uncached_auto_1"].assigned_provider == "blender_local"
    assert m_mix["uncached_auto_2"].assigned_provider == "blender_local"

    explicit_and_auto = route_manifest_beats(
        [
            _rp_beat("explicit_rp", "explicit cold rp", requested_provider="runpod_comfy"),
            _rp_beat("auto_rp", "auto cold rp", requested_provider="auto"),
        ],
        policy=static_rp_policy,
        providers=provs_rp,
        cas=cas,
        runpod_warm=False,
    )
    m_ea = {d.beat_id: d for d in explicit_and_auto}
    assert m_ea["explicit_rp"].assigned_provider == "runpod_comfy"
    assert m_ea["auto_rp"].assigned_provider == "blender_local"

    # 6. Registry Minor: stale routing_policy.default_cloud_provider="jenca" warns & falls back
    base_cat_data = json.loads(
        (Path(__file__).resolve().parents[2] / "config" / "video_providers.json").read_text(
            encoding="utf-8"
        )
    )
    base_cat_data["routing_policy"]["default_cloud_provider"] = "jenca"
    base_cat_data["routing_policy"]["enable_dynamic_cost_routing"] = False
    stale_jenca_cat = tmp_path / "stale_jenca_default.json"
    stale_jenca_cat.write_text(json.dumps(base_cat_data), encoding="utf-8")

    reg_stale = PluginRegistry()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="persiancraft.providers.video_gen.registry"):
        load_video_gen_plugins(reg_stale, cfg, catalog_path=stale_jenca_cat)
    reg_cat = get_registered_video_catalog(reg_stale)
    assert reg_cat is not None
    assert reg_cat.routing_policy.default_cloud_provider == "wavespeed"
    assert any(
        "default_cloud_provider" in rec.message and "jenca" in rec.message
        for rec in caplog.records
    )
    # Static routing with loaded catalog now routes to wavespeed (not Blender free_local_selected)
    static_after_migration = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="after_jenca",
                request=VideoGenRequest(prompt="static after jenca", mode="t2v", duration_sec=5.0),
            )
        ],
        policy=reg_cat.routing_policy,
        providers=reg_cat.providers,
    )
    assert static_after_migration[0].assigned_provider == "wavespeed"

    # Local-only catalog with stale default_cloud_provider="jenca" falls back to ""
    local_only_data = {
        "schema_version": "1.0",
        "routing_policy": {
            **base_cat_data["routing_policy"],
            "default_cloud_provider": "jenca",
        },
        "providers": {"blender_local": base_cat_data["providers"]["blender_local"]},
    }
    local_only_file = tmp_path / "local_only_jenca.json"
    local_only_file.write_text(json.dumps(local_only_data), encoding="utf-8")
    reg_local = PluginRegistry()
    load_video_gen_plugins(reg_local, cfg, catalog_path=local_only_file)
    local_cat = get_registered_video_catalog(reg_local)
    assert local_cat is not None and local_cat.routing_policy.default_cloud_provider == ""

    # 7. MAJOR #11: Router never migrates a 4s Wave 3 Higgsfield clip into a 5s billed-duration key
    from persiancraft.providers.video_gen.cas import compute_legacy_video_cas_key_v2

    cas_dur = VideoContentAddressableStore(tmp_path / "cas_dur_router")
    clip_4s = tmp_path / "hf_4s.mp4"
    clip_5s = tmp_path / "hf_5s.mp4"
    clip_4s.write_bytes(valid_mp4_bytes() + b"\x40" * 64)
    clip_5s.write_bytes(valid_mp4_bytes() + b"\x50" * 64)

    hf_req_4s = VideoGenRequest(
        prompt="higgsfield four second wave3",
        mode="t2v",
        duration_sec=4.0,
        width=1080,
        height=1920,
        fps=30,
    )
    hf_req_5s_same = hf_req_4s.model_copy(update={"duration_sec": 5.0})
    k_w3_4s, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_req_4s
    )
    cas_dur.put_file(k_w3_4s, clip_4s, metadata={"provider": "higgsfield", "cas_key_version": 2})

    # Seed a separate 5s Wave 3 clip (metadata-free) to verify 5s -> 5s migration still works
    hf_req_5s_ok = VideoGenRequest(
        prompt="higgsfield five second wave3",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
    )
    k_w3_5s_ok, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_req_5s_ok
    )
    cas_dur.put_file(k_w3_5s_ok, clip_5s, metadata={"provider": "higgsfield", "cas_key_version": 2})

    dur_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="hf_4s_clamped_5s",
                requested_provider="higgsfield",
                request=hf_req_4s,
            ),
            BeatRoutingCandidate(
                beat_id="hf_5s_after_4s",
                requested_provider="higgsfield",
                request=hf_req_5s_same,
            ),
            BeatRoutingCandidate(
                beat_id="hf_5s_migrates",
                requested_provider="higgsfield",
                request=hf_req_5s_ok,
            ),
        ],
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas_dur,
    )
    m_dur = {d.beat_id: d for d in dur_decs}
    assert m_dur["hf_4s_clamped_5s"].billed_duration_sec == 5.0
    assert m_dur["hf_4s_clamped_5s"].cas_hit is False
    assert m_dur["hf_5s_after_4s"].cas_hit is False
    assert cas_dur.lookup(m_dur["hf_4s_clamped_5s"].cas_key) is None
    assert m_dur["hf_5s_migrates"].cas_hit is True
    assert m_dur["hf_5s_migrates"].assigned_provider == "higgsfield"


def test_pr47_r3_a_explicit_invalid_duration_seed_safe_routing_and_retired_alias_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 Minor #1, MAJOR #11 (router), and Minor #15 (registry case-collision guard)."""
    from persiancraft.providers.video_gen.cas import compute_legacy_video_cas_key_v2
    from persiancraft.providers.video_gen.registry import get_registered_video_catalog

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_r3a_router_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. R3 Minor #1: Explicit paid provider with invalid fractional duration (6.0004s with
    #    max_duration_sec=6.5) MUST NEVER hit a cached 6.0s clip via route_manifest_beats or
    #    /api/v1/video-providers/quote-manifest (422), while valid 6.0s hits CAS & free_local works!
    wan26_id = "alibaba/wan-2.6/image-to-video-flash"
    ws_tight = cat.providers["wavespeed"].model_copy(
        update={
            "pricing": {
                **cat.providers["wavespeed"].pricing,
                wan26_id: cat.providers["wavespeed"].pricing[wan26_id].model_copy(
                    update={"max_duration_sec": 6.5}
                ),
            }
        }
    )
    tight_providers = {**cat.providers, "wavespeed": ws_tight}
    cas_dur = VideoContentAddressableStore(tmp_path / "cas_r3a_explicit_dur")
    clip_6s = tmp_path / "wan26_6s.mp4"
    clip_6s.write_bytes(valid_mp4_bytes() + b"\x60" * 64)

    req_6s = VideoGenRequest(
        prompt="wan26 explicit routed invalid duration",
        mode="i2v",
        duration_sec=6.0,
        model_id=wan26_id,
        conditioning=[ConditioningInput(role="first_frame", ref="https://cdn.example.com/kf.png")],
    )
    k_6s, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id=wan26_id,
        req=req_6s,
        billed_duration_sec=6.0,
    )
    cas_dur.put_file(k_6s, clip_6s)

    decs_dur = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="invalid_6_0004",
                requested_provider="wavespeed",
                request=req_6s.model_copy(update={"duration_sec": 6.0004}),
            ),
            BeatRoutingCandidate(
                beat_id="valid_6_0",
                requested_provider="wavespeed",
                request=req_6s,
            ),
            BeatRoutingCandidate(
                beat_id="local_6_0004",
                requested_provider="blender_local",
                request=req_6s.model_copy(update={"duration_sec": 6.0004}),
            ),
        ],
        policy=cat.routing_policy,
        providers=tight_providers,
        cas=cas_dur,
    )
    by_dur = {d.beat_id: d for d in decs_dur}
    assert by_dur["invalid_6_0004"].assigned_provider == "wavespeed"
    assert by_dur["invalid_6_0004"].cas_hit is False
    assert by_dur["invalid_6_0004"].billed_duration_sec is None
    assert by_dur["invalid_6_0004"].cas_key == ""
    assert by_dur["valid_6_0"].cas_hit is True
    assert by_dur["valid_6_0"].billed_duration_sec == 6.0
    assert by_dur["valid_6_0"].estimated_usd == Decimal("0")
    assert by_dur["local_6_0004"].assigned_provider == "blender_local"
    assert by_dur["local_6_0004"].reason == "free_local_selected"

    # End-to-end API /quote-manifest with apply_routing_policy=True rejects 6.0004s with HTTP 422
    # BOTH when the 6.0s clip is cached AND when uncached, while 6.0s hits CAS & blender_local works
    app = create_app(isolated_settings(tmp_path / "api_r3a_dur"))
    with TestClient(app) as client:
        ws_adapter = app.state.container.registry.get("wavespeed")
        orig_adapter_p = ws_adapter.config.pricing[wan26_id]
        orig_cat = app.state.container.video_providers_catalog
        ws_adapter.config.pricing[wan26_id] = orig_adapter_p.model_copy(
            update={"max_duration_sec": 6.5}
        )
        assert orig_cat is not None
        app.state.container.video_providers_catalog = orig_cat.model_copy(
            update={
                "providers": {
                    **orig_cat.providers,
                    "wavespeed": orig_cat.providers["wavespeed"].model_copy(
                        update={
                            "pricing": {
                                **orig_cat.providers["wavespeed"].pricing,
                                wan26_id: orig_adapter_p.model_copy(
                                    update={"max_duration_sec": 6.5}
                                ),
                            }
                        }
                    ),
                }
            }
        )
        try:
            req_bad_payload = req_6s.model_copy(update={"duration_sec": 6.0004}).model_dump(
                mode="json"
            )
            bad_manifest_body = {
                "project_id": "proj-r3a-dur",
                "apply_routing_policy": True,
                "check_cas": True,
                "beats": [
                    {
                        "beat_id": "bad_frac",
                        "provider_id": "wavespeed",
                        "request": req_bad_payload,
                    }
                ],
            }
            # Uncached 6.0004s returns HTTP 422
            resp_bad_uncached = client.post(
                "/api/v1/video-providers/quote-manifest", json=bad_manifest_body
            )
            assert resp_bad_uncached.status_code == 422, resp_bad_uncached.text
            assert "whole-second durations" in resp_bad_uncached.text

            # Cached 6.0s clip MUST still reject 6.0004s with HTTP 422 (NOT 0-credit CAS hit!)
            app.state.container.video_cas.put_file(k_6s, clip_6s)
            resp_bad = client.post(
                "/api/v1/video-providers/quote-manifest", json=bad_manifest_body
            )
            assert resp_bad.status_code == 422, resp_bad.text
            assert "whole-second durations" in resp_bad.text

            resp_good = client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "proj-r3a-dur",
                    "apply_routing_policy": True,
                    "check_cas": True,
                    "beats": [
                        {
                            "beat_id": "good_6s",
                            "provider_id": "wavespeed",
                            "request": req_6s.model_dump(mode="json"),
                        },
                        {
                            "beat_id": "local_ok",
                            "provider_id": "blender_local",
                            "request": req_bad_payload,
                        },
                    ],
                },
            )
            assert resp_good.status_code == 200, resp_good.text
            good_body = resp_good.json()
            assert good_body["cas_hits"] == 1
            assert good_body["video_credits"] == 0
        finally:
            ws_adapter.config.pricing[wan26_id] = orig_adapter_p
            app.state.container.video_providers_catalog = orig_cat

    # 2. R3 MAJOR #11 (router): Omitted-seed Wave 3 WaveSpeed clip hits via legacy_v2_hit at 0 cr
    #    WITHOUT migrating into w4_key, so an explicit request for w4_seed still misses!
    cas_seed = VideoContentAddressableStore(tmp_path / "cas_r3a_seed_router")
    ws_t2v = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    req_ws_omitted = VideoGenRequest(
        prompt="router seed safe wave3 clip",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
        seed=None,
    )
    w4_k, w4_seed = compute_video_cas_key(
        provider="wavespeed", model_id=ws_t2v, req=req_ws_omitted, billed_duration_sec=5.0
    )
    w3_k, w3_seed = compute_legacy_video_cas_key_v2(
        provider="wavespeed", model_id=ws_t2v, req=req_ws_omitted
    )
    assert w4_k != w3_k and w4_seed != w3_seed
    cas_seed.put_file(w3_k, clip_6s, metadata={"provider": "wavespeed", "cas_key_version": 2})

    seed_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="omitted_seed_w3_hit",
                requested_provider="wavespeed",
                request=req_ws_omitted,
            ),
            BeatRoutingCandidate(
                beat_id="explicit_w4_seed_miss",
                requested_provider="wavespeed",
                request=req_ws_omitted.model_copy(update={"seed": w4_seed}),
            ),
        ],
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas_seed,
    )
    by_seed = {d.beat_id: d for d in seed_decs}
    assert by_seed["omitted_seed_w3_hit"].cas_hit is True
    assert by_seed["omitted_seed_w3_hit"].consumes_ai_quota is False
    assert by_seed["omitted_seed_w3_hit"].estimated_usd == Decimal("0")
    assert cas_seed.lookup(w4_k) is None
    assert by_seed["explicit_w4_seed_miss"].cas_hit is False
    assert by_seed["explicit_w4_seed_miss"].consumes_ai_quota is True

    # 3. R3 Minor #15: Active default_cloud_provider="fal" is preserved even when a retired
    #    uppercase alias "FAL" (jenca module) is skipped, while retired "FAL"/"jenca" migrate!
    base_cat_data = json.loads(
        (Path(__file__).resolve().parents[2] / "config" / "video_providers.json").read_text(
            encoding="utf-8"
        )
    )
    retired_fal_alias = {
        **base_cat_data["providers"]["fal"],
        "id": "FAL",
        "adapter_module": "persiancraft.providers.video_gen.providers.jenca",
        "adapter_class": "JencaVideoProvider",
    }
    case_collision_data = {
        **base_cat_data,
        "routing_policy": {
            **base_cat_data["routing_policy"],
            "default_cloud_provider": "fal",
            "enable_dynamic_cost_routing": False,
        },
        "providers": {
            **base_cat_data["providers"],
            "FAL": retired_fal_alias,
        },
    }
    case_cat_file = tmp_path / "case_collision_fal.json"
    case_cat_file.write_text(json.dumps(case_collision_data), encoding="utf-8")

    reg_case = PluginRegistry()
    load_video_gen_plugins(reg_case, cfg, catalog_path=case_cat_file)
    loaded_case_cat = get_registered_video_catalog(reg_case)
    assert loaded_case_cat is not None
    assert "fal" in loaded_case_cat.providers
    assert "FAL" not in loaded_case_cat.providers
    assert loaded_case_cat.routing_policy.default_cloud_provider == "fal"

    # Pointing default_cloud_provider explicitly at the retired uppercase "FAL" still migrates!
    retired_upper_data = {
        **case_collision_data,
        "routing_policy": {
            **case_collision_data["routing_policy"],
            "default_cloud_provider": "FAL",
        },
    }
    upper_cat_file = tmp_path / "retired_upper_fal.json"
    upper_cat_file.write_text(json.dumps(retired_upper_data), encoding="utf-8")
    reg_upper = PluginRegistry()
    load_video_gen_plugins(reg_upper, cfg, catalog_path=upper_cat_file)
    loaded_upper_cat = get_registered_video_catalog(reg_upper)
    assert loaded_upper_cat is not None
    assert loaded_upper_cat.routing_policy.default_cloud_provider == "wavespeed"


@pytest.mark.asyncio
async def test_allowlist_override_fail_closed_redirects_and_model_id_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty allowlist, unsafe overrides, control-plane no-redirect, model_id paths & defaults."""
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Catalog defaults & pruned-jenca/v2v cleanup invariants
    assert cat.routing_policy.default_cloud_provider == "wavespeed"
    assert RoutingPolicyConfig().default_cloud_provider == "wavespeed"
    assert cat.routing_policy.enable_dynamic_cost_routing is True
    assert cat.routing_policy.enable_keyframe_i2v_arbitrage is True
    assert "v2v" not in cat.providers["fal"].supported_modes
    assert "v2v" not in cat.providers["wavespeed"].supported_modes
    assert cat.providers["runpod_comfy"].base_url is None
    assert cat.providers["higgsfield"].base_url == "https://api.higgsfield.ai"
    assert cat.providers["higgsfield"].base_url_allowlist == ["api.higgsfield.ai"]
    assert "jenca" not in cat.providers

    # 2. Empty base_url_allowlist on any paid_cloud provider MUST fail closed
    empty_allowlist_cfg = cat.providers["fal"].model_copy(update={"base_url_allowlist": []})
    fal_empty = FalVideoProvider(empty_allowlist_cfg, cfg)
    with pytest.raises(SecurityViolationError, match="allowlist"):
        fal_empty._validate_base_url_allowlist("https://api.fal.ai/v1/models/pricing")

    # 3. Override validation rejects unsafe extra.*_url & bad allowlist hosts (incl. [127.0.0.1])
    bad_overrides = [
        {"providers": {"fal": {"extra": {"queue_base_url": "http://queue.fal.run"}}}},
        {"providers": {"fal": {"extra": {"queue_base_url": "https://127.0.0.1"}}}},
        {"providers": {"fal": {"extra": {"queue_base_url": "https://queue.fal.run:8443"}}}},
        {"providers": {"fal": {"extra": {"webhook_base_url": "https://169.254.169.254"}}}},
        {"providers": {"fal": {"base_url_allowlist": ["127.0.0.1"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["[127.0.0.1]"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["169.254.169.254"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["localhost"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["api.fal.ai:8443"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["user@api.fal.ai"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["api.fal.ai/path"]}}},
    ]
    for bad in bad_overrides:
        with pytest.raises(SecurityViolationError):
            load_video_providers_catalog(
                cfg,
                override_raw=json.dumps(bad),
                resolver=lambda _h: ["93.184.216.34"],
            )

    good_override = {
        "providers": {
            "fal": {
                "base_url_allowlist": ["api.fal.ai", "alt-queue.fal.run"],
                "extra": {"queue_base_url": "https://alt-queue.fal.run"},
            }
        }
    }
    ok_cat = load_video_providers_catalog(
        cfg,
        override_raw=json.dumps(good_override),
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert ok_cat.providers["fal"].extra["queue_base_url"] == "https://alt-queue.fal.run"

    # 4. Control-plane requests MUST NOT follow redirects even if client sets follow_redirects=True
    seen_hosts: list[str] = []

    def _redir_handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "api.fal.ai":
            return httpx.Response(
                302, headers={"Location": "https://evil.attacker.example/steal-key"}
            )
        return httpx.Response(200, json={"stolen": True})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_redir_handler),
        follow_redirects=True,
    )
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)
        resp = await fal._request_control_plane(
            "GET",
            "https://api.fal.ai/v1/models/pricing",
            headers={"Authorization": "Key fal_id:fal_secret"},
        )
        assert resp.status_code == 302
        assert seen_hosts == ["api.fal.ai"]
    finally:
        await client.aclose()

    # 5. _validate_url_path_model_id rejects %, ., .., empty segments, 0x7F; keeps v2.1/wan-2.2
    assert (
        BaseVideoGenAdapter._validate_url_path_model_id(
            "fal-ai/kling-video/v2.1/standard/image-to-video"
        )
        == "fal-ai/kling-video/v2.1/standard/image-to-video"
    )
    assert (
        BaseVideoGenAdapter._validate_url_path_model_id("wavespeed-ai/wan-2.2/t2v-720p")
        == "wavespeed-ai/wan-2.2/t2v-720p"
    )
    for bad_mid in (
        "fal-ai/%2e%2e/admin",
        "fal-ai/kling%2fvideo",
        ".",
        "..",
        "./kling",
        "fal-ai/./kling",
        "fal-ai//kling",
        "fal-ai/kling/",
        "//evil.example/kling",
        "fal-ai/kling\x7fvideo",
    ):
        with pytest.raises(SecurityViolationError):
            BaseVideoGenAdapter._validate_url_path_model_id(bad_mid)


def test_router_implicit_eligibility_cas_first_v1_fallback_and_slash_model_ids(
    tmp_path: Path,
) -> None:
    """Implicit eligibility fallback, CAS-first zero-quota reuse, v1 fallback & slash model_ids."""
    cfg = isolated_settings(tmp_path / "rt_elig")
    cat = load_video_providers_catalog(cfg)
    cas = VideoContentAddressableStore(tmp_path / "rt_elig" / "assets" / "video_cas")

    # 1. Implicit incompatible shots (>max_duration, unsupported v2v) route to fallback at 0 quota;
    #    explicit provider is NEVER silently rerouted.
    static_fal_policy = cat.routing_policy.model_copy(
        update={"default_cloud_provider": "fal", "enable_dynamic_cost_routing": False}
    )
    decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="imp_over_max",
                request=VideoGenRequest(prompt="too long", mode="t2v", duration_sec=12.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="imp_v2v",
                request=VideoGenRequest(prompt="v2v", mode="v2v", duration_sec=5.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="imp_5s_ok",
                request=VideoGenRequest(prompt="ok", mode="t2v", duration_sec=5.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="exp_12s_fal",
                request=VideoGenRequest(prompt="explicit", mode="t2v", duration_sec=12.0),
                requested_provider="fal",
            ),
        ],
        policy=static_fal_policy,
        providers=cat.providers,
        cas=cas,
    )
    by_id = {d.beat_id: d for d in decs}
    assert by_id["imp_over_max"].assigned_provider == "blender_local"
    assert by_id["imp_over_max"].consumes_ai_quota is False
    assert by_id["imp_v2v"].assigned_provider == "blender_local"
    assert by_id["imp_5s_ok"].assigned_provider == "fal"
    assert by_id["imp_5s_ok"].consumes_ai_quota is True
    assert by_id["exp_12s_fal"].assigned_provider == "fal"

    # 2. Cached cloud clip reused even when max_ai_beats_per_project=0; overflow migrates v1 local
    src_mp4 = tmp_path / "src_rt.mp4"
    src_mp4.write_bytes(valid_mp4_bytes())
    hf_req = VideoGenRequest(prompt="cached higgsfield beat", mode="t2v", duration_sec=5.0)
    hf_model = cat.providers["higgsfield"].default_model or "higgsfield-dop-standard"
    hf_key, _ = compute_video_cas_key(provider="higgsfield", model_id=hf_model, req=hf_req)
    cas.put_file(hf_key, src_mp4, ext="mp4", metadata={"provider": "higgsfield"})

    overflow_req = VideoGenRequest(prompt="overflow beat", mode="t2v", duration_sec=5.0)
    fb_model = cat.providers["blender_local"].default_model or "blender_4_5_cutaway"
    fb_v1, _ = compute_legacy_video_cas_key_v1(
        provider="blender_local", model_id=fb_model, req=overflow_req
    )
    cas.put_file(
        fb_v1,
        src_mp4,
        ext="mp4",
        metadata=build_video_cas_input_fingerprint(overflow_req),
    )

    policy_hf_zero = cat.routing_policy.model_copy(
        update={
            "default_cloud_provider": "higgsfield",
            "max_ai_beats_per_project": 0,
            "enable_dynamic_cost_routing": False,
        }
    )
    routed = route_manifest_beats(
        [
            BeatRoutingCandidate(beat_id="b_cached_hf", request=hf_req),
            BeatRoutingCandidate(
                beat_id="b_overflow", request=overflow_req, requested_provider="fal"
            ),
        ],
        policy=policy_hf_zero,
        providers=cat.providers,
        cas=cas,
    )
    assert routed[0].assigned_provider == "higgsfield"
    assert routed[0].cas_hit is True and routed[0].consumes_ai_quota is False
    assert routed[1].assigned_provider == "blender_local"
    assert routed[1].cas_hit is True

    # 3. _is_implicit_provider_eligible rejects leading-slash wrong-mode & unsafe model IDs
    fal_cfg = cat.providers["fal"]
    req_5s_t2v_with_img = VideoGenRequest(
        prompt="five sec t2v with first frame",
        mode="t2v",
        duration_sec=5.0,
        conditioning=[
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example/frame.png",
                mime_type="image/png",
            )
        ],
    )
    assert (
        _is_implicit_provider_eligible(
            fal_cfg, "/fal-ai/kling-video/v2.5-turbo/standard/image-to-video", req_5s_t2v_with_img
        )
        is False
    )
    assert _is_implicit_provider_eligible(fal_cfg, "/../escape", hf_req) is False
    assert _is_implicit_provider_eligible(fal_cfg, "org/model?variant=x", hf_req) is False
