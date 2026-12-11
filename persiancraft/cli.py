"""persiancraft-cli: standalone operational & Day-1 ElevenLabs smoke-test CLI."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Callable
from typing import Any

from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import PluginKind
from persiancraft.core.governor import probe_resources
from persiancraft.core.ledger import (
    CreditGovernorError,
    estimate_music_credits,
    estimate_scribe_cost_usd,
    estimate_sfx_credits,
    estimate_tts_credits,
)
from persiancraft.core.persian_tones import list_tone_presets
from persiancraft.core.security import redact_secrets
from persiancraft.core.settings import Settings
from persiancraft.providers.voice.elevenlabs_rest import validate_voice_id


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persiancraft", description="PersianCraft Studio standalone CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Initialize SQLite WAL database and print schema version")
    sub.add_parser("health", help="Print system resources, plugins health, and credit caps")
    sub.add_parser("plugins", help="List all registered plugins across all 9 contracts")
    sub.add_parser("backup-db", help="Run online SQLite WAL backup")
    sub.add_parser("tones", help="List all 5 calibrated Persian tone presets")

    est = sub.add_parser("estimate", help="Estimate ElevenLabs TTS, SFX, Music & Scribe costs")
    est.add_argument("--text", default="", help="Text to estimate TTS credits for")
    est.add_argument("--model", default="eleven_v4_turbo", help="ElevenLabs model ID")
    est.add_argument("--sfx-sec", type=float, default=None, help="Manual SFX duration in seconds")
    est.add_argument("--music-sec", type=float, default=None, help="Music v2.5 duration in seconds")
    est.add_argument("--scribe-sec", type=float, default=None, help="Scribe v3 audio duration (s)")
    est.add_argument("--promo", type=float, default=1.0, help="Promo multiplier (e.g. 0.5)")

    smoke = sub.add_parser(
        "smoke-test-elevenlabs",
        help="Run a tiny <=200-char live ElevenLabs REST call guarded by CreditLedger",
    )
    smoke.add_argument(
        "--voice-id", required=True, help="Target ElevenLabs voice ID (Infinity/IVC)"
    )
    smoke.add_argument("--text", default="سلام دنیا، تست کوتاه فارسی.", help="Short test text")
    smoke.add_argument(
        "--allow-legacy",
        action="store_true",
        help="Allow deprecated pre-Dec-31 legacy default voice IDs",
    )
    return parser


def _cmd_init_db(container: StudioContainer, _args: argparse.Namespace) -> int:
    _print_json(
        {
            "db_path": str(container.settings.resolved_db_path()),
            "schema_version": container.db.get_schema_version(),
        }
    )
    return 0


def _cmd_health(container: StudioContainer, _args: argparse.Namespace) -> int:
    snap = probe_resources(container.settings.resolved_data_dir())
    _print_json(
        {
            "runtime_profile": container.settings.runtime_profile,
            "resources": snap.to_dict(),
            "birefnet_allowed": container.governor.can_run_birefnet(snap),
            "kill_switch": container.ledger.is_kill_switch_active(),
            "daily_credits_used": container.ledger.daily_spent_or_reserved(),
            "daily_credit_cap": container.settings.daily_credit_cap,
            "plugins_health": container.registry.healthcheck_all(),
        }
    )
    return 0


def _cmd_plugins(container: StudioContainer, _args: argparse.Namespace) -> int:
    _print_json([m.model_dump() for m in container.registry.list_manifests()])
    return 0


def _cmd_backup_db(container: StudioContainer, _args: argparse.Namespace) -> int:
    path = container.db.online_backup(container.settings.resolved_backups_dir())
    _print_json({"backup_path": str(path), "size_bytes": path.stat().st_size})
    return 0


def _cmd_tones(_container: StudioContainer, _args: argparse.Namespace) -> int:
    _print_json([preset.model_dump() for preset in list_tone_presets()])
    return 0


def _cmd_estimate(_container: StudioContainer, args: argparse.Namespace) -> int:
    out: dict[str, Any] = {"promo_mult": args.promo}
    if args.text:
        out["tts_credits"] = estimate_tts_credits(args.text, args.model, promo_mult=args.promo)
        out["char_count"] = len(args.text)
        out["model_id"] = args.model
    if args.sfx_sec is not None:
        out["sfx_credits"] = estimate_sfx_credits(args.sfx_sec, promo_mult=args.promo)
    if args.music_sec is not None:
        out["music_credits"] = estimate_music_credits(args.music_sec, promo_mult=args.promo)
    if args.scribe_sec is not None:
        out["scribe_cost_usd"] = estimate_scribe_cost_usd(args.scribe_sec)
    _print_json(out)
    return 0


def _cmd_smoke_test_elevenlabs(container: StudioContainer, args: argparse.Namespace) -> int:
    max_chars = min(200, container.settings.max_chars_per_request)
    if len(args.text) > max_chars:
        print(
            f"ERROR: smoke-test text length ({len(args.text)}) exceeds limit ({max_chars}).",
            file=sys.stderr,
        )
        return 2

    try:
        validate_voice_id(args.voice_id, allow_legacy=bool(getattr(args, "allow_legacy", False)))
    except ValueError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2

    api_key = container.settings.get_elevenlabs_api_key()
    if not api_key:
        print(
            "ERROR: No ElevenLabs API key found. Set PERSIANCRAFT_ELEVENLABS_API_KEY "
            "or provide systemd credential 'elevenlabs_api_key'.",
            file=sys.stderr,
        )
        return 2

    if container.ledger.is_kill_switch_active():
        print("ERROR: synthesis_kill_switch is active.", file=sys.stderr)
        return 3

    model_id = "eleven_v4_turbo"
    est_credits = estimate_tts_credits(args.text, model_id)
    try:
        reservation_id = container.ledger.reserve(
            project_id="cli_smoke_test",
            block_hash="smoke_test_elevenlabs",
            provider="elevenlabs_rest",
            model_id=model_id,
            est_credits=est_credits,
            char_count=len(args.text),
        )
    except CreditGovernorError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 3

    committed = False
    try:
        voice_plugin: Any = container.registry.resolve(
            PluginKind.VOICE, "elevenlabs_rest", strict=True
        )
        res = asyncio.run(
            voice_plugin.smoke_test_live(api_key=api_key, voice_id=args.voice_id, text=args.text)
        )
        if res.get("ok"):
            char_cost = res.get("character_cost")
            actual = (
                int(char_cost)
                if isinstance(char_cost, int) and char_cost >= 0
                else est_credits
            )
            container.ledger.commit(reservation_id, actual)
            committed = True
        else:
            container.ledger.release(reservation_id)
        _print_json(res)
        return 0 if res.get("ok") else 4
    except BaseException as exc:
        if not committed:
            with contextlib.suppress(CreditGovernorError):
                container.ledger.release(reservation_id)
        if not isinstance(exc, Exception):
            raise
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 4


_COMMAND_HANDLERS: dict[str, Callable[[StudioContainer, argparse.Namespace], int]] = {
    "init-db": _cmd_init_db,
    "health": _cmd_health,
    "plugins": _cmd_plugins,
    "backup-db": _cmd_backup_db,
    "tones": _cmd_tones,
    "estimate": _cmd_estimate,
    "smoke-test-elevenlabs": _cmd_smoke_test_elevenlabs,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.cmd)
    if handler is None:
        return 1
    container = build_container(Settings())
    return handler(container, args)


if __name__ == "__main__":
    raise SystemExit(main())
