"""persiancraft-cli: standalone operational & Day-1 ElevenLabs smoke-test CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from persiancraft.core.container import build_container
from persiancraft.core.domain import PluginKind
from persiancraft.core.governor import probe_resources
from persiancraft.core.ledger import estimate_sfx_credits, estimate_tts_credits
from persiancraft.core.settings import Settings


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="persiancraft", description="PersianCraft Studio standalone CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Initialize SQLite WAL database and print schema version")
    sub.add_parser("health", help="Print system resources, plugins health, and credit caps")
    sub.add_parser("plugins", help="List all registered plugins across all 9 contracts")
    sub.add_parser("backup-db", help="Run online SQLite WAL backup")

    est = sub.add_parser("estimate", help="Estimate ElevenLabs TTS & SFX credits")
    est.add_argument("--text", default="", help="Text to estimate TTS credits for")
    est.add_argument("--model", default="eleven_v4_turbo", help="ElevenLabs model ID")
    est.add_argument("--sfx-sec", type=float, default=None, help="Manual SFX duration in seconds")
    est.add_argument("--promo", type=float, default=1.0, help="Promo multiplier (e.g. 0.5)")

    smoke = sub.add_parser(
        "smoke-test-elevenlabs",
        help="Run a tiny 20-char live ElevenLabs REST call to verify character-cost & format",
    )
    smoke.add_argument(
        "--voice-id", required=True, help="Target ElevenLabs voice ID (Infinity/IVC)"
    )
    smoke.add_argument("--text", default="سلام دنیا، تست کوتاه فارسی.", help="Short test text")

    args = parser.parse_args(argv)
    container = build_container(Settings())

    if args.cmd == "init-db":
        _print_json(
            {
                "db_path": str(container.settings.resolved_db_path()),
                "schema_version": container.db.get_schema_version(),
            }
        )
        return 0

    if args.cmd == "health":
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

    if args.cmd == "plugins":
        _print_json([m.model_dump() for m in container.registry.list_manifests()])
        return 0

    if args.cmd == "backup-db":
        path = container.db.online_backup(container.settings.resolved_backups_dir())
        _print_json({"backup_path": str(path), "size_bytes": path.stat().st_size})
        return 0

    if args.cmd == "estimate":
        out: dict[str, Any] = {"promo_mult": args.promo}
        if args.text:
            out["tts_credits"] = estimate_tts_credits(
                args.text, args.model, promo_mult=args.promo
            )
            out["char_count"] = len(args.text)
            out["model_id"] = args.model
        if args.sfx_sec is not None:
            out["sfx_credits"] = estimate_sfx_credits(args.sfx_sec, promo_mult=args.promo)
        _print_json(out)
        return 0

    if args.cmd == "smoke-test-elevenlabs":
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
        voice_plugin: Any = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest")
        res = asyncio.run(
            voice_plugin.smoke_test_live(api_key=api_key, voice_id=args.voice_id, text=args.text)
        )
        _print_json(res)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
