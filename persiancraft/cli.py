"""persiancraft-cli: standalone operational & Day-1 ElevenLabs smoke-test CLI."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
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
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.core.settings import Settings
from persiancraft.pipeline.media_qa import verify_receipt
from persiancraft.pipeline.preview_queue import (
    DEFAULT_STALE_MAX_AGE_SECONDS,
    PreviewQueueWorker,
    purge_stale_files,
)
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.render.cdp_ffmpeg import (
    _validate_contact_sheet,
    _validate_preview_timestamps,
)
from persiancraft.providers.voice.elevenlabs_rest import validate_voice_id


def _print_json(data: Any) -> None:
    print(json.dumps(redact_value(data), ensure_ascii=False, indent=2))


def _close_container_sync(container: StudioContainer) -> None:
    """Close StudioContainer resources cleanly from synchronous CLI exit path."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        with contextlib.suppress(Exception):
            asyncio.run(container.aclose())
        return
    close_all = getattr(container.db, "close_all", None)
    if callable(close_all):
        with contextlib.suppress(Exception):
            close_all()


# Pipeline errors that mean "spending is blocked" map to exit code 3, like CreditGovernorError.
_SPEND_BLOCK_CODES: frozenset[str] = frozenset(
    {"preflight_rejected", "expected_max_credits_exceeded", "kill_switch_active"}
)


# QA failures are exit 4 even though the pipeline reports them as HTTP 422.
_QA_FAILURE_CODES: frozenset[str] = frozenset({"qa_critic_failed", "media_qa_failed"})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persiancraft",
        description="PersianCraft Studio standalone CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit codes:\n"
            "  0  success (render --execute: QA passed; dry runs/previews: the command ran)\n"
            "  2  invalid arguments or missing configuration (fix the input)\n"
            "  3  spend blocked: kill switch, credit cap, budget or credit governor\n"
            "  4  pipeline or QA failure (read the printed error; do not report success)\n"
            "agent guide: AGENTS.md and persiancraft/agent_docs/agent_workflow.md"
        ),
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

    rnd = sub.add_parser(
        "render",
        help="Plan, preview, or execute a project render via ModularPipelineRunner + CDP",
    )
    rnd.add_argument("--project", required=True, help="Target project ID")
    rnd.add_argument(
        "--aspect",
        choices=("9:16", "16:9", "1:1", "4:5"),
        default=None,
        help="Optional output canvas aspect ratio override (default: keep project aspect ratio)",
    )
    rnd.add_argument(
        "--execute",
        action="store_true",
        help="Execute live Chromium CDP + FFmpeg render to MP4",
    )
    rnd.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and validate render bundle without paid synthesis or Chromium execution",
    )
    rnd.add_argument(
        "--preview-frames",
        default=None,
        help="Comma-separated millisecond timestamps to render as preview frames (e.g. 0,1500)",
    )
    rnd.add_argument(
        "--contact-sheet",
        default=None,
        help="Render a contact sheet grid <cols>x<rows> (e.g. 3x2)",
    )
    rnd.add_argument(
        "--output",
        default=None,
        help="Optional output file or directory path for MP4, preview frames, or contact sheet",
    )
    rnd.add_argument(
        "--expected-max-credits",
        type=int,
        default=0,
        help="Maximum ElevenLabs credits authorized for live synthesis (default: 0)",
    )
    rnd.add_argument("--job-id", default=None, help="Optional explicit job ID")

    pw = sub.add_parser(
        "preview-worker",
        help="Run the split preview render queue worker (consumes FileQueuePreviewDispatcher jobs)",
    )
    pw.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued preview job (if available) and exit",
    )
    pw.add_argument(
        "--poll-ms",
        type=int,
        default=150,
        help="Polling interval in milliseconds when idle (default: 150)",
    )
    pw.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Optional maximum number of jobs to process before exiting",
    )
    pw.add_argument(
        "--queue-dir",
        default=None,
        help="Optional preview queue directory (default: <data_dir>/preview_queue)",
    )
    pw.add_argument(
        "--purge-stale-seconds",
        type=float,
        default=DEFAULT_STALE_MAX_AGE_SECONDS,
        help="Purge stale queue files older than this many seconds (default: 3600)",
    )

    vr = sub.add_parser(
        "verify-receipt",
        help="Verify a post-render qa_receipt.json against its SHA-256 and rendered artifact",
    )
    vr.add_argument("receipt_path", help="Path to qa_receipt.json")
    vr.add_argument(
        "--expected-artifact",
        default=None,
        help="Optional expected rendered artifact path that the receipt must reference",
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


def _cmd_render(container: StudioContainer, args: argparse.Namespace) -> int:
    if args.dry_run and args.execute:
        print("ERROR: Cannot combine --dry-run and --execute.", file=sys.stderr)
        return 2
    if args.expected_max_credits < 0:
        print("ERROR: --expected-max-credits must be >= 0.", file=sys.stderr)
        return 2

    is_preview = bool(args.preview_frames or args.contact_sheet)
    validated_preview_ms: list[int] = []
    validated_sheet: str | None = None
    if is_preview:
        try:
            validated_preview_ms = _validate_preview_timestamps(args.preview_frames)
            validated_sheet = _validate_contact_sheet(args.contact_sheet)
        except ValueError as exc:
            print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
            return 2

    async def _run_render() -> int:
        try:
            runner = ModularPipelineRunner(container)
            if is_preview:
                plan = await runner.run(
                    args.project,
                    PipelineRunOptions(
                        dry_run=True,
                        execute_render=False,
                        aspect_ratio=args.aspect,
                        job_id=args.job_id,
                    ),
                )
                canvas = plan.render_bundle.get("canvas", {})
                default_out = (
                    container.settings.resolved_data_dir()
                    / "renders"
                    / args.project
                    / plan.job_id
                    / ("contact_sheet.jpg" if validated_sheet else "preview.jpg")
                )
                out_path = Path(args.output) if args.output else default_out
                if args.dry_run:
                    _print_json(
                        {
                            "ok": True,
                            "mode": "preview_dry_run",
                            "project_id": plan.project_id,
                            "job_id": plan.job_id,
                            "aspect": plan.composition_graph.aspect_ratio,
                            "width": canvas.get("width"),
                            "height": canvas.get("height"),
                            "fps": canvas.get("fps"),
                            "dry_run": True,
                            "preview_frames": validated_preview_ms,
                            "contact_sheet": validated_sheet,
                            "output_path": str(out_path),
                            "theme_pack": plan.render_bundle.get("theme_pack"),
                            "beats_count": len(plan.render_bundle.get("beats", [])),
                        }
                    )
                    return 0

                render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
                preview_res = await asyncio.to_thread(
                    render_plugin.execute_preview_frames,
                    plan.render_bundle,
                    out_path,
                    preview_frames=validated_preview_ms or None,
                    contact_sheet=validated_sheet,
                    assets_root=container.settings.resolved_assets_dir(),
                )
                _print_json(
                    {
                        "ok": True,
                        "mode": "preview",
                        "project_id": plan.project_id,
                        "job_id": plan.job_id,
                        "aspect": plan.composition_graph.aspect_ratio,
                        "width": canvas.get("width"),
                        "height": canvas.get("height"),
                        "dry_run": False,
                        **preview_res,
                    }
                )
                return 0

            effective_dry_run = not bool(args.execute)
            result = await runner.run(
                args.project,
                PipelineRunOptions(
                    dry_run=effective_dry_run,
                    execute_render=bool(args.execute),
                    aspect_ratio=args.aspect,
                    expected_max_credits=args.expected_max_credits,
                    job_id=args.job_id,
                ),
            )
            render_manifest = result.render_bundle.get("render_manifest", {})
            output_mp4 = render_manifest.get("output_mp4")
            output_bytes = int(render_manifest.get("output_bytes") or 0)

            if args.execute and args.output and isinstance(output_mp4, str) and output_mp4:
                src_mp4 = Path(output_mp4).resolve()
                dst_mp4 = Path(args.output).resolve()
                if src_mp4.is_file() and src_mp4 != dst_mp4:
                    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_mp4, dst_mp4)
                    output_mp4 = str(dst_mp4)
                    output_bytes = dst_mp4.stat().st_size

            canvas = result.render_bundle.get("canvas", {})
            _print_json(
                {
                    "ok": bool(result.qa_passed),
                    "mode": "execute" if args.execute else "dry_run",
                    "project_id": result.project_id,
                    "job_id": result.job_id,
                    "aspect": result.composition_graph.aspect_ratio,
                    "width": canvas.get("width"),
                    "height": canvas.get("height"),
                    "fps": canvas.get("fps"),
                    "final_stage": result.final_stage.value,
                    "dry_run": result.dry_run,
                    "executed": bool(render_manifest.get("executed", False)),
                    "qa_passed": result.qa_passed,
                    "blocks_total": result.blocks_total,
                    "blocks_cached": result.blocks_cached,
                    "blocks_synthesized": result.blocks_synthesized,
                    "credits_estimated": result.credits_estimated,
                    "credits_spent": result.credits_spent,
                    "beats_count": len(result.render_bundle.get("beats", [])),
                    "theme_pack": result.render_bundle.get("theme_pack"),
                    "output_mp4": output_mp4,
                    "output_bytes": output_bytes,
                    "output_paths": result.render_bundle.get("output_paths", {}),
                }
            )
            return 0 if result.qa_passed else 4
        finally:
            await container.aclose()

    try:
        return asyncio.run(_run_render())
    except CreditGovernorError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 3
    except PipelineExecutionError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        if exc.code in _SPEND_BLOCK_CODES:
            return 3
        if exc.code in _QA_FAILURE_CODES:
            return 4
        return 2 if exc.status_code in (400, 404, 422) else 4
    except ValueError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 4


def _cmd_preview_worker(container: StudioContainer, args: argparse.Namespace) -> int:
    if args.poll_ms < 10:
        print("ERROR: --poll-ms must be >= 10.", file=sys.stderr)
        return 2
    if args.max_jobs is not None and args.max_jobs < 1:
        print("ERROR: --max-jobs must be >= 1.", file=sys.stderr)
        return 2
    if args.purge_stale_seconds < 0:
        print("ERROR: --purge-stale-seconds must be >= 0.", file=sys.stderr)
        return 2

    queue_dir = (
        Path(args.queue_dir)
        if args.queue_dir
        else (container.settings.resolved_data_dir() / "preview_queue")
    )

    async def _run_worker() -> int:
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        purged = await asyncio.to_thread(
            purge_stale_files,
            worker.queue_dir,
            max_age_seconds=args.purge_stale_seconds,
        )
        if args.once:
            did_work = await worker.process_once()
            _print_json(
                {
                    "ok": True,
                    "mode": "once",
                    "queue_dir": str(worker.queue_dir),
                    "processed": 1 if did_work else 0,
                    "purged": purged,
                }
            )
            return 0

        processed = await worker.run_forever(
            poll_ms=args.poll_ms,
            max_jobs=args.max_jobs,
            purge_stale_seconds=args.purge_stale_seconds,
        )
        _print_json(
            {
                "ok": True,
                "mode": "loop",
                "queue_dir": str(worker.queue_dir),
                "processed": processed,
                "purged": purged,
            }
        )
        return 0

    try:
        return asyncio.run(_run_worker())
    except KeyboardInterrupt:
        return 0
    except ValueError as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 4


def _cmd_verify_receipt(_container: StudioContainer, args: argparse.Namespace) -> int:
    receipt_path = Path(args.receipt_path)
    expected_artifact = Path(args.expected_artifact) if args.expected_artifact else None
    ok, problems = verify_receipt(receipt_path, expected_artifact=expected_artifact)
    _print_json(
        {
            "ok": ok,
            "problems": problems,
            "receipt_path": str(receipt_path),
        }
    )
    return 0 if ok else 4


_COMMAND_HANDLERS: dict[str, Callable[[StudioContainer, argparse.Namespace], int]] = {
    "init-db": _cmd_init_db,
    "health": _cmd_health,
    "plugins": _cmd_plugins,
    "backup-db": _cmd_backup_db,
    "tones": _cmd_tones,
    "estimate": _cmd_estimate,
    "smoke-test-elevenlabs": _cmd_smoke_test_elevenlabs,
    "render": _cmd_render,
    "preview-worker": _cmd_preview_worker,
    "verify-receipt": _cmd_verify_receipt,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.cmd)
    if handler is None:
        return 1
    container = build_container(Settings())
    try:
        return handler(container, args)
    finally:
        _close_container_sync(container)


if __name__ == "__main__":
    raise SystemExit(main())
