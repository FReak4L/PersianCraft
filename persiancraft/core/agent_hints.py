"""Actionable next-step hints for error codes, shared by the MCP server, API and CLI.

Weak and strong models alike recover faster when an error says exactly what to do next.
"""

from __future__ import annotations

from typing import Any

ERROR_HINTS: dict[str, str] = {
    "hero_approval_required": (
        "Call preview_contact_sheet(project_id), check the image, then call "
        "approve_and_render(project_id, approve_hero=true, contact_sheet_path=<returned "
        "contact_sheet_path>)."
    ),
    "contact_sheet_required": (
        "Call preview_contact_sheet(project_id) first and pass the returned "
        "contact_sheet_path; it must be an existing file inside the studio data directory."
    ),
    "expected_max_credits_exceeded": (
        "Run estimate_credits(project_id). If the user accepts the cost, retry with "
        "expected_max_credits >= credits_estimated."
    ),
    "linter_failed": (
        "Run project_lint(project_id), fix every issue with severity ERROR (see rule_id and "
        "message), save with project_create_or_update, and retry."
    ),
    "qa_critic_failed": (
        "Read details.issues, fix the project (contrast, safe zones, caption length), lint "
        "again and retry. Do not report success."
    ),
    "validation_error": (
        "The input does not match the schema; fix the fields named in the message. Prefer "
        "video_md over spec_json (see resource persiancraft://docs/video-md)."
    ),
    "invalid_input": (
        "Fix the parameter named in the message. Use catalog_list to see valid capsule, "
        "tone and scene ids."
    ),
    "project_not_found": (
        "Create the project with project_create_or_update first, or check the project_id."
    ),
    "beat_not_found": (
        "Check beat_id against the project's beats (call project_lint or inspect video_md)."
    ),
    "project_revision_conflict": (
        "The project changed concurrently; reload it and retry rework_beat "
        "with the latest updated_at."
    ),
    "invalid_aspect_ratio": "Use one of: 9:16, 16:9, 1:1, 4:5.",
    "invalid_aspect_ratios": "Pass a non-empty list using only: 9:16, 16:9, 1:1, 4:5.",
    "kill_switch_active": ("Spending is disabled by the operator. Do not retry; tell the user."),
    "quota_cap_exceeded": ("The credit cap is reached. Do not retry today; tell the user."),
    "media_qa_failed": (
        "The rendered MP4 failed measured checks (see details.media_qa_failed_ids and the "
        "receipt at details.qa_receipt_path). Fix the cause (duration, black frames, loudness) "
        "and render again. Do not report the video as finished."
    ),
    "split_render_worker_required": (
        "In-process rendering is disabled on this node (split render worker). You cannot "
        "produce the MP4 from here; tell the user that the operator's persiancraft-render "
        "worker must render it. Do not report the video as finished."
    ),
    "split_render_worker_blocked": (
        "Local previews are disabled on this node; ask the operator to enable the preview "
        "queue (enable_file_queue) or run previews on the render worker."
    ),
}


def hint_for(code: str, details: dict[str, Any]) -> str | None:
    """Return a short, actionable next step for a known error code."""
    if code == "expected_max_credits_exceeded":
        estimated = details.get("credits_estimated")
        if isinstance(estimated, int) and not isinstance(estimated, bool):
            return (
                f"This run needs {estimated} credits. If the user accepts the cost, retry with "
                f"expected_max_credits={estimated}."
            )
    return ERROR_HINTS.get(code)
