# PersianCraft agent workflow

This guide is for any model driving PersianCraft Studio through MCP, the CLI or the API.
Small and large models follow the same steps. The tools do the checking; your job is to
write good Persian content, call the tools in order, and report only what the tools return.

## The six steps

| # | Call | You get | Go on when |
|---|---|---|---|
| 1 | `catalog_list(kind="capsules")` | capsule ids + what each one is for | you picked one capsule |
| 2 | `project_create_or_update(video_md=..., capsule_id=...)` | `project_id`, normalized `video_md`, `input_repairs` | `ok` is true (read `input_repairs`; they were applied for you) |
| 3 | `project_lint(project_id)` | `passed`, issues with `rule_id` / `severity` | `passed` is true (fix every ERROR, re-save, re-lint) |
| 4 | `preview_contact_sheet(project_id)` | `contact_sheet_path` | you looked at the image and it matches the script |
| 5 | `estimate_credits(project_id)` | `credits_estimated` (spends 0) | the user accepts the cost |
| 6 | `approve_and_render(project_id, approve_hero=true, contact_sheet_path=..., expected_max_credits=<credits_estimated>, execute_render=true)` | `video_ready`, `rendered_mp4_path`, `next_action` | `video_ready` is true |

More aspect ratios: after step 6,
`render_multi_aspect(project_id, aspect_ratios=[...], execute_render=true)` reuses the cached
audio and spends 0 extra credits; done when `all_videos_ready` is true. Publishing metadata:
`export_nle_and_platforms(project_id)`.

## What "done" means

- The video is finished only when `video_ready` is true. `ok: true` alone is not enough:
  a run can export a render bundle without producing an MP4 (`next_action` says what to do).
- Report the `rendered_mp4_path`, `credits_spent` and `qa_passed` fields exactly as returned.
- Live renders are measured after rendering (size, fps, duration, black frames, loudness).
  The result is a tool-written receipt at `qa_receipt_path`. `video_ready` is true only when
  its `media_qa_verdict` is `PASS`. Quote `media_qa_verdict` and the receipt path; never
  type QA numbers yourself. `media_qa_failed` means the file is not acceptable.

## Rules for every model tier

1. Never invent ids. Capsule, tone, scene, theme ids come from `catalog_list`.
2. Never invent numbers. Credits, durations and QA results come from tool output.
3. Never approve the hero contact sheet without a `contact_sheet_path` from step 4.
4. Never raise `expected_max_credits` above what the user approved.
5. On an error, read `error.code` and `error.details.hint` and do what the hint says.
   If the code is `kill_switch_active` or `quota_cap_exceeded`, stop and tell the user.
6. Small or fast models must not judge visual quality on their own. Show the contact sheet
   to the user (or a stronger reviewer) and let them approve (see `persiancraft://docs/tiers`).

## Writing Persian that passes lint the first time

- Persian `ی` / `ک` only; half-space (ZWNJ) in `می‌شه`, `کتاب‌ها`.
- Hook beat first, about 3–7 words.
- Every beat on `whiteboard_stroke` / `data_kpi_chart` / `split_compare` needs its `scene_props`
  content; otherwise use `kinetic_typo` (lint rule R23 enforces this).
- One short line per caption (`display`); longer narration goes in `tts`.
- Audio tags like `[excited]` only in `tts`, at most two per beat.
- Full grammar and one example per capsule: resource `persiancraft://docs/video-md`.

## Common errors and the fix

| `error.code` | Fix |
|---|---|
| `linter_failed` | `project_lint`, fix the ERROR issues, save, retry |
| `hero_approval_required` | `preview_contact_sheet`, then `approve_and_render(approve_hero=true, contact_sheet_path=...)` |
| `contact_sheet_required` | pass the exact `contact_sheet_path` from `preview_contact_sheet` |
| `expected_max_credits_exceeded` | ask the user; retry with `expected_max_credits` = the number in the hint |
| `qa_critic_failed` | read `details.issues`, fix the project, lint, retry |
| `split_render_worker_required` | this node cannot render; tell the user the operator's render worker must do it |
| `validation_error` / `invalid_input` | fix the named field; prefer `video_md` |
| `media_qa_failed` | read `details.media_qa_failed_ids`, fix the cause, render again |
