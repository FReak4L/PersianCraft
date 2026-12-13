# Model tiers: who may decide what

Shared policy for stage3 and PersianCraft. Tools measure; models write content, run commands
and quote tool output.

| Decision | Small / fast models (Flash, Flash-Lite) | Frontier models | Human |
|---|---|---|---|
| Run lint / render / QA receipt checks | yes | yes | yes |
| Say a render passed QA | only by quoting `verdict`, `artifact.sha256`, `receipt_sha256` from `qa_receipt.json` (or `media_qa_verdict`, `artifact_sha256`, `receipt_sha256` in the render manifest) | same | yes |
| Type a metric (LUFS, fps, duration, black ratio) | never; quote the receipt or tool stdout | quote; may interpret | yes |
| Judge visual taste / closeness to a reference | never | yes, citing the contact sheet path (preview stage) and QA receipt (after render) | final say |
| Approve a hero contact sheet (PersianCraft) | never | only with the `contact_sheet_path` | yes |
| Decide asset license status | never | only from the license page / manifest entry | yes |
| Spend credits above the estimate | never | never | yes |

Rules:
1. A report without a verified QA receipt (`video_ready: true` in the MCP render response, `media_qa_verdict: "PASS"` in the render manifest, and `verdict: "PASS"` in `qa_receipt.json`) is a draft, not a result.
2. Verify receipts via MCP `studio_health(receipt_path=...)` (check both `receipt_verification.ok` and `receipt_verification.problems`, not just top-level `ok`) or CLI `persiancraft verify-receipt <qa_receipt.json>`; if a file changed after its receipt (`verify_receipt` fails), the receipt is void.
3. When tools disagree with a model's impression, the tool wins until a human says otherwise.
