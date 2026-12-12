# Model tiers: who may decide what

Shared policy for stage3 and PersianCraft. Tools measure; models write content, run commands
and quote tool output.

| Decision | Small / fast models (Flash, Flash-Lite) | Frontier models | Human |
|---|---|---|---|
| Run lint / render / QA receipt checks | yes | yes | yes |
| Say a render passed QA | only by quoting `media_qa_verdict`, `artifact_sha256`, `receipt_sha256` from the receipt | same | yes |
| Type a metric (LUFS, fps, duration, black ratio) | never; quote the receipt or tool stdout | quote; may interpret | yes |
| Judge visual taste / closeness to a reference | never | yes, citing the contact sheet path and QA receipt | final say |
| Approve a hero contact sheet (PersianCraft) | never | only with the `contact_sheet_path` | yes |
| Decide asset license status | never | only from the license page / manifest entry | yes |
| Spend credits above the estimate | never | never | yes |

Rules:
1. A report without a verified QA receipt (`video_ready: true`, `media_qa_verdict: "PASS"`) is a draft, not a result.
2. If a file changed after its receipt (`verify_receipt` fails), the receipt is void.
3. When tools disagree with a model's impression, the tool wins until a human says otherwise.
