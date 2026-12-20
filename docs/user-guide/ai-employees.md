# AI Employees

AI employees are supervised, bounded task runs. Each employee has a name, a
role and a **review mode**; each execution takes a short ordered list of
steps, executes them one at a time, records progress in SQLite, and produces
validated artifacts (documents, screenshots, email drafts).

The design follows the review-enforcing parts of the Jiwa reference audit
(`docs/jiwa-audit.md`). Hands-free execution is deliberately **not** available:
a model can never approve its own step.

## Guarantees

- **Review is never bypassed.** The default review mode is `all`. `never` is
  rejected with a fixed error, and every request body forbids unknown fields,
  so a client or model cannot send an `approved`/`reviewed` flag.
- **Capabilities are enforced first.** Each step action maps to a canonical
  capability (`file:write`, `channel:send`, …) checked against the existing
  `CapabilityPolicy` under the identity `employee:<id>`. A denied capability
  cannot be overridden by an approval.
- **Duplicate irreversible actions are blocked.** Send, delete, type, upload,
  close-window and risky clicks (`Send`, `Pay`, `Delete`, `Publish`,
  `Submit`, …) are claimed per execution. Repeating one marks the attempt
  `unknown`, which stops the run for inspection.
- **Cancellation works everywhere.** `POST .../cancel` stops the worker at the
  next check point, including while a step is waiting for approval.
- **Artifacts are validated before and after writing.** File names are names
  only (no path separators or control characters, no traversal), files are
  regular files and not symlinks, screenshots must carry the PNG magic number,
  artifact folders come from a fixed allow-list, and each artifact is written
  with owner-only permissions (never overwriting an existing file).
- **No secret or provider text leaks.** Step text bodies are never persisted
  or returned by the API; failures are fixed sentences; provider errors map to
  fixed sentences using only a validated provider label.

## API

All routes live under `/v1/employees` and are mounted with the rest of the
extended API routes; they are not exposed in TaskFlore inference-only mode.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/employees` | List employees |
| `POST` | `/v1/employees` | Create an employee (`name`, `role`, `review_mode`) |
| `GET` | `/v1/employees/{employee_id}` | Fetch one employee |
| `POST` | `/v1/employees/{employee_id}/executions` | Start an execution (`task`, `steps`) |
| `GET` | `/v1/employees/executions/{execution_id}` | Execution status and progress |
| `POST` | `/v1/employees/executions/{execution_id}/cancel` | Cancel a running or paused execution |
| `POST` | `/v1/employees/executions/{execution_id}/approvals/{idx}` | Approve or deny a paused step (`decision`: `approved` \| `denied`) |
| `GET` | `/v1/employees/artifacts/{artifact_id}` | Read a text artifact |
| `GET` | `/v1/employees/artifacts/{artifact_id}/download` | Download an artifact |

### Review modes

| Mode | Asks before |
| --- | --- |
| `all` (default) | every reviewed step: clicks, presses, typing, documents, email drafts, uploads, deletes, screenshots, tab/window closes |
| `matters` | costly steps only: pay, delete, send, run, record, move, agree, or an unknown risk |
| `clicks` | clicks and tab/window closes (send always asks) |

A step's declared `effect` (`pay`, `delete`, `run`, `send`, `move`, `agree`,
`record`) can only make a step riskier; `none` never removes a click's review.

### Steps

A step is an object with only these fields: `action`, `target`, `text`,
`effect`, `count`. An execution accepts 1–8 steps. Unknown actions and any
other field are rejected with a fixed error. Text is capped at 5000
characters; target hints at 120.

Built-in handlers:

| Action | Effect |
| --- | --- |
| `inspect`, `wait`, `open`, `focus` | no-op checkpoints |
| `write_document` | writes `target` (or `document.md`) with `text` into `~/documents` |
| `save_screenshot` | decodes a PNG data URL from `text` into `~/pictures` |
| `draft_email` | validates the recipient in `target` and writes a draft summary into `~/documents` |

Other declared actions (for example `click` or `type`) are covered by the
review and capability policy, but fail with `action_unavailable` unless a
handler is registered on the service.

### Execution status and progress

`GET /v1/employees/executions/{execution_id}` returns:

- `status`: `queued`, `running`, `awaiting_approval`, `completed`, `stopped`,
  `cancelled`
- `outcome`: `running`, `verified`, `partial`, `stopped`
- `progress`: `{index, total, completed, running, stopped, outcome, states}`
- per-step `state` (`waiting`, `running`, `verified`, `failed`, `stopped`,
  `awaiting_approval`), `detail_code` and a fixed `detail`
- `approval_required_index` while paused, `approvals`, and `artifacts` metadata
  (no absolute paths)

If a step fails after an earlier step was verified, the outcome is `partial`.
Waiting for approval times out after the service's approval timeout (default
300 seconds) and stops the execution with `approval_timeout`.

## Example

```bash
# create an employee that asks before every reviewed step
curl -s -X POST http://127.0.0.1:8000/v1/employees \
  -H 'content-type: application/json' \
  -d '{"name":"Ops","role":"reports","review_mode":"all"}'

# start an execution (returns execution id)
curl -s -X POST http://127.0.0.1:8000/v1/employees/emp_.../executions \
  -H 'content-type: application/json' \
  -d '{"task":"Write the weekly report","steps":[{"action":"write_document","target":"weekly.md","text":"..."}]}'

# the execution pauses with approval_required_index = 0
curl -s -X POST http://127.0.0.1:8000/v1/employees/executions/exec_.../approvals/0 \
  -H 'content-type: application/json' -d '{"decision":"approved"}'
```

## Storage

Employee definitions, executions, approvals and artifact metadata are stored
in `~/.openjarvis/employees.db` (owner-only permissions). Typical failure
codes: `capability_denied` (403), `approval_required` (409),
`not_awaiting_approval` / `approval_already_decided` (409), `invalid_step` /
`invalid_artifact` (400), `artifact_unreadable` (415), and not-found
(404).
