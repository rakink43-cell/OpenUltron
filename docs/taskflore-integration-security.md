# TaskFlore Runtime Integration Security Contract

This document defines the security boundary for using OpenUltron as TaskFlore's
inference runtime. It records the implemented controls in TaskFlore mode and
the checks that exercise them; it is not a production approval.

## Scope and ownership

- TaskFlore remains the authority for employees, task state, workflows, memory,
  tools, permissions, approvals, sandboxing, and audit records.
- OpenUltron is an inference service only. TaskFlore sends a bounded prompt to
  its OpenAI-compatible chat endpoint and receives model output.
- Do not expose OpenUltron's agent execution, MCP tools, desktop controls,
  channel gateway, or persistent memory as TaskFlore capabilities.
- Keep this work on the `taskflore/security-hardening` branch. Do not change
  upstream or the TaskFlore production deployment.

## TaskFlore mode runtime configuration

TaskFlore mode is opt-in and fails closed. It is enabled only when
`TASKFLORE_MODE=1` is set in the server process environment. Startup requires
all of the following server-side settings:

- `TASKFLORE_API_KEY`: random secret with at least 32 characters. It is read
  only from this variable; `OPENJARVIS_API_KEY` and credential-store values are
  never accepted as the TaskFlore key.
- `TASKFLORE_ENGINE=cloud`: no engine substitution is permitted.
- `TASKFLORE_MODEL` and `TASKFLORE_ALLOWED_MODEL`: must be identical and must
  name a model with a recognized cloud provider (`gpt-*`, `claude*`, `gemini*`,
  `openrouter/*`, `atlascloud/*`, `codex/*`, `minimax*`, `deepseek*`). Local
  names such as `llama3`, `qwen*`, or `gpt-oss:20b` are rejected before the
  server starts.
- `TASKFLORE_PROVIDER`: must match the provider implied by the model ID.
- `TASKFLORE_CLOUD_CONSENT=1` and `TASKFLORE_CONSENT_PROVIDER`: explicit
  administrator consent naming the same provider. This confirms that task
  prompts leave the local machine for that provider; it is not a per-user
  consent UI.
- `TASKFLORE_MAX_INFERENCE_SECONDS`: optional positive number (default `60`)
  bounding the complete inference request on the server side.

The service binds only to `127.0.0.1` in this mode. Start it with
`ultron serve --host 127.0.0.1 --engine cloud --model gpt-4o-mini` after setting
the environment values above.

Example environment names (do not put real secrets in Git):
```text
TASKFLORE_MODE=1
TASKFLORE_API_KEY=<random-secret-at-least-32-characters>
TASKFLORE_ENGINE=cloud
TASKFLORE_PROVIDER=openai
TASKFLORE_MODEL=gpt-4o-mini
TASKFLORE_ALLOWED_MODEL=gpt-4o-mini
TASKFLORE_CLOUD_CONSENT=1
TASKFLORE_CONSENT_PROVIDER=openai
TASKFLORE_MAX_INFERENCE_SECONDS=60
```

This is an administrator-level consent switch. A TaskFlore product-level
per-user consent workflow is still required before production use where
different users can submit prompts.

## Runtime boundary

1. **Loopback only.** `ultron serve` refuses any bind host other than exactly
   `127.0.0.1` in TaskFlore mode.
2. **Authentication on every request except health.** A bearer token matching
   `TASKFLORE_API_KEY` is required for every route except `GET /health`,
   including loopback requests and unknown paths. Missing, malformed, or
   incorrect keys return `401` with a uniform `{"detail": "Invalid API key"}`
   body; the check runs in the outermost request guard before route matching or
   body parsing, and compares keys in constant time. If the guard cannot be
   constructed, app creation fails instead of serving open inference routes.
   Every response (authenticated or not, including 401/404/413/429) carries
   `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, and
   `Referrer-Policy: no-referrer`.
3. **No WebSocket or browser surface.** The WebSocket chat stream is not
   registered. The app exposes exactly `GET /health`, `GET /v1/models`, and
   `POST /v1/chat/completions`; with a valid key, `/docs`, `/redoc`,
   `/openapi.json`, `/docs/oauth2-redirect`, `/metrics`, `/dashboard`,
   `/v1/info`, `/v1/security/scan`, `/v1/cloud/reload`, model pull/delete,
   channels, and agent routes return `404` (without a valid key they return
   `401` first). Trailing slashes are not redirected
   (`redirect_slashes=False`), so no route is reachable through an alternate
   path spelling. No CORS middleware or CORS headers are installed; preflights
   without a key get `401` and with a key get `405` from route matching. The
   Tailscale phone-pairing guard is not installed in this mode.
4. **Inference only, transparent to prompts.** No server agent, memory
   backend/service, MCP client, channel bridge, speech backend, scheduler, or
   webhook surface is retained, even if a caller passes one to `create_app`.
   TaskFlore mode skips guardrail scanning, prompt rewriting, the desktop audit
   store, telemetry instrumentation, and tool-credential injection; the
   explicit messages supplied by the Brain Adapter reach the model unchanged.
   The caller's `temperature` and `max_tokens` are used as sent, with
   `max_tokens` clamped to `4096`.
5. **Explicit model allowlist.** Requests for any model other than
   `TASKFLORE_MODEL` fail with `400` before routing. `/v1/models` lists only
   that model. There is no provider/model fallback.
6. **No local engines or fallback paths.** Only the configured cloud engine is
   reachable. Streaming, tool calling, and empty message lists are rejected with
   `400`. Provider failures return `502` (or `504` for a deadline) and never
   reach a local engine or the cloud streaming router.
7. **Deadline.** Every inference request is bounded end to end by
   `TASKFLORE_MAX_INFERENCE_SECONDS`. The server stops waiting at the deadline
   and returns `504` before any response bytes are sent; the same absolute
   deadline is propagated to the provider client, which is given the remaining
   budget as its request timeout with SDK retries disabled, so the upstream HTTP
   call closes when the budget expires. Because the synchronous engine call
   runs on a worker thread that Python cannot forcibly terminate, the server
   does not claim that in-process computation is cancelled; it stops waiting,
   tracks the abandoned task until it unwinds, and never leaks its result.
8. **Request and response limits.** Request bodies are limited to 1 MiB. Both
   `Content-Length` and chunked requests are buffered up to that limit by the
   request guard and rejected with `413` before the app parses them (and before
   rate-limit accounting consumes a slot for an oversized body that is rejected
   after reading — rate limiting counts every authenticated inference POST).
   The
   complete serialized non-streaming response is limited to 1 MiB; larger
   responses fail with `502` ("...size limit") before any payload is sent.
9. **Rate limiting.** `POST /v1/chat/completions` is limited to 600 requests per
   minute per client IP; excess requests get `429` with `retry-after: 60`.
   `GET /health` and `GET /v1/models` are not rate limited.
10. **No error-detail leakage.** Provider failures return the fixed detail
    `Inference provider request failed`; deadline breaches return
    `Inference deadline exceeded`. Upstream exception text (which can contain
    credentials or prompt fragments) is never echoed to the client; only the
    exception class name is logged. Structured logging of prompts, responses,
    and keys is disabled; the app does not attach request-body logging.
11. **Health checks.** `GET /health` is unauthenticated and returns only
    `{"status": "ok"}` — no model, provider, version, or configuration details.
12. **TaskFlore responsibilities.** TaskFlore must independently enforce tool
    permissions, approval gates, sandbox boundaries, and audit logging. A model
    response is never authorization.

## Integration API

- Health: `GET /health` (minimal liveness response only).
- Models: `GET /v1/models` (only the allowlisted model, authenticated).
- Inference: `POST /v1/chat/completions` with the allowlisted model
  (authenticated, non-streaming, no tools).
- Do not call agent, memory, tools, browser, desktop, channel, or admin
  endpoints from TaskFlore; they are not mounted in this mode.
- The Brain Adapter is the only TaskFlore component allowed to call this
  service.
- Credentials are injected by the TaskFlore server process through
  environment/config secrets, never committed to Git.

## Verification

Automated tests (mocked providers, no network) cover the boundary:

- `tests/server/test_taskflore_runtime.py` — startup validation, route
  surface, auth, request shape, size limits (including chunked), response size,
  rate limiting, deadline/`504`, `502` without leakage, prompt transparency,
  and an end-to-end request through the real `CloudEngine` and a real provider
  SDK over an in-memory transport.
- `tests/engine/test_cloud_deadline.py` — deadline propagation into
  OpenAI/Anthropic/Google clients and the Codex HTTP call, and timeout
  classification.
- `tests/cli/test_serve_taskflore.py` — startup env validation, fail-closed
  rejections, and that desktop surfaces (credentials injection, discovery,
  guardrails) are skipped in TaskFlore mode.

Run them with:

```bash
uv run pytest tests/server/test_taskflore_runtime.py \
  tests/engine/test_cloud_deadline.py tests/cli/test_serve_taskflore.py \
  tests/server/test_security_factory_wiring.py -q -m "not live and not cloud"
```

## Remaining before production

- A product-level per-user cloud-consent workflow; the current environment
  switch represents administrator consent only.
- A real authenticated provider inference test against the chosen provider
  (the automated tests use in-memory transports).
- Verification of the TaskFlore application's own approval, sandbox, and audit
  tests in the TaskFlore repository.

Do not treat the controls above as production approval or remove Ollama from
TaskFlore until the full acceptance criteria and verification steps pass.
