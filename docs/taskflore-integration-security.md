# TaskFlore Runtime Integration Security Contract

This document defines the security boundary for using OpenUltron as TaskFlore's inference runtime. It is intentionally a contract and implementation checklist; it does not claim that the current OpenUltron server already enforces these controls.

## Scope and ownership

- TaskFlore remains the authority for employees, task state, workflows, memory, tools, permissions, approvals, sandboxing, and audit records.
- OpenUltron is an inference service only. TaskFlore sends a bounded prompt to its OpenAI-compatible chat endpoint and receives model output.
- Do not expose OpenUltron's agent execution, MCP tools, desktop controls, channel gateway, or persistent memory as TaskFlore capabilities.
- Keep this work on the `taskflore/security-hardening` branch. Do not change upstream or the TaskFlore production deployment.

## Required runtime boundary

1. Bind the service to `127.0.0.1` only. Do not expose it to a LAN or public interface.
2. Require a high-entropy API key for every inference request, including loopback requests. Fail startup if the key is missing. Keep the key server-side; never put it in browser code, logs, task records, or model prompts.
3. Authenticate HTTP and WebSocket inference paths. Keep health checks unauthenticated only if they disclose no configuration, model, provider, or operational details.
4. Disable the built-in server agent and all memory-context injection. TaskFlore owns orchestration and memory; only the explicit messages supplied by the Brain Adapter may reach the model.
5. Use an explicit provider/model allowlist. A model not on the allowlist must fail closed; never silently switch provider or model.
6. Do not include local engines in TaskFlore mode. In particular, no Ollama discovery, OmniRoute fallback, streaming fallback, or default local model fallback may be reachable from a TaskFlore request.
7. Do not advertise a model as available unless the configured provider can actually serve it. A failed cloud provider must return an error, not route to a local engine.
8. TaskFlore must obtain explicit user/admin consent before sending task content or memory to a cloud provider. Consent must identify the provider and explain that prompt data leaves the local machine.
9. Apply request timeouts, response-size limits, rate limits, and cancellation. Treat model output as untrusted data; never execute it directly.
10. TaskFlore must independently enforce tool permissions, approval gates, sandbox boundaries, and audit logging. A model response is never authorization.

## Integration API

- Health: `GET /health` (minimal liveness response only).
- Inference: `POST /v1/chat/completions` with an explicit allowlisted model.
- Do not call agent, memory, tools, browser, desktop, channel, or admin endpoints from TaskFlore.
- The Brain Adapter is the only TaskFlore component allowed to call this service.
- Credentials are injected by the TaskFlore server process through environment/config secrets, never committed to Git.

## Acceptance tests before replacing Ollama

### Authentication
- Missing key and incorrect key return 401 on inference.
- Correct key succeeds.
- Missing configured key prevents TaskFlore-mode startup.
- WebSocket inference is authenticated or disabled.
- CORS preflight remains functional without creating an unauthenticated inference path.

### Isolation and privacy
- Server agent is absent in TaskFlore mode.
- Memory-context injection is absent in both streaming and non-streaming paths.
- No task memory is persisted by OpenUltron.
- Cloud inference is blocked until explicit consent is recorded by TaskFlore.
- API keys and prompt content do not appear in logs or error messages.

### Provider routing
- Only explicitly allowlisted provider/model pairs are exposed.
- Unknown, unavailable, and unhealthy providers fail closed.
- Tests prove no Ollama/local route is used for chat, streaming, model discovery, or any router fallback path.
- No automatic provider/model fallback occurs.

### TaskFlore boundary
- Model output cannot directly execute tools or alter task permissions.
- Existing TaskFlore approval, sandbox, and audit tests remain green.
- Timeouts, oversized responses, provider errors, and cancellation are handled safely.

## Verification status

- Fork confirmed at upstream base commit `c80aa57818102074798c1379539412c5e11f9794`.
- Dedicated branch: `taskflore/security-hardening`.
- This contract is not evidence that the acceptance tests have passed.
- Do not remove Ollama from TaskFlore until code changes, static checks, automated tests, and a real authenticated inference test have all passed.


## TaskFlore mode runtime configuration

TaskFlore mode is opt-in and fails closed. It is enabled only when
`TASKFLORE_MODE=1` is set in the server process environment. The process then
requires all of the following server-side settings:

- `TASKFLORE_API_KEY`: random secret with at least 32 characters.
- `TASKFLORE_ENGINE=cloud`: no engine substitution is permitted.
- `TASKFLORE_MODEL` and `TASKFLORE_ALLOWED_MODEL`: must be identical.
- `TASKFLORE_PROVIDER`: must match the provider implied by the model ID.
- `TASKFLORE_CLOUD_CONSENT=1` and
  `TASKFLORE_CONSENT_PROVIDER`: explicit administrator consent naming the
  same provider. This confirms that task prompts leave the local machine for
  that provider; it is not a per-user consent UI.

The service binds only to `127.0.0.1` in this mode. Start it with\n`ultron serve --host 127.0.0.1 --engine cloud --model gpt-4o-mini` after setting\nthe environment values above. The TaskFlore app exposes only
`GET /health`, `GET /v1/models`, and `POST /v1/chat/completions`.
Model listing returns only the configured allowlisted model. Agent, memory,
MCP, tools, channels, dashboards, static UI, webhooks, trace persistence,
analytics, and other API routes are not mounted. Request-supplied tool calling
and unapproved model IDs are rejected.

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
```

This is an administrator-level consent switch. A TaskFlore product-level
per-user consent workflow is still required before production use where
different users can submit prompts.


## Remaining hardening before production

The current TaskFlore mode is a partial security boundary, not yet production
approved.

Implemented controls:
- Inference request bodies are limited to 1 MiB, including chunked requests.
- Inference requests are rate-limited per client IP (600 requests/minute).
- Requested output is capped at 4096 tokens.
- The complete serialized non-streaming response is limited to 1 MiB; larger
  responses fail with HTTP 502 before any response payload is sent.
- Streaming is explicitly rejected in TaskFlore mode. This avoids an
  unbounded SSE response path until cancellation and streaming byte limits
  can be enforced reliably.

Remaining before production:
- A strict end-to-end inference deadline with reliable upstream cancellation.
  The provider client's own timeout is not an end-to-end deadline.
- A product-level per-user cloud-consent workflow; the current environment
  switch represents administrator consent only.
- Automated test execution and a real authenticated provider inference test.
- Verification that provider failures and timeout paths never trigger local
  engine fallback.

Do not treat the controls above as production approval or remove Ollama from
TaskFlore until the full acceptance criteria and verification steps pass.
