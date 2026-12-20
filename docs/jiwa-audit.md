# Jiwa Reference Audit (Task 5)

Read-only audit of the `AryaBandhu/jiwa` desktop assistant repository, used as a
source of design ideas for the TaskFlore work in this repository.

## Inspected reference

| Field | Value |
| --- | --- |
| Repository | `https://github.com/AryaBandhu/jiwa` |
| Default branch | `main` |
| Inspected commit | `70d813ae19c37d9af2a3d3fca13dfcf4adc1c173` |
| Commit date / subject | 2026-12-20 · `Release Jiwa v0.9.0 ...` |
| Version | v0.9.0 (`package.json`) |
| License | MIT — `Copyright (c) 2026 Aryabandhu and Yashu Developer (Jiwa)` and `Copyright (c) 2026 Saad Kamal and Opensky contributors` |
| How inspected | Shallow clone `git clone --depth 1`, read-only; no changes made to the reference repo |

Because the license is MIT, any copied code must retain the copyright and
permission notice. No code is copied verbatim in this change: the modules below
were read for behavior and reimplemented in Python for OpenUltron. If any
verbatim fragment is ever taken, the MIT notice must be carried in the file
header and in `THIRD_PARTY_NOTICES`.

## Layout

- **Electron desktop app** (`app/`, 125 files, ~28.5k lines, plain CommonJS
  JavaScript, no bundler). Main process `app/main.js`; windows for bar, island,
  overlay, pulse, review, setup, label; platform helpers for Windows, macOS
  (Accessibility/Screen Recording), Linux (X11/Hyprland/GNOME portal).
- **Provider layer**: `app/providers.js` (provider metadata, key shapes,
  env stripping), `app/ai.js` (service + model catalogue, key-format checks),
  `app/chat-completions.js`, `app/chat-stream.js` (SSE parser, tool calls),
  `app/research.js` (Wikipedia/Wikidata lookup, source limit 512 KB),
  `app/local-services.js` / `app/on-device.js` / `app/minicpm.js` (local
  whisper/llama servers).
- **Desktop control & approval**: `app/commands.js` (local command parser),
  `app/controls/guard.js` (action guard / review policy), `app/controls/`
  (`map.js`, `cost.js`, `front.js`, `linux.js`, `mac.js`, `windows.js`,
  `review.js`), `app/evidence.js` (duplicate-action claim, expectation, progress),
  `app/task-plan.js`, `app/task-files.js`, `app/workflows.js`,
  `app/journal.js`, `app/context-memory.js`, `app/permissions.js`.
- **Tests**: 87 `test/*.test.js` files run with `node --test`; Windows
  integration scripts under `scripts/check-*.js`. `TESTING.md` documents a
  fixture cache downloaded from a pinned upstream commit of `saadkamal/opensky`.
- **Packaging**: `packaging/` + `electron-builder` scripts producing NSIS/zip
  (Windows) and DMG (macOS); `releases/v0.9.0.md`; `ANALYTICS.md`.

## Security posture observed

- API keys: `providers.js` keeps provider metadata in one place and
  `takeProviderEnvironment()` strips `*_API_KEY` from the environment handed to
  child processes; `credentials()` reports which providers have a saved key vs.
  an environment key without echoing the key. The README states keys live in the
  OS keyring. `SECURITY.md` says usage analytics is opt-in and GA runs in a
  sandboxed session without preload or Node access.
- **Hands-free default (do NOT port)**: `SECURITY.md` states "Jiwa is
  hands-free by default: it carries out what you ask, including uploads and
  sends, without approval popups." This directly conflicts with OpenUltron's
  policy of asking before risky actions. The guard's `reviewMode()` supports
  `all | matters | clicks | never`; only the review-enforcing modes are
  consistent with OpenUltron. Do not port `never` as a default, and do not
  port any flag that lets a model self-approve.
- `controls/guard.js` `needsReview(step)`: every click is reviewed; `press`
  is reviewed unless it is a safe navigation key (`tab`, `shift+tab`, `escape`,
  arrows, `home/end/pageup/pagedown`, `primary/ctrl+…`); `type`, `copy_region`,
  `record`, `close_window`, `close_tab`, `save_screenshot` are reviewed. A
  `Changed` error with a `reviewed` flag means the target went stale before the
  action ran → pause and re-inspect instead of retrying blindly. `wrote()`
  remembers recently typed text (TTL 300 s, same app+window only) so a later
  "Send" can show a confirmation preview.
- `evidence.js`: `Attempts.claim()` blocks duplicate irreversible actions within
  one utterance (send/type/attach/save_screenshot/new_tab/record and clicks whose
  target matches `send|pay|delete|publish|submit|purchase|buy|transfer|confirm|upload`,
  plus effects `send/pay/delete/agree/run`) and flips the attempt to `unknown`
  once a repeat is refused, requiring inspection before further input.
  `expectation()` derives the expected post-action state (toggles for
  switch/checkbox/tab/radio, submission for send, semantic pairs such as
  connect↔disconnect, pause↔play, mute) so success can be verified rather than
  assumed. `Progress` reports `running | verified | partial | stopped` with
  per-step states.
- `task-files.js`: validates file actions before acting (email shape, folder
  allow-list, file-name-only selection with no path separators/control chars,
  attach must follow a selected file), checks that the selected file is a
  regular file (not a symlink) and records a dev/inode/size/mtime identity to
  detect replacement before use; screenshots are checked for PNG magic bytes.
- `task-plan.js` / `workflows.js`: bounded plan/workflow step counts
  (`maxSteps`), typed `{{field}}` inputs only in type/click steps, strict
  unknown-step rejection, reserved command prefixes never forwarded to the model.
- `research.js`: fixed Wikipedia/Wikidata endpoints, `redirect: "error"`,
  `credentials: "omit"`, 512 KB response cap, output sanitized and clipped.
- `ai.js` `requestFailure()` maps network/DNS/TLS errors to fixed user-facing
  sentences and never shows raw error text (which can quote an `Authorization`
  header or model output). Same idea as OpenUltron's opaque `502`
  ("Inference provider request failed") in TaskFlore mode.

## Porting decisions (Task 5 → Tasks 7, 8, 10)

| Jiwa module | Ported into OpenUltron? | Where / why |
| --- | --- | --- |
| `evidence.js` `Attempts.claim` + `Progress` | Yes, reimplemented in Python | Task 7 cancellation/retry guard and Task 10 execution status (`partial`/`stopped` progress) |
| `controls/guard.js` `needsReview` / `reviewMode` | Yes (review-enforcing subset only) | Task 8 AI-employee capability/permission policy; never port the hands-free default |
| `providers.js` env stripping + credential status | Yes, reimplemented in Python | Task 8 server-side credential handling and redacted verification report |
| `ai.js` `requestFailure` fixed messages | Yes, concept | Task 8/10: never echo provider error text or credentials |
| `task-files.js` regular-file / magic-byte checks | Yes, concept | Artifact validation for Task 9 real AI execution outputs |
| `task-plan.js` / `workflows.js` bound checks | Partial | Step/attempt bounds on execution records |
| `chat-stream.js` SSE parsing | Not needed | OpenUltron already has its own SSE handling |
| Electron UI, voice, desktop control, Gmail/Chrome automation | No | Out of scope and unsafe to port; OpenUltron keeps its own approval model |

## Notes

- The reference repository was inspected only; nothing in it was modified.
- No credentials, tokens, or personal data were copied from the reference.
- This audit is a design reference, not an endorsement or a security
  certification of Jiwa or of the ported behavior.
