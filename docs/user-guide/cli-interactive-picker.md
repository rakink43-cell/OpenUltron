# Interactive CLI model picker (TUI)

Optional terminal UX for `ultron chat` and bare `ultron` on an interactive TTY.
Upstream previously relied on `default_model` in config or `-m` / `--model` only.

## Who may find this useful

- Local-engine users who switch models often and want a numbered list at session start.
- Power users who keep presets in `[intelligence]` (`model_chat`, `model_long`, etc.) but
  still want to override interactively sometimes.

Non-interactive use (CI, pipes, scripts) is unchanged when stdin is not a TTY or when
skip env vars are set.

## Behavior

### Model picker

On a TTY (unless skipped):

1. Lists models from the active engine (`engine.list_models()`).
2. User picks by index, exact id, or Enter to fall back to config.
3. Resolution order after picker: `-m` / `--model` → `model_*` preset → `default_model` → first discovered model.
4. `-m smart` uses the variant preset (e.g. `model_chat`) like a named default.

Skip picker:

- `ULTRON_SKIP_MODEL_PICK=1`
- `ultron chat` without bare `ultron` (picker only auto-runs on bare `ultron` unless `--pick-model`)
- `ultron chat --pick-model` forces the list

### Config additions

```toml
[intelligence]
default_model = "qwen3.5:4b"
model_chat = ""
model_short = ""
model_long = ""
model_code = ""
```

## Security notes

- Model ids from TTY/CLI are sanitized (control characters stripped, max length 512).
- Picker accepts only ids present in the engine list (no free-form path-like strings).
- Engine options are not forwarded from CLI/TUI; the runtime panel was removed with the legacy local backend.

## Related commands

| Command | Role |
|---------|------|
| `ultron model list` | Inspect models without starting chat |
| `ultron chat -m MODEL` | Skip picker, fixed model |
