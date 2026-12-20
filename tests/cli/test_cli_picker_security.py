"""Security tests for CLI model picker and agent engine-option layers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from ultron.cli._model_switch import (
    MAX_MODEL_ID_LEN,
    interactive_pick_model,
    resolve_chat_cli_model,
    sanitize_model_id,
    tty_wants_model_picker,
)
from ultron.core.config import UltronConfig


class TestSanitizeModelId:
    def test_strips_control_characters(self) -> None:
        raw = "gemma\x00\x1f4:e4b\n"
        assert "\x00" not in sanitize_model_id(raw)
        assert "\n" not in sanitize_model_id(raw)

    def test_truncates_oversized_ids(self) -> None:
        raw = "m" * (MAX_MODEL_ID_LEN + 50)
        assert len(sanitize_model_id(raw)) == MAX_MODEL_ID_LEN

    def test_rejects_empty_after_sanitize(self) -> None:
        assert sanitize_model_id("  \t\x00  ") == ""


class TestModelPickerSecurity:
    def test_arbitrary_freeform_choice_not_accepted(self) -> None:
        """Unknown ids must not be passed through (only listed models)."""
        engine = MagicMock()
        engine.list_models.return_value = ["safe-model:latest"]
        console = MagicMock()
        with patch("builtins.input", return_value="../../../etc/passwd"):
            picked = interactive_pick_model(console, engine)
        assert picked is None

    def test_exact_listed_model_accepted(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["safe-model:latest"]
        console = MagicMock()
        with patch("builtins.input", return_value="safe-model:latest"):
            picked = interactive_pick_model(console, engine)
        assert picked == "safe-model:latest"

    def test_resolve_sanitizes_explicit_cli_model(self) -> None:
        cfg = UltronConfig()
        eng = MagicMock()
        eng.list_models.return_value = []
        model = resolve_chat_cli_model(
            console=MagicMock(),
            config=cfg,
            engine=eng,
            engine_name="vllm",
            cli_model="ok\x00model",
            chat_variant="chat",
        )
        assert "\x00" not in model

    def test_substring_match_cannot_select_unlisted_model(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["prod-model:v1", "prod-model:v2"]
        console = MagicMock()
        with patch("builtins.input", return_value="prod"):
            picked = interactive_pick_model(console, engine)
        assert picked is None

    def test_catalog_labels_are_sanitized_and_rich_escaped(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["[red]safe-id[/red]\n"]
        console = MagicMock()
        with patch("builtins.input", return_value="1"):
            picked = interactive_pick_model(console, engine)

        assert picked == "[red]safe-id[/red]"
        rendered = "\n".join(str(call.args[0]) for call in console.print.call_args_list)
        assert r"\[red]safe-id\[/red]" in rendered


class TestTtyGates:
    def test_explicit_chat_does_not_auto_prompt_on_tty(self) -> None:
        with patch("sys.stdin.isatty", return_value=True):
            assert tty_wants_model_picker(False) is False

    def test_explicit_picker_flag_is_honored(self) -> None:
        assert tty_wants_model_picker(True) is True

    def test_tty_does_not_auto_prompt_for_explicit_chat(self) -> None:
        with patch("sys.stdin.isatty", return_value=True):
            assert tty_wants_model_picker(False) is False


class TestAgentEngineOptionsIsolation:
    def test_engine_options_merge_does_not_leak_extra_keys(self) -> None:
        from ultron.agents._stubs import _ALLOWED_ENGINE_OPTION_KEYS
        from ultron.agents.simple import SimpleAgent
        from ultron.core.registry import AgentRegistry
        from ultron.core.types import Message, Role

        engine = MagicMock()
        engine.generate.return_value = {"content": "x"}
        if not AgentRegistry.contains("simple"):
            AgentRegistry.register_value("simple", SimpleAgent)

        agent = SimpleAgent(
            engine,
            "m",
            engine_options={"num_ctx": 8192, "evil": "payload"},
        )
        assert _ALLOWED_ENGINE_OPTION_KEYS == frozenset()
        agent._generate([Message(role=Role.USER, content="hi")])
        call_kwargs = engine.generate.call_args[1]
        assert "evil" not in call_kwargs
        # Per-engine runtime knobs (num_ctx/num_gpu) are no longer forwarded.
        assert "num_ctx" not in call_kwargs
