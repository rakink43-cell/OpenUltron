"""Integration tests for CLI model picker paths."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from ultron.cli._model_switch import (
    interactive_pick_model,
    resolve_chat_cli_model,
    variant_preset_model,
)
from ultron.cli.chat_cmd import chat
from ultron.core.config import UltronConfig


def _chat_patches(engine: MagicMock, config: UltronConfig | None = None):
    cfg = config or UltronConfig()
    cfg.intelligence.default_model = "default-m"
    return (
        patch("ultron.cli.chat_cmd.load_config", return_value=cfg),
        patch("ultron.engine.get_engine", return_value=("vllm", engine)),
        patch("ultron.intelligence.register_builtin_models"),
    )


class TestModelSwitchBranches:
    def test_variant_preset_no_intelligence(self) -> None:
        assert variant_preset_model(object(), "chat") == ""

    def test_interactive_pick_by_index(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["a", "b"]
        with patch("builtins.input", return_value="2"):
            assert interactive_pick_model(MagicMock(), engine) == "b"

    def test_interactive_pick_enter_default(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["only"]
        with patch("builtins.input", return_value=""):
            assert interactive_pick_model(MagicMock(), engine) is None

    def test_interactive_pick_list_models_raises(self) -> None:
        engine = MagicMock()
        engine.list_models.side_effect = RuntimeError("down")
        console = MagicMock()
        assert interactive_pick_model(console, engine) is None
        console.print.assert_called()

    def test_interactive_pick_empty_catalog(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = []
        console = MagicMock()
        assert interactive_pick_model(console, engine) is None

    def test_interactive_pick_keyboard_interrupt(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["m"]
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            assert interactive_pick_model(MagicMock(), engine) is None

    def test_resolve_falls_back_to_discovered_model(self) -> None:
        cfg = UltronConfig()
        cfg.intelligence.default_model = ""
        eng = MagicMock()
        with (
            patch(
                "ultron.engine.discover_engines",
                return_value=[("vllm", eng)],
            ),
            patch(
                "ultron.engine.discover_models",
                return_value={"vllm": ["discovered"]},
            ),
        ):
            m = resolve_chat_cli_model(
                console=MagicMock(),
                config=cfg,
                engine=eng,
                engine_name="vllm",
                cli_model=None,
                chat_variant="chat",
            )
        assert m == "discovered"


class TestChatPickerIntegration:
    def test_cloud_chat_never_receives_local_runtime_kwargs(self) -> None:
        engine = MagicMock()
        engine.generate.return_value = {"content": "ok"}
        cfg = UltronConfig()
        cfg.intelligence.default_model = "gpt-4o-mini"
        with (
            patch("ultron.cli.chat_cmd.load_config", return_value=cfg),
            patch("ultron.engine.get_engine", return_value=("cloud", engine)),
            patch("ultron.intelligence.register_builtin_models"),
            patch(
                "ultron.cli._model_switch.tty_wants_model_picker",
                return_value=False,
            ),
        ):
            result = CliRunner().invoke(
                chat,
                ["--agent", "none"],
                input="hello\n/quit\n",
            )

        assert result.exit_code == 0
        engine.generate.assert_called_once()
        kwargs = engine.generate.call_args.kwargs
        assert kwargs["model"] == "gpt-4o-mini"
        # Runtime tuning knobs were removed with the runtime panel; cloud calls
        # must never receive per-engine context/GPU overrides.
        assert "num_ctx" not in kwargs
        assert "num_gpu" not in kwargs

    def test_removed_runtime_flags_are_not_accepted(self) -> None:
        result = CliRunner().invoke(
            chat,
            ["--agent", "none", "--num-ctx", "4096"],
        )

        assert result.exit_code == 2
        assert "no such option" in result.output.lower()

    def test_rich_markup_in_model_labels_is_rendered_literally(self) -> None:
        engine = MagicMock()
        engine.generate.return_value = {"content": "ok"}
        cfg = UltronConfig()
        cfg.intelligence.default_model = "default-m"
        with (
            patch("ultron.cli.chat_cmd.load_config", return_value=cfg),
            patch(
                "ultron.engine.get_engine",
                return_value=("[bold]engine[/bold]", engine),
            ),
            patch("ultron.intelligence.register_builtin_models"),
        ):
            result = CliRunner().invoke(
                chat,
                ["--agent", "none", "--model", "[red]model[/red]"],
                input="/model\n/quit\n",
            )

        assert result.exit_code == 0
        assert "[bold]engine[/bold]" in result.output
        assert "[red]model[/red]" in result.output

    def test_native_react_gets_engine_options_via_setattr(self) -> None:
        """NativeReActAgent rejects engine_options kwarg; chat uses setattr."""
        import ultron.agents  # noqa: F401
        from ultron.agents.native_react import NativeReActAgent
        from ultron.core.registry import AgentRegistry

        if not AgentRegistry.contains("native_react"):
            AgentRegistry.register_value("native_react", NativeReActAgent)

        engine = MagicMock()
        engine.generate.return_value = {"content": "ok"}
        cfg = UltronConfig()
        cfg.intelligence.default_model = "gemma4:e4b"
        cfg.agent.default_agent = "native_react"
        p = _chat_patches(engine, cfg)
        with (
            p[0],
            p[1],
            p[2],
            patch(
                "ultron.cli._model_switch.tty_wants_model_picker",
                return_value=False,
            ),
        ):
            result = CliRunner().invoke(
                chat,
                ["--agent", "none"],
                input="/quit\n",
            )
        assert result.exit_code == 0
        assert "failed" not in result.output.lower()

    def test_picker_selects_model_and_shows_banner(self) -> None:
        engine = MagicMock()
        engine.list_models.return_value = ["picked-model"]
        engine.generate.return_value = {"content": "hi"}
        p = _chat_patches(engine)
        with (
            p[0],
            p[1],
            p[2],
            patch(
                "ultron.cli._model_switch.tty_wants_model_picker",
                return_value=True,
            ),
            patch(
                "ultron.cli._model_switch.interactive_pick_model",
                return_value="picked-model",
            ),
        ):
            result = CliRunner().invoke(
                chat,
                ["--agent", "none"],
                input="/model\n/quit\n",
            )
        assert result.exit_code == 0
        assert "picked-model" in result.output

    def test_no_model_available_exits(self) -> None:
        engine = MagicMock()
        cfg = UltronConfig()
        cfg.intelligence.default_model = ""
        p = _chat_patches(engine, cfg)
        with (
            p[0],
            p[1],
            p[2],
            patch(
                "ultron.cli._model_switch.tty_wants_model_picker",
                return_value=False,
            ),
            patch(
                "ultron.cli._model_switch.resolve_chat_cli_model",
                return_value="",
            ),
        ):
            result = CliRunner().invoke(chat, [])
        assert result.exit_code == 1
        assert "No model available" in result.output

    def test_smart_preset_used_when_no_flag(self) -> None:
        cfg = UltronConfig()
        cfg.intelligence.model_chat = "preset-chat"
        eng = MagicMock()
        eng.generate.return_value = {"content": "x"}
        p = _chat_patches(eng, cfg)
        with (
            p[0],
            p[1],
            p[2],
            patch(
                "ultron.cli._model_switch.tty_wants_model_picker",
                return_value=False,
            ),
        ):
            result = CliRunner().invoke(
                chat,
                ["-m", "smart", "--agent", "none"],
                input="/quit\n",
            )
        assert result.exit_code == 0
        assert "preset-chat" in result.output
