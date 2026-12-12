import pytest

from telos.desktop_tools import COMMANDS, tool_args
from telos.tui import COMMANDS as TUI_COMMANDS


def test_every_terminal_workload_has_a_visual_tool():
    assert COMMANDS == TUI_COMMANDS
    assert set(COMMANDS) == {"generate", "serve", "dataprep", "pretrain", "posttrain", "eval", "bench", "afm", "test"}


def test_tool_forms_emit_structured_arguments():
    assert tool_args("generate", {"checkpoint": "/models/a model", "prompt": "-hello & goodbye"}) == [
        "generate", "--stream", "--checkpoint=/models/a model", "--prompt=-hello & goodbye",
        "--device=auto", "--max-new-tokens=128",
    ]
    assert tool_args("afm_generate", {"prompt": "-local"}) == ["afm", "generate", "--", "-local"]
    assert tool_args("test", {}) == ["test"]
    assert tool_args("document_replay", {})[:4] == ["eval", "documents", "replay", "--reference"]


def test_tool_forms_validate_paths_choices_and_limits():
    with pytest.raises(ValueError, match="one local corpus"):
        tool_args("dataprep", {"corpus": "a.txt", "dataset": "repo/id"})
    with pytest.raises(ValueError, match="positive integer"):
        tool_args("bench", {"duration": "-1"})
    with pytest.raises(ValueError, match="required"):
        tool_args("serve", {})
    with pytest.raises(ValueError, match="Unknown form field"):
        tool_args("test", {"unsupported": "value"})
