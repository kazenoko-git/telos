import pytest

from telos.desktop_tools import COMMANDS, tool_args
from telos.tui import COMMANDS as TUI_COMMANDS


def test_every_terminal_workload_has_a_visual_tool():
    assert COMMANDS == TUI_COMMANDS
    assert set(COMMANDS) == {"generate", "serve", "dataprep", "pretrain", "posttrain", "eval", "bench", "test"}


def test_tool_forms_emit_structured_arguments():
    assert tool_args("generate", {"checkpoint": "/models/a model", "prompt": "-hello & goodbye"}) == [
        "generate", "--stream", "--checkpoint=/models/a model", "--prompt=-hello & goodbye",
        "--device=auto", "--max-new-tokens=128",
    ]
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


def test_pretraining_uses_cli_builder_without_yaml():
    args = tool_args("pretrain", {"data":"/work/tokens.bin","params":"25M","paradigm":"ar"})
    assert "--params=25M" in args and "--data=/work/tokens.bin" in args
    assert not any(x.startswith("--config") for x in args)
    practice = tool_args("pretrain", {"source":"synthetic","data":"old.bin","config":"old.yaml"})
    assert "--synthetic" in practice and "--max-steps=5" in practice
    assert not any("old." in arg for arg in practice)
    legacy = tool_args("pretrain", {"config":"run.yaml","params":"12M"})
    assert legacy == ["pretrain", "--config=run.yaml", "--hardware=auto"]
    with pytest.raises(ValueError, match="token dataset"):
        tool_args("pretrain", {})


def test_prepare_preserves_existing_tokens(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/dataset.bin").write_bytes(b"original")
    with pytest.raises(ValueError, match="already exists"):
        tool_args("dataprep", {"corpus": "new.txt"})
    assert "--output=data/new.bin" in tool_args("dataprep", {"corpus": "new.txt", "output": "data/new.bin"})
