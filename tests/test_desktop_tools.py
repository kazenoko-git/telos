import pytest

from telos.desktop_tools import COMMANDS, TOOLS, tool_args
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
        tool_args("dataprep", {"corpus": "new.txt", "output": "data/dataset.bin"})
    assert "--output=data/new.bin" in tool_args("dataprep", {"corpus": "new.txt", "output": "data/new.bin"})


def test_blank_outputs_get_fresh_names_that_never_replace_a_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chosen = {}
    assert "--output=data/tiny-shakespeare.bin" in tool_args("dataprep", {"corpus": "datasets/tiny-shakespeare/input.txt"}, chosen)
    assert chosen == {"output": "data/tiny-shakespeare.bin"}
    (tmp_path / "data").mkdir()
    (tmp_path / "data/tiny-shakespeare.bin").write_bytes(b"old")
    assert "--output=data/tiny-shakespeare-2.bin" in tool_args("dataprep", {"corpus": "datasets/tiny-shakespeare/input.txt"})
    assert "--output=data/fineweb.bin" in tool_args("dataprep", {"dataset": "HuggingFaceFW/fineweb"})
    (tmp_path / "checkpoints/ar-12m").mkdir(parents=True)
    assert "--checkpoint-dir=checkpoints/ar-12m-2" in tool_args("pretrain", {"data": "t.bin"})
    assert "--checkpoint-dir=checkpoints/practice-25m" in tool_args("pretrain", {"source": "synthetic", "params": "25M"})
    assert not any(a.startswith("--checkpoint-dir") for a in tool_args("pretrain", {"config": "run.yaml"}))
    assert "--checkpoint-dir=mine" in tool_args("pretrain", {"data": "t.bin", "checkpoint-dir": "mine"})
    assert "--output=adapters/sft-ar-12m" in tool_args("posttrain", {"checkpoint": "checkpoints/ar-12m", "data": "x.jsonl"})
    assert "--output=adapters/sft-qwen3-0-6b" in tool_args("posttrain", {"checkpoint": "models/Qwen--Qwen3-0.6B", "data": "x.jsonl"})
    assert "--output=results/compare-ar-12m.json" in tool_args("eval", {"contenders": '[{"kind": "local", "path": "checkpoints/ar-12m/"}]'})
    replay = tool_args("document_replay", {})
    assert "--output=results/document-results.json" in replay and "--html-report=results/document-report.html" in replay


def test_new_language_models_default_to_one_generate_can_use():
    assert next(f for f in TOOLS["pretrain"]["fields"] if f["key"] == "paradigm")["default"] == "ar"


def test_tokenizer_is_a_choice_and_size_caps_the_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    standard = tool_args("dataprep", {"dataset": "org/stories", "tokenizer": "old.json", "tokens": "10000000"})
    assert "--tokens=10000000" in standard and not any(a.startswith(("--tokenizer", "--train")) for a in standard)
    assert "--split=train" in standard
    trained = tool_args("dataprep", {"dataset": "org/stories", "tokenizer-choice": "train"})
    assert "--train-tokenizer" in trained and not any(a.startswith("--tokenizer") for a in trained)
    assert "--tokenizer=mine.json" in tool_args("dataprep", {"corpus": "a.txt", "tokenizer-choice": "file", "tokenizer": "mine.json"})
    with pytest.raises(ValueError, match="tokenizer file"):
        tool_args("dataprep", {"corpus": "a.txt", "tokenizer-choice": "file"})
    with pytest.raises(ValueError, match="how much text"):
        tool_args("dataprep", {"corpus": "a.txt", "tokens": "7"})
