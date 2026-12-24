import json

import pytest

from telos import desktop_finetune as ft


def test_check_says_which_methods_the_examples_fit(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"prompt": "Hi", "chosen": "Hello!", "rejected": "Go away"}\n\n{"prompt": "", "chosen": "a", "rejected": "b"}\n')
    found = ft.check(str(path))
    assert (found["count"], found["methods"], found["empty"]) == (2, ["dpo"], 1)
    assert found["example"] == {"prompt": "Hi", "reply": "Hello!"}
    path.write_text("not json\n")
    with pytest.raises(ValueError, match="Line 1"):
        ft.check(str(path))
    with pytest.raises(ValueError, match="no file"):
        ft.check(str(tmp_path / "none.jsonl"))


def test_written_examples_are_saved_under_a_new_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"prompt": " 2+2? ", "response": "4"}, {"prompt": "blank", "response": " "}]
    first, second = ft.save(rows, "My maths"), ft.save(rows, "My maths")
    assert first["count"] == 1 and first["path"].endswith("data/my-maths.jsonl") and second["path"].endswith("my-maths-2.jsonl")
    assert json.loads(open(first["path"]).read()) == {"prompt": "2+2?", "response": "4"}
    with pytest.raises(ValueError, match="at least one"):
        ft.save([{"prompt": "", "response": ""}])


def test_run_answers_the_same_prompts_before_and_after(tmp_path, monkeypatch, capsys):
    data = tmp_path / "ex.jsonl"
    data.write_text("".join(json.dumps({"prompt": f"p{i}", "response": "r"}) + "\n" for i in range(5)))
    output = tmp_path / "out"
    seen = []
    monkeypatch.setattr(ft, "_replies", lambda checkpoint, prompts, device: seen.append(checkpoint) or [checkpoint[-3:]] * len(prompts))
    import telos.posttrain.cli as cli
    monkeypatch.setattr(cli, "main", lambda: output.mkdir())
    ft.run([f"--checkpoint={tmp_path}/base", f"--data={data}", f"--output={output}"])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Sample")]
    assert len(lines) == 6 and lines[0] == 'Sample before 1: {"prompt": "p0", "reply": "ase", "wanted": "r"}'
    assert lines[3].startswith("Sample after 1:") and seen == [f"{tmp_path}/base", str(output)]


def test_fits_counts_the_weights_from_their_headers(tmp_path, monkeypatch):
    import struct
    header = json.dumps({"a": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
                         "__metadata__": {"format": "pt"}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 64)
    monkeypatch.setattr("telos.desktop_models.memory_bytes", lambda: 16 * 2**30)
    found = ft.fits(str(tmp_path))
    assert (found["parameters"], found["bytes"], found["fits"]) == (32, 64, "yes")
    assert "16 GB" in found["words"]
    with pytest.raises(ValueError):
        ft.fits(str(tmp_path / "missing"))
