import json
from pathlib import Path

import pytest

from telos.blueprint_runner import run
from telos.desktop_schema import examples


def test_train_snapshot(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = json.dumps(examples()["audio"])
    request = dict(source=source, action="train", steps=2, accumulation=3, device="cpu")
    result = run(request, managed=True)
    assert "Step 2/2" in capsys.readouterr().out
    checkpoint = Path(result["checkpoint"])
    assert checkpoint.parent.parent == tmp_path / "checkpoints"
    assert checkpoint.with_name("blueprint.json").read_text() == source
    assert run(dict(source=source, action="sample", checkpoint=str(checkpoint)))["kind"] == "audio"


def test_managed_rejects_python():
    with pytest.raises(ValueError, match="approval"):
        run(dict(action="train", source="raise RuntimeError()", trusted_python=True), managed=True)
