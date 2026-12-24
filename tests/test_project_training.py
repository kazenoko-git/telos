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


def test_gan_uses_registered_weights_for_external_calls():
    import torch
    from telos.blueprints import Architecture

    model = Architecture(examples()["gan"])
    for parameter in model.parameters():
        parameter.data.zero_()
    for name, key in [("generator", "fake"), ("discriminator", "score")]:
        inputs = model._subgraphs_spec[name]["inputs"]
        values = {k: torch.ones(v["shape"]) for k, v in inputs.items()}
        assert not model.execute_subgraph(name, values)[key].count_nonzero()


def test_image_folder_is_not_truncated(tmp_path, monkeypatch):
    from PIL import Image
    from telos import blueprint_runner

    monkeypatch.chdir(tmp_path)
    for i in range(513):
        (tmp_path / f"{i}.png").touch()
    reads = []

    def read(path, size):
        reads.append(path)
        return Image.new("RGB", (size, size))

    monkeypatch.setattr(blueprint_runner, "_read_image", read)
    result = run(dict(source=json.dumps(examples()["ddpm"]), action="train",
                      steps=1, batch_size=2, dataset=str(tmp_path), device="cpu"), managed=True)
    # Every image is used: four in five to train on, and one in five kept back to test with.
    assert result["samples"] == 513 - 513 // 5
    assert len(reads) == 2
