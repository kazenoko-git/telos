from pathlib import Path

import pytest
from PIL import Image

from telos.blueprint_runner import run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "blueprints"


@pytest.mark.parametrize("extension", ["py", "json"])
def test_ddpm_blueprint_trains_and_exports_rgb(extension, tmp_path, monkeypatch):
    source = (EXAMPLES / f"image_ddpm.{extension}").read_text()
    monkeypatch.chdir(tmp_path)
    trained = run({"action": "train", "source": source, "trusted_python": extension == "py", "steps": 2})
    assert trained["images"] == 64
    assert trained["steps"] == 2
    assert trained["final_loss"] > 0
    request = {"action": "sample", "source": source, "trusted_python": extension == "py",
               "checkpoint": trained["checkpoint"], "sampler_node": "diffusion"}
    result = run(request)
    with Image.open(result["image"]) as png:
        assert png.mode == "RGB"
        assert png.size == (32, 32)
        assert any(lo < hi for lo, hi in png.getextrema())
    with pytest.raises(ValueError, match="different Blueprint source"):
        run({**request, "source": source + "\n"})


def test_inline_function_training_and_reload_require_approval(tmp_path, monkeypatch):
    import json
    from telos.desktop_schema import examples

    monkeypatch.chdir(tmp_path)
    graph = examples()["audio"]
    graph["nodes"][1].update(op="function", params={"source": "def forward(x): return torch.relu(x)"})
    request = dict(source=json.dumps(graph), action="train", steps=2)
    with pytest.raises(ValueError, match="trusted"):
        run(request)
    trained = run(dict(request, trusted_python=True))
    request.update(action="sample", checkpoint=trained["checkpoint"])
    with pytest.raises(ValueError, match="trusted"):
        run(request)
    assert run(dict(request, trusted_python=True))["kind"] == "audio"


def test_training_reports_measured_tensor_memory(tmp_path, monkeypatch):
    import json
    from telos.desktop_schema import examples

    monkeypatch.chdir(tmp_path)
    trained = run({"action": "train", "source": json.dumps(examples()["lstm"]), "steps": 2, "optimizer": "adamw"})
    memory = trained["memory"]
    assert memory["device"] == "cpu"
    assert memory["weights"] == memory["gradients"] == 4 * trained["trainable"]
    # AdamW keeps two float32 moments per parameter plus a step counter per tensor.
    assert 2 * memory["weights"] <= memory["optimizer"] < 2 * memory["weights"] + 1024
    assert memory["activations"] > 0
    assert memory["total"] == sum(memory[key] for key in ("weights", "gradients", "optimizer", "activations"))
