"""End-to-end tests for no-code composable Blueprints across all architecture families."""

import json
from pathlib import Path

import pytest
import torch

from telos.blueprints import Architecture, inspect_blueprint, sample_inputs
from telos.blueprint_runner import run
from telos.desktop_schema import ddpm_blueprint, examples, studio_schema

ROOT = Path(__file__).resolve().parents[1]


def test_all_family_presets_contain_no_custom_python_nodes():
    for key, bp in examples().items():
        assert all(node["op"] != "custom" for node in bp["nodes"]), f"{key} uses custom Python node"
        for sub_name, sub in bp.get("subgraphs", {}).items():
            assert all(node["op"] != "custom" for node in sub["nodes"]), f"{key}.{sub_name} uses custom Python node"


def test_ddpm_json_is_fully_graphical_and_generates_nonblank_png(tmp_path, monkeypatch):
    bp_path = ROOT / "examples" / "blueprints" / "image_ddpm.json"
    source = bp_path.read_text(encoding="utf-8")
    parsed = json.loads(source)
    assert all(node["op"] != "custom" for node in parsed["nodes"])
    assert {"denoiser", "reverse_step", "sampler"}.issubset(parsed["subgraphs"].keys())

    report = inspect_blueprint(source)
    assert report["parameters"] > 200_000
    assert "ddpm_denoiser" in report["shared_groups"]

    monkeypatch.chdir(tmp_path)
    trained = run({"action": "train", "source": source, "steps": 6, "lr": 0.002})
    sampled = run({"action": "sample", "source": source, "checkpoint": trained["checkpoint"]})
    assert sampled["kind"] == "image"
    assert sampled["width"] == 32 and sampled["height"] == 32
    assert Path(sampled["image"]).is_file()
    assert max(sampled["rgb"]) - min(sampled["rgb"]) > 10


@pytest.mark.parametrize("key", [
    "residual",
    "vision",
    "transformer",
    "moe_transformer",
    "ssm_scan",
    "gnn",
    "vae",
    "multimodal",
    "gan",
    "heldout_hybrid",
])
def test_family_train_reload_and_infer_without_python(key, tmp_path, monkeypatch):
    source = json.dumps(examples()[key])
    monkeypatch.chdir(tmp_path)
    trained = run({"action": "train", "source": source, "steps": 6})
    assert Path(trained["checkpoint"]).is_file()
    sampled = run({"action": "sample", "source": source, "checkpoint": trained["checkpoint"]})
    assert "kind" in sampled
    if key == "moe_transformer":
        assert "routing_utilization" in sampled
        assert len(sampled["routing_utilization"]) == 4
    if key == "gan":
        owners = trained["param_ownership"]
        assert set(owners.keys()) == {"generator", "discriminator"}
        assert set(owners["generator"]).isdisjoint(set(owners["discriminator"]))
    if key == "gnn":
        assert sampled["tested_nodes"] == 9
    if key == "ssm_scan":
        assert sampled["tested_length"] == 18


def test_weight_sharing_freezing_symbolic_shapes_and_loop_bounds():
    bp = {
        "version": 1,
        "name": "Shared & Frozen Check",
        "inputs": {"x": {"shape": ["B", 16], "dtype": "float32"}},
        "nodes": [
            {"id": "a", "op": "linear", "inputs": ["x"], "params": {"in_features": 16, "out_features": 16}, "weight_group": "shared_lin"},
            {"id": "b", "op": "linear", "inputs": ["a"], "params": {"in_features": 16, "out_features": 16}, "weight_group": "shared_lin"},
            {"id": "c", "op": "linear", "inputs": ["b"], "params": {"in_features": 16, "out_features": 4}, "frozen": True},
        ],
        "outputs": {"y": "c"},
    }
    model = Architecture(bp)
    assert model.layers[0] is model.layers[1]
    assert all(not p.requires_grad for p in model.layers[2].parameters())
    out = model(**sample_inputs(model.inputs))
    assert list(out["y"].shape) == [2, 4]

    bad_loop = ddpm_blueprint()
    bad_loop["subgraphs"]["sampler"]["nodes"][1]["params"]["steps"] = 999
    with pytest.raises(ValueError, match="max_steps"):
        Architecture(bad_loop).get_subgraph("sampler")


def test_desktop_gui_exposes_subgraph_authoring_and_multi_adapter_runner():
    html = (ROOT / "desktop" / "public" / "index.html").read_text(encoding="utf-8")
    studio = (ROOT / "desktop" / "public" / "studio.js").read_text(encoding="utf-8")
    runner = (ROOT / "desktop" / "public" / "blueprint-runner.js").read_text(encoding="utf-8")
    schema = studio_schema()

    assert "subgraph-bar" in html
    assert "add-subgraph" in html
    assert "blueprint-adapter" in html
    assert "openSubgraph" in studio and "saveUserSubgraph" in studio
    assert "renderBarGroup" in runner and "blueprint-preview-output" in runner
    assert len(schema["operators"]) >= 45
    assert {"ddpm", "moe_transformer", "ssm_scan", "gnn", "vae", "multimodal", "gan", "heldout_hybrid"}.issubset(schema["examples"].keys())


@pytest.mark.parametrize("key", ["ddpm", "ssm_scan", "heldout_hybrid"])
def test_reordered_control_flow_inputs(key, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = json.dumps(examples()[key], sort_keys=True)
    trained = run({"source": source, "action": "train", "steps": 1})
    result = run({"source": source, "action": "sample", "checkpoint": trained["checkpoint"]})
    assert result["kind"] == {"ddpm": "image", "ssm_scan": "numeric", "heldout_hybrid": "probabilities"}[key]


@pytest.mark.parametrize("key,kind", [("audio", "audio"), ("video", "image"), ("ssm_scan", "numeric"), ("residual", "numeric")])
def test_file_backed_graphs(tmp_path, monkeypatch, key, kind):
    import wave
    import numpy as np
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    if key == "audio":
        path = "tone.wav"
        with wave.open(path, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes((10000*np.sin(np.arange(8192)*0.1)).astype("<i2").tobytes())
    elif key == "video":
        path = "clip.gif"
        frames = [Image.new("RGB", (16, 16), (i*25, 0, 0)) for i in range(8)]
        frames[0].save(path, save_all=True, append_images=frames[1:])
    elif key == "ssm_scan":
        path = "series.csv"
        np.savetxt(path, np.ones((16, 8)), delimiter=",")
    else:
        path = "pairs.npz"
        np.savez(path, features=np.ones((3, 64)), target_logits=np.ones((3, 10)))
    request = {"source": json.dumps(examples()[key]), "dataset": path}
    if key == "residual":
        request["adapter"] = "paired"
    trained = run(dict(request, action="train", steps=2))
    result = run(dict(request, action="sample", checkpoint=trained["checkpoint"]))
    assert result["kind"] == kind


def test_workspace_datasets_and_audio_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "datasets" / "clips"
    folder.mkdir(parents=True)
    (folder / "tone.wav").touch()
    (folder / "frame.png").touch()
    (tmp_path / "private.wav").touch()
    assert studio_schema()["datasets"] == {"audio": [str(folder / "tone.wav")], "image": [str(folder)]}
    source = json.dumps(examples()["audio"])
    train = run(dict(action="train", source=source, steps=45))
    assert train["trainable"] > 0 and train["updates_per_second"] > 0
    assert train["checkpoint_bytes"] == Path(train["checkpoint"]).stat().st_size
    assert train["loss_history"][-1] == round(train["last_loss"], 5)
    result = run(dict(action="sample", source=source, checkpoint=train["checkpoint"]))
    assert len(result["samples"]) == len(result["noisy"]) == 4096
    assert result["input_mse"] > 0 and result["output_mse"] >= 0


@pytest.mark.parametrize("op,expected", [("loop", 0.9**5), ("until", 0.9**3), ("scan", None)])
def test_blocks_generated_control_bodies(op, expected):
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Blocks requires Node for this bridge test")
    script = (ROOT / "desktop/public/blocks.js").read_text()
    shape = [2, 4, 3] if op == "scan" else [2, 3]
    script += f'\nconsole.log(JSON.stringify(controlBody("{op}", {shape})))'
    body = json.loads(subprocess.check_output(["node", "-e", script]))
    params = {"state_dim": 3} if op == "scan" else {"steps": 5, "direction": "forward"}
    bp = {"version": 1, "inputs": {"x": {"shape": shape, "dtype": "float32"}},
          "nodes": [{"id": "run", "op": op, "inputs": ["x"], "params": {"subgraph": "body", **params}}],
          "subgraphs": {"body": body}, "outputs": {"value": "run:state"}}
    model = Architecture(bp)
    x = torch.ones(shape, requires_grad=True)
    y = model(x=x)["value"]
    target = torch.zeros(2, 3)
    if op == "scan":
        for _ in range(4):
            target = torch.tanh(target + 1)
    else:
        target.fill_(expected)
    torch.testing.assert_close(y, target)
    y.sum().backward()
    assert x.grad.abs().sum() > 0


def test_branch_respects_each_example():
    from telos.blueprints import CondOp
    x = torch.ones(2, 3)
    out = CondOp()(torch.tensor([True, False]), x, -x)
    torch.testing.assert_close(out, torch.stack([x[0], -x[1]]))


def test_branch_only_executes_selected_body_and_requires_nested_trust():
    def body(code):
        return {"inputs": {"x": {"shape": [2, 3]}},
                "nodes": [{"id": "fn", "op": "function", "inputs": ["x"], "params": {"source": code}}],
                "outputs": {"output": "fn"}}
    bp = {"version": 1, "inputs": {"x": {"shape": [2, 3]}},
          "subgraphs": {"yes": body("def build(): return nn.Linear(3, 2)"),
                        "no": body("def forward(x): raise ValueError('else ran')")},
          "nodes": [{"id": "positive", "op": "compare", "inputs": ["x"]},
                    {"id": "choose", "op": "branch", "inputs": ["x", "positive"],
                     "params": {"then_body": "yes", "else_body": "no", "match": "all"}}],
          "outputs": {"result": "choose"}}
    with pytest.raises(ValueError, match="trusted"):
        Architecture(bp)
    model = Architecture(bp, trusted_python=True)
    x = torch.ones(2, 3)
    model(x=x)["result"].sum().backward()
    assert next(model.parameters()).grad is not None
    with pytest.raises(ValueError, match="else ran"):
        model(x=-x)
    with pytest.raises(ValueError, match="trusted"):
        run({"action": "train", "source": json.dumps(bp)})


@pytest.mark.parametrize("key", ["points", "volume", "lstm", "gru", "rnn"])
def test_spatial_and_recurrent_roundtrip(key, tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.chdir(tmp_path)
    request = {"source": json.dumps(examples()[key])}
    if key == "points":
        np.savetxt("cloud.csv", np.arange(384).reshape(128, 3), delimiter=",")
        request["dataset"] = "cloud.csv"
    if key == "volume":
        np.save("voxels.npy", np.arange(4096).reshape(16, 16, 16))
        request["dataset"] = "voxels.npy"
    trained = run(dict(request, action="train", steps=2))
    result = run(dict(request, action="sample", checkpoint=trained["checkpoint"]))
    if key == "points":
        assert np.shape(result["points"]) == (128, 3)
    elif key == "volume":
        assert np.shape(result["slices"]) == (16, 16, 16)
    else:
        assert len(result["values"]) == 8


def test_color_lesson_learns_and_predicts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = {"version": 1, "inputs": {"color": {"shape": [2, 3], "dtype": "float32"}},
             "nodes": [
                 {"id": "mix", "op": "linear", "inputs": ["color"], "params": {"in_features": 3, "out_features": 12}},
                 {"id": "activate", "op": "relu", "inputs": ["mix"]},
                 {"id": "scores", "op": "linear", "inputs": ["activate"], "params": {"in_features": 12, "out_features": 3}},
             ], "outputs": {"prediction": "scores"}, "training": {"adapter": "colors"}}
    source = json.dumps(graph)
    result = run(dict(action="train", source=source, steps=200, batch_size=32, lr=0.02))
    assert result["metrics"]["accuracy"] > 0.9
    for index, color in enumerate(("#ed6543", "#38ca51", "#5f42f2")):
        pred = run(dict(action="sample", source=source, checkpoint=result["checkpoint"], color=color))
        assert pred["predicted_class"] == index
        assert pred["kind"] == "color"
