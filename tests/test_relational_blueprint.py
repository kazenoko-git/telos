from pathlib import Path

import torch

from telos.blueprint_runner import load_model, run

SOURCE = (Path(__file__).parents[1] / "research/relational_state.json").read_text()


def test_prefix_and_gradient_flow():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model, _, _ = load_model(SOURCE, trusted_python=True)
        tokens = torch.randint(32, (2, 32))
        out = model(tokens=tokens)
        assert out["scores"].shape == (2, 32, 32)
        assert ((out["depth"] >= 1) & (out["depth"] <= 3)).all()
        for size in (1, 3, 17):
            prefix = model(tokens=tokens[:, :size])
            for key in ("scores", "depth"):
                torch.testing.assert_close(prefix[key], out[key][:, :size])
        out["scores"].square().mean().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_desktop_text_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = dict(source=SOURCE, trusted_python=True)
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            train = run(dict(request, action="train", steps=30))
            assert train["final_loss"] < train["initial_loss"]
            sample = run(dict(request, action="sample", checkpoint=train["checkpoint"], prompt="ice"))
            assert sample["text"].startswith("ice") and len(sample["text"]) == 27
    finally:
        torch.set_num_threads(threads)
