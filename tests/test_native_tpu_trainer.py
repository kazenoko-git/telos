"""CPU-backed routing tests, independent of a TPU installation."""
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_eager_trainer_checkpoint_and_timer(monkeypatch, tmp_path):
    from telos.training.trainer_pytorch import UnifiedPyTorchTrainer
    from telos.training.benchmark_timing import pytorch_benchmark_timer

    calls = []
    monkeypatch.setitem(sys.modules, "telos.tpu", SimpleNamespace(
        tpu_device=lambda: torch.device("cpu"),
        synchronize=lambda: calls.append("sync"),
    ))
    model = torch.nn.Linear(4, 4)
    trainer = UnifiedPyTorchTrainer("ar", model, {"training": {"precision": "fp32"}}, "tpu")
    assert trainer.is_native_tpu and not trainer.is_tpu and not trainer.is_ddp
    timer = pytorch_benchmark_timer(trainer)
    timer.begin()
    model(torch.ones(1, 4)).sum().backward()
    trainer.optimizer.step()
    timer.end()
    assert calls
    calls.clear()
    trainer.save_checkpoint(tmp_path / "model.pt")
    assert calls
    saved = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    assert saved["step_rng"] and "xla_rng" not in saved
    assert torch.equal(saved["model_state_dict"]["weight"], model.weight)
