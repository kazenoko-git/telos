import sys
import pytest
from telos.configs.builder import build_config
from telos import tpu


def test_tpu_world_size(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    cfg = build_config("ar", hardware="tpu", params="12M", effective_batch=32)
    assert cfg["_device"] == "tpu" and cfg["_device_count"] == 2
    train = cfg["training"]
    assert train["batch_size"] * train["gradient_accumulation"] * 2 == 32
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        build_config("ar", hardware="tpu", devices=8)


def test_missing_tpu_runtime_never_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_tpu", None)
    with pytest.raises(RuntimeError, match="telos-ml"):
        tpu.tpu_device()
