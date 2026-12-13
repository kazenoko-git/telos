import pytest

from telos import desktop_research as research


def test_recommendation_keeps_accumulation_and_headroom(monkeypatch):
    monkeypatch.setattr(research, "local_device", lambda: ("Local", 24 * research.GIB, None))
    plan = research.recommend("50M", 512, 64, 8192)
    assert plan["choice"] == "Local"
    assert plan["grad_accum"] > 1
    assert plan["batch_size"] * plan["grad_accum"] == 64
    assert plan["estimated_peak_bytes"] <= plan["allocation_budget_bytes"]
    assert plan["headroom_bytes"] >= research.GIB


def test_small_host_recommends_alternative(monkeypatch):
    monkeypatch.setattr(research, "local_device", lambda: ("Local", 2 * research.GIB, None))
    assert research.recommend("50M", 512, 16, 8192)["choice"] == "8 GiB device"


def test_no_silent_fallback_for_unsupported_geometry():
    with pytest.raises(ValueError):
        research.recommend("900B", 512, 16, 8192)
