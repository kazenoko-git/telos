import json
import math
import struct
import wave
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from telos import desktop_blueprint_eval as be
from telos import desktop_generator_eval as ge
from telos.blueprint_runner import HELD_OUT, run
from telos.desktop_schema import examples


def train(graph, steps, dataset=None):
    request = {"action": "train", "source": json.dumps(graph), "steps": steps, "device": "cpu"}
    if dataset:
        request["dataset"] = str(dataset)
    return str(Path(run(request, managed=True)["checkpoint"]).parent)


def test_real_examples_look_real_and_noise_does_not():
    torch.manual_seed(0)
    real = torch.randn(40, 6)
    assert ge._share_near(real[:20], real[20:]) > 0.5
    assert ge._share_near(torch.randn(20, 6) * 20 + 50, real) == 0
    assert ge._share_near(real[:1].repeat(20, 1), real) == 1  # one kind of example, repeated, still looks real…
    assert ge._share_near(real, real[:1].repeat(20, 1) + 1e-3) < 0.2  # …but has no variety


def test_kinds_of_generator_are_told_apart():
    ex = examples()
    assert ge.family("audio", ex["audio"]) == ("cleaner", "Sound cleaner")
    assert ge.family("image", ex["vae"]) == ("cleaner", "Picture rebuilder")
    assert ge.family("image", ex["ddpm"]) == ("maker", "Picture maker")
    assert ge.family("adversarial", ex["gan"]) == ("maker", "Number maker")
    assert ge.family("multimodal", ex["multimodal"]) == (None, None)


def test_a_sound_cleaner_is_tested_on_clips_of_its_file_it_never_trained_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = examples()["audio"]
    length = graph["inputs"][next(iter(graph["inputs"]))]["shape"][2]
    with wave.open(str(tmp_path / "hum.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(20000 * math.sin(i * 0.05))) for i in range(length * 20)))
    folder = train(graph, 60, tmp_path / "hum.wav")
    assert torch.load(Path(folder) / "weights.pt", weights_only=False)["held_out"] == HELD_OUT
    found = be.evaluate(folder)
    assert found["kind"] == "cleaner" and found["seen"] == "held out" and found["total"] == 4
    assert found["baseline"] == "doing nothing" and found["naive_error"] > 0
    assert {"given", "made", "original"} <= set(found["examples"][0]) and "values" in found["examples"][0]["made"]
    again = be.evaluate(folder)
    assert again["mean_error"] == found["mean_error"]  # the same noise every time


def test_a_picture_maker_is_compared_with_pictures_it_never_saw_and_checked_for_copies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pictures = tmp_path / "circles"
    pictures.mkdir()
    for i in range(20):
        image = Image.new("RGB", (32, 32), "#151a30")
        ImageDraw.Draw(image).ellipse((6 + i % 5, 6 + i // 5, 22 + i % 5, 22 + i // 5), fill="#ffb63a")
        image.save(pictures / f"{i:02}.png")
    folder = train(examples()["ddpm"], 5, pictures)
    found = be.evaluate(folder)
    assert found["kind"] == "maker" and found["seen"] == "held out" and found["real"] == 4 and found["total"] == 48
    assert 0 <= found["looks_real"] <= 1 and 0 <= found["variety"] <= 1 and isinstance(found["copies"], int)
    assert len(found["made_samples"]) == 16 and len(found["real_samples"]) == 4
    assert len(found["spot"]["made"]) == 24 and found["spot"]["real"][0]["picture"]["width"] == 32
    assert be.listing()[0]["family"] == "maker" and be.listing()[0]["kind"] == "Picture maker"


def test_a_number_maker_shows_how_its_numbers_spread_beside_real_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    found = be.evaluate(train(examples()["gan"], 10))
    assert found["seen"] == "fresh" and found["reference"]["looks_real"] > 0
    histogram = found["histogram"]
    assert len(histogram["edges"]) == 21 and abs(sum(histogram["real"]) - 1) < 1e-3


def test_each_pick_is_added_to_the_comparison_it_belongs_to(tmp_path):
    import pytest
    results = tmp_path / "results"
    results.mkdir()
    (results / "compare-a.json").write_text(json.dumps({"schema": "telos.desktop.comparison.v1",
                                                         "made": {"unseen": {"Painter": {"kind": "maker"}}}}))
    ge.spot({"path": "results/compare-a.json", "suite": "unseen", "model": "Painter", "right": True}, root=tmp_path)
    assert ge.spot({"path": "results/compare-a.json", "suite": "unseen", "model": "Painter", "right": False}, root=tmp_path) == {"right": 1, "total": 2}
    saved = json.loads((results / "compare-a.json").read_text())
    assert saved["spotted"] == {"unseen": {"Painter": {"right": 1, "total": 2}}} and "made" in saved
    with pytest.raises(ValueError, match="made no pictures"):
        ge.spot({"path": "results/compare-a.json", "suite": "unseen", "model": "Someone else", "right": True}, root=tmp_path)
    (tmp_path / "elsewhere.json").write_text("{}")
    with pytest.raises(ValueError, match="only with a comparison"):
        ge.spot({"path": "../elsewhere.json", "suite": "unseen", "model": "Painter"}, root=tmp_path)
