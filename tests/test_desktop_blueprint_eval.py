import csv
import json
import random
from pathlib import Path

import pytest

from telos import desktop_blueprint_eval as be
from telos.blueprint_runner import HELD_OUT, held_out_split, run
from telos.desktop_schema import examples


def train(graph, steps=40, dataset=None):
    request = {"action": "train", "source": json.dumps(graph), "steps": steps, "device": "cpu"}
    if dataset:
        request["dataset"] = str(dataset)
    return str(Path(run(request, managed=True)["checkpoint"]).parent)


def test_one_row_in_five_is_kept_back_the_same_way_every_time():
    trained, kept = held_out_split(100)
    assert len(kept) == 20 and not set(trained) & set(kept) and sorted(trained + kept) == list(range(100))
    assert held_out_split(100) == (trained, kept)
    assert held_out_split(4) == ([0, 1, 2, 3], [])


def test_a_table_classifier_is_tested_on_the_rows_it_never_trained_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = examples()["residual"]
    width = graph["inputs"]["features"]["shape"][-1]
    random.seed(1)
    rows = [[random.gauss(cls * 3, 0.3) for _ in range(width)] + [cls] for cls in range(4) for _ in range(25)]
    (tmp_path / "sorted.csv").write_text("\n".join(",".join(map(str, row)) for row in rows))
    folder = train(graph, 60, tmp_path / "sorted.csv")
    import torch
    assert torch.load(Path(folder) / "weights.pt", weights_only=False)["held_out"] == HELD_OUT
    found = be.evaluate(folder)
    assert found["seen"] == "held out" and found["total"] == 20
    assert {item["name"] for item in found["per_class"] if item["total"]} == {"Class 1", "Class 2", "Class 3", "Class 4"}
    assert sum(map(sum, found["confusion"])) == 20 and found["correct"] == sum(found["confusion"][i][i] for i in range(len(found["classes"])))
    assert 0 < found["common"]["accuracy"] < 1
    # The same model on another file is said to be tested on a new file.
    (tmp_path / "other.csv").write_text("\n".join(",".join(map(str, row)) for row in rows[::7]))
    assert be.evaluate(folder, dataset=str(tmp_path / "other.csv"))["seen"] == "new file"


def test_shapes_are_tested_on_fresh_shapes_with_their_names_and_pictures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["vision"], 30)
    found = be.evaluate(folder)
    assert found["seen"] == "fresh" and found["total"] == 100
    assert found["classes"][:4] == ["circle", "square", "triangle", "cross"] and len(found["classes"]) <= 10
    assert all("picture" in item and item["truth"] != item["guess"] for item in found["wrong"])
    confidences = [item["confidence"] for item in found["wrong"]]
    assert confidences == sorted(confidences, reverse=True)
    assert be.listing()[0]["kind"] == "Image classifier"


def test_a_model_of_another_kind_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["multimodal"], 2)
    with pytest.raises(ValueError, match="only classifiers, forecasters, cleaners and makers"):
        be.evaluate(folder)
    assert not be.listing()[0]["classifier"] and be.listing()[0]["family"] is None


def test_an_old_table_model_asks_for_a_table_instead_of_guessing_what_it_trained_on(tmp_path, monkeypatch):
    import torch
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["residual"], 2)
    saved = torch.load(Path(folder) / "weights.pt", weights_only=False)
    del saved["dataset"], saved["held_out"]
    torch.save(saved, Path(folder) / "weights.pt")
    with pytest.raises(ValueError, match="before Télos noted"):
        be.evaluate(folder)


def _forecaster(columns):
    import copy
    graph = copy.deepcopy(examples()["lstm"])
    graph["inputs"]["sequence"]["shape"] = [2, 12, columns]
    graph["nodes"][0]["params"]["input_size"] = columns
    graph["nodes"][1]["params"]["out_features"] = columns
    return graph


def test_a_forecaster_never_trains_on_the_final_fifth_of_its_series(tmp_path, monkeypatch):
    import math
    import torch
    from telos.blueprint_runner import HELD_OUT_SERIES, series_cutoff
    assert series_cutoff(100, 12) == 80 and series_cutoff(14, 12) is None and series_cutoff(4, 2) is None
    monkeypatch.chdir(tmp_path)
    lines = ["temp,wind"] + [f"{math.sin(i / 7):.4f},{math.cos(i / 11):.4f}" for i in range(100)]
    (tmp_path / "weather.csv").write_text("\n".join(lines))
    folder = train(_forecaster(2), 120, tmp_path / "weather.csv")
    assert torch.load(Path(folder) / "weights.pt", weights_only=False)["held_out"] == HELD_OUT_SERIES
    found = be.evaluate(folder)
    assert found["kind"] == "forecaster" and found["seen"] == "held out" and found["total"] == 20
    assert found["columns"] == ["temp", "wind"]
    assert found["naive_error"] > 0 and found["skill"] == pytest.approx(1 - found["mean_error"] / found["naive_error"], abs=1e-3)
    line = found["lines"][0]
    assert line["start"] == 80 and line["first"] == 68 and len(line["real"][0]) == 32 and len(line["guess"][0]) == 20
    errors = [item["error"] for item in found["worst"]]
    assert errors == sorted(errors, reverse=True) and all(80 <= item["row"] < 100 for item in found["worst"])
    assert be.listing()[0]["family"] == "forecaster"


def test_a_forecaster_without_a_file_is_tested_on_new_waves(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["gru"], 20)
    found = be.evaluate(folder)
    assert found["seen"] == "fresh" and found["total"] == 100 and len(found["lines"]) == 4
    assert found["lines"][0]["title"] == "Wave 1" and len(found["lines"][0]["guess"][0]) == 25


def test_a_series_in_large_units_is_scaled_from_its_training_rows_and_predicted_in_its_own_units(tmp_path, monkeypatch):
    import math
    import torch
    torch.manual_seed(0)
    monkeypatch.chdir(tmp_path)
    # Around 1000, with the last fifth higher still, so a scale that peeked at it would show.
    rows = [f"{1000 + 50 * math.sin(i / 6) + (200 if i >= 80 else 0):.3f},{20 + 5 * math.cos(i / 9):.3f}" for i in range(100)]
    (tmp_path / "plant.csv").write_text("\n".join(rows))
    folder = train(_forecaster(2), 200, tmp_path / "plant.csv")
    scale = torch.load(Path(folder) / "weights.pt", weights_only=False)["scale"]
    first_80 = torch.tensor([[float(v) for v in row.split(",")] for row in rows[:80]])
    assert scale["mean"] == pytest.approx(first_80.mean(dim=0).tolist(), rel=1e-5)
    found = be.evaluate(folder)
    guesses = found["lines"][0]["guess"][0]
    assert min(guesses) > 800  # in the series' own units, not around 0
