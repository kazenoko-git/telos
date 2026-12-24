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


def test_a_model_that_is_not_a_classifier_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["lstm"], 2)
    with pytest.raises(ValueError, match="only classifiers"):
        be.evaluate(folder)
    assert not be.listing()[0]["classifier"]


def test_an_old_table_model_asks_for_a_table_instead_of_guessing_what_it_trained_on(tmp_path, monkeypatch):
    import torch
    monkeypatch.chdir(tmp_path)
    folder = train(examples()["residual"], 2)
    saved = torch.load(Path(folder) / "weights.pt", weights_only=False)
    del saved["dataset"], saved["held_out"]
    torch.save(saved, Path(folder) / "weights.pt")
    with pytest.raises(ValueError, match="before Télos noted"):
        be.evaluate(folder)
