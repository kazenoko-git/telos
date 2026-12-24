"""Starters train in about a second, and what they predict is about examples they never saw."""

import json
import time

import pytest

from telos.blueprint_runner import run
from telos.blueprint_starters import COLOR_NAMES, color_name, named_colors, starters, varied_shapes
from telos.desktop_schema import studio_schema


@pytest.fixture(autouse=True)
def in_a_scratch_folder(tmp_path, monkeypatch):
    """Training saves weights in the current folder; keep them out of the project."""
    monkeypatch.chdir(tmp_path)


def train(name):
    blueprint = starters()[name]
    started = time.perf_counter()
    result = run({"source": json.dumps(blueprint), "action": "train", **blueprint["training"]})
    return result, time.perf_counter() - started


@pytest.mark.parametrize("name", ["shapes", "colors"])
def test_classifier_starters_get_unseen_examples_right(name):
    result, seconds = train(name)
    assert seconds < 10
    shown = result["predictions"]
    right = sum(item["guess"] == item["truth"] for item in shown["items"])
    assert len(shown["items"]) == 8 and right >= 6


def test_shape_predictions_carry_their_pictures():
    item = train("shapes")[0]["predictions"]["items"][0]
    picture = item["picture"]
    assert len(picture["rgb"]) == picture["width"] * picture["height"] * 3
    assert item["truth"] in {"circle", "square", "triangle", "cross"}


def test_the_writer_continues_each_start_with_letters():
    shown = train("writer")[0]["predictions"]
    assert shown["kind"] == "text" and len(shown["items"]) == 3
    for item in shown["items"]:
        assert item["prompt"].endswith(" ") and len(item["text"]) == 24


def test_shapes_vary_so_the_model_must_learn_the_shape():
    images, labels = varied_shapes(16, 8, seed=1)
    assert labels == [0, 1, 2, 3, 0, 1, 2, 3]
    assert len({image.tobytes() for image in images}) == 8
    assert varied_shapes(16, 8, seed=1)[0][0].tobytes() == images[0].tobytes()


def test_colors_are_named_by_hue():
    assert COLOR_NAMES[color_name((1, 0, 0))] == "red"
    assert COLOR_NAMES[color_name((0, 0, 1))] == "blue"
    assert COLOR_NAMES[color_name((1, 1, 0))] == "yellow"
    _, names = named_colors(8, seed=3, spread=True)
    assert len(set(names.tolist())) >= 5


def test_the_app_gets_the_starters():
    assert set(studio_schema()["starters"]) == {"shapes", "writer", "colors"}


def test_a_starter_trained_with_other_settings_still_shows_predictions():
    blueprint = starters()["colors"]
    result = run({"source": json.dumps(blueprint), "action": "train", "steps": 5})
    assert result["predictions"]["kind"] == "colors"


def test_blocks_name_themselves_when_they_cannot_be_built():
    from telos.blueprints import Architecture

    blueprint = starters()["writer"]
    blueprint["nodes"][2]["params"]["num_heads"] = 5
    with pytest.raises(ValueError, match="^look_back: "):
        Architecture(blueprint)


def test_shared_sizes_drive_every_block_that_names_them():
    from telos.blueprints import apply_sizes, inspect_blueprint

    blueprint = starters()["writer"]
    blueprint["sizes"]["d_model"] = 32
    report = inspect_blueprint(json.dumps(blueprint))
    assert report["nodes"]["steady"]["shape"][-1] == 32
    resolved = apply_sizes(blueprint)
    assert resolved["nodes"][2]["params"] == {"embed_dim": 32, "num_heads": 4, "causal": True}
    assert blueprint["nodes"][2]["params"]["embed_dim"] == "$d_model"  # the original keeps its names


def test_input_shapes_and_subgraphs_use_shared_sizes():
    from telos.blueprints import apply_sizes

    blueprint = {"version": 1, "sizes": {"width": 8},
                 "inputs": {"x": {"shape": [2, "$width"], "dtype": "float32"}},
                 "nodes": [{"id": "a", "op": "linear", "inputs": ["x"], "params": {"in_features": "$width", "out_features": 3}}],
                 "outputs": {"y": "a"},
                 "subgraphs": {"inner": {"inputs": {"z": {"shape": [2, "$width"]}},
                                         "nodes": [{"id": "b", "op": "linear", "inputs": ["z"], "params": {"in_features": "$width", "out_features": 2}}],
                                         "outputs": {"o": "b"}}}}
    resolved = apply_sizes(blueprint)
    assert resolved["inputs"]["x"]["shape"] == [2, 8]
    assert resolved["subgraphs"]["inner"]["nodes"][0]["params"]["in_features"] == 8
    assert resolved["subgraphs"]["inner"]["inputs"]["z"]["shape"] == [2, 8]


@pytest.mark.parametrize("sizes, message", [({}, "no shared size called width"), ({"width": 0}, "above zero"), ({"width": "8"}, "above zero")])
def test_bad_shared_sizes_are_refused(sizes, message):
    from telos.blueprints import apply_sizes

    blueprint = {"version": 1, "sizes": sizes, "inputs": {"x": {"shape": [2, 4]}},
                 "nodes": [{"id": "a", "op": "linear", "inputs": ["x"], "params": {"in_features": "$width", "out_features": 3}}],
                 "outputs": {"y": "a"}}
    with pytest.raises(ValueError, match=message):
        apply_sizes(blueprint)
