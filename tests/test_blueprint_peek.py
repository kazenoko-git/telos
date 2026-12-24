"""Peeking at a block runs real example data up to it and returns something to look at."""

import json

import pytest

from telos.blueprint_runner import run
from telos.desktop_schema import examples


def peek(name, node, **extra):
    return run({"source": json.dumps(examples()[name]), "action": "peek", "node": node, **extra})


def test_image_blocks_show_their_feature_maps_and_the_input():
    result = peek("vision", "conv")
    assert result["source"] == "Two shapes it never trained on"
    assert result["view"]["show"] == "image"
    image = result["view"]["image"]
    assert len(image["rgb"]) == image["width"] * image["height"] * 3
    assert image["height"] == 16 and image["width"] == 8 * 17 - 1
    assert result["view"]["caption"] == "8 of 16 feature maps"
    assert result["input"]["caption"] == "Colour image"
    assert result["trained"] is False


def test_vector_blocks_show_their_numbers():
    view = peek("vision", "head")["view"]
    assert view["show"] == "values" and len(view["values"]) == view["total"] == 10
    assert set(view["stats"]) == {"min", "max", "mean", "std"}


def test_text_inputs_show_tokens_and_their_text():
    blueprint = examples()["transformer"]
    view = peek("transformer", next(iter(blueprint["inputs"])))["view"]
    assert view["show"] == "tokens" and view["text"]


def test_a_checkpoint_for_other_source_is_not_used(tmp_path):
    import torch

    stale = tmp_path / "old.pt"
    torch.save({"source_hash": "something else", "weights": {}}, stale)
    assert peek("residual", "expand", checkpoint=str(stale))["trained"] is False


def test_unknown_blocks_are_refused():
    with pytest.raises(ValueError, match="no block called"):
        peek("residual", "nope")


@pytest.mark.parametrize("name", sorted(examples()))
def test_every_example_can_be_peeked_at_its_last_block(name):
    last = examples()[name]["nodes"][-1]["id"]
    assert peek(name, last)["view"]
