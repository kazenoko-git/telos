"""Blocks declare the kinds of data they take; every built-in example must agree with them."""

import json

import pytest

from telos.blueprints import inspect_blueprint
from telos.blueprint_starters import starters
from telos.desktop_schema import DATA_KINDS, OPERATORS, data_kind, examples


def everything():
    return {**examples(), **{"starter-" + key: model for key, model in starters().items()}}


def test_declared_kinds_are_known():
    for key, op in OPERATORS.items():
        assert set(op.accepts) <= set(DATA_KINDS), key


def test_kinds_come_from_shape_and_dtype():
    assert data_kind([2, 16], "int64") == "tokens"
    assert data_kind([2, 64]) == "vector"
    assert data_kind([2, 16, 64]) == "sequence"
    assert data_kind([2, 3, 32, 32]) == "image"
    assert data_kind([2, 1, 8, 8, 8]) == "volume"
    assert data_kind({"type": "dict"}) is None


def _source_value(report, ref):
    id, _, port = ref.partition(":")
    value = report["inputs"].get(id, report["nodes"].get(id))
    if port and isinstance(value, list):
        value = value[int(port)] if port.isdigit() else None
    elif port and isinstance(value, dict):
        value = value.get(port)
    return value


@pytest.mark.parametrize("name", sorted(everything()))
def test_examples_feed_each_block_a_kind_it_takes(name):
    blueprint = everything()[name]
    report = inspect_blueprint(json.dumps(blueprint))
    for node in blueprint["nodes"]:
        accepts = OPERATORS[node["op"]].accepts
        if not accepts or not node["inputs"]:
            continue
        value = _source_value(report, node["inputs"][0])
        kind = data_kind(value.get("shape"), value.get("dtype")) if isinstance(value, dict) else None
        assert kind is None or kind in accepts, f"{name}: {node['id']} ({node['op']}) gets {kind} {value}"
