import json

import pytest
import torch

from telos.blueprints import Architecture, examples, inspect_blueprint, sample_inputs


@pytest.mark.parametrize(("name", "output", "shape"), [
    ("residual", "logits", [2, 10]),
    ("transformer", "scores", [2, 16, 32]),
    ("vision", "logits", [2, 10]),
])
def test_architecture_runs_and_backpropagates(name, output, shape):
    blueprint = examples()[name]
    blueprint["nodes"].reverse()
    model = Architecture(blueprint)
    result = model(**sample_inputs(model.inputs))
    assert list(result[output].shape) == shape
    result[output].square().mean().backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum().item() > 0
               for parameter in model.parameters())


def test_cycle_fails_before_model_execution():
    blueprint = examples()["residual"]
    blueprint["nodes"][0]["inputs"] = ["head"]
    with pytest.raises(ValueError, match="connection cycle"):
        Architecture(blueprint)


def test_recurrent_module_can_reference_both_outputs():
    blueprint = {
        "version": 1, "name": "Recurrent encoder",
        "inputs": {"input_tensor": {"shape": [2, 5, 64]}},
        "nodes": [{"id": "encoder", "op": "gru", "inputs": ["input_tensor"]}],
        "outputs": {"sequence": "encoder:0", "hidden": "encoder:1"},
    }
    report = inspect_blueprint(json.dumps(blueprint))
    assert report["outputs"]["sequence"]["shape"] == [2, 5, 64]
    assert report["outputs"]["hidden"]["shape"] == [1, 2, 64]


def test_python_mode_builds_actual_user_model():
    source = """
from torch import nn
INPUTS = {"vector": {"shape": [3, 4]}}
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 7)
    def forward(self, vector):
        return self.linear(vector)

def build_model():
    return Network()
"""
    with pytest.raises(ValueError, match="explicitly trust"):
        inspect_blueprint(source)
    report = inspect_blueprint(source, trusted_python=True)
    assert report["outputs"]["shape"] == [3, 7]
    assert report["parameters"] == 35


def test_inspect_reports_each_blocks_parameters():
    import json as _json

    from telos.blueprints import inspect_blueprint
    from telos.desktop_schema import examples

    report = inspect_blueprint(_json.dumps(examples()["residual"]))
    per_block = report["node_parameters"]
    assert per_block["expand"] == 64 * 128 + 128
    assert per_block["activate"] == 0
    assert sum(per_block.values()) == report["parameters"]
