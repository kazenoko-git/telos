"""Define, build, and exercise ML architectures from graph or Python blueprints."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import importlib
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn

from .desktop_schema import OPERATORS as SPECS, Operator, examples, studio_schema


class Merge(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def forward(self, left, right):
        return left + right if self.dim is None else torch.cat((left, right), dim=self.dim)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x):
        return self.attention(x, x, x, need_weights=False)[0]


class Reshape(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        return x.reshape(x.shape[0], *self.shape)


def _runtime_operator(spec):
    if spec.factory is None:
        return spec
    if spec.factory.startswith("nn."):
        factory = getattr(nn, spec.factory[3:])
    else:
        factory = {"Merge": Merge, "SelfAttention": SelfAttention, "Reshape": Reshape}[spec.factory]
    return replace(spec, factory=factory)


OPERATORS = {key: _runtime_operator(spec) for key, spec in SPECS.items()}
DTYPES = {"float32": torch.float32, "float64": torch.float64, "int64": torch.int64}
MAX_EXAMPLE_ELEMENTS = 2_000_000


def sample_inputs(spec):
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Declare at least one named example input")
    result = {}
    for name, item in spec.items():
        if not isinstance(name, str) or not name.isidentifier() or not isinstance(item, dict):
            raise ValueError("Example inputs need identifier names and tensor specifications")
        shape, dtype = item.get("shape"), item.get("dtype", "float32")
        if (not isinstance(shape, list) or not shape or
                not all(type(size) is int and size > 0 for size in shape) or
                math.prod(shape) > MAX_EXAMPLE_ELEMENTS):
            raise ValueError(f"{name}: expected a valid positive sample shape")
        if dtype not in DTYPES:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        result[name] = (torch.zeros(shape, dtype=torch.int64) if dtype == "int64"
                        else torch.randn(shape, dtype=DTYPES[dtype]))
    return result


def _reference(ref):
    if not isinstance(ref, str):
        raise ValueError("Connections must be string references")
    name, marker, port = ref.partition(":")
    if not name.isidentifier() or (marker and not (port.isdecimal() or port.isidentifier())):
        raise ValueError(f"Invalid connection {ref!r}; use node, node:0 or node:output")
    return name, (int(port) if port.isdecimal() else port) if marker else None


def _resolve(values, ref):
    name, port = _reference(ref)
    value = values[name]
    if port is None:
        return value
    if isinstance(port, str):
        if not isinstance(value, dict) or port not in value:
            raise ValueError(f"{ref} does not refer to an available named output")
        return value[port]
    if not isinstance(value, (tuple, list)) or port >= len(value):
        raise ValueError(f"{ref} does not refer to an available output")
    return value[port]


def _custom(params):
    factory = params.pop("factory", None)
    if not isinstance(factory, str) or factory.count(":") != 1:
        raise ValueError("Custom operators need a Python factory named module:function")
    module, name = factory.split(":")
    if not all(token.isidentifier() for token in module.split(".") + [name]):
        raise ValueError("Custom operator factory must be module:function")
    result = getattr(importlib.import_module(module), name)(**params)
    if not isinstance(result, nn.Module):
        raise ValueError(f"{factory} must return torch.nn.Module")
    return result


class Architecture(nn.Module):
    def __init__(self, blueprint, *, trusted_python=False):
        super().__init__()
        if not isinstance(blueprint, dict) or type(blueprint.get("version")) is not int or blueprint["version"] != 1:
            raise ValueError("Use a version 1 architecture blueprint")
        self.inputs = blueprint.get("inputs")
        if not isinstance(self.inputs, dict) or not self.inputs or not all(key.isidentifier() for key in self.inputs):
            raise ValueError("Architecture inputs must have unique identifier names")
        rows = blueprint.get("nodes")
        self.outputs = blueprint.get("outputs")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Add at least one architecture operator")
        if not isinstance(self.outputs, dict) or not self.outputs or not all(key.isidentifier() for key in self.outputs):
            raise ValueError("Name at least one architecture output")
        nodes = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each architecture node must be an object")
            id, op = row.get("id"), row.get("op")
            if not isinstance(id, str) or not id.isidentifier() or id in nodes or id in self.inputs:
                raise ValueError(f"Invalid or duplicate node identifier: {id!r}")
            if op not in OPERATORS:
                raise ValueError(f"{id}: unknown operator {op!r}")
            references, params = row.get("inputs"), row.get("params", {})
            if (not isinstance(references, list) or not isinstance(params, dict)
                    or (op != "custom" and len(references) != len(OPERATORS[op].ports))):
                raise ValueError(f"{id}: invalid inputs or parameters for {op}")
            nodes[id] = (op, references, params)
        available = set(self.inputs) | set(nodes)
        dependencies = {id: {_reference(ref)[0] for ref in row[1]} for id, row in nodes.items()}
        unknown = (set.union(*dependencies.values()) | {_reference(ref)[0] for ref in self.outputs.values()}) - available
        if unknown:
            raise ValueError("Unknown connection source: " + ", ".join(sorted(unknown)))
        self.order = []
        built = set(self.inputs)
        pending = dict(dependencies)
        while pending:
            ready = [id for id, parents in pending.items() if parents <= built]
            if not ready:
                raise ValueError("Architecture has a connection cycle: " + ", ".join(pending))
            self.order.extend(ready)
            built.update(ready)
            for id in ready:
                del pending[id]
        self.layers = nn.ModuleList()
        self.references = []
        for id in self.order:
            op, references, params = nodes[id]
            operator = OPERATORS[op]
            options = {**operator.defaults, **params}
            if op == "custom":
                if not trusted_python:
                    raise ValueError("Custom modules require explicitly trusted Python")
                module = _custom(options)
            else:
                module = operator.factory(**options)
            self.layers.append(module)
            self.references.append(references)

    def execute(self, inputs):
        values = dict(inputs)
        for id, layer, refs in zip(self.order, self.layers, self.references, strict=True):
            try:
                values[id] = layer(*[_resolve(values, ref) for ref in refs])
            except (RuntimeError, TypeError, ValueError, IndexError) as error:
                raise ValueError(f"{id}: {error}") from error
        return {name: _resolve(values, ref) for name, ref in self.outputs.items()}, values

    def forward(self, **inputs):
        return self.execute(inputs)[0]


def describe(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
    if isinstance(value, (tuple, list)):
        return [describe(item) for item in value]
    if isinstance(value, dict):
        return {key: describe(item) for key, item in value.items()}
    return {"type": type(value).__name__}


def inspect_blueprint(source, *, trusted_python=False, source_path=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        try:
            blueprint = json.loads(source)
        except json.JSONDecodeError:
            if not trusted_python:
                raise ValueError("Use valid architecture JSON or explicitly trust a Python blueprint") from None
            scope = {"__name__": "__telos_blueprint__", "__file__": str(source_path or "<blueprint>")}
            with redirect_stdout(sys.stderr):
                exec(compile(source, scope["__file__"], "exec"), scope)
                blueprint = scope.get("ARCHITECTURE")
                if blueprint is None:
                    model = scope["build_model"]()
                    if not isinstance(model, nn.Module):
                        raise ValueError("build_model() must return torch.nn.Module")
                    inputs = sample_inputs(scope.get("INPUTS"))
                    with torch.inference_mode():
                        outputs = model(**inputs)
                    return _report(model, inputs, outputs, {})
        with redirect_stdout(sys.stderr):
            model = Architecture(blueprint, trusted_python=trusted_python).eval()
            inputs = sample_inputs(model.inputs)
            with torch.inference_mode():
                outputs, values = model.execute(inputs)
        return _report(model, inputs, outputs, {key: values[key] for key in model.order})


def _report(model, inputs, outputs, nodes):
    return {
        "inputs": describe(inputs), "nodes": describe(nodes), "outputs": describe(outputs),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("studio", help="Emit built-in operators and example architectures as JSON")
    inspect = commands.add_parser("inspect", help="Build an architecture and run a sample forward pass")
    inspect.add_argument("source", help="Path to a blueprint or - for stdin")
    inspect.add_argument("--trusted-python", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "studio":
            data = studio_schema()
        else:
            path = None if args.source == "-" else Path(args.source).resolve()
            source = sys.stdin.read() if path is None else path.read_text(encoding="utf-8")
            data = inspect_blueprint(source, trusted_python=args.trusted_python, source_path=path)
        print(json.dumps(data, ensure_ascii=False))
    except Exception as error:
        parser.exit(1, f"Architecture blueprint: {error}\n")
