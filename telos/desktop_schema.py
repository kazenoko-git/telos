"""Desktop metadata available before a tensor runtime is loaded."""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Operator:
    label: str
    factory: object
    defaults: dict
    ports: tuple[str, ...] = ("input",)


OPERATORS = {
    "linear": Operator("Linear", "nn.Linear", {"in_features": 64, "out_features": 64}),
    "gelu": Operator("GELU", "nn.GELU", {}),
    "relu": Operator("ReLU", "nn.ReLU", {}),
    "layer_norm": Operator("Layer norm", "nn.LayerNorm", {"normalized_shape": 64}),
    "embedding": Operator("Embedding", "nn.Embedding", {"num_embeddings": 256, "embedding_dim": 64}),
    "conv2d": Operator("Convolution 2D", "nn.Conv2d", {
        "in_channels": 3, "out_channels": 16, "kernel_size": 3, "padding": 1,
    }),
    "max_pool2d": Operator("Max pool 2D", "nn.MaxPool2d", {"kernel_size": 2}),
    "flatten": Operator("Flatten", "nn.Flatten", {"start_dim": 1}),
    "reshape": Operator("Reshape", "Reshape", {"shape": [8, 8]}),
    "attention": Operator("Self-attention", "SelfAttention", {"embed_dim": 64, "num_heads": 4}),
    "gru": Operator("GRU", "nn.GRU", {"input_size": 64, "hidden_size": 64, "batch_first": True}),
    "dropout": Operator("Dropout", "nn.Dropout", {"p": 0.1}),
    "add": Operator("Add", "Merge", {}, ("left", "right")),
    "concat": Operator("Concatenate", "Merge", {"dim": -1}, ("left", "right")),
    "custom": Operator("Custom Python module", None, {"factory": "my_layers:create"}, ("input",)),
}


def examples():
    def node(id, op, inputs, **params):
        return {"id": id, "op": op, "inputs": inputs, "params": params}

    return {
        "residual": {
            "version": 1, "name": "Residual MLP",
            "inputs": {"features": {"shape": [2, 64], "dtype": "float32"}},
            "nodes": [
                node("expand", "linear", ["features"], in_features=64, out_features=128),
                node("activate", "gelu", ["expand"]),
                node("compress", "linear", ["activate"], in_features=128, out_features=64),
                node("residual", "add", ["compress", "features"]),
                node("head", "linear", ["residual"], in_features=64, out_features=10),
            ],
            "outputs": {"logits": "head", "representation": "residual"},
        },
        "transformer": {
            "version": 1, "name": "Transformer Encoder",
            "inputs": {"tokens": {"shape": [2, 16], "dtype": "int64"}},
            "nodes": [
                node("embedding", "embedding", ["tokens"], num_embeddings=256, embedding_dim=64),
                node("attention", "attention", ["embedding"], embed_dim=64, num_heads=4),
                node("residual", "add", ["attention", "embedding"]),
                node("normalized", "layer_norm", ["residual"], normalized_shape=64),
                node("head", "linear", ["normalized"], in_features=64, out_features=32),
            ],
            "outputs": {"scores": "head"},
        },
        "vision": {
            "version": 1, "name": "Convolutional Classifier",
            "inputs": {"image": {"shape": [2, 3, 16, 16], "dtype": "float32"}},
            "nodes": [
                node("conv", "conv2d", ["image"], in_channels=3, out_channels=16, kernel_size=3, padding=1),
                node("activation", "relu", ["conv"]),
                node("pool", "max_pool2d", ["activation"], kernel_size=2),
                node("flat", "flatten", ["pool"], start_dim=1),
                node("head", "linear", ["flat"], in_features=1024, out_features=10),
            ],
            "outputs": {"logits": "head"},
        },
    }


def studio_schema():
    from telos.desktop_tools import TOOLS

    return {
        "operators": {key: {"label": op.label, "defaults": op.defaults, "ports": op.ports}
                      for key, op in OPERATORS.items()},
        "examples": examples(),
        "tools": TOOLS,
    }


if __name__ == "__main__":
    print(json.dumps(studio_schema(), ensure_ascii=False))
