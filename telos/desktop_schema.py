"""Desktop metadata available before a tensor runtime is loaded."""

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Operator:
    label: str
    factory: object
    defaults: dict
    ports: tuple[str, ...] = ("input",)
    category: str = "layers"
    port_types: tuple[str, ...] = ("tensor",)
    output_ports: tuple[str, ...] = ()
    accepts: tuple[str, ...] = ()  # data kinds the first input takes; empty takes anything


# What a tensor holds, read from its shape with the batch first. The canvas shows these kinds on
# blocks and refuses a drop whose input a block cannot take.
DATA_KINDS = {
    "tokens": "Whole numbers, such as token IDs",
    "vector": "One row of numbers per example",
    "sequence": "A row of numbers for each step",
    "image": "Channels × height × width",
    "volume": "Channels × depth × height × width",
}


def data_kind(shape, dtype="float32"):
    if not isinstance(shape, (list, tuple)):
        return None
    if str(dtype).startswith(("int", "uint", "long")):
        return "tokens"
    return {2: "vector", 3: "sequence", 4: "image", 5: "volume"}.get(len(shape))


ACCEPTS = {
    **dict.fromkeys(("conv3d", "pool3d", "up3d"), ("volume",)),
    **dict.fromkeys(("conv2d", "conv_transpose2d", "max_pool2d", "avg_pool2d", "upsample", "batch_norm2d",
                     "group_norm"), ("image",)),
    "conv1d": ("sequence",),
    "embedding": ("tokens",),
    **dict.fromkeys(("linear", "layer_norm", "rms_norm"), ("vector", "sequence")),
    **dict.fromkeys(("attention", "cross_attention", "lstm", "rnn", "gru", "moe_dispatch", "causal_mask", "positional_embedding"),
                    ("sequence",)),
}


OPERATORS = {
    **{
        f"conv{dim}d": Operator(f"Convolution {dim}D", f"nn.Conv{dim}d", {
            "in_channels": channels, "out_channels": 8, "kernel_size": 3, "stride": 1, "padding": 1,
        }) for dim, channels in ((1, 1), (3, 3))
    },
    "pool3d": Operator("Max pool 3D", "nn.MaxPool3d", {"kernel_size": 2}),
    "up3d": Operator("Transpose convolution 3D", "nn.ConvTranspose3d",
                     {"in_channels": 8, "out_channels": 8, "stride": 2, "kernel_size": 2}),
    "amax": Operator("Global maximum", "Reduce", {"op": "max", "dim": 1, "keepdim": True}, category="math"),
    # Core neural layers
    "linear": Operator("Linear", "nn.Linear", {"in_features": 64, "out_features": 64}, ("input",), "layers", ("tensor",)),
    "conv2d": Operator("Convolution 2D", "nn.Conv2d", {
        "in_channels": 3, "out_channels": 16, "kernel_size": 3, "stride": 1, "padding": 1,
    }, ("input",), "layers", ("tensor",)),
    "conv_transpose2d": Operator("Conv transpose 2D", "nn.ConvTranspose2d", {
        "in_channels": 64, "out_channels": 32, "kernel_size": 4, "stride": 2, "padding": 1,
    }, ("input",), "layers", ("tensor",)),
    "embedding": Operator("Embedding", "nn.Embedding", {"num_embeddings": 256, "embedding_dim": 64}, ("input",), "layers", ("tensor",)),
    "positional_embedding": Operator("Positional embedding", "PositionalEmbedding", {
        "max_length": 128, "embedding_dim": 64,
    }, ("input",), "layers", ("tensor",)),
    "max_pool2d": Operator("Max pool 2D", "nn.MaxPool2d", {"kernel_size": 2}, ("input",), "layers", ("tensor",)),
    "avg_pool2d": Operator("Avg pool 2D", "nn.AvgPool2d", {"kernel_size": 2}, ("input",), "layers", ("tensor",)),
    "upsample": Operator("Upsample 2D", "nn.Upsample", {"scale_factor": 2, "mode": "nearest"}, ("input",), "layers", ("tensor",)),
    "dropout": Operator("Dropout", "nn.Dropout", {"p": 0.1}, ("input",), "layers", ("tensor",)),
    "identity": Operator("Identity", "nn.Identity", {}, ("input",), "layers", ("any",)),

    # Normalization
    "layer_norm": Operator("Layer norm", "nn.LayerNorm", {"normalized_shape": 64}, ("input",), "norm", ("tensor",)),
    "rms_norm": Operator("RMS norm", "RMSNorm", {"dim": 64, "eps": 1e-6}, ("input",), "norm", ("tensor",)),
    "group_norm": Operator("Group norm", "nn.GroupNorm", {"num_groups": 8, "num_channels": 32}, ("input",), "norm", ("tensor",)),
    "batch_norm2d": Operator("Batch norm 2D", "nn.BatchNorm2d", {"num_features": 32}, ("input",), "norm", ("tensor",)),

    # Activations
    "gelu": Operator("GELU", "nn.GELU", {}, ("input",), "activations", ("tensor",)),
    "relu": Operator("ReLU", "nn.ReLU", {}, ("input",), "activations", ("tensor",)),
    "silu": Operator("SiLU", "nn.SiLU", {}, ("input",), "activations", ("tensor",)),
    "tanh": Operator("Tanh", "nn.Tanh", {}, ("input",), "activations", ("tensor",)),
    "sigmoid": Operator("Sigmoid", "nn.Sigmoid", {}, ("input",), "activations", ("tensor",)),
    "softmax": Operator("Softmax", "nn.Softmax", {"dim": -1}, ("input",), "activations", ("tensor",)),

    # Shape, indexing & tensor manipulation
    "flatten": Operator("Flatten", "nn.Flatten", {"start_dim": 1}, ("input",), "shape", ("tensor",)),
    "reshape": Operator("Reshape", "Reshape", {"shape": [8, 8]}, ("input",), "shape", ("tensor",)),
    "broadcast_spatial": Operator("Broadcast to 2D", "BroadcastSpatial", {}, ("input",), "shape", ("tensor",)),
    "unsqueeze": Operator("Unsqueeze", "Unsqueeze", {"dim": -1}, ("input",), "shape", ("tensor",)),
    "squeeze": Operator("Squeeze", "Squeeze", {"dim": -1}, ("input",), "shape", ("tensor",)),
    "permute": Operator("Permute", "Permute", {"dims": [0, 2, 1]}, ("input",), "shape", ("tensor",)),
    "slice": Operator("Slice", "Slice", {"dim": -1, "start": 0, "end": 16}, ("input",), "shape", ("tensor",)),
    "index_select": Operator("Index select", "IndexSelect", {"dim": 1}, ("input", "indices"), "shape", ("tensor", "tensor")),
    "gather": Operator("Gather", "Gather", {"dim": -1}, ("input", "indices"), "shape", ("tensor", "tensor")),
    "scatter_add": Operator("Scatter add", "ScatterAdd", {"dim": 0}, ("target", "indices", "source"), "shape", ("tensor", "tensor", "tensor")),
    "chunk": Operator("Chunk", "Chunk", {"chunks": 2, "dim": -1}, ("input",), "shape", ("tensor",), ("0", "1")),
    "concat": Operator("Concatenate", "Merge", {"dim": -1}, ("left", "right"), "shape", ("tensor", "tensor")),

    "topk": Operator("Top K", "TopK", {"k": 4, "dim": -1}, category="shape", output_ports=("0", "1")),
    "fixed_graph": Operator("Fixed relation graph", "FixedGraph", {"slots": 16, "hops": 2},
                            ("probabilities",), "sequence", ("tensor",), ("0", "1")),
    "causal_mask": Operator("Causal mask", "CausalMask", {}, category="sequence"),
    "softplus": Operator("Softplus", "nn.Softplus", {}, category="activations"),
    "vector_norm": Operator("L2 norm", "Reduce", {"op": "norm", "dim": -1, "keepdim": False}, category="math"),
    "detach": Operator("Stop gradient", "Detach", {}, category="math"),
    # Arithmetic, reductions & tensor creation
    "add": Operator("Add", "Merge", {}, ("left", "right"), "math", ("tensor", "tensor")),
    "sub": Operator("Subtract", "BinaryOp", {"op": "sub"}, ("left", "right"), "math", ("tensor", "tensor")),
    "mul": Operator("Multiply", "BinaryOp", {"op": "mul"}, ("left", "right"), "math", ("tensor", "tensor")),
    "div": Operator("Divide", "BinaryOp", {"op": "div"}, ("left", "right"), "math", ("tensor", "tensor")),
    "scale_shift": Operator("Scale & shift", "ScaleShift", {"scale": 1.0, "shift": 0.0}, ("input",), "math", ("tensor",)),
    "clamp": Operator("Clamp", "Clamp", {"min_val": -1.0, "max_val": 1.0}, ("input",), "math", ("tensor",)),
    "mean": Operator("Mean reduce", "Reduce", {"op": "mean", "dim": 1, "keepdim": False}, ("input",), "math", ("tensor",)),
    "sum": Operator("Sum reduce", "Reduce", {"op": "sum", "dim": 1, "keepdim": False}, ("input",), "math", ("tensor",)),
    "matmul": Operator("MatMul", "BinaryOp", {"op": "matmul"}, ("left", "right"), "math", ("tensor", "tensor")),
    "sinusoidal_embedding": Operator("Sinusoidal embedding", "SinusoidalEmbedding", {"dim": 64}, ("step",), "math", ("tensor",)),
    "randn_like": Operator("Random normal like", "RandnLike", {}, ("input",), "math", ("tensor",)),
    "constant": Operator("Constant tensor", "ConstantTensor", {"value": 0.0, "shape": [1]}, (), "math", ()),

    # Attention, sequence, recurrence & SSM
    "attention": Operator("Self-attention", "SelfAttention", {
        "embed_dim": 64, "num_heads": 4, "causal": False,
    }, ("input",), "attention", ("tensor",)),
    "cross_attention": Operator("Cross-attention", "CrossAttention", {
        "embed_dim": 64, "num_heads": 4,
    }, ("query", "context"), "attention", ("tensor", "tensor")),
    **{kind.lower(): Operator(kind, "nn." + kind, {
        "input_size": 8, "hidden_size": 8, "batch_first": True, "num_layers": 1,
    }, ("input",), "sequence", ("tensor",), ("0", "1")) for kind in ("LSTM", "RNN")},
    "gru": Operator("GRU", "nn.GRU", {
        "input_size": 64, "hidden_size": 64, "batch_first": True,
    }, ("input",), "sequence", ("tensor",), ("0", "1")),
    "ssm_step": Operator("SSM state step", "SSMStep", {
        "input_dim": 16, "state_dim": 32,
    }, ("x", "state"), "sequence", ("tensor", "state"), ("output", "state")),

    # Graph neural networks
    "graph_aggregate": Operator("Graph aggregate", "GraphAggregate", {
        "in_features": 16, "out_features": 32, "aggr": "mean",
    }, ("nodes", "edges"), "graph", ("tensor", "tensor")),

    # Routing & Mixture of Experts
    "moe_dispatch": Operator("Top-k MoE block", "MoEDispatch", {
        "embed_dim": 64, "hidden_dim": 128, "num_experts": 4, "top_k": 2,
    }, ("input",), "routing", ("tensor",), ("output", "utilization", "aux_loss")),

    # Diffusion primitives
    "cosine_schedule": Operator("Cosine noise schedule", "CosineSchedule", {
        "steps": 64,
    }, (), "diffusion", (), ("betas", "alphas", "cumulative", "variance", "clean_weight", "noisy_weight")),
    "ddpm_add_noise": Operator("DDPM forward noise", "DDPMAddNoise", {}, ("images", "schedule"), "diffusion", ("tensor", "dict"), ("noisy", "noise", "step")),
    "ddpm_reverse_step": Operator("DDPM reverse step", "DDPMReverseStep", {}, ("image", "predicted_noise", "step", "schedule"), "diffusion", ("tensor", "tensor", "scalar", "dict")),

    # Autoencoder / VAE
    "reparameterize": Operator("VAE reparameterize", "Reparameterize", {}, ("mu", "logvar"), "layers", ("tensor", "tensor")),

    # Losses
    "mse_loss": Operator("MSE loss", "LossOp", {"kind": "mse"}, ("prediction", "target"), "loss", ("tensor", "tensor")),
    "l1_loss": Operator("L1 loss", "LossOp", {"kind": "l1"}, ("prediction", "target"), "loss", ("tensor", "tensor")),
    "cross_entropy": Operator("Cross-entropy loss", "LossOp", {"kind": "cross_entropy"}, ("logits", "targets"), "loss", ("tensor", "tensor")),
    "bce_with_logits": Operator("BCE logits loss", "LossOp", {"kind": "bce_with_logits"}, ("logits", "targets"), "loss", ("tensor", "tensor")),
    "kl_divergence": Operator("VAE KL divergence", "KLDivergence", {"weight": 0.001}, ("mu", "logvar"), "loss", ("tensor", "tensor")),
    "clip_contrastive_loss": Operator("Contrastive loss", "ClipContrastiveLoss", {"temperature": 0.07}, ("image_embed", "text_embed"), "loss", ("tensor", "tensor")),

    # Reusable subgraphs & control flow
    "branch": Operator("If / else", None, {
        "then_body": "", "else_body": "", "match": "all",
    }, ("input", "condition"), "control", ("tensor", "condition")),
    "function": Operator("Python function", None, {
        "source": "def forward(x):\n    return x\n",
    }, ("input",), "extensions", ("any",)),
    "until": Operator("Repeat until", "LoopOp", {
        "subgraph": "", "steps": 16, "direction": "forward", "max_steps": 256,
    }, ("state",), "control", ("state",), ("state",)),
    "compare": Operator("Compare", "Compare", {"relation": "above", "threshold": 0.0}, ("value",), "control"),
    "subgraph": Operator("Subgraph call", "SubgraphCall", {"subgraph": ""}, ("input",), "control", ("any",)),
    "cond": Operator("Select by mask", "CondOp", {}, ("condition", "if_true", "if_false"), "control", ("condition", "any", "any")),
    "scan": Operator("For each time step", "ScanOp", {
        "subgraph": "", "dim": 1, "state_dim": 32,
    }, ("sequence",), "control", ("tensor",), ("outputs", "state")),
    "loop": Operator("Repeat", "LoopOp", {
        "subgraph": "", "steps": 64, "direction": "reverse", "max_steps": 256,
    }, ("state", "context"), "control", ("state", "any"), ("state",)),

    # Legacy custom escape hatch
    "custom": Operator("Custom Python module", None, {"factory": "my_layers:create"}, ("input",), "custom", ("any",)),
}
OPERATORS = {key: Operator(**{**op.__dict__, "accepts": ACCEPTS.get(key, ())}) for key, op in OPERATORS.items()}


def _node(id, op, inputs, **params):
    row = {"id": id, "op": op, "inputs": inputs, "params": params}
    return row


def _res_block_subgraph(incoming, outgoing):
    nodes = [
        _node("conv1", "conv2d", ["image"], in_channels=incoming, out_channels=outgoing, kernel_size=3, stride=1, padding=1),
        _node("time_proj", "linear", ["time"], in_features=64, out_features=outgoing),
        _node("time_2d", "broadcast_spatial", ["time_proj"]),
        _node("cond_add", "add", ["conv1", "time_2d"]),
        _node("norm", "group_norm", ["cond_add"], num_groups=8, num_channels=outgoing),
        _node("act", "silu", ["norm"]),
        _node("conv2", "conv2d", ["act"], in_channels=outgoing, out_channels=outgoing, kernel_size=3, stride=1, padding=1),
    ]
    if incoming != outgoing:
        nodes.append(_node("skip", "conv2d", ["image"], in_channels=incoming, out_channels=outgoing, kernel_size=1, stride=1, padding=0))
        skip_ref = "skip"
    else:
        skip_ref = "image"
    nodes.append(_node("out", "add", [skip_ref, "conv2"]))
    return {
        "inputs": {
            "image": {"type": "tensor", "shape": [2, incoming, 32, 32], "dtype": "float32"},
            "time": {"type": "tensor", "shape": [2, 64], "dtype": "float32"},
        },
        "nodes": nodes,
        "outputs": {"out": "out"},
    }


def ddpm_blueprint():
    """100% graphical 32x32 RGB DDPM with editable denoiser, schedule, loss, and reverse loop."""
    return {
        "version": 1,
        "name": "RGB Image DDPM (Graphical)",
        "inputs": {"images": {"shape": [2, 3, 32, 32], "dtype": "float32"}},
        "subgraphs": {
            "res_block_3_32": _res_block_subgraph(3, 32),
            "res_block_64_64": _res_block_subgraph(64, 64),
            "res_block_64_32": _res_block_subgraph(64, 32),
            "denoiser": {
                "inputs": {
                    "image": {"type": "tensor", "shape": [2, 3, 32, 32], "dtype": "float32"},
                    "step": {"type": "tensor", "shape": [2], "dtype": "int64"},
                },
                "nodes": [
                    _node("t_sin", "sinusoidal_embedding", ["step"], dim=64),
                    _node("t_lin1", "linear", ["t_sin"], in_features=64, out_features=64),
                    _node("t_act", "silu", ["t_lin1"]),
                    _node("t_emb", "linear", ["t_act"], in_features=64, out_features=64),
                    _node("encoder", "subgraph", ["image", "t_emb"], subgraph="res_block_3_32"),
                    _node("down", "conv2d", ["encoder:out"], in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
                    _node("mid1", "subgraph", ["down", "t_emb"], subgraph="res_block_64_64"),
                    _node("mid2", "subgraph", ["mid1:out", "t_emb"], subgraph="res_block_64_64"),
                    _node("up", "conv_transpose2d", ["mid2:out"], in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
                    _node("skip_cat", "concat", ["up", "encoder:out"], dim=1),
                    _node("decoder", "subgraph", ["skip_cat", "t_emb"], subgraph="res_block_64_32"),
                    _node("out_conv", "conv2d", ["decoder:out"], in_channels=32, out_channels=3, kernel_size=3, stride=1, padding=1),
                ],
                "outputs": {"predicted_noise": "out_conv"},
            },
            "reverse_step": {
                "inputs": {
                    "state": {"type": "state", "shape": [1, 3, 32, 32], "dtype": "float32"},
                    "step": {"type": "scalar", "shape": [1], "dtype": "int64"},
                    "context": {"type": "dict"},
                },
                "nodes": [
                    {**_node("denoise", "subgraph", ["state", "step"], subgraph="denoiser"), "weight_group": "ddpm_denoiser"},
                    _node("step_update", "ddpm_reverse_step", ["state", "denoise:predicted_noise", "step", "context"]),
                ],
                "outputs": {"state": "step_update"},
            },
            "sampler": {
                "inputs": {
                    "seed_noise": {"type": "tensor", "shape": [1, 3, 32, 32], "dtype": "float32"},
                },
                "nodes": [
                    _node("schedule", "cosine_schedule", [], steps=64),
                    _node("reverse_loop", "loop", ["seed_noise", "schedule"], subgraph="reverse_step", steps=64, direction="reverse", max_steps=256),
                    _node("clamped", "clamp", ["reverse_loop:state"], min_val=-1.0, max_val=1.0),
                    _node("pixels", "scale_shift", ["clamped"], scale=0.5, shift=0.5),
                ],
                "outputs": {"pixels": "pixels"},
            },
        },
        "nodes": [
            _node("schedule", "cosine_schedule", [], steps=64),
            _node("forward_noise", "ddpm_add_noise", ["images", "schedule"]),
            {**_node("denoiser", "subgraph", ["forward_noise:noisy", "forward_noise:step"], subgraph="denoiser"), "weight_group": "ddpm_denoiser"},
            _node("loss", "mse_loss", ["denoiser:predicted_noise", "forward_noise:noise"]),
        ],
        "outputs": {"loss": "loss", "predicted_noise": "denoiser:predicted_noise"},
        "training": {"adapter": "image", "optimizer": "adamw", "lr": 0.001, "steps": 450, "batch_size": 8},
        "inference": {"entry": "subgraph:sampler", "input": "seed_noise", "output": "pixels", "mode": "image"},
    }


def denoiser(kind, shape, op):
    return {
        "version": 1, "name": f"{kind.title()} denoiser",
        "inputs": {kind: {"shape": shape, "dtype": "float32"}},
        "nodes": [
            _node("encode", op, [kind], in_channels=shape[1], out_channels=8, kernel_size=3, padding=1),
            _node("activate", "relu", ["encode"]),
            _node("decode", op, ["activate"], in_channels=8, out_channels=shape[1], kernel_size=3, padding=1),
        ],
        "outputs": {"prediction": "decode"},
        "training": {"adapter": kind, "steps": 60, "batch_size": 4, "lr": 0.005},
        "inference": {"output": "prediction"},
    }


def examples():
    return {
        **{kind: {
            "version": 1, "name": kind.upper() + " forecaster",
            "inputs": {"sequence": {"shape": [2, 12, 8], "dtype": "float32"}},
            "nodes": [
                _node("memory", kind, ["sequence"], input_size=8, hidden_size=16, batch_first=True),
                _node("readout", "linear", ["memory:0"], in_features=16, out_features=8),
            ],
            "outputs": {"prediction": "readout"},
            "training": {"adapter": "sequence", "steps": 60, "lr": 0.005},
        } for kind in ("lstm", "rnn", "gru")},
        "points": {
            "version": 1, "name": "Point cloud denoiser",
            "inputs": {"points": {"shape": [2, 128, 3], "dtype": "float32"}},
            "nodes": [
                _node("embed", "linear", ["points"], in_features=3, out_features=32),
                _node("local", "relu", ["embed"]),
                _node("global_pool", "amax", ["local"], dim=1, keepdim=True),
                _node("combined", "add", ["local", "global_pool"]),
                _node("reconstruct", "linear", ["combined"], in_features=32, out_features=3),
            ],
            "outputs": {"prediction": "reconstruct"},
            "training": {"adapter": "points", "steps": 100, "lr": 0.005},
        },
        "volume": {
            "version": 1, "name": "3D U-Net denoiser",
            "inputs": {"volume": {"shape": [2, 1, 16, 16, 16], "dtype": "float32"}},
            "nodes": [
                _node("encode", "conv3d", ["volume"], in_channels=1, out_channels=8),
                _node("skip", "relu", ["encode"]),
                _node("down", "pool3d", ["skip"], kernel_size=2),
                _node("middle", "conv3d", ["down"], in_channels=8, out_channels=8),
                _node("activate", "relu", ["middle"]),
                _node("up", "up3d", ["activate"], in_channels=8, out_channels=8),
                _node("join", "concat", ["skip", "up"], dim=1),
                _node("decode", "conv3d", ["join"], in_channels=16, out_channels=1),
            ],
            "outputs": {"prediction": "decode"},
            "training": {"adapter": "volume", "steps": 40, "batch_size": 2, "lr": 0.003},
        },
        "audio": denoiser("audio", [2, 1, 4096], "conv1d"),
        "video": denoiser("video", [2, 3, 8, 24, 24], "conv3d"),
        "residual": {
            "version": 1, "name": "Residual MLP",
            "inputs": {"features": {"shape": [2, 64], "dtype": "float32"}},
            "nodes": [
                _node("expand", "linear", ["features"], in_features=64, out_features=128),
                _node("activate", "gelu", ["expand"]),
                _node("compress", "linear", ["activate"], in_features=128, out_features=64),
                _node("residual", "add", ["compress", "features"]),
                _node("head", "linear", ["residual"], in_features=64, out_features=10),
            ],
            "outputs": {"logits": "head", "representation": "residual"},
            "training": {"adapter": "tabular", "optimizer": "adamw", "lr": 0.005, "steps": 80, "batch_size": 16},
            "inference": {"entry": "root", "output": "logits", "mode": "probabilities"},
        },
        "ddpm": ddpm_blueprint(),
        "transformer": {
            "version": 1, "name": "Causal Transformer",
            "inputs": {"tokens": {"shape": [2, 16], "dtype": "int64"}},
            "nodes": [
                _node("embedding", "embedding", ["tokens"], num_embeddings=32, embedding_dim=64),
                _node("pos", "positional_embedding", ["embedding"], max_length=128, embedding_dim=64),
                _node("attn", "attention", ["pos"], embed_dim=64, num_heads=4, causal=True),
                _node("res1", "add", ["attn", "pos"]),
                _node("norm1", "layer_norm", ["res1"], normalized_shape=64),
                _node("ffn_up", "linear", ["norm1"], in_features=64, out_features=128),
                _node("ffn_act", "gelu", ["ffn_up"]),
                _node("ffn_down", "linear", ["ffn_act"], in_features=128, out_features=64),
                _node("res2", "add", ["ffn_down", "norm1"]),
                _node("norm2", "layer_norm", ["res2"], normalized_shape=64),
                _node("head", "linear", ["norm2"], in_features=64, out_features=32),
            ],
            "outputs": {"scores": "head"},
            "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.005, "steps": 80, "batch_size": 8},
            "inference": {"entry": "root", "output": "scores", "mode": "text"},
        },
        "moe_transformer": {
            "version": 1, "name": "Causal Transformer (Top-k MoE)",
            "inputs": {"tokens": {"shape": [2, 16], "dtype": "int64"}},
            "nodes": [
                _node("embedding", "embedding", ["tokens"], num_embeddings=32, embedding_dim=64),
                _node("pos", "positional_embedding", ["embedding"], max_length=128, embedding_dim=64),
                _node("attn", "attention", ["pos"], embed_dim=64, num_heads=4, causal=True),
                _node("res1", "add", ["attn", "pos"]),
                _node("norm1", "layer_norm", ["res1"], normalized_shape=64),
                _node("moe", "moe_dispatch", ["norm1"], embed_dim=64, hidden_dim=128, num_experts=4, top_k=2),
                _node("res2", "add", ["moe:output", "norm1"]),
                _node("norm2", "layer_norm", ["res2"], normalized_shape=64),
                _node("head", "linear", ["norm2"], in_features=64, out_features=32),
            ],
            "outputs": {"scores": "head", "utilization": "moe:utilization", "aux_loss": "moe:aux_loss"},
            "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.005, "steps": 80, "batch_size": 8},
            "inference": {"entry": "root", "output": "scores", "mode": "text"},
        },
        "vision": {
            "version": 1, "name": "Convolutional Classifier",
            "inputs": {"image": {"shape": [2, 3, 16, 16], "dtype": "float32"}},
            "nodes": [
                _node("conv", "conv2d", ["image"], in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
                _node("activation", "relu", ["conv"]),
                _node("pool", "max_pool2d", ["activation"], kernel_size=2),
                _node("flat", "flatten", ["pool"], start_dim=1),
                _node("head", "linear", ["flat"], in_features=1024, out_features=10),
            ],
            "outputs": {"logits": "head"},
            "training": {"adapter": "image_classifier", "optimizer": "adamw", "lr": 0.003, "steps": 60, "batch_size": 8},
            "inference": {"entry": "root", "output": "logits", "mode": "probabilities"},
        },
        "ssm_scan": {
            "version": 1, "name": "State-Space Sequence Scan",
            "inputs": {"sequence": {"shape": [2, 12, 8], "dtype": "float32"}},
            "subgraphs": {
                "ssm_cell": {
                    "inputs": {
                        "x": {"type": "tensor", "shape": [2, 8], "dtype": "float32"},
                        "state": {"type": "state", "shape": [2, 32], "dtype": "float32"},
                    },
                    "nodes": [
                        _node("step", "ssm_step", ["x", "state"], input_dim=8, state_dim=32),
                    ],
                    "outputs": {"output": "step:output", "state": "step:state"},
                },
            },
            "nodes": [
                _node("scan", "scan", ["sequence"], subgraph="ssm_cell", dim=1, state_dim=32),
                _node("head", "linear", ["scan:outputs"], in_features=32, out_features=8),
            ],
            "outputs": {"prediction": "head", "final_state": "scan:state"},
            "training": {"adapter": "sequence", "optimizer": "adamw", "lr": 0.005, "steps": 60, "batch_size": 8},
            "inference": {"entry": "root", "output": "prediction", "mode": "numeric"},
        },
        "gnn": {
            "version": 1, "name": "Graph Neural Classifier",
            "inputs": {
                "nodes": {"shape": [6, 16], "dtype": "float32"},
                "edges": {"shape": [2, 10], "dtype": "int64"},
            },
            "nodes": [
                _node("mp1", "graph_aggregate", ["nodes", "edges"], in_features=16, out_features=32, aggr="mean"),
                _node("act1", "relu", ["mp1"]),
                _node("mp2", "graph_aggregate", ["act1", "edges"], in_features=32, out_features=32, aggr="mean"),
                _node("act2", "relu", ["mp2"]),
                _node("pool", "mean", ["act2"], dim=0, keepdim=True),
                _node("head", "linear", ["pool"], in_features=32, out_features=3),
            ],
            "outputs": {"logits": "head"},
            "training": {"adapter": "graph", "optimizer": "adamw", "lr": 0.005, "steps": 60, "batch_size": 1},
            "inference": {"entry": "root", "output": "logits", "mode": "probabilities"},
        },
        "vae": {
            "version": 1, "name": "Convolutional VAE",
            "inputs": {"images": {"shape": [2, 3, 16, 16], "dtype": "float32"}},
            "nodes": [
                _node("enc_c1", "conv2d", ["images"], in_channels=3, out_channels=16, kernel_size=4, stride=2, padding=1),
                _node("enc_a1", "silu", ["enc_c1"]),
                _node("enc_c2", "conv2d", ["enc_a1"], in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1),
                _node("enc_a2", "silu", ["enc_c2"]),
                _node("enc_flat", "flatten", ["enc_a2"], start_dim=1),
                _node("mu", "linear", ["enc_flat"], in_features=512, out_features=16),
                _node("logvar", "linear", ["enc_flat"], in_features=512, out_features=16),
                _node("z", "reparameterize", ["mu", "logvar"]),
                _node("dec_fc", "linear", ["z"], in_features=16, out_features=512),
                _node("dec_rs", "reshape", ["dec_fc"], shape=[32, 4, 4]),
                _node("dec_u1", "conv_transpose2d", ["dec_rs"], in_channels=32, out_channels=16, kernel_size=4, stride=2, padding=1),
                _node("dec_a1", "silu", ["dec_u1"]),
                _node("dec_u2", "conv_transpose2d", ["dec_a1"], in_channels=16, out_channels=3, kernel_size=4, stride=2, padding=1),
                _node("recon", "tanh", ["dec_u2"]),
                _node("recon_loss", "mse_loss", ["recon", "images"]),
                _node("kl_loss", "kl_divergence", ["mu", "logvar"], weight=0.005),
                _node("loss", "add", ["recon_loss", "kl_loss"]),
            ],
            "outputs": {"loss": "loss", "reconstruction": "recon", "mu": "mu", "logvar": "logvar"},
            "training": {"adapter": "image", "optimizer": "adamw", "lr": 0.003, "steps": 80, "batch_size": 8},
            "inference": {"entry": "root", "output": "reconstruction", "mode": "image"},
        },
        "multimodal": {
            "version": 1, "name": "Two-Branch Image-Text Model",
            "inputs": {
                "images": {"shape": [4, 3, 16, 16], "dtype": "float32"},
                "tokens": {"shape": [4, 8], "dtype": "int64"},
            },
            "nodes": [
                _node("img_conv", "conv2d", ["images"], in_channels=3, out_channels=16, kernel_size=4, stride=2, padding=1),
                _node("img_act", "silu", ["img_conv"]),
                _node("img_pool", "avg_pool2d", ["img_act"], kernel_size=4),
                _node("img_flat", "flatten", ["img_pool"], start_dim=1),
                _node("img_proj", "linear", ["img_flat"], in_features=64, out_features=32),
                _node("txt_emb", "embedding", ["tokens"], num_embeddings=128, embedding_dim=32),
                _node("txt_pool", "mean", ["txt_emb"], dim=1, keepdim=False),
                _node("txt_proj", "linear", ["txt_pool"], in_features=32, out_features=32),
                _node("loss", "clip_contrastive_loss", ["img_proj", "txt_proj"], temperature=0.1),
            ],
            "outputs": {"loss": "loss", "image_embed": "img_proj", "text_embed": "txt_proj"},
            "training": {"adapter": "multimodal", "optimizer": "adamw", "lr": 0.005, "steps": 60, "batch_size": 4},
            "inference": {"entry": "root", "output": "image_embed", "mode": "tensor"},
        },
        "gan": {
            "version": 1, "name": "Adversarial Generator & Discriminator",
            "inputs": {
                "noise": {"shape": [4, 16], "dtype": "float32"},
                "real": {"shape": [4, 16], "dtype": "float32"},
            },
            "subgraphs": {
                "generator": {
                    "inputs": {"z": {"type": "tensor", "shape": [4, 16], "dtype": "float32"}},
                    "nodes": [
                        {**_node("g1", "linear", ["z"], in_features=16, out_features=32), "param_group": "generator"},
                        _node("ga1", "silu", ["g1"]),
                        {**_node("g2", "linear", ["ga1"], in_features=32, out_features=16), "param_group": "generator"},
                        _node("g_out", "tanh", ["g2"]),
                    ],
                    "outputs": {"fake": "g_out"},
                },
                "discriminator": {
                    "inputs": {"x": {"type": "tensor", "shape": [4, 16], "dtype": "float32"}},
                    "nodes": [
                        {**_node("d1", "linear", ["x"], in_features=16, out_features=32), "param_group": "discriminator"},
                        _node("da1", "silu", ["d1"]),
                        {**_node("d2", "linear", ["da1"], in_features=32, out_features=1), "param_group": "discriminator"},
                    ],
                    "outputs": {"score": "d2"},
                },
            },
            "nodes": [
                {**_node("gen", "subgraph", ["noise"], subgraph="generator"), "weight_group": "gan_gen", "param_group": "generator"},
                {**_node("disc_real", "subgraph", ["real"], subgraph="discriminator"), "weight_group": "gan_disc", "param_group": "discriminator"},
                {**_node("disc_fake", "subgraph", ["gen:fake"], subgraph="discriminator"), "weight_group": "gan_disc", "param_group": "discriminator"},
            ],
            "outputs": {"fake": "gen:fake", "real_score": "disc_real:score", "fake_score": "disc_fake:score"},
            "training": {
                "adapter": "adversarial", "optimizer": "adamw", "lr": 0.002, "steps": 60, "batch_size": 8,
                "groups": ["discriminator", "generator"],
            },
            "inference": {"entry": "subgraph:generator", "input": "z", "output": "fake", "mode": "numeric"},
        },
        "heldout_hybrid": {
            "version": 1, "name": "Held-out: Recurrent MoE Sequence Classifier",
            "inputs": {"sequence": {"shape": [2, 10, 16], "dtype": "float32"}},
            "subgraphs": {
                "recurrent_step": {
                    "inputs": {
                        "x": {"type": "tensor", "shape": [2, 16], "dtype": "float32"},
                        "state": {"type": "state", "shape": [2, 32], "dtype": "float32"},
                    },
                    "nodes": [
                        _node("ssm", "ssm_step", ["x", "state"], input_dim=16, state_dim=32),
                    ],
                    "outputs": {"output": "ssm:output", "state": "ssm:state"},
                },
            },
            "nodes": [
                _node("scan", "scan", ["sequence"], subgraph="recurrent_step", dim=1, state_dim=32),
                _node("norm", "rms_norm", ["scan:outputs"], dim=32, eps=1e-6),
                _node("moe", "moe_dispatch", ["norm"], embed_dim=32, hidden_dim=64, num_experts=4, top_k=2),
                _node("res", "add", ["moe:output", "norm"]),
                _node("pool", "mean", ["res"], dim=1, keepdim=False),
                _node("head", "linear", ["pool"], in_features=32, out_features=4),
            ],
            "outputs": {"logits": "head", "utilization": "moe:utilization", "final_state": "scan:state"},
            "training": {"adapter": "sequence_classifier", "optimizer": "adamw", "lr": 0.005, "steps": 50, "batch_size": 8},
            "inference": {"entry": "root", "output": "logits", "mode": "probabilities"},
        },
    }


def workspace_datasets():
    """Bound discovery to the project's data folders and one level of children."""
    from pathlib import Path
    from itertools import islice

    types = {".bin": ["tokens"], ".jsonl": ["jsonl"], ".wav": ["audio"], ".gif": ["video"], ".txt": ["text"],
             ".csv": ["tabular", "sequence", "points"], ".npy": ["volume"], ".npz": ["paired"]}
    found = {}
    def visit(folder, depth):
        if folder.is_symlink() or not folder.is_dir():
            return
        try:
            for entry in islice(folder.iterdir(), 512):
                if entry.is_symlink() or entry.name.startswith("."):
                    continue
                if depth and entry.is_dir():
                    visit(entry, depth - 1)
                elif entry.is_file():
                    ext = entry.suffix.lower()
                    if ext in {".png", ".jpeg", ".jpg", ".webp"}:
                        found.setdefault("image", set()).add(str(folder.absolute()))
                    for kind in types.get(ext, []):
                        found.setdefault(kind, set()).add(str(entry.absolute()))
        except OSError:
            return
    for name in ("data", "datasets"):
        visit(Path(name), 1)
    return {key: sorted(paths)[:80] for key, paths in found.items()}


def studio_schema():
    from telos.desktop_tools import TOOLS

    return {
        "operators": {
            key: {
                "label": op.label,
                "defaults": op.defaults,
                "ports": op.ports,
                "category": op.category,
                "port_types": op.port_types,
                "output_ports": op.output_ports,
                "accepts": op.accepts,
            }
            for key, op in OPERATORS.items()
        },
        "kinds": DATA_KINDS,
        "examples": examples(),
        "starters": __import__("telos.blueprint_starters", fromlist=["starters"]).starters(),
        "datasets": workspace_datasets(),
        "tools": TOOLS,
    }


if __name__ == "__main__":
    print(json.dumps(studio_schema(), ensure_ascii=False))
