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
from torch.nn import functional as F

from .desktop_schema import OPERATORS as SPECS, Operator, examples, studio_schema


class Merge(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def forward(self, left, right):
        return left + right if self.dim is None else torch.cat((left, right), dim=self.dim)


class BinaryOp(nn.Module):
    def __init__(self, op="add"):
        super().__init__()
        self.op = op

    def forward(self, left, right):
        if self.op == "add":
            return left + right
        if self.op == "sub":
            return left - right
        if self.op == "mul":
            return left * right
        if self.op == "div":
            return left / right.clamp_min(1e-6)
        if self.op == "matmul":
            return torch.matmul(left, right)
        raise ValueError(f"Unsupported binary op {self.op!r}")


class ScaleShift(nn.Module):
    def __init__(self, scale=1.0, shift=0.0):
        super().__init__()
        self.scale = float(scale)
        self.shift = float(shift)

    def forward(self, x):
        return x * self.scale + self.shift


class Clamp(nn.Module):
    def __init__(self, min_val=-1.0, max_val=1.0):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)

    def forward(self, x):
        return x.clamp(self.min_val, self.max_val)


class FixedGraph(nn.Module):
    """One outgoing edge per concept, storing the first observation of each change.

    Input [batch, time, slots]. Discrete routing is detached. Reads gather the
    original soft destination so gradients reach the concept projection.
    Each sequence starts empty. The CPU table never grows with context length.
    """

    def __init__(self, slots=16, hops=2):
        super().__init__()
        if not (isinstance(slots, int) and slots >= 2 and isinstance(hops, int) and 1 <= hops <= 8):
            raise ValueError("Use at least two slots and one to eight hops")
        self.slots, self.hops = slots, hops

    def forward(self, probabilities):
        if (probabilities.ndim != 3 or probabilities.size(-1) != self.slots
                or not probabilities.is_floating_point() or not probabilities.size(1)):
            raise ValueError("Expected floating concept probabilities [batch, time, slots]")
        batch, length, slots = probabilities.shape
        reads, changes = [], []
        for sequence in probabilities.detach().argmax(-1).tolist():
            edges = [-1] * slots
            written = [0] * slots
            previous = -1
            for step, current in enumerate(sequence, 1):
                changed = previous >= 0 and edges[previous] != current
                if changed:
                    edges[previous] = current
                    written[previous] = step
                changes.append(changed)
                previous = current
                node = current
                for _ in range(self.hops):
                    if node < 0:
                        reads.append(0)
                    else:
                        reads.append(written[node])
                        node = edges[node]
        # Index zero represents missing edges. Never allocate a time x time matrix.
        indices = torch.tensor(reads, device=probabilities.device, dtype=torch.long).view(batch, -1)
        source = F.pad(probabilities, (0, 0, 1, 0))
        values = source.gather(1, indices.unsqueeze(-1).expand(-1, -1, slots))
        writes = probabilities.new_tensor(changes).view(batch, length, 1)
        return values.view(batch, length, slots * self.hops), writes


class TopK(nn.Module):
    """Return values and indices, allowing prefixes shorter than k."""

    def __init__(self, k=4, dim=-1):
        super().__init__()
        self.k, self.dim = int(k), int(dim)
        if self.k < 1:
            raise ValueError("Top K needs a positive k")

    def forward(self, x):
        return x.topk(min(self.k, x.size(self.dim)), dim=self.dim)


class CausalMask(nn.Module):
    def forward(self, x):
        if x.ndim < 2 or not x.is_floating_point():
            raise ValueError("Causal mask needs floating-point query by key scores")
        future = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device).triu(1)
        return x.masked_fill(future, -torch.inf)


class Detach(nn.Module):
    def forward(self, x):
        return x.detach()


class Reduce(nn.Module):
    def __init__(self, op="mean", dim=1, keepdim=False):
        super().__init__()
        self.op = op
        self.dim = int(dim)
        self.keepdim = bool(keepdim)

    def forward(self, x):
        if self.op == "norm":
            # CPU strided norms over short axes can dominate routing time.
            if x.device.type == "cpu" and x.ndim and x.stride(self.dim) != 1:
                packed = x.movedim(self.dim, -1).contiguous()
                result = torch.linalg.vector_norm(packed, dim=-1, keepdim=self.keepdim)
                return result.movedim(-1, self.dim) if self.keepdim else result
            return torch.linalg.vector_norm(x, dim=self.dim, keepdim=self.keepdim)
        if self.op == "max":
            return x.amax(dim=self.dim, keepdim=self.keepdim)
        if self.op == "mean":
            return x.mean(dim=self.dim, keepdim=self.keepdim)
        if self.op == "sum":
            return x.sum(dim=self.dim, keepdim=self.keepdim)
        raise ValueError(f"Unsupported reduce op {self.op!r}")


class RMSNorm(nn.Module):
    def __init__(self, dim=64, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class PositionalEmbedding(nn.Module):
    def __init__(self, max_length=128, embedding_dim=64):
        super().__init__()
        self.max_length = int(max_length)
        self.pos = nn.Embedding(self.max_length, int(embedding_dim))

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len > self.max_length:
            raise ValueError(f"Sequence length {seq_len} exceeds max_length {self.max_length}")
        positions = torch.arange(seq_len, device=x.device)
        return x + self.pos(positions)[None, :, :]


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, causal=False):
        super().__init__()
        self.causal = bool(causal)
        self.attention = nn.MultiheadAttention(int(embed_dim), int(num_heads), batch_first=True)

    def forward(self, x):
        mask = None
        if self.causal:
            seq_len = x.shape[1]
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        return self.attention(x, x, x, attn_mask=mask, need_weights=False)[0]


class CrossAttention(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(int(embed_dim), int(num_heads), batch_first=True)

    def forward(self, query, context):
        return self.attention(query, context, context, need_weights=False)[0]


class Reshape(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(int(s) for s in shape)

    def forward(self, x):
        return x.reshape(x.shape[0], *self.shape)


class BroadcastSpatial(nn.Module):
    def forward(self, x):
        return x[:, :, None, None]


class Unsqueeze(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        return x.unsqueeze(self.dim)


class Squeeze(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        return x.squeeze(self.dim)


class Permute(nn.Module):
    def __init__(self, dims=(0, 2, 1)):
        super().__init__()
        self.dims = tuple(int(d) for d in dims)

    def forward(self, x):
        return x.permute(*self.dims)


class Slice(nn.Module):
    def __init__(self, dim=-1, start=0, end=16):
        super().__init__()
        self.dim = int(dim)
        self.start = int(start)
        self.end = int(end)

    def forward(self, x):
        return x.narrow(self.dim, self.start, max(0, min(self.end, x.shape[self.dim]) - self.start))


class IndexSelect(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x, indices):
        return torch.index_select(x, self.dim, indices.long().reshape(-1))


class Gather(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x, indices):
        return torch.gather(x, self.dim, indices.long())


class ScatterAdd(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = int(dim)

    def forward(self, target, indices, source):
        return target.scatter_add(self.dim, indices.long(), source)


class Chunk(nn.Module):
    def __init__(self, chunks=2, dim=-1):
        super().__init__()
        self.chunks = int(chunks)
        self.dim = int(dim)

    def forward(self, x):
        return torch.chunk(x, self.chunks, dim=self.dim)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = int(dim)
        if self.dim < 2 or self.dim % 2 != 0:
            raise ValueError("Sinusoidal embedding dim must be an even integer >= 2")

    def forward(self, step):
        half = self.dim // 2
        denom = max(1, half - 1)
        frequencies = torch.exp(torch.arange(half, device=step.device, dtype=torch.float32) * (-math.log(10_000.0) / denom))
        angles = step.float().reshape(-1, 1) * frequencies[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class RandnLike(nn.Module):
    def forward(self, x):
        return torch.randn_like(x)


class ConstantTensor(nn.Module):
    def __init__(self, value=0.0, shape=(1,)):
        super().__init__()
        self.register_buffer("tensor", torch.full(tuple(int(s) for s in shape), float(value)))

    def forward(self):
        return self.tensor


class SSMStep(nn.Module):
    def __init__(self, input_dim=16, state_dim=32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.state_dim = int(state_dim)
        self.log_decay = nn.Parameter(torch.full((self.state_dim,), -0.5))
        self.in_proj = nn.Linear(self.input_dim, self.state_dim)
        self.out_proj = nn.Linear(self.state_dim, self.state_dim)
        self.skip = nn.Linear(self.input_dim, self.state_dim)

    def forward(self, x, state):
        decay = torch.sigmoid(self.log_decay)
        next_state = decay * state + torch.tanh(self.in_proj(x))
        output = self.out_proj(next_state) + self.skip(x)
        return {"output": output, "state": next_state}


class GraphAggregate(nn.Module):
    def __init__(self, in_features=16, out_features=32, aggr="mean"):
        super().__init__()
        self.aggr = aggr
        self.self_linear = nn.Linear(int(in_features), int(out_features))
        self.msg_linear = nn.Linear(int(in_features), int(out_features))

    def forward(self, nodes, edges):
        if nodes.ndim != 2:
            raise ValueError("GraphAggregate expects node features shaped [num_nodes, features]")
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("GraphAggregate expects edges shaped [2, num_edges]")
        num_nodes = nodes.shape[0]
        src = edges[0].long().clamp(0, max(0, num_nodes - 1))
        dst = edges[1].long().clamp(0, max(0, num_nodes - 1))
        messages = self.msg_linear(nodes[src])
        agg = torch.zeros((num_nodes, messages.shape[1]), device=nodes.device, dtype=nodes.dtype)
        agg.index_add_(0, dst, messages)
        if self.aggr == "mean":
            deg = torch.zeros((num_nodes, 1), device=nodes.device, dtype=nodes.dtype)
            deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), device=nodes.device, dtype=nodes.dtype))
            agg = agg / deg.clamp_min(1.0)
        return self.self_linear(nodes) + agg


class MoEDispatch(nn.Module):
    def __init__(self, embed_dim=64, hidden_dim=128, num_experts=4, top_k=2):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_experts = int(num_experts)
        self.top_k = max(1, min(int(top_k), self.num_experts))
        self.router = nn.Linear(self.embed_dim, self.num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), self.embed_dim),
            )
            for _ in range(self.num_experts)
        ])

    def forward(self, x):
        orig_shape = x.shape
        flat = x.reshape(-1, self.embed_dim)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.zeros_like(flat)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=x.dtype)
        for expert_id, expert in enumerate(self.experts):
            mask = (top_idx == expert_id)
            if not mask.any():
                continue
            token_idx, slot_idx = mask.nonzero(as_tuple=True)
            expert_out = expert(flat[token_idx])
            out.index_add_(0, token_idx, expert_out * weights[token_idx, slot_idx].unsqueeze(-1))
            counts[expert_id] = float(token_idx.numel())
        utilization = counts / counts.sum().clamp_min(1.0)
        mean_probs = probs.mean(dim=0)
        aux_loss = (utilization * mean_probs).sum() * self.num_experts
        return {"output": out.reshape(orig_shape), "utilization": utilization, "aux_loss": aux_loss}


class CosineSchedule(nn.Module):
    def __init__(self, steps=64):
        super().__init__()
        self.steps = int(steps)
        if not 2 <= self.steps <= 1024:
            raise ValueError("CosineSchedule steps must be between 2 and 1024")
        ticks = torch.linspace(0, 1, self.steps + 1)
        cosine = torch.cos((ticks + 0.008) / 1.008 * math.pi / 2).square()
        betas = (1 - cosine[1:] / cosine[:-1]).clamp(1e-5, 0.999)
        alphas = 1 - betas
        cumulative = alphas.cumprod(0)
        previous = F.pad(cumulative[:-1], (1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("cumulative", cumulative)
        self.register_buffer("variance", betas * (1 - previous) / (1 - cumulative))
        self.register_buffer("clean_weight", betas * previous.sqrt() / (1 - cumulative))
        self.register_buffer("noisy_weight", (1 - previous) * alphas.sqrt() / (1 - cumulative))

    def forward(self):
        return {
            "betas": self.betas,
            "alphas": self.alphas,
            "cumulative": self.cumulative,
            "variance": self.variance,
            "clean_weight": self.clean_weight,
            "noisy_weight": self.noisy_weight,
        }


class DDPMAddNoise(nn.Module):
    def forward(self, images, schedule):
        cumulative = schedule["cumulative"].to(images.device)
        steps = cumulative.shape[0]
        step = torch.randint(steps, (images.shape[0],), device=images.device)
        noise = torch.randn_like(images)
        alpha_bar = cumulative[step]
        while alpha_bar.ndim < images.ndim:
            alpha_bar = alpha_bar.unsqueeze(-1)
        noisy = alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise
        return {"noisy": noisy, "noise": noise, "step": step}


class DDPMReverseStep(nn.Module):
    def forward(self, image, predicted_noise, step, schedule):
        index = int(step.reshape(-1)[0].item())
        cumulative = schedule["cumulative"][index].to(image.device)
        clean_weight = schedule["clean_weight"][index].to(image.device)
        noisy_weight = schedule["noisy_weight"][index].to(image.device)
        variance = schedule["variance"][index].to(image.device)
        clean = ((image - (1 - cumulative).sqrt() * predicted_noise) / cumulative.sqrt()).clamp(-1.0, 1.0)
        next_image = clean_weight * clean + noisy_weight * image
        if index > 0:
            next_image = next_image + variance.sqrt() * torch.randn_like(image)
        return next_image


class Reparameterize(nn.Module):
    def forward(self, mu, logvar):
        std = torch.exp(0.5 * logvar.clamp(-10.0, 10.0))
        return mu + std * torch.randn_like(std)


class LossOp(nn.Module):
    def __init__(self, kind="mse"):
        super().__init__()
        self.kind = kind

    def forward(self, prediction, target):
        if self.kind == "mse":
            return F.mse_loss(prediction, target)
        if self.kind == "l1":
            return F.l1_loss(prediction, target)
        if self.kind == "cross_entropy":
            if prediction.ndim == 3:
                return F.cross_entropy(prediction.reshape(-1, prediction.shape[-1]), target.long().reshape(-1))
            return F.cross_entropy(prediction, target.long().reshape(-1))
        if self.kind == "bce_with_logits":
            return F.binary_cross_entropy_with_logits(prediction, target.float())
        raise ValueError(f"Unsupported loss kind {self.kind!r}")


class KLDivergence(nn.Module):
    def __init__(self, weight=0.001):
        super().__init__()
        self.weight = float(weight)

    def forward(self, mu, logvar):
        lv = logvar.clamp(-10.0, 10.0)
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        return kl * self.weight


class ClipContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = max(1e-3, float(temperature))

    def forward(self, image_embed, text_embed):
        img = F.normalize(image_embed, dim=-1)
        txt = F.normalize(text_embed, dim=-1)
        logits = (img @ txt.T) / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


class Compare(nn.Module):
    def __init__(self, relation="above", threshold=0):
        super().__init__()
        self.compare = {"above": torch.gt, "below": torch.lt, "equal": torch.eq}[relation]
        self.threshold = threshold

    def forward(self, value):
        return self.compare(value, self.threshold)


class Branch(nn.Module):
    """Only the selected body runs forward. Both bodies own registered weights."""
    def __init__(self, yes, no, match):
        super().__init__()
        if match not in ("all", "any"):
            raise ValueError("Choose all or any for the branch condition")
        self.yes, self.no, self.match = yes, no, match

    def forward(self, x, condition):
        if not isinstance(condition, torch.Tensor) or condition.dtype != torch.bool or not condition.numel():
            raise ValueError("Connect a Compare block to the condition input")
        take = condition.all() if self.match == "all" else condition.any()
        return (self.yes if take.item() else self.no)(x=x)["output"]


class InlineFunction(nn.Module):
    def __init__(self, source, name):
        super().__init__()
        scope = {"torch": torch, "nn": nn, "F": F, "__name__": "blueprint_function"}
        exec(compile(source, f"<Function {name}>", "exec"), scope)
        if "build" in scope:
            self.fn = scope["build"]()
            if not isinstance(self.fn, nn.Module):
                raise ValueError("build() must return an nn.Module")
        else:
            self.fn = scope.get("forward")
            if not callable(self.fn):
                raise ValueError("Define forward(x) or build() in the Function block")

    def forward(self, *args):
        return self.fn(*args)


class CondOp(nn.Module):
    def forward(self, condition, if_true, if_false):
        if isinstance(condition, torch.Tensor) and condition.numel() > 1:
            mask = condition.bool()
            if mask.ndim == 1 and mask.shape[0] == if_true.shape[0]:
                mask = mask.reshape(-1, *([1] * (if_true.ndim - 1)))
            return torch.where(mask, if_true, if_false)
        flag = bool(condition)
        return if_true if flag else if_false


class SubgraphCall(nn.Module):
    def __init__(self, subgraph_module, input_names):
        super().__init__()
        self.subgraph = subgraph_module
        self.input_names = list(input_names)

    def forward(self, *args):
        if len(args) != len(self.input_names):
            raise ValueError(f"Subgraph expected {len(self.input_names)} inputs ({', '.join(self.input_names)}), got {len(args)}")
        return self.subgraph(**dict(zip(self.input_names, args, strict=True)))


class ScanOp(nn.Module):
    def __init__(self, subgraph_module, input_names, dim=1, state_dim=32):
        super().__init__()
        self.subgraph = subgraph_module
        self.input_names = list(input_names)
        self.dim = int(dim)
        self.state_dim = int(state_dim)

    def forward(self, sequence):
        if sequence.ndim < 2:
            raise ValueError("Scan expects a sequence tensor with at least 2 dimensions [batch, time, ...]")
        batch = sequence.shape[0]
        seq_len = sequence.shape[self.dim]
        state = torch.zeros((batch, self.state_dim), device=sequence.device, dtype=sequence.dtype)
        outputs = []
        state_key = "state" if "state" in self.input_names else self.input_names[1]
        x_key = next(name for name in self.input_names if name != state_key)
        for t in range(seq_len):
            step_x = sequence.select(self.dim, t)
            result = self.subgraph(**{x_key: step_x, state_key: state})
            if not isinstance(result, dict) or "state" not in result:
                raise ValueError("Scan subgraph must output a 'state' tensor")
            state = result["state"]
            outputs.append(result.get("output", state))
        return {"outputs": torch.stack(outputs, dim=self.dim), "state": state}


class LoopOp(nn.Module):
    def __init__(self, subgraph_module, input_names, steps=64, direction="reverse", max_steps=256, until=False):
        super().__init__()
        self.subgraph = subgraph_module
        roles = ["state", "step", "context"][:len(input_names)]
        self.input_names = roles if set(input_names) == set(roles) else list(input_names)
        self.steps = int(steps)
        self.direction = str(direction)
        self.until = until
        self.max_steps = int(max_steps)
        if self.steps < 1 or self.steps > self.max_steps:
            raise ValueError(f"Loop steps ({self.steps}) must be between 1 and max_steps ({self.max_steps})")
        if self.direction not in {"forward", "reverse"}:
            raise ValueError("Loop direction must be 'forward' or 'reverse'")

    def forward(self, state, context=None):
        batch = state.shape[0] if isinstance(state, torch.Tensor) and state.ndim > 0 else 1
        device = state.device if isinstance(state, torch.Tensor) else torch.device("cpu")
        indices = range(self.steps - 1, -1, -1) if self.direction == "reverse" else range(self.steps)
        for index in indices:
            step = torch.full((batch,), index, device=device, dtype=torch.long)
            kwargs = {}
            if len(self.input_names) >= 1:
                kwargs[self.input_names[0]] = state
            if len(self.input_names) >= 2:
                kwargs[self.input_names[1]] = step
            if len(self.input_names) >= 3:
                kwargs[self.input_names[2]] = context
            result = self.subgraph(**kwargs)
            if not isinstance(result, dict) or "state" not in result:
                raise ValueError("Loop subgraph must return a 'state' output")
            state = result["state"]
            if self.until:
                done = result.get("done")
                if not isinstance(done, torch.Tensor) or done.dtype != torch.bool or not done.numel():
                    raise ValueError("Repeat until needs a boolean done output. Connect a Compare block.")
                if done.all().item():
                    break
        return {"state": state}


_CUSTOM_FACTORIES = {
    "FixedGraph": FixedGraph,
    "TopK": TopK,
    "CausalMask": CausalMask,
    "Detach": Detach,
    "Merge": Merge,
    "BinaryOp": BinaryOp,
    "ScaleShift": ScaleShift,
    "Clamp": Clamp,
    "Reduce": Reduce,
    "RMSNorm": RMSNorm,
    "PositionalEmbedding": PositionalEmbedding,
    "SelfAttention": SelfAttention,
    "CrossAttention": CrossAttention,
    "Reshape": Reshape,
    "BroadcastSpatial": BroadcastSpatial,
    "Unsqueeze": Unsqueeze,
    "Squeeze": Squeeze,
    "Permute": Permute,
    "Slice": Slice,
    "IndexSelect": IndexSelect,
    "Gather": Gather,
    "ScatterAdd": ScatterAdd,
    "Chunk": Chunk,
    "SinusoidalEmbedding": SinusoidalEmbedding,
    "RandnLike": RandnLike,
    "ConstantTensor": ConstantTensor,
    "SSMStep": SSMStep,
    "GraphAggregate": GraphAggregate,
    "MoEDispatch": MoEDispatch,
    "CosineSchedule": CosineSchedule,
    "DDPMAddNoise": DDPMAddNoise,
    "DDPMReverseStep": DDPMReverseStep,
    "Reparameterize": Reparameterize,
    "LossOp": LossOp,
    "KLDivergence": KLDivergence,
    "ClipContrastiveLoss": ClipContrastiveLoss,
    "CondOp": CondOp,
    "Compare": Compare,
    "SubgraphCall": SubgraphCall,
    "ScanOp": ScanOp,
    "LoopOp": LoopOp,
}


def _runtime_operator(spec):
    if spec.factory is None:
        return spec
    if spec.factory.startswith("nn."):
        factory = getattr(nn, spec.factory[3:])
    else:
        factory = _CUSTOM_FACTORIES[spec.factory]
    return replace(spec, factory=factory)


OPERATORS = {key: _runtime_operator(spec) for key, spec in SPECS.items()}
DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "bool": torch.bool,
}
SYMBOLIC_DEFAULTS = {"B": 2, "T": 16, "N": 6, "H": 32, "W": 32, "C": 3, "D": 64}
MAX_EXAMPLE_ELEMENTS = 2_000_000


def _resolve_shape(shape, sample_shape=None):
    if sample_shape is not None:
        shape = sample_shape
    if not isinstance(shape, list) or not shape:
        raise ValueError("Expected a non-empty list of dimensions")
    resolved = []
    for dim in shape:
        if type(dim) is int and dim > 0:
            resolved.append(dim)
        elif isinstance(dim, str) and dim.isidentifier():
            resolved.append(SYMBOLIC_DEFAULTS.get(dim, 4))
        else:
            raise ValueError(f"Invalid dimension {dim!r}")
    if math.prod(resolved) > MAX_EXAMPLE_ELEMENTS:
        raise ValueError("Sample tensor exceeds maximum element limit")
    return resolved


def sample_inputs(spec):
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Declare at least one named example input")
    result = {}
    for name, item in spec.items():
        if not isinstance(name, str) or not name.isidentifier() or not isinstance(item, dict):
            raise ValueError("Example inputs need identifier names and tensor specifications")
        if item.get("type") == "dict":
            result[name] = {}
            continue
        dtype = item.get("dtype", "float32")
        if dtype not in DTYPES:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        try:
            resolved = _resolve_shape(item.get("shape"), item.get("sample_shape"))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        if dtype == "int64":
            result[name] = torch.zeros(resolved, dtype=torch.int64)
        elif dtype == "bool":
            result[name] = torch.ones(resolved, dtype=torch.bool)
        else:
            result[name] = torch.randn(resolved, dtype=DTYPES[dtype])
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


def _apply_node_modifiers(module, row):
    init_mode = row.get("init")
    if init_mode and init_mode != "default":
        for param in module.parameters():
            if param.ndim >= 2:
                if init_mode == "xavier_uniform":
                    nn.init.xavier_uniform_(param)
                elif init_mode == "kaiming_normal":
                    nn.init.kaiming_normal_(param)
                elif init_mode == "orthogonal":
                    nn.init.orthogonal_(param)
                elif init_mode == "zeros":
                    nn.init.zeros_(param)
            elif init_mode == "zeros":
                nn.init.zeros_(param)
    if row.get("frozen"):
        for param in module.parameters():
            param.requires_grad_(False)


def apply_sizes(blueprint):
    """Swap each "$name" in block settings for the Blueprint's shared size of that name.

    Shared sizes (`"sizes": {"d_model": 64}`) let one number drive every block that uses it.
    Subgraphs use the same table. Returns a copy; the original keeps its names.
    """
    sizes = blueprint.get("sizes") or {}
    if not isinstance(sizes, dict) or not all(isinstance(k, str) and k.isidentifier() for k in sizes):
        raise ValueError("Shared sizes must map names to values")
    for name, value in sizes.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"Shared size {name} must be a whole number above zero")

    def size(value, where):
        if isinstance(value, str) and value.startswith("$"):
            if value[1:] not in sizes:
                raise ValueError(f"{where}: there is no shared size called {value[1:]}")
            return sizes[value[1:]]
        return value

    def graph(spec):
        inputs = spec.get("inputs")
        if isinstance(inputs, dict):
            inputs = {name: {**item, "shape": [size(dim, name) for dim in item["shape"]]}
                      if isinstance(item, dict) and isinstance(item.get("shape"), list) else item
                      for name, item in inputs.items()}
        nodes = []
        for row in spec.get("nodes", []):
            if not isinstance(row, dict) or not isinstance(row.get("params", {}), dict):
                nodes.append(row)
                continue
            params = {key: size(value, row.get("id")) for key, value in row.get("params", {}).items()}
            nodes.append({**row, "params": params})
        return {**spec, "nodes": nodes, **({"inputs": inputs} if inputs is not None else {})}

    if not sizes and "$" not in json.dumps([blueprint.get(k) for k in ("nodes", "inputs", "subgraphs")]):
        return blueprint
    resolved = graph(blueprint)
    if isinstance(blueprint.get("subgraphs"), dict):
        resolved["subgraphs"] = {name: graph(sub) if isinstance(sub, dict) else sub for name, sub in blueprint["subgraphs"].items()}
    return resolved


class Architecture(nn.Module):
    def __init__(
        self,
        blueprint,
        *,
        trusted_python=False,
        _subgraphs_spec=None,
        _shared_modules=None,
        _param_groups=None,
        _default_param_group=None,
        _is_subgraph=False,
    ):
        super().__init__()
        if not _is_subgraph:
            if not isinstance(blueprint, dict) or type(blueprint.get("version")) is not int or blueprint["version"] != 1:
                raise ValueError("Use a version 1 architecture blueprint")
            blueprint = apply_sizes(blueprint)
        self.blueprint = blueprint
        self.inputs = blueprint.get("inputs")
        if not isinstance(self.inputs, dict) or not self.inputs or not all(key.isidentifier() for key in self.inputs):
            raise ValueError("Architecture inputs must have unique identifier names")
        rows = blueprint.get("nodes")
        self.outputs = blueprint.get("outputs")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Add at least one architecture operator")
        if not isinstance(self.outputs, dict) or not self.outputs or not all(key.isidentifier() for key in self.outputs):
            raise ValueError("Name at least one architecture output")

        self._subgraphs_spec = _subgraphs_spec if _subgraphs_spec is not None else blueprint.get("subgraphs", {})
        if not isinstance(self._subgraphs_spec, dict):
            raise ValueError("Subgraphs must be a mapping of name to graph definition")
        self._shared_modules = _shared_modules if _shared_modules is not None else {}
        self._param_group_map = _param_groups if _param_groups is not None else {}
        self._trusted_python = trusted_python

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
            if not isinstance(references, list) or not isinstance(params, dict):
                raise ValueError(f"{id}: invalid inputs or parameters for {op}")
            if op not in {"custom", "function", "subgraph", "loop", "until"} and len(references) != len(OPERATORS[op].ports):
                raise ValueError(f"{id}: invalid input count for {op}; expected {len(OPERATORS[op].ports)}")
            nodes[id] = (op, references, params, row)

        available = set(self.inputs) | set(nodes)
        dependencies = {id: {_reference(ref)[0] for ref in row[1]} for id, row in nodes.items()}
        all_deps = set().union(*dependencies.values()) if dependencies else set()
        unknown = (all_deps | {_reference(ref)[0] for ref in self.outputs.values()}) - available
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
        self.node_meta = {}
        self._subgraph_cache = {}
        self._called_subgraphs = {}

        for id in self.order:
            op, references, params, row = nodes[id]
            operator = OPERATORS[op]
            options = {**operator.defaults, **params}
            weight_group = row.get("weight_group")
            param_group = row.get("param_group") or _default_param_group
            self.node_meta[id] = {
                "op": op,
                "weight_group": weight_group,
                "frozen": bool(row.get("frozen", False)),
                "precision": row.get("precision"),
                "param_group": param_group,
            }

            if weight_group and weight_group in self._shared_modules:
                module = self._shared_modules[weight_group]
            else:
                if op == "function":
                    if not trusted_python:
                        raise ValueError("Function blocks require explicitly trusted Python")
                    module = InlineFunction(options["source"], id)
                elif op == "branch":
                    bodies = []
                    for key in ("then_body", "else_body"):
                        body = self._subgraphs_spec.get(options[key])
                        if not body or set(body["inputs"]) != {"x"} or "output" not in body["outputs"]:
                            raise ValueError(f"{id}: {key} needs input x and an output named output")
                        bodies.append(self.get_subgraph(options[key]))
                    module = Branch(*bodies, options["match"])
                elif op == "custom":
                    if not trusted_python:
                        raise ValueError("Custom modules require explicitly trusted Python")
                    module = _custom(dict(options))
                elif op == "subgraph":
                    sub_name = options.get("subgraph")
                    if not sub_name or sub_name not in self._subgraphs_spec:
                        raise ValueError(f"{id}: unknown subgraph {sub_name!r}")
                    sub_spec = self._subgraphs_spec[sub_name]
                    sub_mod = Architecture(
                        sub_spec,
                        trusted_python=trusted_python,
                        _subgraphs_spec=self._subgraphs_spec,
                        _shared_modules=self._shared_modules,
                        _param_groups=self._param_group_map,
                        _default_param_group=param_group,
                        _is_subgraph=True,
                    )
                    module = SubgraphCall(sub_mod, list(sub_spec["inputs"].keys()))
                elif op == "scan":
                    sub_name = options.get("subgraph")
                    if not sub_name or sub_name not in self._subgraphs_spec:
                        raise ValueError(f"{id}: unknown scan subgraph {sub_name!r}")
                    sub_spec = self._subgraphs_spec[sub_name]
                    sub_mod = Architecture(
                        sub_spec,
                        trusted_python=trusted_python,
                        _subgraphs_spec=self._subgraphs_spec,
                        _shared_modules=self._shared_modules,
                        _param_groups=self._param_group_map,
                        _default_param_group=param_group,
                        _is_subgraph=True,
                    )
                    module = ScanOp(
                        sub_mod,
                        list(sub_spec["inputs"].keys()),
                        dim=options.get("dim", 1),
                        state_dim=options.get("state_dim", 32),
                    )
                elif op in {"loop", "until"}:
                    sub_name = options.get("subgraph")
                    if not sub_name or sub_name not in self._subgraphs_spec:
                        raise ValueError(f"{id}: unknown loop subgraph {sub_name!r}")
                    sub_spec = self._subgraphs_spec[sub_name]
                    sub_mod = Architecture(
                        sub_spec,
                        trusted_python=trusted_python,
                        _subgraphs_spec=self._subgraphs_spec,
                        _shared_modules=self._shared_modules,
                        _param_groups=self._param_group_map,
                        _default_param_group=param_group,
                        _is_subgraph=True,
                    )
                    module = LoopOp(
                        sub_mod,
                        list(sub_spec["inputs"].keys()),
                        steps=options.get("steps", 64),
                        direction=options.get("direction", "reverse"),
                        max_steps=options.get("max_steps", 256),
                        until=op == "until",
                    )
                else:
                    try:
                        module = operator.factory(**options)
                    except (AssertionError, ValueError, TypeError) as error:
                        # Name the block, so the app can show the problem on it.
                        raise ValueError(f"{id}: {error}") from error
                _apply_node_modifiers(module, row)
                if weight_group:
                    self._shared_modules[weight_group] = module
            if param_group:
                for p in module.parameters():
                    self._param_group_map[id_or_param(p)] = param_group
            if op == "subgraph":
                self._called_subgraphs.setdefault(options["subgraph"], {})[id_or_param(module)] = module.subgraph
            self.layers.append(module)
            self.references.append(references)

    def get_subgraph(self, name):
        if name not in self._subgraphs_spec:
            raise ValueError(f"Unknown subgraph {name!r}")
        if name not in self._subgraph_cache:
            self._subgraph_cache[name] = Architecture(
                self._subgraphs_spec[name],
                trusted_python=self._trusted_python,
                _subgraphs_spec=self._subgraphs_spec,
                _shared_modules=self._shared_modules,
                _param_groups=self._param_group_map,
                _is_subgraph=True,
            )
        return self._subgraph_cache[name]

    def execute_subgraph(self, name, inputs):
        # Explicit inference entries must reuse registered, checkpointed weights.
        calls = self._called_subgraphs.get(name, {})
        if len(calls) > 1:
            raise ValueError(f"{name} has multiple independent weights. Share weights or select a distinct subgraph.")
        sub = next(iter(calls.values())) if calls else self.get_subgraph(name)
        return sub.execute(inputs)[0]

    def parameter_groups(self):
        groups = {}
        seen = set()
        for name, param in self.named_parameters():
            pid = id_or_param(param)
            if pid in seen:
                continue
            seen.add(pid)
            group = self._param_group_map.get(pid, "default")
            groups.setdefault(group, []).append((name, param))
        return groups

    def execute(self, inputs):
        values = dict(inputs)
        for id, layer, refs in zip(self.order, self.layers, self.references, strict=True):
            try:
                args = [_resolve(values, ref) for ref in refs]
                precision = self.node_meta[id].get("precision")
                if precision in {"float16", "bfloat16", "float32", "float64"}:
                    target_dtype = DTYPES[precision]
                    args = [a.to(target_dtype) if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args]
                values[id] = layer(*args)
            except (RuntimeError, TypeError, ValueError, IndexError) as error:
                raise ValueError(f"{id}: {error}") from error
        return {name: _resolve(values, ref) for name, ref in self.outputs.items()}, values

    def forward(self, **inputs):
        return self.execute(inputs)[0]


def id_or_param(param):
    return id(param)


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
    unique_params = list({id(p): p for p in model.parameters()}.values())
    report = {
        "inputs": describe(inputs),
        "nodes": describe(nodes),
        "outputs": describe(outputs),
        "parameters": sum(p.numel() for p in unique_params),
        "trainable_parameters": sum(p.numel() for p in unique_params if p.requires_grad),
    }
    if isinstance(model, Architecture):
        groups = model.parameter_groups()
        report["param_groups"] = {g: sum(p.numel() for _, p in items) for g, items in groups.items()}
        report["shared_groups"] = sorted(model._shared_modules.keys())
        # Each block's own weights, so the canvas can show where the size of a model comes from.
        report["node_parameters"] = {id: sum(p.numel() for p in layer.parameters())
                                     for id, layer in zip(model.order, model.layers)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("studio", help="Emit built-in operators and example architectures as JSON")
    inspect = commands.add_parser("inspect", help="Build an architecture and run a sample forward pass")
    inspect.add_argument("source", help="Path to a blueprint or - for stdin")
    inspect.add_argument("--trusted-python", action="store_true")
    train = commands.add_parser("train", help="Train a Blocks project or built-in template")
    source_group = train.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--template", choices=sorted(examples()))
    source_group.add_argument("--project", type=Path, help="Exported graph JSON")
    train.add_argument("--dataset")
    train.add_argument("--steps", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--accumulation", type=int, default=1)
    train.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    sample = commands.add_parser("sample", help="Run the graph saved alongside trained weights")
    sample.add_argument("checkpoint", type=Path)
    sample.add_argument("--dataset")
    sample.add_argument("--prompt")
    args = parser.parse_args()
    try:
        if args.action == "studio":
            data = studio_schema()
        elif args.action in {"train", "sample"}:
            from .blueprint_runner import run

            request = {k: v for k, v in vars(args).items() if v is not None}
            if args.action == "sample":
                source = args.checkpoint.with_name("blueprint.json").read_bytes().decode()
            elif args.template:
                source = json.dumps(examples()[args.template], ensure_ascii=False, indent=2)
            else:
                source = args.project.read_text(encoding="utf-8")
            with redirect_stdout(sys.stderr):
                data = run({**request, "source": source}, managed=True)
        else:
            path = None if args.source == "-" else Path(args.source).resolve()
            source = sys.stdin.read() if path is None else path.read_text(encoding="utf-8")
            data = inspect_blueprint(source, trusted_python=args.trusted_python, source_path=path)
        print(json.dumps(data, ensure_ascii=False))
    except Exception as error:
        parser.exit(1, f"Architecture blueprint: {error}\n")
