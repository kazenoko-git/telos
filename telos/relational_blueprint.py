"""Experimental causal concept graph operators for Telos Blueprints."""

import torch
from torch import nn
from torch.nn import functional as F


class Concepts(nn.Module):
    """Compose a diagonal Gaussian from independent primitive distributions."""

    def __init__(self, width=48, primitives=96, active=4):
        super().__init__()
        self.active = active
        self.router = nn.Linear(width, primitives)
        self.means = nn.Embedding(primitives, width)
        self.scales = nn.Embedding(primitives, width)
        self.context = nn.Linear(width, width)

    def forward(self, x):
        logits, ids = self.router(x).topk(self.active)
        weights = logits.softmax(-1).unsqueeze(-1)
        mean = (weights * self.means(ids)).sum(-2)
        std = (weights * F.softplus(self.scales(ids))).norm(dim=-2)
        # Deterministic contextual point, so decoding is repeatable.
        return mean + std * self.context(x).tanh()


class Relations(nn.Module):
    """Each prefix position is a node. Recompute directed edges at each hop."""

    def __init__(self, width=48, hops=3, neighbors=4):
        super().__init__()
        if hops < 1 or neighbors < 1:
            raise ValueError("Use positive hops and neighbors")
        self.hops, self.neighbors = hops, neighbors
        self.qkv = nn.Linear(width, 3 * width)
        self.update = nn.Linear(2 * width, width)
        self.verify = nn.Linear(2 * width, 1)
        self.shortcut = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        length = x.size(1)
        future = torch.ones(length, length, device=x.device, dtype=torch.bool).triu(1)
        fast = self.shortcut(x)
        state = x + fast
        remaining = torch.ones_like(x[..., :1])
        output = torch.zeros_like(x)
        depth = torch.zeros_like(remaining)
        for hop in range(self.hops):
            q, k, v = self.qkv(state).chunk(3, -1)
            scores = (q @ k.transpose(-2, -1)) / q.size(-1)**0.5
            scores = scores.masked_fill(future, -torch.inf)
            values, edges = scores.topk(min(length, self.neighbors))
            links = torch.zeros_like(scores).scatter(-1, edges, values.softmax(-1))
            evidence = torch.cat((state, links @ v), -1)
            # Soft halting during training. Force all residual mass to stop at cap.
            depth = depth + remaining
            stop = remaining if hop == self.hops - 1 else remaining * self.verify(evidence).sigmoid()
            output = output + stop * state
            remaining = remaining - stop
            if hop + 1 < self.hops:
                state = self.norm(state + self.update(evidence).tanh())
        # Teach the direct path to approximate the deepest residual.
        aux = F.mse_loss(fast, (state - x).detach()) + 0.1 * depth.mean()
        return output, aux, depth
