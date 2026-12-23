"""DG-12-v1. No architectural changes; vectorized training, scalar lazy replay."""
from collections import Counter
import json
import math
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'FROZEN_CONFIG.json').read_text())


class DemandGrown(nn.Module):
    def __init__(self, seed=7101):
        super().__init__()
        torch.manual_seed(seed)
        c = CONFIG
        self.E = nn.Embedding(c['V'], c['R'])
        self.weights = nn.Parameter(torch.empty(c['max_level'], c['R'], c['P']))
        self.bias = nn.Parameter(torch.zeros(c['max_level'], c['R']))
        self.c = nn.Parameter(torch.empty(c['R'], c['D']))
        self.B = nn.Parameter(torch.empty(c['R'], c['D']))
        self.q = nn.Parameter(torch.zeros(c['D']))
        self.Wq = nn.Linear(c['D'], c['D'], bias=False)
        self.head = nn.Linear(c['D'], c['V'])
        self.Eout = nn.Embedding(c['V'], c['D'])
        self.gru = nn.GRUCell(c['D'], c['D'])
        self.router = nn.Sequential(nn.Linear(90, 8), nn.Tanh(), nn.Linear(8, 12))
        deps = torch.tensor([c['dependencies_by_level'][str(l)]
                             for l in range(1, c['max_level'] + 1)])
        self.register_buffer('left_index', deps[..., 0])
        self.register_buffer('right_index', deps[..., 1])
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.uniform_(self.weights, -math.sqrt(6 / (2*c['P'])), math.sqrt(6 / (2*c['P'])))
        nn.init.xavier_uniform_(self.c)
        nn.init.xavier_uniform_(self.B)
        # GRUCell initializes all parameters uniformly in +/-1/sqrt(D).

    def tree(self, tokens, return_levels=False):
        h = self.E(tokens)
        levels = [h]
        for l in range(tokens.shape[1].bit_length()-1):
            left = h[:, 0::2, :][:, :, self.left_index[l]]
            right = h[:, 1::2, :][:, :, self.right_index[l]]
            # Preserve the frozen scalar sum order: bias, term 0, term 1.
            value = self.bias[l] + self.weights[l, :, 0] * left[..., 0] * right[..., 0]
            value = value + self.weights[l, :, 1] * left[..., 1] * right[..., 1]
            h = torch.tanh(value)
            levels.append(h)
        return levels if return_levels else h[:, 0, :]

    def logits(self, roots, masks=None, q=None):
        q = self.q if q is None else q
        evidence = roots * torch.sigmoid(self.c @ q)
        if masks is not None:
            evidence = evidence * masks
        z = evidence @ self.B
        return self.head(torch.tanh(z + self.Wq(q)))

    def forward(self, tokens, masks=None):
        return self.logits(self.tree(tokens), masks)


class LazyTree:
    """Span-keyed persistent cache. Values valid only while weights stay fixed."""
    def __init__(self, model, tokens, q=None):
        self.model = model
        self.tokens = list(tokens)
        self.capacity = 1 << max(0, (len(tokens)-1).bit_length())
        while self.tokens and self.tokens[-1] == 0:
            self.tokens.pop()
        self.q = model.q.detach().clone() if q is None else q.detach().clone()
        self.cache = {}
        self.stats = Counter()

    def feature(self, start, level, j):
        self.stats['cache_checks'] += 1
        self.stats['index_ops'] += 1
        key = (start, level, j)
        if key in self.cache:
            self.stats['cache_hits'] += 1
            self.stats['bytes_read'] += 4
            return self.cache[key]
        if level == 0:
            tid = self.tokens[start] if start < len(self.tokens) else 0
            value = self.model.E.weight[tid, j]
            self.stats['leaf_features'] += 1
            self.stats['lookups'] += 1
            self.stats['bytes_read'] += 8  # source token and embedding scalar
        else:
            value = self.model.bias[level-1, j]
            half = 1 << (level-1)
            for p, (a, b) in enumerate(CONFIG['dependencies_by_level'][str(level)][j]):
                self.stats['index_ops'] += 2
                left = self.feature(start, level-1, a)
                right = self.feature(start+half, level-1, b)
                value = value + self.model.weights[level-1, j, p] * left * right
            value = torch.tanh(value)
            self.stats['internal_features'] += 1
            self.stats['arithmetic'] += 6
            self.stats['nonlinear'] += 1
            self.stats['bytes_read'] += 12  # two weights and bias
        self.cache[key] = value
        self.stats['bytes_written'] += 4
        return value

    def roots(self, channels):
        level = self.capacity.bit_length()-1
        return torch.stack([self.feature(0, level, j) for j in channels])

    def predict(self, channels):
        values = self.roots(channels)
        ids = torch.tensor(channels)
        gates = torch.sigmoid(self.model.c[ids] @ self.q)
        z = (values * gates) @ self.model.B[ids]
        logits = self.model.head(torch.tanh(z + self.model.Wq(self.q)))
        return logits.log_softmax(-1)

    def append(self, token, update_q=True):
        with torch.no_grad():
            if update_q:
                self.q = self.model.gru(self.model.Eout(torch.tensor(token)), self.q)
        pos = len(self.tokens)
        self.tokens.append(int(token))
        old_capacity = self.capacity
        if len(self.tokens) > self.capacity:
            self.capacity *= 2
        invalid = [key for key in self.cache
                   if key[0] <= pos < key[0] + (1 << key[1])]
        for key in invalid:
            del self.cache[key]
        self.stats['invalidated_values'] += len(invalid)
        self.stats['append_index_checks'] += len(self.cache) + len(invalid)
        self.stats['capacity_doublings'] += self.capacity != old_capacity
        return len(invalid)


def all_masks():
    masks = torch.ones(1024, 12)
    for m in range(1024):
        for j in range(10):
            masks[m, j+2] = (m >> j) & 1
    return masks
