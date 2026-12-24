"""Standalone reproducible pilot benchmark for research/relational_state.json.

Compares the unchanged native Telos relational-state graph against parameter-matched
native Telos JSON baselines (causal Transformer and GRU) plus the extracted GRU
backbone ablation on deterministic 1-hop and 2-hop relational retrieval with paired
counterfactual fact edits, distractors, and held-out (entity, value) combinations.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from telos.blueprints import Architecture

# Exact 32-char Telos text alphabet: space, a-z, ".,!?", newline.
ALPHABET = " abcdefghijklmnopqrstuvwxyz.,!?\n"
CHAR_TO_ID = {ch: idx for idx, ch in enumerate(ALPHABET)}
VOCAB_SIZE = len(ALPHABET)
MAX_SEQ_LEN = 32
TARGET_PARAMS = 47_745
PARAM_TOLERANCE = 0.05

# Disjoint single-character symbol pools keep every example within 32 chars.
ENTITIES = tuple("abcdef")
BRIDGES = tuple("ghijkl")
VALUES = tuple("rstuvw")
REL_LINK = "n"
REL_VAL = "x"

# Three 2-element groups split (entity, value) pairs 24 train / 12 held-out.
TRAIN_EV_PAIRS = frozenset(
    (e, v)
    for ei, e in enumerate(ENTITIES)
    for vi, v in enumerate(VALUES)
    if (ei % 3) != (vi % 3)
)
HELDOUT_EV_PAIRS = frozenset(
    (e, v)
    for ei, e in enumerate(ENTITIES)
    for vi, v in enumerate(VALUES)
    if (ei % 3) == (vi % 3)
)

# Example layout (32 chars): "f1 f2 f3 f4 e?v\n" (4x6 + 3 spaces + 1 + 3 + 1).
# Next-char tensors use x=ids[:-1], y=ids[1:] (length 31), so '?' is at index 29.
ANSWER_POS = 29
INPUT_LEN = MAX_SEQ_LEN - 1

FLOPS_CAVEATS = [
    "Analytical forward-pass FLOPs count dense MACs as 2*MACs for Linear, GRU, "
    "and matmul/attention projections only.",
    "Non-dense ops (LayerNorm, activations, softmax, topk, scatter_add, softplus, "
    "vector_norm, MSE distill loss, and mask/elementwise ops) are excluded.",
    "research/relational_state.json runs the shared reason subgraph 3 times "
    "unconditionally; learned halting weights outputs but does not skip compute.",
    "Sparse topk and scatter_add indexing in compose/reason can be memory- and "
    "dispatch-bound on CPU rather than FLOP-bound.",
    "Forward-only estimates exclude backward (~2x dense forward, variable for "
    "sparse indexing) and AdamW updates; models are parameter-matched, not FLOP-matched.",
]


@dataclass(frozen=True)
class Example:
    text: str
    hops: int
    swap_kind: str
    pair_id: int
    role: str
    entity: str
    answer: str
    distractors: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    fact_perm: tuple[int, ...]


def verify_constants() -> None:
    assert VOCAB_SIZE == 32
    assert ALPHABET[0] == " "
    assert ALPHABET[1:27] == "abcdefghijklmnopqrstuvwxyz"
    assert ALPHABET[27:31] == ".,!?"
    assert ALPHABET[31] == "\n"
    symbols = set(ENTITIES) | set(BRIDGES) | set(VALUES) | {REL_LINK, REL_VAL}
    assert len(symbols) == len(ENTITIES) + len(BRIDGES) + len(VALUES) + 2
    assert symbols.issubset(set(ALPHABET))
    assert len(TRAIN_EV_PAIRS) == 24
    assert len(HELDOUT_EV_PAIRS) == 12
    assert TRAIN_EV_PAIRS.isdisjoint(HELDOUT_EV_PAIRS)
    assert len(TRAIN_EV_PAIRS | HELDOUT_EV_PAIRS) == len(ENTITIES) * len(VALUES)


def encode(text: str) -> list[int]:
    return [CHAR_TO_ID[ch] for ch in text]


def _format_example(facts: list[str], perm: tuple[int, ...], query: str, answer: str) -> str:
    ordered = [facts[i] for i in perm]
    text = f"{' '.join(ordered)} {query}?{answer}\n"
    assert len(text) == MAX_SEQ_LEN, f"Expected length {MAX_SEQ_LEN}, got {len(text)}: {text!r}"
    assert set(text).issubset(set(ALPHABET)), f"Invalid chars in {text!r}"
    assert text[ANSWER_POS] == "?", f"Expected '?' at {ANSWER_POS} in {text!r}"
    assert text[ANSWER_POS + 1] == answer
    return text


def _make_1hop_pair(
    rng: random.Random,
    split: str,
    pair_id: int,
    seen_pairs: set[tuple[str, str]],
) -> tuple[Example, Example]:
    allowed_ev = TRAIN_EV_PAIRS if split == "train" else HELDOUT_EV_PAIRS
    while True:
        a = rng.choice(ENTITIES)
        valid_r = [v for v in VALUES if (a, v) in allowed_ev]
        r, t = rng.sample(valid_r, 2)
        if split == "train":
            valid_c = [
                e for e in ENTITIES
                if e != a and (e, r) in TRAIN_EV_PAIRS and (e, t) in TRAIN_EV_PAIRS
            ]
            c = rng.choice(valid_c)
            b = rng.choice([e for e in ENTITIES if e not in (a, c)])
            valid_s = [v for v in VALUES if v not in (r, t) and (b, v) in TRAIN_EV_PAIRS]
            s = rng.choice(valid_s)
        else:
            # Partner c shares a's group so both (a, r) and (a, t) remain held-out.
            c = ENTITIES[(ENTITIES.index(a) + 3) % len(ENTITIES)]
            b = rng.choice([e for e in ENTITIES if e not in (a, c)])
            s = rng.choice([v for v in VALUES if v not in (r, t)])
        g = rng.choice(BRIDGES)
        perm = tuple(rng.sample(range(4), 4))

        # Swap r and t between a and c at identical slots so bag-of-values stays fixed.
        orig_facts = [
            f"{a} {REL_VAL} {r}.",
            f"{c} {REL_VAL} {t}.",
            f"{b} {REL_LINK} {g}.",
            f"{g} {REL_VAL} {s}.",
        ]
        changed_facts = [
            f"{a} {REL_VAL} {t}.",
            f"{c} {REL_VAL} {r}.",
            f"{b} {REL_LINK} {g}.",
            f"{g} {REL_VAL} {s}.",
        ]
        orig_text = _format_example(orig_facts, perm, a, r)
        changed_text = _format_example(changed_facts, perm, a, t)
        key = (orig_text, changed_text) if orig_text < changed_text else (changed_text, orig_text)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        orig = Example(
            text=orig_text,
            hops=1,
            swap_kind="direct_swap",
            pair_id=pair_id,
            role="orig",
            entity=a,
            answer=r,
            distractors=(t, s),
            edges=((a, r), (c, t), (b, g), (g, s)),
            fact_perm=perm,
        )
        changed = Example(
            text=changed_text,
            hops=1,
            swap_kind="direct_swap",
            pair_id=pair_id,
            role="changed",
            entity=a,
            answer=t,
            distractors=(r, s),
            edges=((a, t), (c, r), (b, g), (g, s)),
            fact_perm=perm,
        )
        return orig, changed


def _make_2hop_pair(
    rng: random.Random,
    split: str,
    swap_kind: str,
    pair_id: int,
    seen_pairs: set[tuple[str, str]],
) -> tuple[Example, Example]:
    allowed_ev = TRAIN_EV_PAIRS if split == "train" else HELDOUT_EV_PAIRS
    while True:
        a = rng.choice(ENTITIES)
        valid_r = [v for v in VALUES if (a, v) in allowed_ev]
        r, s = rng.sample(valid_r, 2)
        if split == "train":
            valid_b = [
                e for e in ENTITIES
                if e != a and (e, r) in TRAIN_EV_PAIRS and (e, s) in TRAIN_EV_PAIRS
            ]
            b = rng.choice(valid_b)
        else:
            b = ENTITIES[(ENTITIES.index(a) + 3) % len(ENTITIES)]
        g, h = rng.sample(BRIDGES, 2)
        perm = tuple(rng.sample(range(4), 4))

        orig_facts = [
            f"{a} {REL_LINK} {g}.",
            f"{g} {REL_VAL} {r}.",
            f"{b} {REL_LINK} {h}.",
            f"{h} {REL_VAL} {s}.",
        ]
        if swap_kind == "hop1_swap":
            changed_facts = [
                f"{a} {REL_LINK} {h}.",
                f"{g} {REL_VAL} {r}.",
                f"{b} {REL_LINK} {g}.",
                f"{h} {REL_VAL} {s}.",
            ]
            changed_edges = ((a, h), (g, r), (b, g), (h, s))
        elif swap_kind == "hop2_swap":
            changed_facts = [
                f"{a} {REL_LINK} {g}.",
                f"{g} {REL_VAL} {s}.",
                f"{b} {REL_LINK} {h}.",
                f"{h} {REL_VAL} {r}.",
            ]
            changed_edges = ((a, g), (g, s), (b, h), (h, r))
        else:
            raise ValueError(f"Unknown swap_kind: {swap_kind!r}")

        orig_text = _format_example(orig_facts, perm, a, r)
        changed_text = _format_example(changed_facts, perm, a, s)
        key = (orig_text, changed_text) if orig_text < changed_text else (changed_text, orig_text)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        orig = Example(
            text=orig_text,
            hops=2,
            swap_kind=swap_kind,
            pair_id=pair_id,
            role="orig",
            entity=a,
            answer=r,
            distractors=(s,),
            edges=((a, g), (g, r), (b, h), (h, s)),
            fact_perm=perm,
        )
        changed = Example(
            text=changed_text,
            hops=2,
            swap_kind=swap_kind,
            pair_id=pair_id,
            role="changed",
            entity=a,
            answer=s,
            distractors=(r,),
            edges=changed_edges,
            fact_perm=perm,
        )
        return orig, changed


def build_split(
    split: str,
    num_pairs_per_hop: int,
    seed: int,
) -> list[tuple[Example, Example]]:
    assert num_pairs_per_hop >= 2 and num_pairs_per_hop % 2 == 0
    rng = random.Random(seed)
    seen_pairs: set[tuple[str, str]] = set()
    pairs: list[tuple[Example, Example]] = []
    pair_id = 0

    for _ in range(num_pairs_per_hop):
        pairs.append(_make_1hop_pair(rng, split, pair_id, seen_pairs))
        pair_id += 1

    half_2hop = num_pairs_per_hop // 2
    for _ in range(half_2hop):
        pairs.append(_make_2hop_pair(rng, split, "hop1_swap", pair_id, seen_pairs))
        pair_id += 1
    for _ in range(half_2hop):
        pairs.append(_make_2hop_pair(rng, split, "hop2_swap", pair_id, seen_pairs))
        pair_id += 1

    return pairs


def verify_datasets(
    train_pairs: list[tuple[Example, Example]],
    heldout_pairs: list[tuple[Example, Example]],
) -> dict[str, object]:
    train_texts = {ex.text for pair in train_pairs for ex in pair}
    heldout_texts = {ex.text for pair in heldout_pairs for ex in pair}
    assert train_texts.isdisjoint(heldout_texts), "Train/held-out text overlap detected"

    train_queried = {(ex.entity, ex.answer) for pair in train_pairs for ex in pair}
    heldout_queried = {(ex.entity, ex.answer) for pair in heldout_pairs for ex in pair}
    assert train_queried.issubset(TRAIN_EV_PAIRS)
    assert heldout_queried.issubset(HELDOUT_EV_PAIRS)
    assert train_queried.isdisjoint(heldout_queried)

    for split_name, pairs in (("train", train_pairs), ("heldout", heldout_pairs)):
        n1 = sum(1 for o, _ in pairs if o.hops == 1)
        n2 = sum(1 for o, _ in pairs if o.hops == 2)
        n2_h1 = sum(1 for o, _ in pairs if o.swap_kind == "hop1_swap")
        n2_h2 = sum(1 for o, _ in pairs if o.swap_kind == "hop2_swap")
        assert n1 == n2, f"{split_name} hops unbalanced: {n1} vs {n2}"
        assert n2_h1 == n2_h2, f"{split_name} 2-hop swaps unbalanced: {n2_h1} vs {n2_h2}"

        for orig, changed in pairs:
            assert orig.pair_id == changed.pair_id
            assert orig.role == "orig" and changed.role == "changed"
            assert orig.hops == changed.hops
            assert orig.swap_kind == changed.swap_kind
            assert orig.entity == changed.entity
            assert orig.answer != changed.answer
            assert orig.text != changed.text
            assert orig.fact_perm == changed.fact_perm
            assert orig.answer in changed.distractors
            assert changed.answer in orig.distractors
            for ex in (orig, changed):
                ids = encode(ex.text)
                assert len(ids) == MAX_SEQ_LEN
                assert ids[ANSWER_POS] == CHAR_TO_ID["?"]
                assert ids[ANSWER_POS + 1] == CHAR_TO_ID[ex.answer]

    # Every individual entity, bridge, value, and held-out 2-hop edge appears in train.
    train_entities = {ex.entity for pair in train_pairs for ex in pair}
    train_values = {ex.answer for pair in train_pairs for ex in pair}
    train_2hop_edges = {
        edge
        for pair in train_pairs
        for ex in pair
        if ex.hops == 2
        for edge in ex.edges
    }
    heldout_2hop_edges = {
        edge
        for pair in heldout_pairs
        for ex in pair
        if ex.hops == 2
        for edge in ex.edges
    }
    train_bridges = {dst for src, dst in train_2hop_edges if dst in BRIDGES}
    assert train_entities == set(ENTITIES)
    assert train_values == set(VALUES)
    assert train_bridges == set(BRIDGES)
    assert heldout_2hop_edges.issubset(train_2hop_edges), (
        f"Unseen 2-hop atomic edges in held-out: {heldout_2hop_edges - train_2hop_edges}"
    )

    return {
        "train_pairs": len(train_pairs),
        "train_examples": len(train_pairs) * 2,
        "heldout_pairs": len(heldout_pairs),
        "heldout_examples": len(heldout_pairs) * 2,
        "train_queried_ev_combos": len(train_queried),
        "heldout_queried_ev_combos": len(heldout_queried),
        "train_2hop_atomic_edges": len(train_2hop_edges),
        "heldout_2hop_atomic_edges": len(heldout_2hop_edges),
    }


def examples_to_tensors(examples: list[Example]) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for ex in examples:
        ids = encode(ex.text)
        xs.append(ids[:-1])
        ys.append(ids[1:])
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    assert x.shape == (len(examples), INPUT_LEN)
    assert y.shape == (len(examples), INPUT_LEN)
    assert bool((x[:, ANSWER_POS] == CHAR_TO_ID["?"]).all().item())
    return x, y


def build_batches(
    train_pairs: list[tuple[Example, Example]],
    steps: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[Example], str]:
    rng = random.Random(seed)
    p1 = [pair for pair in train_pairs if pair[0].hops == 1]
    p2_h1 = [pair for pair in train_pairs if pair[0].swap_kind == "hop1_swap"]
    p2_h2 = [pair for pair in train_pairs if pair[0].swap_kind == "hop2_swap"]
    rng.shuffle(p1)
    rng.shuffle(p2_h1)
    rng.shuffle(p2_h2)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    sample_examples: list[Example] = []
    digest = hashlib.sha256()

    for step in range(steps):
        # Each batch of 8 holds 2 1-hop pairs + 1 hop1_swap pair + 1 hop2_swap pair.
        selected = [
            p1[(2 * step) % len(p1)],
            p1[(2 * step + 1) % len(p1)],
            p2_h1[step % len(p2_h1)],
            p2_h2[step % len(p2_h2)],
        ]
        batch_examples = [ex for pair in selected for ex in pair]
        assert len(batch_examples) == 8
        assert sum(1 for ex in batch_examples if ex.hops == 1) == 4
        assert sum(1 for ex in batch_examples if ex.hops == 2) == 4
        if len(sample_examples) < 64:
            sample_examples.extend(batch_examples)
        rng.shuffle(batch_examples)
        x, y = examples_to_tensors(batch_examples)
        batches.append((x, y))
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())

    return batches, sample_examples[:64], digest.hexdigest()


def build_transformer_blueprint(
    embed_dim: int = 48,
    num_heads: int = 4,
    ffn_dim: int = 128,
    num_layers: int = 2,
) -> dict:
    # 2-layer causal Transformer: 48,768 params (+2.14% vs 47,745 target).
    nodes: list[dict] = [
        {
            "id": "embedding",
            "op": "embedding",
            "inputs": ["tokens"],
            "params": {"num_embeddings": VOCAB_SIZE, "embedding_dim": embed_dim},
        },
        {
            "id": "pos",
            "op": "positional_embedding",
            "inputs": ["embedding"],
            "params": {"max_length": MAX_SEQ_LEN, "embedding_dim": embed_dim},
        },
    ]
    prev = "pos"
    for layer in range(1, num_layers + 1):
        attn = f"attn{layer}"
        res1 = f"res{layer}_1"
        norm1 = f"norm{layer}_1"
        ffn_up = f"ffn{layer}_up"
        ffn_act = f"ffn{layer}_act"
        ffn_down = f"ffn{layer}_down"
        res2 = f"res{layer}_2"
        norm2 = f"norm{layer}_2"
        nodes.extend([
            {
                "id": attn,
                "op": "attention",
                "inputs": [prev],
                "params": {"embed_dim": embed_dim, "num_heads": num_heads, "causal": True},
            },
            {"id": res1, "op": "add", "inputs": [attn, prev], "params": {}},
            {"id": norm1, "op": "layer_norm", "inputs": [res1], "params": {"normalized_shape": embed_dim}},
            {
                "id": ffn_up,
                "op": "linear",
                "inputs": [norm1],
                "params": {"in_features": embed_dim, "out_features": ffn_dim},
            },
            {"id": ffn_act, "op": "gelu", "inputs": [ffn_up], "params": {}},
            {
                "id": ffn_down,
                "op": "linear",
                "inputs": [ffn_act],
                "params": {"in_features": ffn_dim, "out_features": embed_dim},
            },
            {"id": res2, "op": "add", "inputs": [ffn_down, norm1], "params": {}},
            {"id": norm2, "op": "layer_norm", "inputs": [res2], "params": {"normalized_shape": embed_dim}},
        ])
        prev = norm2

    nodes.append({
        "id": "head",
        "op": "linear",
        "inputs": [prev],
        "params": {"in_features": embed_dim, "out_features": VOCAB_SIZE},
    })
    return {
        "version": 1,
        "name": "Causal Transformer Baseline (Parameter-Matched)",
        "inputs": {"tokens": {"shape": [2, MAX_SEQ_LEN], "dtype": "int64"}},
        "nodes": nodes,
        "outputs": {"scores": "head"},
        "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.003, "steps": 300, "batch_size": 8},
        "inference": {"entry": "root", "output": "scores", "mode": "text"},
    }


def build_gru_blueprint(hidden_size: int = 84) -> dict:
    # 1-layer GRU with embed=hidden=84: 48,248 params (+1.05% vs 47,745 target).
    return {
        "version": 1,
        "name": "GRU Baseline (Parameter-Matched)",
        "inputs": {"tokens": {"shape": [2, MAX_SEQ_LEN], "dtype": "int64"}},
        "nodes": [
            {
                "id": "embedding",
                "op": "embedding",
                "inputs": ["tokens"],
                "params": {"num_embeddings": VOCAB_SIZE, "embedding_dim": hidden_size},
            },
            {
                "id": "memory",
                "op": "gru",
                "inputs": ["embedding"],
                "params": {"input_size": hidden_size, "hidden_size": hidden_size, "batch_first": True},
            },
            {
                "id": "head",
                "op": "linear",
                "inputs": ["memory:0"],
                "params": {"in_features": hidden_size, "out_features": VOCAB_SIZE},
            },
        ],
        "outputs": {"scores": "head"},
        "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.003, "steps": 300, "batch_size": 8},
        "inference": {"entry": "root", "output": "scores", "mode": "text"},
    }


def build_gru_backbone_ablation(relational_graph: dict) -> dict:
    # Extract exact letters -> context GRU -> decoder backbone from relational_state.json.
    by_id = {node["id"]: copy.deepcopy(node) for node in relational_graph["nodes"]}
    letters = by_id["letters"]
    context = by_id["context"]
    decoder = by_id["decoder"]
    decoder["inputs"] = ["context:0"]
    return {
        "version": 1,
        "name": "GRU Backbone Ablation (relational_state.json backbone)",
        "inputs": copy.deepcopy(relational_graph["inputs"]),
        "nodes": [letters, context, decoder],
        "outputs": {"scores": "decoder"},
        "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.003, "steps": 300, "batch_size": 8},
        "inference": {"entry": "root", "output": "scores", "mode": "text"},
    }


def count_unique_params(model: torch.nn.Module) -> int:
    unique = {id(p): p for p in model.parameters()}
    return sum(p.numel() for p in unique.values())


def estimate_forward_flops_per_seq(model_key: str, seq_len: int) -> int:
    # Dense MAC-based FLOPs (2 * MACs) for a single sequence of length seq_len.
    if model_key == "relational_state":
        d, r, steps = 48, 96, 3
        gru = 2 * seq_len * 3 * d * (d + d)
        compose = 2 * seq_len * (d * r + d * d)
        shortcut = 2 * seq_len * d * d
        reason_one = (
            2 * seq_len * d * (3 * d)      # qkv projection
            + 2 * seq_len * seq_len * d    # Q @ K^T
            + 2 * seq_len * seq_len * d    # links @ V
            + 2 * seq_len * (2 * d) * d    # update linear
            + 2 * seq_len * (2 * d) * 1    # verify linear
        )
        decoder = 2 * seq_len * d * VOCAB_SIZE
        return gru + compose + shortcut + steps * reason_one + decoder
    if model_key == "transformer_matched":
        d, f, layers = 48, 128, 2
        attn = 8 * seq_len * d * d + 4 * seq_len * seq_len * d
        ffn = 2 * seq_len * (d * f + f * d)
        head = 2 * seq_len * d * VOCAB_SIZE
        return layers * (attn + ffn) + head
    if model_key == "gru_matched":
        h = 84
        return 2 * seq_len * 3 * h * (h + h) + 2 * seq_len * h * VOCAB_SIZE
    if model_key == "gru_backbone":
        h = 48
        return 2 * seq_len * 3 * h * (h + h) + 2 * seq_len * h * VOCAB_SIZE
    raise ValueError(f"Unknown model_key: {model_key!r}")


def read_rss_mb() -> tuple[float | None, float]:
    # ru_maxrss is cumulative process peak: bytes on macOS, KiB on Linux.
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = max_rss / (1024 * 1024) if sys.platform == "darwin" else max_rss / 1024
    current_mb: float | None = None
    statm = Path("/proc/self/statm")
    if statm.is_file():
        parts = statm.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            current_mb = int(parts[1]) * 4096 / (1024 * 1024)
    return current_mb, peak_mb


def assert_causal(model: Architecture, seq_len: int = INPUT_LEN) -> None:
    model.eval()
    gen = torch.Generator().manual_seed(999)
    x1 = torch.randint(0, VOCAB_SIZE, (1, seq_len), generator=gen, dtype=torch.long)
    # Test both an interior cut and the answer position so logits at '?' cannot see x[30].
    for cut in (INPUT_LEN // 2, ANSWER_POS):
        x2 = x1.clone()
        x2[:, cut + 1:] = (x2[:, cut + 1:] + 1) % VOCAB_SIZE
        with torch.inference_mode():
            y1 = model(tokens=x1)["scores"]
            y2 = model(tokens=x2)["scores"]
        assert torch.allclose(y1[:, :cut + 1], y2[:, :cut + 1], atol=1e-5, rtol=1e-5), (
            f"Non-causal leakage detected before modified suffix at cut={cut}"
        )
    assert y1.shape == (1, seq_len, VOCAB_SIZE)
    assert bool(torch.isfinite(y1).all().item())


def evaluate(
    model: Architecture,
    heldout_pairs: list[tuple[Example, Example]],
    eval_batch_size: int = 32,
) -> dict[str, object]:
    flat = [ex for pair in heldout_pairs for ex in pair]
    x_all, y_all = examples_to_tensors(flat)
    model.eval()

    logits_parts: list[torch.Tensor] = []
    depth_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(flat), eval_batch_size):
            xb = x_all[start:start + eval_batch_size]
            out = model(tokens=xb)
            logits_parts.append(out["scores"])
            if "depth" in out:
                depth_parts.append(out["depth"].squeeze(-1))

    logits = torch.cat(logits_parts, dim=0)
    assert logits.shape == (len(flat), INPUT_LEN, VOCAB_SIZE)
    assert bool(torch.isfinite(logits).all().item())

    full_ce = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y_all.reshape(-1)).item())
    ans_logits = logits[:, ANSWER_POS, :]
    ans_targets = y_all[:, ANSWER_POS]
    ans_ce = float(F.cross_entropy(ans_logits, ans_targets).item())
    preds = ans_logits.argmax(dim=-1)
    correct = preds == ans_targets

    hops_t = torch.tensor([ex.hops for ex in flat], dtype=torch.long)
    mask_1 = hops_t == 1
    mask_2 = hops_t == 2

    def _subset_ce(mask: torch.Tensor) -> tuple[float, float]:
        full = float(F.cross_entropy(logits[mask].reshape(-1, VOCAB_SIZE), y_all[mask].reshape(-1)).item())
        ans = float(F.cross_entropy(ans_logits[mask], ans_targets[mask]).item())
        return full, ans

    full_ce_1, ans_ce_1 = _subset_ce(mask_1)
    full_ce_2, ans_ce_2 = _subset_ce(mask_2)

    pair_ok: list[bool] = []
    pair_hops: list[int] = []
    pair_swaps: list[str] = []
    for p_idx in range(len(heldout_pairs)):
        i, j = 2 * p_idx, 2 * p_idx + 1
        ok = bool(correct[i].item() and correct[j].item())
        pair_ok.append(ok)
        pair_hops.append(flat[i].hops)
        pair_swaps.append(flat[i].swap_kind)

    def _pair_acc(predicate) -> float:
        vals = [ok for ok, h, s in zip(pair_ok, pair_hops, pair_swaps, strict=True) if predicate(h, s)]
        assert vals, "Empty pair subset"
        return sum(vals) / len(vals)

    err_indices = (~correct).nonzero(as_tuple=True)[0].tolist()
    distractor_hits = sum(
        1 for idx in err_indices if int(preds[idx].item()) in {CHAR_TO_ID[d] for d in flat[idx].distractors}
    )
    distractor_error_rate = distractor_hits / len(err_indices) if err_indices else 0.0

    depth_stats: dict[str, float] | None = None
    if depth_parts:
        depth = torch.cat(depth_parts, dim=0)
        assert depth.shape == (len(flat), INPUT_LEN)
        assert bool(torch.isfinite(depth).all().item())
        d_min = float(depth.min().item())
        d_max = float(depth.max().item())
        assert d_min >= 1.0 - 1e-5 and d_max <= 3.0 + 1e-5, f"Unexpected depth range [{d_min}, {d_max}]"
        depth_stats = {
            "mean_all_tokens": float(depth.mean().item()),
            "mean_answer_pos": float(depth[:, ANSWER_POS].mean().item()),
            "mean_answer_pos_1hop": float(depth[mask_1, ANSWER_POS].mean().item()),
            "mean_answer_pos_2hop": float(depth[mask_2, ANSWER_POS].mean().item()),
            "min": d_min,
            "max": d_max,
        }

    metrics = {
        "full_ce": full_ce,
        "full_ce_1hop": full_ce_1,
        "full_ce_2hop": full_ce_2,
        "answer_ce": ans_ce,
        "answer_ce_1hop": ans_ce_1,
        "answer_ce_2hop": ans_ce_2,
        "answer_acc": float(correct.float().mean().item()),
        "answer_acc_1hop": float(correct[mask_1].float().mean().item()),
        "answer_acc_2hop": float(correct[mask_2].float().mean().item()),
        "paired_acc": _pair_acc(lambda h, s: True),
        "paired_acc_1hop": _pair_acc(lambda h, s: h == 1),
        "paired_acc_2hop": _pair_acc(lambda h, s: h == 2),
        "paired_acc_2hop_hop1_swap": _pair_acc(lambda h, s: s == "hop1_swap"),
        "paired_acc_2hop_hop2_swap": _pair_acc(lambda h, s: s == "hop2_swap"),
        "distractor_error_rate": distractor_error_rate,
        "num_errors": len(err_indices),
        "depth": depth_stats,
    }
    assert all(0.0 <= metrics[k] <= 1.0 for k in (
        "answer_acc",
        "answer_acc_1hop",
        "answer_acc_2hop",
        "paired_acc",
        "paired_acc_1hop",
        "paired_acc_2hop",
        "paired_acc_2hop_hop1_swap",
        "paired_acc_2hop_hop2_swap",
        "distractor_error_rate",
    ))
    assert full_ce > 0.0 and ans_ce > 0.0
    return metrics


def train_and_evaluate(
    model_key: str,
    graph: dict,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    heldout_pairs: list[tuple[Example, Example]],
    *,
    lr: float,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed)
    model = Architecture(copy.deepcopy(graph))
    param_count = count_unique_params(model)
    assert_causal(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rss_before_mb, peak_before_mb = read_rss_mb()

    ce_history: list[float] = []
    aux_history: list[float] = []
    total_history: list[float] = []
    train_depth_history: list[float] = []

    model.train()
    started = time.perf_counter()
    for x, y in batches:
        optimizer.zero_grad(set_to_none=True)
        out = model(tokens=x)
        logits = out["scores"]
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if "aux_loss" in out:
            aux_loss = out["aux_loss"]
            loss = ce_loss + 0.01 * aux_loss
            aux_history.append(float(aux_loss.detach().item()))
        else:
            loss = ce_loss
        if "depth" in out:
            train_depth_history.append(float(out["depth"].detach().mean().item()))
        assert bool(torch.isfinite(loss).item()), f"{model_key} produced non-finite loss"
        loss.backward()
        optimizer.step()
        ce_history.append(float(ce_loss.detach().item()))
        total_history.append(float(loss.detach().item()))
    train_seconds = time.perf_counter() - started

    rss_after_mb, peak_after_mb = read_rss_mb()
    heldout = evaluate(model, heldout_pairs)
    fwd_flops_seq = estimate_forward_flops_per_seq(model_key, INPUT_LEN)
    steps = len(batches)
    batch_size = int(batches[0][0].shape[0])

    return {
        "model_key": model_key,
        "name": graph.get("name", model_key),
        "params": param_count,
        "param_delta_pct": (param_count - TARGET_PARAMS) / TARGET_PARAMS * 100.0,
        "has_aux_loss": bool(aux_history),
        "train_seconds": train_seconds,
        "steps_per_second": steps / train_seconds,
        "initial_total_loss_mean10": sum(total_history[:10]) / min(10, len(total_history)),
        "final_total_loss_mean10": sum(total_history[-10:]) / min(10, len(total_history)),
        "initial_ce_mean10": sum(ce_history[:10]) / min(10, len(ce_history)),
        "final_ce_mean10": sum(ce_history[-10:]) / min(10, len(ce_history)),
        "final_aux_mean10": (
            sum(aux_history[-10:]) / min(10, len(aux_history)) if aux_history else None
        ),
        "train_depth_final_mean10": (
            sum(train_depth_history[-10:]) / min(10, len(train_depth_history))
            if train_depth_history else None
        ),
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
        "rss_delta_mb": (
            rss_after_mb - rss_before_mb
            if rss_before_mb is not None and rss_after_mb is not None else None
        ),
        "process_peak_rss_before_mb": peak_before_mb,
        "process_peak_rss_after_mb": peak_after_mb,
        "process_peak_rss_delta_mb": peak_after_mb - peak_before_mb,
        "est_forward_flops_per_seq": fwd_flops_seq,
        "est_forward_mflops_total": (fwd_flops_seq * batch_size * steps) / 1e6,
        "heldout": heldout,
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def print_summary(results: list[dict[str, object]], batch_digest: str) -> None:
    print("\n=== Telos Relational Pilot Results (CPU 2 threads, same batches) ===")
    print(f"Batch SHA-256: {batch_digest[:16]}...")
    header = (
        f"{'Model':<21} {'Params':>7} {'d%':>6} {'HO CE':>6} {'AnsCE':>6} "
        f"{'Ans':>6} {'Ans1':>6} {'Ans2':>6} {'Pair':>6} {'Pair1':>6} {'Pair2':>6} "
        f"{'Dpth':>5} {'Time':>6} {'PkRSS':>7} {'MF/sq':>6}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        ho = row["heldout"]
        depth = ho["depth"]
        dpth_str = _fmt(depth["mean_answer_pos"] if depth else None, 2)
        print(
            f"{row['model_key']:<21} "
            f"{row['params']:>7d} "
            f"{row['param_delta_pct']:>+5.2f}% "
            f"{ho['full_ce']:>6.3f} "
            f"{ho['answer_ce']:>6.3f} "
            f"{ho['answer_acc']:>6.3f} "
            f"{ho['answer_acc_1hop']:>6.3f} "
            f"{ho['answer_acc_2hop']:>6.3f} "
            f"{ho['paired_acc']:>6.3f} "
            f"{ho['paired_acc_1hop']:>6.3f} "
            f"{ho['paired_acc_2hop']:>6.3f} "
            f"{dpth_str:>5} "
            f"{row['train_seconds']:>5.2f}s "
            f"{row['process_peak_rss_after_mb']:>6.1f}M "
            f"{row['est_forward_flops_per_seq'] / 1e6:>6.2f}"
        )
    print("\n2-hop paired swap breakdown & distractor error rate:")
    for row in results:
        ho = row["heldout"]
        depth = ho["depth"]
        depth_detail = (
            f"depth(1h={depth['mean_answer_pos_1hop']:.2f}, 2h={depth['mean_answer_pos_2hop']:.2f}, "
            f"all={depth['mean_all_tokens']:.2f})"
            if depth else "depth=n/a"
        )
        print(
            f"  {row['model_key']:<20} "
            f"hop1_swap={ho['paired_acc_2hop_hop1_swap']:.3f}  "
            f"hop2_swap={ho['paired_acc_2hop_hop2_swap']:.3f}  "
            f"distractor_err={ho['distractor_error_rate']:.3f} ({ho['num_errors']} errs)  "
            f"{depth_detail}"
        )
    print("\nRSS & FLOPs caveats:")
    print("  - process_peak_rss_after_mb uses ru_maxrss (cumulative process lifetime peak, not isolated per model).")
    for caveat in FLOPS_CAVEATS:
        print(f"  - {caveat}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-pairs-per-hop", type=int, default=600)
    parser.add_argument("--heldout-pairs-per-hop", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verify_constants()

    torch.set_num_threads(2)
    assert torch.get_num_threads() == 2

    state_path = REPO_ROOT / "research" / "relational_state.json"
    state_bytes = state_path.read_bytes()
    state_sha256 = hashlib.sha256(state_bytes).hexdigest()
    relational_graph = json.loads(state_bytes.decode("utf-8"))

    transformer_graph = build_transformer_blueprint()
    gru_graph = build_gru_blueprint()
    backbone_graph = build_gru_backbone_ablation(relational_graph)

    # Assert exact target parameter count and <=5% matching before training.
    rel_params = count_unique_params(Architecture(copy.deepcopy(relational_graph)))
    tf_params = count_unique_params(Architecture(copy.deepcopy(transformer_graph)))
    gru_params = count_unique_params(Architecture(copy.deepcopy(gru_graph)))
    bb_params = count_unique_params(Architecture(copy.deepcopy(backbone_graph)))

    assert rel_params == TARGET_PARAMS, f"Expected {TARGET_PARAMS} params, got {rel_params}"
    assert abs(tf_params - TARGET_PARAMS) / TARGET_PARAMS <= PARAM_TOLERANCE, (
        f"Transformer params {tf_params} outside 5% of {TARGET_PARAMS}"
    )
    assert abs(gru_params - TARGET_PARAMS) / TARGET_PARAMS <= PARAM_TOLERANCE, (
        f"GRU params {gru_params} outside 5% of {TARGET_PARAMS}"
    )
    assert bb_params == 17_216, f"Expected 17216 backbone params, got {bb_params}"

    train_pairs = build_split("train", args.train_pairs_per_hop, seed=args.seed)
    heldout_pairs = build_split("heldout", args.heldout_pairs_per_hop, seed=args.seed + 1)
    data_stats = verify_datasets(train_pairs, heldout_pairs)
    batches, sample_examples, batch_digest = build_batches(
        train_pairs, steps=args.steps, seed=args.seed + 2
    )

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_transformer.json").write_text(
        json.dumps(transformer_graph, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "baseline_gru.json").write_text(
        json.dumps(gru_graph, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "ablation_gru_backbone.json").write_text(
        json.dumps(backbone_graph, indent=2) + "\n", encoding="utf-8"
    )
    sample_text = "".join(ex.text for ex in sample_examples)
    assert all(len(line) <= MAX_SEQ_LEN - 1 for line in sample_text.splitlines())
    (out_dir / "sample_training_text.txt").write_text(sample_text, encoding="utf-8")

    models = [
        ("relational_state", relational_graph),
        ("transformer_matched", transformer_graph),
        ("gru_matched", gru_graph),
        ("gru_backbone", backbone_graph),
    ]
    results = [
        train_and_evaluate(
            key, graph, batches, heldout_pairs, lr=args.lr, seed=args.seed
        )
        for key, graph in models
    ]

    # Confirm research/relational_state.json remained byte-identical.
    assert hashlib.sha256(state_path.read_bytes()).hexdigest() == state_sha256

    payload = {
        "config": {
            "steps": args.steps,
            "batch_size": 8,
            "lr": args.lr,
            "optimizer": "AdamW",
            "aux_loss_weight": 0.01,
            "cpu_threads": torch.get_num_threads(),
            "seed": args.seed,
            "alphabet": ALPHABET,
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
            "input_len": INPUT_LEN,
            "answer_pos": ANSWER_POS,
            "target_params": TARGET_PARAMS,
            "param_tolerance": PARAM_TOLERANCE,
            "relational_state_sha256": state_sha256,
            "batch_sha256": batch_digest,
            "platform": sys.platform,
            "torch_version": torch.__version__,
        },
        "dataset": data_stats,
        "rss_note": (
            "process_peak_rss_after_mb is cumulative process lifetime peak (ru_maxrss), "
            "converted from bytes on macOS or KiB on Linux. current rss_before/after_mb "
            "uses /proc/self/statm when available (Linux)."
        ),
        "flops_caveats": FLOPS_CAVEATS,
        "results": results,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print_summary(results, batch_digest)
    print(f"\nSaved artifacts to {out_dir}")


if __name__ == "__main__":
    main()
