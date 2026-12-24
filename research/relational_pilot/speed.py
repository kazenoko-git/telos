"""CPU training cost breakdown. Run from the repository root with python -m research.relational_pilot.speed."""
import copy
import json
import statistics
import time

import torch
from torch.nn import functional as F

from .pilot import Architecture, REPO_ROOT, build_batches, build_split, build_transformer_blueprint


def variants():
    full = json.loads((REPO_ROOT / "research/relational_state.json").read_text())
    yield "transformer", build_transformer_blueprint()
    yield "fixed", json.loads((REPO_ROOT / "research/fixed_graph.json").read_text())
    yield "full", full
    # Diagnostic graphs keep the residual decoder but omit shortcut, halting mix and auxiliary loss.
    for count, source in enumerate(["context:0", "concepts:point", "first:state", "second:state", "third:state"]):
        g = copy.deepcopy(full)
        nodes = {n["id"]: n for n in g["nodes"]}
        ids = ["letters", "context", "concepts", "first", "second", "third"][:2 + count]
        if count:
            nodes["language"]["inputs"][1] = source
            ids.append("language")
        else:
            nodes["decoder"]["inputs"] = [source]
        g["nodes"] = [nodes[key] for key in ids + ["decoder"]]
        g["outputs"] = {"scores": "decoder"}
        yield ("GRU" if not count else f"GRU + concepts + {count - 1} hops"), g


def measure(graph, batches):
    torch.manual_seed(42)
    model = Architecture(graph)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    timings = []
    for x, y in batches:
        start = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        out = model(tokens=x)
        loss = F.cross_entropy(out["scores"].flatten(0, 1), y.flatten()) + 0.01 * out.get("aux_loss", 0)
        forward = time.perf_counter_ns()
        loss.backward()
        backward = time.perf_counter_ns()
        opt.step()
        end = time.perf_counter_ns()
        timings.append((forward-start, backward-forward, end-backward, end-start))
    return timings[20:]


if __name__ == "__main__":
    torch.set_num_threads(2)
    batches, _, _ = build_batches(build_split("train", 600, seed=42), steps=170, seed=44)
    graphs = dict(variants())
    samples = {key: [] for key in graphs}
    for order in (list(graphs), list(reversed(graphs))):
        for key in order:
            samples[key].extend(measure(graphs[key], batches))
    print("Median ms per batch of 8 x 31 tokens: forward + loss, backward, AdamW, total")
    for key, rows in samples.items():
        print(key, *(round(statistics.median(col)/1e6, 3) for col in zip(*rows)))
