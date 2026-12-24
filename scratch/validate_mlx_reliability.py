"""Fresh-process ABBA validation for MLX reliability_metrics optimization.

Fixes the two measurement gaps from exp_v18x_candidates.py:
1. Runs each trial in a fresh subprocess so mx.get_peak_memory() reflects ONLY
   reliability_metrics and the model (no carryover allocations).
2. Evaluates causal_ce before running the infill forward pass so both [B, T, V]
   logit matrices are never simultaneously resident, and uses next_token_only=True
   plus Metal cross_entropy (no FP32 logits upcast).

Usage:
    .venv/bin/python scratch/validate_mlx_reliability.py --output scratch/validate_mlx_reliability.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _optimized_reliability_metrics(model, tokens):
    import mlx.core as mx
    import numpy as np
    from telos.training.mlx_losses import cross_entropy

    logits, scores = model(tokens, mask_override=True, return_reliability=True, next_token_only=True)
    targets = tokens[:, 1:]
    labels = mx.argmax(logits, axis=-1) == targets
    scores = scores[:, :-1]
    causal_ce = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")
    # Materialize causal outputs before building the infill graph so causal logits are released.
    mx.eval(labels, scores, causal_ce)
    del logits

    positions = mx.broadcast_to((mx.arange(tokens.shape[1]) % 7 == 1)[None, :], tokens.shape)
    masked = mx.where(positions, mx.ones_like(tokens), tokens)
    infill = model(masked, mask_override=False)
    per_token = cross_entropy(infill.reshape(-1, infill.shape[-1]), tokens.reshape(-1), reduction="none").reshape(tokens.shape)
    infill_ce = mx.sum(per_token * positions) / mx.maximum(mx.sum(positions), 1)
    mx.eval(infill_ce)
    del infill

    labels_np = np.array(labels).reshape(-1)
    scores_np = np.array(scores.astype(mx.float32)).reshape(-1)
    accuracy = float(np.mean((scores_np >= 0) == labels_np))
    positives = scores_np[labels_np]
    negatives = scores_np[~labels_np]
    if not len(positives) or not len(negatives):
        auc = 0.5
    else:
        values, inverse = np.unique(scores_np, return_inverse=True)
        negative_counts = np.bincount(inverse[~labels_np], minlength=len(values))
        below = np.cumsum(negative_counts) - negative_counts
        positive_bins = inverse[labels_np]
        auc = float(np.sum(below[positive_bins] + 0.5 * negative_counts[positive_bins])
                    / (len(positives) * len(negatives)))
    return accuracy, auc, float(causal_ce.item()), float(infill_ce.item())


def _run_worker(mode: str, batch: int, seq: int, warmup: int, iters: int, seed: int) -> dict:
    import mlx.core as mx
    from telos.models.mlx_transformer import MLXTelosTransformer
    from telos.training.mlx_reliability import reliability_metrics as baseline_fn

    mx.random.seed(seed)
    model = MLXTelosTransformer(
        vocab_size=8192, d_model=512, n_layers=14, n_heads=8,
        is_causal=True, use_reliability_head=True,
    )
    tokens = mx.random.randint(4, 8192, (batch, seq)).astype(mx.int32)
    mx.eval(model.parameters(), tokens)
    mx.synchronize()

    fn = _optimized_reliability_metrics if mode == "opt" else baseline_fn
    for _ in range(warmup):
        out = fn(model, tokens)
    mx.synchronize()
    mx.reset_peak_memory()

    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(model, tokens)
    mx.synchronize()
    elapsed_ms = (time.perf_counter() - t0) / iters * 1000.0
    peak_bytes = mx.get_peak_memory()
    return {
        "mode": mode,
        "ms_per_call": round(elapsed_ms, 3),
        "peak_mb": round(peak_bytes / 1e6, 2),
        "metrics": [float(v) for v in out],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["base", "opt"], default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("scratch/validate_mlx_reliability.json"))
    args = parser.parse_args()

    if args.worker is not None:
        res = _run_worker(args.worker, args.batch, args.seq, args.warmup, args.iters, args.seed)
        print("RESULT=" + json.dumps(res), flush=True)
        return

    trials = []
    for mode in ("base", "opt", "opt", "base"):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", mode,
             "--batch", str(args.batch), "--seq", str(args.seq),
             "--warmup", str(args.warmup), "--iters", str(args.iters), "--seed", str(args.seed)],
            capture_output=True, text=True, check=True,
        )
        line = [l for l in proc.stdout.splitlines() if l.startswith("RESULT=")][-1]
        trials.append(json.loads(line.removeprefix("RESULT=")))

    base_ms = 0.5 * (trials[0]["ms_per_call"] + trials[3]["ms_per_call"])
    opt_ms = 0.5 * (trials[1]["ms_per_call"] + trials[2]["ms_per_call"])
    base_mb = max(trials[0]["peak_mb"], trials[3]["peak_mb"])
    opt_mb = max(trials[1]["peak_mb"], trials[2]["peak_mb"])
    diffs = [abs(a - b) for a, b in zip(trials[0]["metrics"], trials[1]["metrics"])]
    max_diff = max(diffs)

    passed_parity = max_diff <= 1e-5
    report = {
        "trials": trials,
        "base_ms": round(base_ms, 3),
        "opt_ms": round(opt_ms, 3),
        "speedup_pct": round(100.0 * (base_ms - opt_ms) / base_ms, 2),
        "base_peak_mb": round(base_mb, 2),
        "opt_peak_mb": round(opt_mb, 2),
        "peak_mb_change_pct": round(100.0 * (opt_mb - base_mb) / base_mb, 2),
        "metric_diffs": diffs,
        "max_diff": max_diff,
        "parity_passed": passed_parity,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed_parity:
        raise SystemExit(f"Parity check failed: max_diff={max_diff}")


if __name__ == "__main__":
    main()
