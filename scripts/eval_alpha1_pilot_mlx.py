#!/usr/bin/env python3
"""Evaluate a trained Telos Alpha 1 checkpoint on Apple Silicon MLX (packed 2-bit Metal).

Auto-downloads the latest checkpoint from Hugging Face Hub (via `relay_state.json`)
or loads a local `.pt` checkpoint, losslessly packs BitLinear ternary weights into
Apple Silicon Metal 2-bit (`BitMoETransformerMLX`), and measures:
  1. Packed 2-bit Metal footprint and checkpoint metadata (step, last loss)
  2. Live completions on Python, Rust, Math, and Technical English prompts
  3. Exact live MTP K=3 speculative decoding acceptance rate (per-head match rate,
     real tokens/cycle, and 100% greedy equivalence check vs. T=1 decode)
  4. Compiled M5 Pro T=1 decode throughput and effective MTP K=3 throughput

Usage:
  .venv/bin/python -u scripts/eval_alpha1_pilot_mlx.py
  .venv/bin/python -u scripts/eval_alpha1_pilot_mlx.py --lm-head-bits 4 --max-new-tokens 128
  .venv/bin/python -u scripts/eval_alpha1_pilot_mlx.py --checkpoint /path/to/checkpoint_final.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.utils
import numpy as np
import yaml

from telos.models.bitmoe_mlx import BitMoETransformerMLX

DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("Python", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"),
    ("Rust", "fn fibonacci(n: u64) -> u64 {\n    match n {\n"),
    ("Math", "Problem: Find the sum of the first 20 positive integers.\nSolution:\n"),
    ("English", "The main advantage of sparse Mixture-of-Experts architectures is that"),
]


def _total_param_bytes(model: BitMoETransformerMLX) -> int:
    total = 0
    for _, arr in mlx.utils.tree_flatten(model.parameters()):
        if isinstance(arr, mx.array):
            total += arr.nbytes
    return total


def _resolve_checkpoint(args: argparse.Namespace) -> tuple[Path, dict[str, Any] | None]:
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return ckpt_path, None

    from huggingface_hub import hf_hub_download

    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    baton_remote = f"{args.run_id}/relay_state.json"
    print(f"  [HF Hub] Fetching {args.hf_repo}/{baton_remote}...", flush=True)
    baton_path = Path(
        hf_hub_download(
            repo_id=args.hf_repo,
            filename=baton_remote,
            repo_type="model",
            local_dir=str(cache_dir),
            force_download=args.force_download,
            token=token,
        )
    )
    relay_state = json.loads(baton_path.read_text(encoding="utf-8"))
    latest_remote = relay_state.get("latest_checkpoint")
    if not latest_remote:
        raise RuntimeError(f"No latest_checkpoint recorded in {baton_remote}")

    print(
        f"  [HF Hub] Downloading {args.hf_repo}/{latest_remote} "
        f"(step={relay_state.get('global_step')}, status={relay_state.get('status')})...",
        flush=True,
    )
    ckpt_path = Path(
        hf_hub_download(
            repo_id=args.hf_repo,
            filename=latest_remote,
            repo_type="model",
            local_dir=str(cache_dir),
            force_download=args.force_download,
            token=token,
        )
    )
    return ckpt_path, relay_state


def _sample_next_token(
    logits_1d: mx.array,
    temp: float,
    top_p: float,
    rng: np.random.Generator,
    recent_tokens: list[int] | None = None,
    rep_penalty: float = 1.0,
) -> int:
    logits_np = np.asarray(logits_1d.astype(mx.float32)).copy()
    if rep_penalty > 1.0 and recent_tokens:
        for tid in set(recent_tokens[-64:]):
            if 0 <= tid < logits_np.shape[0]:
                logits_np[tid] = logits_np[tid] / rep_penalty if logits_np[tid] > 0 else logits_np[tid] * rep_penalty
    if temp <= 0.0:
        return int(np.argmax(logits_np))
    logits_np = logits_np / max(temp, 1e-5)
    logits_np = logits_np - np.max(logits_np)
    probs = np.exp(logits_np)
    probs = probs / np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sorted_probs = probs[order]
        cdf = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cdf, top_p)) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep = p_keep / np.sum(p_keep)
        return int(rng.choice(keep, p=p_keep))
    return int(rng.choice(len(probs), p=probs))


def generate_greedy_t1(
    model: BitMoETransformerMLX,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None = None,
) -> tuple[list[int], float]:
    """Exact T=1 greedy generation baseline."""
    caches = model.init_caches(batch=1, dtype=mx.float16)
    prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, _, caches = model.forward_with_cache(prompt_arr, caches)
    next_tok = mx.argmax(logits[:, -1:, :], axis=-1)
    mx.eval(next_tok, caches)

    out_ids = [int(next_tok.item())]
    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and out_ids[-1] == eos_id:
            break
        next_tok, caches = model.decode_step_t1(next_tok, caches)
        mx.eval(next_tok, caches)
        out_ids.append(int(next_tok.item()))
    elapsed = time.perf_counter() - t0
    return out_ids, elapsed


def generate_greedy_mtp_exact(
    model: BitMoETransformerMLX,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None = None,
) -> dict[str, Any]:
    """Exact lossless MTP K-head speculative decoding with GDN/SWA state rollback.

    Verifies drafted tokens `[d_1, ..., d_K]` in parallel with the backbone (`T=1+K`).
    When `n_accept < K`, rolls back `caches` to `caches_before` and advances cleanly
    by only the `n_accept + 1` accepted tokens, guaranteeing 100% greedy equivalence
    to `T=1` decoding while measuring exact real-world acceptance rates.
    """
    k = len(model.mtp_heads)
    caches = model.init_caches(batch=1, dtype=mx.float16)
    prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, hidden, caches = model.forward_with_cache(prompt_arr, caches)
    next_tok = mx.argmax(logits[:, -1:, :], axis=-1)
    last_hidden = hidden[:, -1:, :]
    mx.eval(next_tok, last_hidden, caches)

    out_ids = [int(next_tok.item())]
    head_hits = [0] * k
    head_trials = [0] * k
    cycles = 0
    accepted_per_cycle: list[int] = []

    t0 = time.perf_counter()
    while len(out_ids) < max_new_tokens:
        if eos_id is not None and out_ids[-1] == eos_id:
            break

        drafts = model.draft_mtp(last_hidden, next_tok)  # (1, K)
        verify_in = mx.concatenate((next_tok, drafts), axis=-1)  # (1, 1 + K)
        caches_before = caches

        logits_v, hidden_v, caches_full = model.forward_with_cache(verify_in, caches_before)
        preds = mx.argmax(logits_v, axis=-1)  # (1, 1 + K)
        mx.eval(preds, drafts, hidden_v, caches_full)

        draft_list = [int(x) for x in np.asarray(drafts[0])]
        pred_list = [int(x) for x in np.asarray(preds[0])]

        # Count consecutive prefix matches between drafted tokens and backbone predictions
        n_accept = 0
        for j in range(k):
            head_trials[j] += 1
            if draft_list[j] == pred_list[j]:
                head_hits[j] += 1
                n_accept += 1
            else:
                break

        # Emit n_accept matched draft tokens + 1 backbone bonus/corrected token
        emitted = draft_list[:n_accept] + [pred_list[n_accept]]
        remaining = max_new_tokens - len(out_ids)
        emitted_clipped = emitted[:remaining]
        out_ids.extend(emitted_clipped)

        cycles += 1
        accepted_per_cycle.append(len(emitted))

        if len(out_ids) >= max_new_tokens or (eos_id is not None and eos_id in emitted_clipped):
            break

        if n_accept == k:
            # All K drafts matched: caches_full already advanced by all (1 + K) tokens
            caches = caches_full
            last_hidden = hidden_v[:, k : k + 1, :]
            next_tok = mx.array([[pred_list[k]]], dtype=mx.int32)
        else:
            # Roll back to caches_before and advance only the (1 + n_accept) valid tokens
            valid_in = verify_in[:, : n_accept + 1]
            _, hidden_ok, caches = model.forward_with_cache(valid_in, caches_before)
            last_hidden = hidden_ok[:, -1:, :]
            next_tok = mx.array([[pred_list[n_accept]]], dtype=mx.int32)
            mx.eval(last_hidden, caches)

    elapsed = time.perf_counter() - t0
    return {
        "tokens": out_ids,
        "elapsed": elapsed,
        "cycles": cycles,
        "avg_tok_per_cycle": float(np.mean(accepted_per_cycle)) if accepted_per_cycle else 1.0,
        "head_acc": [h / max(1, t) for h, t in zip(head_hits, head_trials)],
        "head_hits": head_hits,
        "head_trials": head_trials,
    }


def generate_sampled(
    model: BitMoETransformerMLX,
    prompt_ids: list[int],
    max_new_tokens: int,
    temp: float,
    top_p: float,
    rep_penalty: float = 1.15,
    seed: int = 42,
    eos_id: int | None = None,
) -> list[int]:
    rng = np.random.default_rng(seed)
    caches = model.init_caches(batch=1, dtype=mx.float16)
    prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
    logits, _, caches = model.forward_with_cache(prompt_arr, caches)
    mx.eval(logits, caches)
    history = list(prompt_ids)
    tok_id = _sample_next_token(logits[0, -1], temp, top_p, rng, history, rep_penalty)
    out_ids = [tok_id]
    history.append(tok_id)

    for _ in range(max_new_tokens - 1):
        if eos_id is not None and tok_id == eos_id:
            break
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        logits, _, caches = model.forward_with_cache(tok_arr, caches)
        mx.eval(logits, caches)
        tok_id = _sample_next_token(logits[0, -1], temp, top_p, rng, history, rep_penalty)
        out_ids.append(tok_id)
        history.append(tok_id)
    return out_ids


def eval_heldout_shard(
    model: BitMoETransformerMLX,
    shard_path: Path,
    n_seqs: int = 8,
    seq_len: int = 256,
) -> dict[str, Any]:
    """Measure unbiased held-out CE, PPL, and teacher-forced MTP K=3 accuracy on shard tail."""
    raw = np.memmap(shard_path, dtype=np.uint16, mode="r")
    total_seqs = len(raw) // seq_len
    start = max(0, total_seqs - n_seqs)
    tail = np.array(raw[start * seq_len : (start + n_seqs) * seq_len], dtype=np.int32).reshape(-1, seq_len)

    k = len(model.mtp_heads)
    ce_sum = 0.0
    tok_count = 0
    main_hits = 0
    mtp_hits = [0] * k
    mtp_counts = [0] * k

    for seq in tail:
        caches = model.init_caches(batch=1, dtype=mx.float16)
        inp = mx.array(seq[:-1][None, :], dtype=mx.int32)
        tgt = seq[1:]
        logits, hidden, _ = model.forward_with_cache(inp, caches)
        logits_f32 = logits[0].astype(mx.float32)
        log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        tgt_mx = mx.array(tgt, dtype=mx.int32)
        nll = -mx.take_along_axis(log_probs, tgt_mx[:, None], axis=-1).squeeze(-1)
        preds = mx.argmax(logits_f32, axis=-1)
        mx.eval(nll, preds, hidden)

        ce_sum += float(mx.sum(nll).item())
        tok_count += len(tgt)
        main_hits += int(mx.sum(preds == tgt_mx).item())

        if k > 0:
            h_curr = hidden[:, :-k, :]
            for j, head in enumerate(model.mtp_heads):
                tok_in = mx.array(seq[j + 1 : len(seq) - k + j][None, :], dtype=mx.int32)
                tgt_j = mx.array(seq[j + 2 : len(seq) - k + j + 1], dtype=mx.int32)
                h_curr = head(h_curr, model.embed_weight[tok_in])
                l_j = model.project_logits(h_curr)[0]
                p_j = mx.argmax(l_j, axis=-1)
                mx.eval(p_j, h_curr)
                mtp_hits[j] += int(mx.sum(p_j == tgt_j).item())
                mtp_counts[j] += int(tgt_j.shape[0])

    val_ce = ce_sum / max(1, tok_count)
    mtp_acc = [h / max(1, c) for h, c in zip(mtp_hits, mtp_counts)]
    exp_tok = 1.0
    prod = 1.0
    for a in mtp_acc:
        prod *= a
        exp_tok += prod
    return {
        "val_ce": val_ce,
        "val_ppl": float(np.exp(min(val_ce, 20.0))),
        "main_top1": main_hits / max(1, tok_count),
        "mtp_acc": mtp_acc,
        "exp_tok_per_cycle": exp_tok,
    }


def bench_compiled_speeds(model: BitMoETransformerMLX, steps: int = 120, mtp_steps: int = 60) -> tuple[float, float]:
    caches = model.init_caches(batch=1, dtype=mx.float16)
    prompt = mx.array([[10 + (i % 100) for i in range(64)]], dtype=mx.int32)
    logits, hidden, caches = model.forward_with_cache(prompt, caches)
    next_tok = mx.argmax(logits[:, -1:, :], axis=-1)
    mx.eval(next_tok, hidden, caches)

    step_t1 = mx.compile(model.decode_step_t1)
    for _ in range(15):
        next_tok, caches = step_t1(next_tok, caches)
        mx.eval(next_tok, caches)

    t0 = time.perf_counter()
    prev_tok = next_tok
    for _ in range(steps):
        next_tok, caches = step_t1(prev_tok, caches)
        mx.async_eval(next_tok, caches)
        _ = prev_tok.item()
        prev_tok = next_tok
    mx.eval(next_tok, caches)
    tps_t1 = steps / (time.perf_counter() - t0)

    cycles_per_s = 0.0
    if model.mtp_heads:
        step_mtp = mx.compile(model.mtp_verify_and_draft_step)
        draft_in = mx.concatenate((next_tok, model.draft_mtp(hidden[:, -1:, :], next_tok)), axis=-1)
        mx.eval(draft_in)
        for _ in range(10):
            draft_in, caches = step_mtp(draft_in, caches)
            mx.eval(draft_in, caches)

        t1 = time.perf_counter()
        prev_win = draft_in
        for _ in range(mtp_steps):
            draft_in, caches = step_mtp(prev_win, caches)
            mx.async_eval(draft_in, caches)
            _ = prev_win[0, 0].item()
            prev_win = draft_in
        mx.eval(draft_in, caches)
        cycles_per_s = mtp_steps / (time.perf_counter() - t1)

    return tps_t1, cycles_per_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Telos Alpha 1 checkpoint on Apple Silicon MLX (2-bit Metal).")
    parser.add_argument("--hf-repo", default="Kazenowoko/telos-alpha1", help="Hugging Face model repo.")
    parser.add_argument("--run-id", default="alpha1-pilot-106m-t4x2", help="Run namespace inside HF repo.")
    parser.add_argument("--checkpoint", default=None, help="Optional local PyTorch .pt checkpoint path (skips HF download).")
    parser.add_argument("--config", default="configs/ar/bitmoe_pilot_150m_mlx.yaml", help="Fallback model YAML if checkpoint lacks config.")
    parser.add_argument("--tokenizer", default="configs/tokenizer_alpha1_32k.json", help="Path to Alpha 1 tokenizer JSON.")
    parser.add_argument("--cache-dir", default="/tmp/telos_eval_cache", help="Local cache directory for HF downloads.")
    parser.add_argument("--force-download", action="store_true", help="Re-download relay_state.json and checkpoint from HF.")
    parser.add_argument("--lm-head-bits", type=int, default=16, choices=[4, 8, 16], help="LM head precision (default: 16 for exact eval).")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Tokens to generate per prompt.")
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature for qualitative preview (0 = greedy only).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p.")
    parser.add_argument("--rep-penalty", type=float, default=1.15, help="Repetition penalty for sampled completions (1.0 = off).")
    parser.add_argument("--val-shard", default="/tmp/alpha1_pilot_shards/shard_0000.bin", help="Optional uint16 shard for held-out PPL & teacher-forced MTP eval.")
    parser.add_argument("--export-mlx", default=None, help="Optional directory to export packed 2-bit MLX safetensors + config.json.")
    parser.add_argument("--skip-speed-bench", action="store_true", help="Skip compiled T=1 / MTP throughput microbenchmark.")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    tok_path = Path(args.tokenizer).expanduser().resolve()
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|eos|>")

    print("=" * 78, flush=True)
    print("  Telos Alpha 1 — Trained Checkpoint Evaluation (Native MLX 2-bit Metal)", flush=True)
    print(f"  MLX: {mx.__version__} | Device: {mx.default_device()} | lm_head_bits={args.lm_head_bits}", flush=True)
    print("=" * 78, flush=True)

    ckpt_path, relay_state = _resolve_checkpoint(args)
    t0 = time.time()
    if ckpt_path.is_dir() and (ckpt_path / "model.safetensors").exists():
        model, meta = BitMoETransformerMLX.from_packed_mlx(ckpt_path, lm_head_bits=args.lm_head_bits)
        model_cfg = meta["model"]
        step_num = meta.get("metadata", {}).get("global_step")
    else:
        import torch

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict) and "model" in ckpt["config"]:
            model_cfg = ckpt["config"]["model"]
        else:
            with open(args.config, "r", encoding="utf-8") as f:
                model_cfg = yaml.safe_load(f)["model"]
        step_num = ckpt.get("global_step") if isinstance(ckpt, dict) else None
        model = BitMoETransformerMLX.from_pytorch_state_dict(model_cfg, sd, lm_head_bits=args.lm_head_bits)
        mx.eval(model.parameters())
        # Release 18 GB PyTorch checkpoint & optimizer state immediately after packing to Metal
        del sd, ckpt
        gc.collect()
    mx.eval(model.parameters())
    load_s = time.time() - t0
    mem_mb = _total_param_bytes(model) / (1024 ** 2)
    if args.export_mlx:
        export_dir = model.save_packed_mlx(args.export_mlx, metadata={"global_step": step_num, "source": ckpt_path.name})
        print(f"  [Export] Saved packed 2-bit MLX model ({mem_mb:.1f} MiB) to {export_dir}", flush=True)

    print(f"  Checkpoint:   {ckpt_path.name} (step={step_num}, loaded & packed in {load_s:.2f}s)", flush=True)
    if relay_state:
        print(
            f"  Relay State:  status={relay_state.get('status')} | "
            f"last_loss={relay_state.get('last_loss')} | updated={relay_state.get('updated_utc')}",
            flush=True,
        )
    print(
        f"  Architecture: L={model_cfg['n_layers']}, D={model_cfg['d_model']}, "
        f"E={model_cfg.get('moe_num_experts', 0)} top-{model_cfg.get('moe_top_k', 0)}, "
        f"MTP K={model_cfg.get('mtp_num_heads', 0)} | Packed Metal Footprint: {mem_mb:.1f} MiB",
        flush=True,
    )
    print("=" * 78, flush=True)

    all_hits = [0] * len(model.mtp_heads)
    all_trials = [0] * len(model.mtp_heads)
    all_cycles = 0
    all_emitted = 0
    exact_matches = 0

    for name, prompt_text in DEFAULT_PROMPTS:
        prompt_ids = tokenizer.encode(prompt_text).ids
        greedy_t1, _ = generate_greedy_t1(model, prompt_ids, args.max_new_tokens, eos_id=eos_id)

        if model.mtp_heads:
            mtp_res = generate_greedy_mtp_exact(model, prompt_ids, args.max_new_tokens, eos_id=eos_id)
            is_exact = (greedy_t1 == mtp_res["tokens"])
            exact_matches += int(is_exact)
            for j in range(len(model.mtp_heads)):
                all_hits[j] += mtp_res["head_hits"][j]
                all_trials[j] += mtp_res["head_trials"][j]
            all_cycles += mtp_res["cycles"]
            all_emitted += max(0, len(mtp_res["tokens"]) - 1)
            head_str = ", ".join(f"H{j+1}:{a*100:.1f}%" for j, a in enumerate(mtp_res["head_acc"]))
            mtp_summary = (
                f"MTP={mtp_res['avg_tok_per_cycle']:.2f} tok/cycle ({head_str}) | "
                f"T=1 exact match: {'PASS' if is_exact else 'DIFF'}"
            )
        else:
            mtp_summary = "No MTP heads"

        print(f"\n--- [{name}] ({mtp_summary}) ---", flush=True)
        print(f"[Prompt]\n{prompt_text}", flush=True)
        print(f"[Greedy Completion]\n{tokenizer.decode(greedy_t1)}", flush=True)

        if args.temp > 0.0:
            sampled_ids = generate_sampled(
                model, prompt_ids, args.max_new_tokens, temp=args.temp, top_p=args.top_p,
                rep_penalty=args.rep_penalty, eos_id=eos_id,
            )
            print(f"[Sampled T={args.temp}, p={args.top_p}, rep={args.rep_penalty}]\n{tokenizer.decode(sampled_ids)}", flush=True)

    print("\n" + "=" * 78, flush=True)
    if args.val_shard and Path(args.val_shard).exists():
        val_res = eval_heldout_shard(model, Path(args.val_shard))
        mtp_str = ", ".join(f"{a*100:.1f}%" for a in val_res["mtp_acc"])
        print(
            f"  [Held-Out Shard Tail]            CE: {val_res['val_ce']:.3f} | PPL: {val_res['val_ppl']:.1f} | "
            f"Main Top-1: {val_res['main_top1']*100:.1f}% | MTP: [{mtp_str}] | "
            f"Exp: {val_res['exp_tok_per_cycle']:.2f} tok/cycle",
            flush=True,
        )
    if model.mtp_heads and all_cycles > 0:
        overall_acc = [h / max(1, t) for h, t in zip(all_hits, all_trials)]
        overall_tok_per_cycle = all_emitted / all_cycles
        print(
            f"  [Real Trained MTP K={len(model.mtp_heads)} Summary]  "
            f"Mean accepted: {overall_tok_per_cycle:.2f} tok/cycle  |  "
            f"Per-head: [{', '.join(f'{a*100:.1f}%' for a in overall_acc)}]  |  "
            f"Exact T=1 match: {exact_matches}/{len(DEFAULT_PROMPTS)}",
            flush=True,
        )
    else:
        overall_tok_per_cycle = 1.0

    if not args.skip_speed_bench:
        tps_t1, cycles_per_s = bench_compiled_speeds(model)
        print(f"  [Compiled M5 Pro T=1 Decode]     {tps_t1:,.1f} tok/s ({1000.0/tps_t1:.2f} ms/tok)", flush=True)
        if cycles_per_s > 0:
            eff_tps = cycles_per_s * overall_tok_per_cycle
            print(
                f"  [Compiled M5 Pro MTP K=3 Cycle]  {1000.0/cycles_per_s:.2f} ms/cycle ({cycles_per_s:.1f} cycles/s) "
                f"-> {eff_tps:,.1f} effective tok/s @ {overall_tok_per_cycle:.2f} tok/cycle",
                flush=True,
            )

    peak_mb = mx.get_peak_memory() / (1024 ** 2)
    print(f"  Peak Metal Memory: {peak_mb:.1f} MiB", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
