#!/usr/bin/env python3
"""Evaluation of Trained 10M Learned Reliability Head (LRH) on Qwen2.5-Coder-0.5B-Instruct.

Evaluates the 805K-parameter probe on the held-out MBPP test suite (30 tasks: MBPP/72 to MBPP/101):
1. Token-Level Calibration & Discrimination:
   - Evaluates teacher-forced hidden states on ground-truth code.
   - Computes Balanced Accuracy, Wilcoxon-Mann-Whitney ROC-AUC, and TPR/TNR under Ambiguity Exclusion (k=5).
   - Measures score separation between correct and incorrect model predictions.
2. Sequence-Level Test Pass Prediction & Selective Generation:
   - Generates autoregressive completions on all 30 tasks with LRH scalar tracking.
   - Executes sandboxed unit tests.
   - Evaluates correlation between sequence reliability and test passage (Selective Classification AUROC).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from telos.eval.runner import ExecutionResult, clean_functional_completion, execute_code_sandboxed
from telos.eval.syntax import check_ast_validity


def compute_vectorized_roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Computes Wilcoxon-Mann-Whitney ROC-AUC efficiently using PyTorch rank-sum."""
    with torch.no_grad():
        s = scores.reshape(-1).float()
        y = labels.reshape(-1).float()

        n_pos = torch.sum(y == 1.0).item()
        n_neg = torch.sum(y == 0.0).item()

        if n_pos == 0 or n_neg == 0:
            return 0.50

        ranks = torch.argsort(torch.argsort(s)) + 1
        r1 = torch.sum(ranks[y == 1.0]).float().item()

        u1 = r1 - (n_pos * (n_pos + 1.0)) / 2.0
        auc = u1 / (n_pos * n_neg)
        return float(max(0.0, min(1.0, auc)))


class LearnedReliabilityHead(nn.Module):
    """Scalar Learned Reliability Head (LRH) for token correctness prediction."""

    def __init__(self, d_model: int = 896):
        super().__init__()
        self.d_model = d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Cast input hidden states to float32 to match weights and avoid MPS NDArray datatype mismatch
        return self.net(h.float()).squeeze(-1)


def load_holdout_tasks(benchmark_path: Path, count: int = 30) -> List[Dict[str, Any]]:
    """Select the first untouched MBPP tasks starting at MBPP/72."""
    with open(benchmark_path) as f:
        suite = json.load(f)
    holdout = [t for t in suite if int(t["id"].split("/")[1]) >= 72][:count]
    assert len(holdout) == count, f"Expected {count} holdout tasks, found {len(holdout)}"
    return holdout


def main():
    parser = argparse.ArgumentParser(description="Evaluate 10M LRH on Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--weights-path", type=str, default="models/lrh_qwen25_10m/lrh_qwen25_10m.safetensors")
    parser.add_argument("--benchmark-path", type=str, default="evals/benchmarks/mbpp_suite.json")
    parser.add_argument("--count", type=int, default=30, help="Number of holdout tasks (default: 30)")
    parser.add_argument("--output-dir", type=str, default="research/qwen25_coder_lrh_10m_eval_2026-10-19")
    parser.add_argument("--k-amb", type=int, default=5, help="Top-k ambiguity exclusion (default: 5)")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_file = PROJECT_ROOT / args.weights_path
    assert weights_file.exists(), f"Weights file not found: {weights_file}"

    bench_file = PROJECT_ROOT / args.benchmark_path
    assert bench_file.exists(), f"Benchmark file not found: {bench_file}"

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("=" * 80)
    print("EVALUATION OF LEARNED RELIABILITY HEAD (10M TOKENS) ON QWEN2.5-CODER")
    print("=" * 80)
    print(f"Device:       {device}")
    print(f"Weights:      {weights_file}")
    print(f"Tasks:        {args.count} held-out tasks from {bench_file.name}")

    # 1. Load Tokenizer & Backbone
    model_id = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    print(f"\nLoading tokenizer & causal backbone: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    backbone = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    # 2. Load LRH Head
    d_model = backbone.config.hidden_size
    lrh_head = LearnedReliabilityHead(d_model=d_model).to(device)
    state_dict = load_file(str(weights_file))
    lrh_head.load_state_dict(state_dict)
    lrh_head.eval()
    for p in lrh_head.parameters():
        p.requires_grad = False
    print(f"Loaded LRH head with {sum(p.numel() for p in lrh_head.parameters()):,} parameters.")

    # 3. Load Holdout Tasks
    tasks = load_holdout_tasks(bench_file, count=args.count)
    print(f"Loaded {len(tasks)} holdout tasks ({tasks[0]['id']} through {tasks[-1]['id']}).")

    # =========================================================================
    # PART 1: Token-Level Calibration & Discrimination Evaluation
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART 1: TOKEN-LEVEL DISCRIMINATION & CALIBRATION (TEACHER-FORCED)")
    print("=" * 80)

    all_scores: List[float] = []
    all_labels: List[float] = []
    all_is_ambiguous: List[bool] = []
    task_token_records: List[Dict[str, Any]] = []

    t0_token_eval = time.perf_counter()

    for task in tasks:
        task_id = task["id"]
        # Construct full prompt + canonical solution
        prompt_text = f"# Task: {task['prompt']}\n"
        code_text = task.get("code") or task.get("canonical_solution", "")
        full_text = prompt_text + code_text

        input_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(input_ids) < 5:
            continue

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = backbone(input_tensor, output_hidden_states=True)
            h = outputs.hidden_states[-1][0, :-1, :]  # [L-1, d_model]
            logits = outputs.logits[0, :-1, :]       # [L-1, vocab]
            targets = input_tensor[0, 1:]             # [L-1]

            pred_tokens = logits.argmax(dim=-1)
            is_exact_match = (pred_tokens == targets)
            labels = is_exact_match.float()

            topk_preds = torch.topk(logits, k=args.k_amb, dim=-1).indices
            is_target_in_topk = (topk_preds == targets.unsqueeze(-1)).any(dim=-1)
            is_ambiguous = is_target_in_topk & (~is_exact_match)

            r_scores = lrh_head(h)  # [L-1] scalar logits

            # Transfer to CPU
            scores_cpu = r_scores.cpu().numpy()
            labels_cpu = labels.cpu().numpy()
            amb_cpu = is_ambiguous.cpu().numpy()

            all_scores.extend(scores_cpu.tolist())
            all_labels.extend(labels_cpu.tolist())
            all_is_ambiguous.extend(amb_cpu.tolist())

            task_token_records.append({
                "task_id": task_id,
                "total_tokens": len(targets),
                "exact_match_tokens": int(labels.sum().item()),
                "ambiguous_tokens": int(is_ambiguous.sum().item()),
                "mean_r_score": float(r_scores.mean().item()),
            })

    dt_token_eval = time.perf_counter() - t0_token_eval

    # Filter by ambiguity exclusion
    scores_arr = np.array(all_scores, dtype=np.float32)
    labels_arr = np.array(all_labels, dtype=np.float32)
    amb_arr = np.array(all_is_ambiguous, dtype=bool)

    valid_mask = ~amb_arr
    valid_scores = scores_arr[valid_mask]
    valid_labels = labels_arr[valid_mask]

    # Compute Token-Level Metrics
    pos_mask = (valid_labels == 1.0)
    neg_mask = (valid_labels == 0.0)

    pos_scores = valid_scores[pos_mask]
    neg_scores = valid_scores[neg_mask]

    mean_pos_score = float(np.mean(pos_scores)) if len(pos_scores) > 0 else 0.0
    mean_neg_score = float(np.mean(neg_scores)) if len(neg_scores) > 0 else 0.0

    # Binary accuracy at threshold 0.0 (sigmoid >= 0.5)
    pred_pos = (valid_scores >= 0.0)
    tpr = float(np.mean(pred_pos[pos_mask])) if len(pos_scores) > 0 else 0.0
    tnr = float(np.mean(~pred_pos[neg_mask])) if len(neg_scores) > 0 else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    raw_acc = float(np.mean(pred_pos == valid_labels))

    # ROC-AUC
    token_auc = compute_vectorized_roc_auc(torch.from_numpy(valid_scores), torch.from_numpy(valid_labels))

    print(f"Total Evaluated Tokens:          {len(scores_arr):,}")
    print(f"Ambiguity Masked (k=5):          {np.sum(amb_arr):,} ({np.mean(amb_arr)*100:.1f}%)")
    print(f"Valid Evaluation Tokens:         {len(valid_scores):,}")
    print(f"  - Model Correct (Exact Match): {len(pos_scores):,} ({len(pos_scores)/len(valid_scores)*100:.1f}%)")
    print(f"  - Model Incorrect (Mistakes):  {len(neg_scores):,} ({len(neg_scores)/len(valid_scores)*100:.1f}%)")
    print("-" * 80)
    print(f"Mean Score on Correct Tokens:    {mean_pos_score:+.4f} (high reliability)")
    print(f"Mean Score on Incorrect Tokens:  {mean_neg_score:+.4f} (low reliability / error penalty)")
    print(f"Score Separation (Delta):        {mean_pos_score - mean_neg_score:+.4f}")
    print("-" * 80)
    print(f"Token Accuracy (Threshold 0.0):  {raw_acc * 100:.2f}%")
    print(f"True Positive Rate (TPR):        {tpr * 100:.2f}%")
    print(f"True Negative Rate (TNR/Recall): {tnr * 100:.2f}% (Error Detection Rate)")
    print(f"Balanced Accuracy:               {bal_acc * 100:.2f}%")
    print(f"Wilcoxon-Mann-Whitney ROC-AUC:   {token_auc:.4f}")
    print(f"γ-Gate Readiness Status:         {'READY (Passes >= 0.55)' if token_auc >= 0.55 else 'NOT READY'}")

    # =========================================================================
    # PART 2: Generative Test Pass Prediction on 30 Holdout Tasks
    # =========================================================================
    print("\n" + "=" * 80)
    print("PART 2: GENERATIVE EVALUATION & SELECTIVE PASS PREDICTION")
    print("=" * 80)

    gen_records: List[Dict[str, Any]] = []
    passed_scores: List[float] = []
    failed_scores: List[float] = []

    t0_gen = time.perf_counter()

    for idx, task in enumerate(tasks, start=1):
        task_id = task["id"]
        prompt = f"# Write a Python function for the following problem:\n# {task['prompt']}\n"
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)

        curr_ids = list(input_ids)
        token_r_scores: List[float] = []

        # Autoregressive generation up to 160 tokens
        max_new = 160
        eos_ids = {tokenizer.encode("<|im_end|>", add_special_tokens=False)[0], tokenizer.encode("<|endoftext|>", add_special_tokens=False)[0]}

        for _ in range(max_new):
            inp = torch.tensor([curr_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                outputs = backbone(inp, output_hidden_states=True)
                last_h = outputs.hidden_states[-1][0, -1:, :]
                last_logits = outputs.logits[0, -1, :]

                # Next token
                next_id = int(last_logits.argmax().item())

                # LRH score for this position
                r_val = float(lrh_head(last_h).item())

            curr_ids.append(next_id)
            token_r_scores.append(r_val)

            if next_id in eos_ids:
                break

            gen_str = tokenizer.decode(curr_ids[len(input_ids):])
            if any(stop_s in gen_str for stop_s in ["\nclass ", "\ndef ", "\nif __name__"]):
                break

        raw_output = tokenizer.decode(curr_ids[len(input_ids):])
        clean_code = clean_functional_completion(prompt, raw_output)
        ast_valid = check_ast_validity(clean_code)

        # Execute Sandboxed Tests
        test_code = "\n".join(task.get("tests") or task.get("test_list", []))
        exec_res, exec_log = execute_code_sandboxed(clean_code, test_code, timeout_seconds=5.0)
        is_passed = (exec_res == ExecutionResult.PASSED)

        # Average LRH reliability of generated sequence
        mean_seq_r = float(np.mean(token_r_scores)) if token_r_scores else 0.0
        min_seq_r = float(np.min(token_r_scores)) if token_r_scores else 0.0

        if is_passed:
            passed_scores.append(mean_seq_r)
        else:
            failed_scores.append(mean_seq_r)

        gen_records.append({
            "task_id": task_id,
            "passed": is_passed,
            "status": exec_res.value,
            "error": exec_log,
            "ast_valid": ast_valid,
            "mean_lrh_score": mean_seq_r,
            "min_lrh_score": min_seq_r,
            "generated_tokens": len(token_r_scores),
            "generated_code": clean_code,
        })

        status_str = "PASS" if is_passed else "FAIL"
        print(f"[{idx:>2d}/{len(tasks)}] {task_id:<10s} | {status_str} | AST: {ast_valid} | Mean LRH: {mean_seq_r:+.3f} | Min LRH: {min_seq_r:+.3f}")

    dt_gen = time.perf_counter() - t0_gen

    total_tasks = len(gen_records)
    total_passed = sum(1 for r in gen_records if r["passed"])
    pass_at_1 = (total_passed / total_tasks) * 100.0

    # Calculate selective classification AUC (can LRH score discriminate passing vs failing code?)
    seq_scores = [r["mean_lrh_score"] for r in gen_records]
    seq_labels = [1.0 if r["passed"] else 0.0 for r in gen_records]
    seq_auc = compute_vectorized_roc_auc(torch.tensor(seq_scores), torch.tensor(seq_labels))

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY & FINDINGS")
    print("=" * 80)
    print(f"Autoregressive Pass@1:           {total_passed}/{total_tasks} ({pass_at_1:.1f}%)")
    print(f"Mean LRH Score on PASS Tasks:    {np.mean(passed_scores):+.4f}" if passed_scores else "N/A")
    print(f"Mean LRH Score on FAIL Tasks:    {np.mean(failed_scores):+.4f}" if failed_scores else "N/A")
    print(f"Sequence Pass-Prediction ROC-AUC: {seq_auc:.4f}")
    print(f"Token Error Discrimination AUC:  {token_auc:.4f}")

    # Save Records
    summary_data = {
        "model_id": model_id,
        "weights_path": str(weights_file),
        "holdout_tasks_count": len(tasks),
        "token_eval": {
            "total_tokens": len(scores_arr),
            "ambiguous_tokens": int(np.sum(amb_arr)),
            "valid_tokens": len(valid_scores),
            "roc_auc": token_auc,
            "balanced_accuracy": bal_acc,
            "tpr_correct": tpr,
            "tnr_error_detection": tnr,
            "mean_pos_score": mean_pos_score,
            "mean_neg_score": mean_neg_score,
            "separation": mean_pos_score - mean_neg_score,
        },
        "generative_eval": {
            "total_tasks": total_tasks,
            "passed_tasks": total_passed,
            "pass_at_1": pass_at_1,
            "mean_score_passed": float(np.mean(passed_scores)) if passed_scores else None,
            "mean_score_failed": float(np.mean(failed_scores)) if failed_scores else None,
            "sequence_pass_auc": seq_auc,
        },
        "records": gen_records,
    }

    summary_file = out_dir / "lrh_10m_evaluation_report.json"
    with open(summary_file, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nSaved evaluation artifacts to {summary_file}")


if __name__ == "__main__":
    main()
