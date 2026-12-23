"""Fail-closed forward+backward parity validation for PyTorch/CUDA/XLA structural candidates.

Checks BOTH forward outputs AND backward gradients (with arbitrary non-ones
upstream cotangents) across dtypes, and asserts strict pass/fail thresholds.

Usage:
    .venv/bin/python scratch/validate_pytorch_structural.py --output scratch/validate_pytorch_structural.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from telos.models.components import RMSNorm, RotaryEmbedding, apply_rope
from telos.diffusion.ar import ar_loss_fn_pytorch


def check_rmsnorm_fwd_bwd() -> dict:
    assert hasattr(F, "rms_norm"), "PyTorch >= 2.4 F.rms_norm required"
    results = {}
    for dtype_name, dtype, tol in [("fp32", torch.float32, 1e-5), ("bf16", torch.bfloat16, 2e-2)]:
        torch.manual_seed(42)
        x1 = torch.randn(4, 64, 512, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w1 = torch.nn.Parameter(torch.randn(512, dtype=dtype))
        w2 = torch.nn.Parameter(w1.detach().clone())
        cot = torch.randn(4, 64, 512, dtype=dtype)

        norm = RMSNorm(512, eps=1e-6)
        norm.weight = w1
        y1 = norm(x1)
        y1.backward(cot)

        y2 = F.rms_norm(x2, (512,), w2, 1e-6)
        y2.backward(cot)

        out_diff = float((y1.float() - y2.float()).abs().max().item())
        gx_diff = float((x1.grad.float() - x2.grad.float()).abs().max().item())
        gw_diff = float((w1.grad.float() - w2.grad.float()).abs().max().item())
        passed = max(out_diff, gx_diff, gw_diff) <= tol
        results[dtype_name] = {
            "out_max_diff": out_diff, "grad_x_max_diff": gx_diff,
            "grad_w_max_diff": gw_diff, "tol": tol, "passed": passed,
        }
    return results


def check_hoisted_rope_fwd_bwd() -> dict:
    torch.manual_seed(42)
    rope = RotaryEmbedding(64, max_seq_len=256)
    q1 = torch.randn(4, 8, 128, 64, dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn(4, 8, 128, 64, dtype=torch.bfloat16, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    cq = torch.randn_like(q1)
    ck = torch.randn_like(k1)

    cos, sin = rope(q1, 128)
    qo1, ko1 = apply_rope(q1, k1, cos, sin)
    (qo1 * cq + ko1 * ck).sum().backward()

    cos_h = cos.to(dtype=q2.dtype).unsqueeze(0).unsqueeze(0)
    sin_h = sin.to(dtype=q2.dtype).unsqueeze(0).unsqueeze(0)
    from telos.models.components import _rotate_half
    qo2 = (q2 * cos_h) + (_rotate_half(q2) * sin_h)
    ko2 = (k2 * cos_h) + (_rotate_half(k2) * sin_h)
    (qo2 * cq + ko2 * ck).sum().backward()

    exact = (
        torch.equal(qo1, qo2) and torch.equal(ko1, ko2)
        and torch.equal(q1.grad, q2.grad) and torch.equal(k1.grad, k2.grad)
    )
    return {"exact_bitwise_fwd_bwd": exact, "passed": exact}


def check_ar_ce_single_shot_fwd_bwd() -> dict:
    torch.manual_seed(42)
    # 32 * 255 = 8160 > 4096 chunk boundary
    logits1 = torch.randn(32, 255, 8192, dtype=torch.float32, requires_grad=True)
    logits2 = logits1.detach().clone().requires_grad_(True)
    seqs = torch.randint(4, 8192, (32, 256), dtype=torch.long)

    l1, _ = ar_loss_fn_pytorch(logits1, seqs)
    l1.backward()

    l2 = F.cross_entropy(logits2.reshape(-1, 8192), seqs[:, 1:].reshape(-1), reduction="mean")
    l2.backward()

    loss_diff = float((l1 - l2).abs().item())
    grad_diff = float((logits1.grad - logits2.grad).abs().max().item())
    passed = loss_diff <= 1e-6 and grad_diff <= 1e-6
    return {"loss_diff": loss_diff, "grad_max_diff": grad_diff, "passed": passed}


def check_gqa_expand_fwd_bwd() -> dict:
    torch.manual_seed(42)
    k1 = torch.randn(4, 2, 128, 64, requires_grad=True)
    k2 = k1.detach().clone().requires_grad_(True)
    cot = torch.randn(4, 8, 128, 64)

    y1 = k1.repeat_interleave(4, dim=1)
    y1.backward(cot)

    b, h, s, d = k2.shape
    y2 = k2[:, :, None, :, :].expand(b, h, 4, s, d).reshape(b, h * 4, s, d)
    y2.backward(cot)

    fwd_exact = bool(torch.equal(y1, y2))
    grad_diff = float((k1.grad - k2.grad).abs().max().item())
    passed = fwd_exact and grad_diff <= 1e-6
    return {"fwd_exact": fwd_exact, "grad_max_diff": grad_diff, "passed": passed}


def check_routing_topk_vs_argsort() -> dict:
    torch.manual_seed(42)
    scores = torch.randn(16, 256)
    scores[:, 0] = 1e9  # BOS invariant
    k = 36
    idx_sort = torch.argsort(scores, dim=-1)[:, :k]
    idx_topk = torch.topk(scores, k=k, dim=-1, largest=False).indices
    m1 = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, idx_sort, True)
    m2 = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, idx_topk, True)
    exact_mask = bool(torch.equal(m1, m2))
    return {"exact_mask_match_no_ties": exact_mask, "passed": exact_mask}


def check_prefetch_int32_staging() -> dict:
    rng = np.random.default_rng(42)
    results = {}
    for dtype_name, np_dtype in [("uint16", np.uint16), ("int32", np.int32)]:
        src = rng.integers(0, 8192, size=(16, 256), dtype=np_dtype)
        ref = torch.empty((16, 256), dtype=torch.long)
        np.copyto(ref.numpy(), src, casting="unsafe")
        staged = torch.empty((16, 256), dtype=torch.int32)
        np.copyto(staged.numpy(), src, casting="unsafe")
        out = staged.to(dtype=torch.long)
        exact = bool(torch.equal(ref, out))
        results[dtype_name] = {"exact_match": exact, "passed": exact}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scratch/validate_pytorch_structural.json"))
    args = parser.parse_args()

    report = {
        "rmsnorm_fwd_bwd": check_rmsnorm_fwd_bwd(),
        "hoisted_rope_fwd_bwd": check_hoisted_rope_fwd_bwd(),
        "ar_ce_single_shot_fwd_bwd": check_ar_ce_single_shot_fwd_bwd(),
        "gqa_expand_fwd_bwd": check_gqa_expand_fwd_bwd(),
        "routing_topk_vs_argsort": check_routing_topk_vs_argsort(),
        "prefetch_int32_staging": check_prefetch_int32_staging(),
    }

    def all_passed(obj):
        if isinstance(obj, dict):
            if "passed" in obj and not obj["passed"]:
                return False
            return all(all_passed(v) for v in obj.values())
        return True

    report["all_passed"] = all_passed(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit("One or more PyTorch forward/backward parity checks failed")


if __name__ == "__main__":
    main()
