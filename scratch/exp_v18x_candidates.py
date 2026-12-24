"""Controlled experimental benchmark suite for remaining MLX, CUDA & XLA candidates.

Run locally with the project venv so Metal GPU and PyTorch are available:
    .venv/bin/python scratch/exp_v18x_candidates.py --output scratch/exp_v18x_results.json

Tests every remaining optimization candidate in isolation (and end-to-end 50M AR
ABBA for the MLX Metal CE kernel) without mutating any production code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np


def run_mlx_experiments(run_e2e: bool = True) -> dict:
    from telos.training.core import metal_usable, clip_grad_norm_mlx
    if not metal_usable():
        return {"skipped": "Metal GPU unavailable in this session"}

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    from telos.training.mlx_losses import cross_entropy as baseline_ce
    from telos.models.mlx_components import _experimental_packed_swiglu as baseline_swiglu
    from telos.models.mlx_qkv_rope import experimental_qkv_rope as baseline_qkv_rope, make_rope_table
    from telos.models.mlx_transformer import MLXTelosTransformer
    from telos.training.mlx_reliability import reliability_metrics as baseline_reliability_metrics
    from telos.training.mlx_step import build_training_step
    from telos.diffusion.ar import ar_loss_fn_mlx

    # --- MLX-1: Online-softmax vec4 CE forward + row-cooperative vec4 CE backward ---
    _CE_FWD_OPT = mx.fast.metal_kernel(
        name="exp_ce_fwd_online_vec4",
        input_names=["logits", "targets"],
        output_names=["loss"],
        ensure_row_contiguous=True,
        source=r"""
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            threadgroup float shared_max[8];
            threadgroup float shared_sum[8];

            uint row_base = row * V;
            float m = -INFINITY;
            float s = 0.0f;

            uint vec_end = V & ~3u;
            for (uint col = tid * 4; col < vec_end; col += 256 * 4) {
                float v0 = float(logits[row_base + col]);
                float v1 = float(logits[row_base + col + 1]);
                float v2 = float(logits[row_base + col + 2]);
                float v3 = float(logits[row_base + col + 3]);
                float local_m = max(max(v0, v1), max(v2, v3));
                float new_m = max(m, local_m);
                s = s * exp(m - new_m)
                    + exp(v0 - new_m) + exp(v1 - new_m)
                    + exp(v2 - new_m) + exp(v3 - new_m);
                m = new_m;
            }
            for (uint col = vec_end + tid; col < V; col += 256) {
                float v = float(logits[row_base + col]);
                float new_m = max(m, v);
                s = s * exp(m - new_m) + exp(v - new_m);
                m = new_m;
            }

            float sm = simd_max(m);
            s = simd_sum(s * exp(m - sm));
            m = sm;

            if (lane == 0) {
                shared_max[simd] = m;
                shared_sum[simd] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd == 0) {
                float tm = (lane < 8) ? shared_max[lane] : -INFINITY;
                float ts = (lane < 8) ? shared_sum[lane] : 0.0f;
                float gm = simd_max(tm);
                float gs = simd_sum(ts * exp(tm - gm));
                if (lane == 0) {
                    loss[row] = log(gs) + (gm - float(logits[row_base + targets[row]]));
                }
            }
        """,
    )

    _CE_BWD_OPT = mx.fast.metal_kernel(
        name="exp_ce_bwd_row_vec4",
        input_names=["logits", "targets", "loss", "cotangent"],
        output_names=["gradient"],
        ensure_row_contiguous=True,
        source=r"""
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint row_base = row * V;
            uint tgt = uint(targets[row]);
            float tgt_logit = float(logits[row_base + tgt]);
            float row_loss = loss[row];
            float row_dy = cotangent[row];

            uint vec_end = V & ~3u;
            for (uint col = tid * 4; col < vec_end; col += 256 * 4) {
                uint base = row_base + col;
                float p0 = exp((float(logits[base])     - tgt_logit) - row_loss);
                float p1 = exp((float(logits[base + 1]) - tgt_logit) - row_loss);
                float p2 = exp((float(logits[base + 2]) - tgt_logit) - row_loss);
                float p3 = exp((float(logits[base + 3]) - tgt_logit) - row_loss);
                gradient[base]     = T((p0 - float(col == tgt))     * row_dy);
                gradient[base + 1] = T((p1 - float(col + 1 == tgt)) * row_dy);
                gradient[base + 2] = T((p2 - float(col + 2 == tgt)) * row_dy);
                gradient[base + 3] = T((p3 - float(col + 3 == tgt)) * row_dy);
            }
            for (uint col = vec_end + tid; col < V; col += 256) {
                uint idx = row_base + col;
                float p = exp((float(logits[idx]) - tgt_logit) - row_loss);
                gradient[idx] = T((p - float(col == tgt)) * row_dy);
            }
        """,
    )

    @mx.custom_function
    def opt_ce(logits, targets):
        return _CE_FWD_OPT(
            inputs=[logits, targets],
            template=[("V", logits.shape[-1])],
            grid=(targets.size * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[targets.shape],
            output_dtypes=[mx.float32],
        )[0]

    @opt_ce.vjp
    def opt_ce_vjp(primals, cotangent, output):
        logits, targets = primals
        grad = _CE_BWD_OPT(
            inputs=[logits, targets, output, cotangent],
            template=[("V", logits.shape[-1]), ("T", logits.dtype)],
            grid=(targets.size * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[logits.shape],
            output_dtypes=[logits.dtype],
        )[0]
        return grad, mx.zeros_like(targets)

    # --- MLX-2: 2D Grid Vectorized Packed SwiGLU ---
    _SWIGLU_FWD_2D = mx.fast.metal_kernel(
        name="exp_swiglu_fwd_2d",
        input_names=["packed"],
        output_names=["activated"],
        ensure_row_contiguous=True,
        source=r"""
            uint col = thread_position_in_grid.x * 4;
            uint row = thread_position_in_grid.y;
            if (row >= N || col >= F) return;
            uint in_base = row * (2 * F) + col;
            uint out_base = row * F + col;
            for (uint k = 0; k < 4 && (col + k) < F; ++k) {
                float gate = float(packed[in_base + k]);
                float up = float(packed[in_base + F + k]);
                T sigmoid = T(1.0f / (1.0f + exp(-gate)));
                T silu = T(gate * float(sigmoid));
                activated[out_base + k] = T(float(silu) * up);
            }
        """,
    )

    _SWIGLU_BWD_2D = mx.fast.metal_kernel(
        name="exp_swiglu_bwd_2d",
        input_names=["packed", "cotangent"],
        output_names=["gradient"],
        ensure_row_contiguous=True,
        source=r"""
            uint col = thread_position_in_grid.x * 4;
            uint row = thread_position_in_grid.y;
            if (row >= N || col >= F) return;
            uint in_base = row * (2 * F) + col;
            uint out_base = row * F + col;
            for (uint k = 0; k < 4 && (col + k) < F; ++k) {
                float gate = float(packed[in_base + k]);
                float up = float(packed[in_base + F + k]);
                T sigmoid = T(1.0f / (1.0f + exp(-gate)));
                T silu = T(gate * float(sigmoid));
                T dy = T(cotangent[out_base + k]);
                T grad_silu = T(float(dy) * up);
                T grad_up = T(float(dy) * float(silu));
                T grad_gate_direct = T(float(grad_silu) * float(sigmoid));
                T grad_sigmoid = T(float(grad_silu) * gate);
                T one_minus_sigmoid = T(1.0f - float(sigmoid));
                T sigmoid_grad = T(float(sigmoid) * float(one_minus_sigmoid));
                T grad_gate_sigmoid = T(float(grad_sigmoid) * float(sigmoid_grad));
                gradient[in_base + k] = T(float(grad_gate_direct) + float(grad_gate_sigmoid));
                gradient[in_base + F + k] = grad_up;
            }
        """,
    )

    @mx.custom_function
    def opt_swiglu(packed):
        rows, twice_hidden = packed.shape
        hidden = twice_hidden // 2
        gx = (hidden + 3) // 4
        return _SWIGLU_FWD_2D(
            inputs=[packed],
            template=[("N", rows), ("F", hidden), ("T", packed.dtype)],
            grid=(gx, rows, 1),
            threadgroup=(min(256, gx), 1, 1),
            output_shapes=[(rows, hidden)],
            output_dtypes=[packed.dtype],
        )[0]

    @opt_swiglu.vjp
    def opt_swiglu_vjp(primals, cotangent, output):
        packed = primals
        rows, twice_hidden = packed.shape
        hidden = twice_hidden // 2
        gx = (hidden + 3) // 4
        return _SWIGLU_BWD_2D(
            inputs=[packed, cotangent],
            template=[("N", rows), ("F", hidden), ("T", packed.dtype)],
            grid=(gx, rows, 1),
            threadgroup=(min(256, gx), 1, 1),
            output_shapes=[packed.shape],
            output_dtypes=[packed.dtype],
        )[0]

    # --- MLX-3: 3D Grid QKV + RoPE ---
    _QKV_FWD_3D = mx.fast.metal_kernel(
        name="exp_qkv_rope_fwd_3d",
        input_names=["qkv", "cos_sin"],
        output_names=["q_out", "k_out", "v_out"],
        ensure_row_contiguous=True,
        source=r"""
            uint p = thread_position_in_grid.x;
            uint t = thread_position_in_grid.y;
            uint bh = thread_position_in_grid.z;
            if (p >= 32u || t >= T || bh >= BH) return;

            uint b = bh / H;
            uint h = bh - b * H;
            uint q_chunk_stride = H * 64u;
            uint total_qkv = 3u * q_chunk_stride;
            uint qkv_row_base = (b * T + t) * total_qkv;
            uint head_offset = h * 64u + (p << 1);

            uint q_in_idx = qkv_row_base + head_offset;
            uint k_in_idx = q_in_idx + q_chunk_stride;
            uint v_in_idx = k_in_idx + q_chunk_stride;

            uint cs_idx = ((t << 5) + p) << 1;
            float c = cos_sin[cs_idx];
            float s = cos_sin[cs_idx + 1];

            float q0 = static_cast<float>(qkv[q_in_idx]);
            float q1 = static_cast<float>(qkv[q_in_idx + 1]);
            float k0 = static_cast<float>(qkv[k_in_idx]);
            float k1 = static_cast<float>(qkv[k_in_idx + 1]);

            uint out_idx = ((bh * T + t) << 6) + (p << 1);
            q_out[out_idx]     = static_cast<T_io>(q0 * c - q1 * s);
            q_out[out_idx + 1] = static_cast<T_io>(q0 * s + q1 * c);
            k_out[out_idx]     = static_cast<T_io>(k0 * c - k1 * s);
            k_out[out_idx + 1] = static_cast<T_io>(k0 * s + k1 * c);
            v_out[out_idx]     = qkv[v_in_idx];
            v_out[out_idx + 1] = qkv[v_in_idx + 1];
        """,
    )

    _QKV_BWD_3D = mx.fast.metal_kernel(
        name="exp_qkv_rope_bwd_3d",
        input_names=["dq", "dk", "dv", "cos_sin"],
        output_names=["dqkv"],
        ensure_row_contiguous=True,
        source=r"""
            uint p = thread_position_in_grid.x;
            uint t = thread_position_in_grid.y;
            uint bh = thread_position_in_grid.z;
            if (p >= 32u || t >= T || bh >= BH) return;

            uint b = bh / H;
            uint h = bh - b * H;
            uint q_chunk_stride = H * 64u;
            uint total_qkv = 3u * q_chunk_stride;

            uint in_idx = ((bh * T + t) << 6) + (p << 1);
            float dq0 = static_cast<float>(dq[in_idx]);
            float dq1 = static_cast<float>(dq[in_idx + 1]);
            float dk0 = static_cast<float>(dk[in_idx]);
            float dk1 = static_cast<float>(dk[in_idx + 1]);

            uint cs_idx = ((t << 5) + p) << 1;
            float c = cos_sin[cs_idx];
            float s = cos_sin[cs_idx + 1];

            uint qkv_row_base = (b * T + t) * total_qkv;
            uint head_offset = h * 64u + (p << 1);
            uint q_out_idx = qkv_row_base + head_offset;
            uint k_out_idx = q_out_idx + q_chunk_stride;
            uint v_out_idx = k_out_idx + q_chunk_stride;

            dqkv[q_out_idx]     = static_cast<T_io>(dq1 * s + dq0 * c);
            dqkv[q_out_idx + 1] = static_cast<T_io>(dq1 * c - dq0 * s);
            dqkv[k_out_idx]     = static_cast<T_io>(dk1 * s + dk0 * c);
            dqkv[k_out_idx + 1] = static_cast<T_io>(dk1 * c - dk0 * s);
            dqkv[v_out_idx]     = dv[in_idx];
            dqkv[v_out_idx + 1] = dv[in_idx + 1];
        """,
    )

    @mx.custom_function
    def opt_qkv_rope(qkv, table):
        B, T, W = qkv.shape
        H = W // 192
        shape = (B, H, T, 64)
        return tuple(_QKV_FWD_3D(
            inputs=[qkv, table],
            template=[("T_io", qkv.dtype), ("T", T), ("H", H), ("BH", B * H)],
            grid=(32, T, B * H),
            threadgroup=(32, 8, 1),
            output_shapes=[shape, shape, shape],
            output_dtypes=[qkv.dtype] * 3,
        ))

    @opt_qkv_rope.vjp
    def opt_qkv_rope_vjp(primals, cotangents, outputs):
        qkv, table = primals
        dq, dk, dv = cotangents
        B, H, T, _ = dq.shape
        grad = _QKV_BWD_3D(
            inputs=[dq, dk, dv, table],
            template=[("T_io", dq.dtype), ("T", T), ("H", H), ("BH", B * H)],
            grid=(32, T, B * H),
            threadgroup=(32, 8, 1),
            output_shapes=[qkv.shape],
            output_dtypes=[qkv.dtype],
        )[0]
        return grad, mx.zeros_like(table)

    def bench_abba(fn_a, fn_b, iters=60, warmup=15):
        def run_one(fn):
            for _ in range(warmup):
                out = fn()
                mx.eval(out)
            mx.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn()
                mx.eval(out)
            mx.synchronize()
            return (time.perf_counter() - t0) / iters * 1000.0

        a1 = run_one(fn_a)
        b1 = run_one(fn_b)
        b2 = run_one(fn_b)
        a2 = run_one(fn_a)
        ma, mb = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
        return {
            "base_ms": round(ma, 4),
            "opt_ms": round(mb, 4),
            "speedup_pct": round(100.0 * (ma - mb) / ma, 2),
            "abba_ms": [round(x, 4) for x in (a1, b1, b2, a2)],
        }

    out = {}
    mx.random.seed(42)

    # 1. MLX-1: Cross-Entropy [2040, 8192] BF16
    logits = mx.random.normal((8 * 255, 8192)).astype(mx.bfloat16)
    targets = mx.random.randint(0, 8192, (8 * 255,)).astype(mx.int32)
    mx.eval(logits, targets)
    ce_base = lambda: mx.value_and_grad(lambda x: mx.mean(baseline_ce(x, targets, reduction="none")))(logits)
    ce_opt = lambda: mx.value_and_grad(lambda x: mx.mean(opt_ce(x, targets)))(logits)
    lb, gb = ce_base()
    lo, go = ce_opt()
    mx.eval(lb, gb, lo, go)
    out["mlx_1_ce_bf16_2040x8192"] = {
        **bench_abba(ce_base, ce_opt, iters=60, warmup=15),
        "loss_max_diff": float(mx.max(mx.abs(lb - lo)).item()),
        "grad_max_diff": float(mx.max(mx.abs(gb.astype(mx.float32) - go.astype(mx.float32))).item()),
    }

    # 2. MLX-2: Packed SwiGLU [2048, 2816] BF16
    packed = mx.random.normal((8 * 256, 2816)).astype(mx.bfloat16)
    mx.eval(packed)
    sw_base = lambda: mx.value_and_grad(lambda x: mx.sum(baseline_swiglu(x)))(packed)
    sw_opt = lambda: mx.value_and_grad(lambda x: mx.sum(opt_swiglu(x)))(packed)
    sb, sgb = sw_base()
    so, sgo = sw_opt()
    mx.eval(sb, sgb, so, sgo)
    out["mlx_2_swiglu_bf16_2048x2816"] = {
        **bench_abba(sw_base, sw_opt, iters=100, warmup=20),
        "out_max_diff": float(mx.max(mx.abs(sb.astype(mx.float32) - so.astype(mx.float32))).item()),
        "grad_max_diff": float(mx.max(mx.abs(sgb.astype(mx.float32) - sgo.astype(mx.float32))).item()),
    }

    # 3. MLX-3: QKV + RoPE [8, 256, 1536] BF16
    qkv = mx.random.normal((8, 256, 1536)).astype(mx.bfloat16)
    table = make_rope_table(256)
    mx.eval(qkv, table)
    qk_base = lambda: mx.value_and_grad(lambda x: sum(mx.sum(t) for t in baseline_qkv_rope(x, table)))(qkv)
    qk_opt = lambda: mx.value_and_grad(lambda x: sum(mx.sum(t) for t in opt_qkv_rope(x, table)))(qkv)
    qb, qgb = qk_base()
    qo, qgo = qk_opt()
    mx.eval(qb, qgb, qo, qgo)
    out["mlx_3_qkv_rope_bf16_8x256x1536"] = {
        **bench_abba(qk_base, qk_opt, iters=100, warmup=20),
        "out_max_diff": float(mx.max(mx.abs(qb.astype(mx.float32) - qo.astype(mx.float32))).item()),
        "grad_max_diff": float(mx.max(mx.abs(qgb.astype(mx.float32) - qgo.astype(mx.float32))).item()),
    }

    # 4. MLX-4: FP32-fused clip_grad_norm into master_params AdamW
    model = MLXTelosTransformer(vocab_size=8192, d_model=512, n_layers=14, n_heads=8, is_causal=True)
    master = tree_map(lambda p: p.astype(mx.float32), model.parameters())
    grads = tree_map(lambda p: mx.random.normal(p.shape).astype(mx.bfloat16) * 0.01, model.parameters())
    opt1 = optim.AdamW(1e-3, betas=[0.9, 0.95], bias_correction=True)
    opt2 = optim.AdamW(1e-3, betas=[0.9, 0.95], bias_correction=True)
    opt1.init(master)
    opt2.init(master)
    mx.eval(master, grads, opt1.state, opt2.state)

    def clip_fp32(g_tree, max_norm, scale):
        total_norm_sq = mx.array(0.0, dtype=mx.float32)
        for _, g in tree_flatten(g_tree):
            gf = g.astype(mx.float32)
            total_norm_sq = total_norm_sq + mx.sum(gf * gf)
        total_norm = mx.sqrt(total_norm_sq)
        eff_norm = total_norm / scale
        clip_coef = max_norm / (eff_norm + 1e-6)
        combined = mx.minimum(mx.array(1.0, dtype=mx.float32), clip_coef) / scale
        return tree_map(lambda g: g.astype(mx.float32) * combined, g_tree)

    def upd_base_fn(m_dict, g_dict):
        g_c, _ = clip_grad_norm_mlx(g_dict, max_norm=1.0, scale=8.0)
        nm = opt1.apply_gradients(g_c, m_dict)
        return nm, tree_map(lambda p: p.astype(mx.bfloat16), nm)

    def upd_opt_fn(m_dict, g_dict):
        g_c = clip_fp32(g_dict, 1.0, 8.0)
        nm = opt2.apply_gradients(g_c, m_dict)
        return nm, tree_map(lambda p: p.astype(mx.bfloat16), nm)

    c_base = mx.compile(upd_base_fn, inputs=[opt1.state], outputs=[opt1.state])
    c_opt = mx.compile(upd_opt_fn, inputs=[opt2.state], outputs=[opt2.state])
    out["mlx_4_opt_clip_fp32_50m"] = bench_abba(
        lambda: c_base(master, grads),
        lambda: c_opt(master, grads),
        iters=40, warmup=10,
    )

    # 5. MLX-5: reliability_metrics using Metal CE instead of FP32 logsumexp upcast
    model_r = MLXTelosTransformer(vocab_size=8192, d_model=512, n_layers=14, n_heads=8,
                                  is_causal=True, use_reliability_head=True)
    toks = mx.random.randint(4, 8192, (8, 256)).astype(mx.int32)
    mx.eval(model_r.parameters(), toks)

    def opt_reliability_metrics(mdl, tokens):
        logits, scores = mdl(tokens, mask_override=True, return_reliability=True)
        labels = mx.argmax(logits[:, :-1], axis=-1) == tokens[:, 1:]
        scores = scores[:, :-1]
        targets_next = tokens[:, 1:]
        causal_ce = baseline_ce(logits[:, :-1].reshape(-1, logits.shape[-1]), targets_next.reshape(-1), reduction="mean")
        positions = mx.broadcast_to((mx.arange(tokens.shape[1]) % 7 == 1)[None, :], tokens.shape)
        masked = mx.where(positions, mx.ones_like(tokens), tokens)
        infill = mdl(masked, mask_override=False)
        per_token = baseline_ce(infill.reshape(-1, infill.shape[-1]), tokens.reshape(-1), reduction="none").reshape(tokens.shape)
        infill_ce = mx.sum(per_token * positions) / mx.maximum(mx.sum(positions), 1)
        mx.eval(labels, scores, causal_ce, infill_ce)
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

    r_base = baseline_reliability_metrics(model_r, toks)
    r_opt = opt_reliability_metrics(model_r, toks)

    def run_rel(fn):
        for _ in range(3):
            fn(model_r, toks)
        mx.synchronize()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for _ in range(10):
            fn(model_r, toks)
        mx.synchronize()
        return (time.perf_counter() - t0) / 10 * 1000.0, mx.get_peak_memory()

    rb_ms, rb_mem = run_rel(baseline_reliability_metrics)
    ro_ms, ro_mem = run_rel(opt_reliability_metrics)
    out["mlx_5_reliability_metrics_50m"] = {
        "base_ms": round(rb_ms, 2),
        "opt_ms": round(ro_ms, 2),
        "speedup_pct": round(100.0 * (rb_ms - ro_ms) / rb_ms, 2),
        "base_peak_mb": round(rb_mem / 1e6, 1),
        "opt_peak_mb": round(ro_mem / 1e6, 1),
        "max_diff": max(abs(a - b) for a, b in zip(r_base, r_opt)),
    }

    # 6. MLX-E2E: 50M AR ABBA comparing baseline_ce vs opt_ce end-to-end
    if run_e2e:
        import telos.diffusion.ar as ar_mod
        orig_ce = ar_mod.cross_entropy

        def run_e2e_trial(use_opt_ce: bool, steps: int = 10, warmup: int = 4):
            ar_mod.cross_entropy = (lambda l, t, reduction="none": (
                mx.mean(opt_ce(l, t)) if reduction == "mean" else
                mx.sum(opt_ce(l, t)) if reduction == "sum" else opt_ce(l, t)
            )) if use_opt_ce else orig_ce
            try:
                mx.random.seed(73)
                m = MLXTelosTransformer(vocab_size=8192, d_model=512, n_layers=14, n_heads=8, is_causal=True)
                m.use_master_weights = True
                o = optim.AdamW(1e-3, betas=[0.9, 0.95], bias_correction=True)
                vg = nn.value_and_grad(m, ar_loss_fn_mlx)
                def micro(x):
                    (a, b), g = vg(m, x, 8192)
                    return a, b, g
                st = build_training_step(m, o, micro, [m.state, mx.random.state], {}, grad_clip=1.0)
                data = np.random.default_rng(71).integers(4, 8192, size=(8, 8, 256), dtype=np.int32)
                def batches():
                    return (mx.array(data[i], dtype=mx.int32) for i in range(8))
                for _ in range(warmup):
                    st(batches(), grad_accum=8)
                st.synchronize(); mx.synchronize(); mx.reset_peak_memory()
                t0 = time.perf_counter()
                losses = []
                for idx in range(steps):
                    o.learning_rate = 1e-3 * (1 - idx / (steps + 1))
                    losses.append(st(batches(), grad_accum=8))
                st.synchronize(); mx.synchronize()
                elapsed = time.perf_counter() - t0
                peak = mx.get_peak_memory()
                mx.eval(losses)
                return {
                    "use_opt_ce": use_opt_ce,
                    "tok_s": round(steps * 8 * 8 * 256 / elapsed, 1),
                    "peak_mb": round(peak / 1e6, 1),
                    "last_loss": round(float(losses[-1][0].item()) / 8.0, 6),
                }
            finally:
                ar_mod.cross_entropy = orig_ce

        e2e_trials = [run_e2e_trial(flag) for flag in (False, True, True, False)]
        base_tps = 0.5 * (e2e_trials[0]["tok_s"] + e2e_trials[3]["tok_s"])
        opt_tps = 0.5 * (e2e_trials[1]["tok_s"] + e2e_trials[2]["tok_s"])
        out["mlx_e2e_50m_ar_ce_abba"] = {
            "base_tok_s": round(base_tps, 1),
            "opt_tok_s": round(opt_tps, 1),
            "speedup_pct": round(100.0 * (opt_tps / base_tps - 1.0), 2),
            "trials": e2e_trials,
        }

    return out


def run_pytorch_experiments() -> dict:
    import torch
    import torch.nn.functional as F
    from telos.models.components import RMSNorm, RotaryEmbedding, apply_rope
    from telos.diffusion.ar import ar_loss_fn_pytorch

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = {"device": str(device), "torch_version": torch.__version__}

    def bench_torch(fn_a, fn_b, iters=30, warmup=5):
        def sync():
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
        def run_one(fn):
            for _ in range(warmup):
                fn()
            sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            sync()
            return (time.perf_counter() - t0) / iters * 1000.0
        a1, b1, b2, a2 = run_one(fn_a), run_one(fn_b), run_one(fn_b), run_one(fn_a)
        ma, mb = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
        return {"base_ms": round(ma, 4), "opt_ms": round(mb, 4), "speedup_pct": round(100.0 * (ma - mb) / ma, 2)}

    # PT-1: RMSNorm (manual vs F.rms_norm)
    torch.manual_seed(42)
    x = torch.randn(8, 256, 512, device=device, dtype=torch.float32)
    norm = RMSNorm(512).to(device)
    if hasattr(F, "rms_norm"):
        y_base = norm(x)
        y_opt = F.rms_norm(x, (512,), norm.weight, norm.eps)
        out["pt_1_rmsnorm_8x256x512"] = {
            **bench_torch(lambda: norm(x), lambda: F.rms_norm(x, (512,), norm.weight, norm.eps), iters=60, warmup=10),
            "max_diff": float((y_base - y_opt).abs().max().item()),
        }

    # PT-2: ar_loss_fn_pytorch (chunked 4096 + cat vs single-shot reduction='mean') on [32, 256, 8192]
    logits_cpu = torch.randn(32, 255, 8192, dtype=torch.float32)
    seqs_cpu = torch.randint(4, 8192, (32, 256), dtype=torch.long)
    def ar_single(logits, seqs):
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), seqs[:, 1:].reshape(-1), reduction="mean")
    l_base, _ = ar_loss_fn_pytorch(logits_cpu, seqs_cpu)
    l_opt = ar_single(logits_cpu, seqs_cpu)
    out["pt_2_ar_ce_single_shot_32x255x8192_cpu"] = {
        **bench_torch(lambda: ar_loss_fn_pytorch(logits_cpu, seqs_cpu), lambda: ar_single(logits_cpu, seqs_cpu), iters=8, warmup=2),
        "max_diff": float((l_base - l_opt).abs().item()),
    }

    # PT-3: RoutingMaskCache argsort vs topk(largest=False) on [64, 512]
    scores = torch.randn(64, 512, device=device)
    k = 72
    idx_sort = torch.argsort(scores, dim=-1)[:, :k]
    idx_topk = torch.topk(scores, k=k, dim=-1, largest=False).indices
    set_match = all(set(idx_sort[i].tolist()) == set(idx_topk[i].tolist()) for i in range(64))
    out["pt_3_routing_topk_vs_argsort_64x512"] = {
        **bench_torch(lambda: torch.argsort(scores, dim=-1)[:, :k],
                      lambda: torch.topk(scores, k=k, dim=-1, largest=False).indices, iters=100, warmup=20),
        "exact_set_match": set_match,
    }

    # PT-4: Prefetcher CPU staging uint16 -> int64 vs uint16 -> int32
    src = np.random.default_rng(42).integers(0, 8192, size=(64, 256), dtype=np.uint16)
    buf64 = torch.empty((64, 256), dtype=torch.long)
    buf32 = torch.empty((64, 256), dtype=torch.int32)
    out["pt_4_prefetch_stage_int32_vs_int64_cpu"] = {
        **bench_torch(lambda: np.copyto(buf64.numpy(), src, casting="unsafe"),
                      lambda: np.copyto(buf32.numpy(), src, casting="unsafe"), iters=500, warmup=50),
        "bytes_ratio": 0.5,
    }

    # PT-5: GQA expand+reshape vs repeat_interleave [8, 2, 256, 64] -> [8, 8, 256, 64]
    k_gqa = torch.randn(8, 2, 256, 64, device=device)
    def gqa_repeat(t):
        return t.repeat_interleave(4, dim=1)
    def gqa_expand(t):
        b, h, s, d = t.shape
        return t[:, :, None, :, :].expand(b, h, 4, s, d).reshape(b, h * 4, s, d)
    out["pt_5_gqa_expand_vs_repeat_8x2x256x64"] = {
        **bench_torch(lambda: gqa_repeat(k_gqa), lambda: gqa_expand(k_gqa), iters=100, warmup=20),
        "exact_match": bool(torch.equal(gqa_repeat(k_gqa), gqa_expand(k_gqa))),
    }

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scratch/exp_v18x_results.json"))
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    report = {
        "mlx": run_mlx_experiments(run_e2e=not args.skip_e2e),
        "pytorch": run_pytorch_experiments(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
