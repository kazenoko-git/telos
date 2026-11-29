"""Native Apple Silicon MLX QAT training model for Telos Alpha 1 (BitMoE + Hybrid GDN/SWA + MTP).

Implements exact W1.58A8 BitLinear STE, FP32 Block Schur-Complement Chunkwise Gated DeltaNet,
Sliding-Window GQA, Sparse `mx.gather_mm` ReLU^2 MoE + Shared Expert, and 3x DeepSeek-V3 MTP
heads with Metal `token_chunked_projection_cross_entropy` for fast M5 Pro training.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from telos.training.mlx_vocab_loss import token_chunked_projection_cross_entropy


def bitlinear_weight_quant_mlx(w: mx.array, eps: float = 1e-5) -> mx.array:
    """Absmean ternary weight quantization {-1, 0, +1} with Straight-Through Estimator."""
    if w.ndim == 3:
        scale = mx.maximum(mx.mean(mx.abs(mx.stop_gradient(w)), axis=(1, 2), keepdims=True), eps)
    else:
        scale = mx.maximum(mx.mean(mx.abs(mx.stop_gradient(w))), eps)
    w_q = mx.clip(mx.round(w / scale), -1.0, 1.0) * scale
    return w + mx.stop_gradient(w_q - w)


def bitlinear_act_quant_mlx(x: mx.array, eps: float = 1e-5) -> mx.array:
    """Per-token absmax INT8 activation quantization [-128, 127] with STE."""
    amax = mx.maximum(mx.max(mx.abs(mx.stop_gradient(x)), axis=-1, keepdims=True), eps)
    scale = 127.0 / amax
    x_q = mx.clip(mx.round(x * scale), -128.0, 127.0) / scale
    return x + mx.stop_gradient(x_q - x)


class BitLinearTrainMLX(nn.Module):
    """Trainable BitNet b1.58 linear layer (W1.58A8 STE) with optional SubLN."""

    def __init__(self, in_features: int, out_features: int, *, use_subln: bool = False):
        super().__init__()
        self.weight = mx.random.normal((out_features, in_features), scale=0.02, dtype=mx.bfloat16)
        self.subln = nn.RMSNorm(in_features) if use_subln else None

    def __call__(self, x: mx.array) -> mx.array:
        if self.subln is not None:
            x = self.subln(x)
        x_q = bitlinear_act_quant_mlx(x)
        w_q = bitlinear_weight_quant_mlx(self.weight)
        return mx.matmul(x_q, w_q.T)


class SquaredReLUMLPTrainMLX(nn.Module):
    """Two-matrix ReLU^2 FFN with BitLinear QAT + SubLN."""

    def __init__(self, d_model: int, hidden_dim: int, *, use_subln: bool = True):
        super().__init__()
        self.w_up = BitLinearTrainMLX(d_model, hidden_dim, use_subln=False)
        self.w_down = BitLinearTrainMLX(hidden_dim, d_model, use_subln=use_subln)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.w_up(x))
        return self.w_down(h * h)


def _invert_unit_lower_triangular_mlx(l_mat: mx.array) -> mx.array:
    """Pure-matmul vectorized Block Schur-Complement inverse of unit lower-triangular matrix in FP32.

    Zero per-block loops or dynamic slices; requires last two dims to be a power of 2.
    """
    c = l_mat.shape[-1]
    batch_shape = l_mat.shape[:-2]
    if c <= 1:
        return mx.ones_like(l_mat)

    inv_blocks = mx.ones((*batch_shape, c, 1, 1), dtype=l_mat.dtype)
    b_size = 1
    while b_size < c:
        next_b = 2 * b_size
        n_groups = c // next_b
        inv_11 = inv_blocks[..., 0::2, :, :]
        inv_22 = inv_blocks[..., 1::2, :, :]

        # Extract lower-left blocks L21 for each group along diagonal of (n_groups, 2, b_size, n_groups, 2, b_size)
        l_grid = l_mat.reshape(*batch_shape, n_groups, 2, b_size, n_groups, 2, b_size)
        g_idx = mx.arange(n_groups)
        l_21 = mx.moveaxis(l_grid[..., g_idx, 1, :, g_idx, 0, :], 0, -3)  # (..., n_groups, b_size, b_size)

        inv_21 = -mx.matmul(mx.matmul(inv_22, l_21), inv_11)
        zeros = mx.zeros_like(inv_11)
        top = mx.concatenate((inv_11, zeros), axis=-1)
        bot = mx.concatenate((inv_21, inv_22), axis=-1)
        inv_blocks = mx.concatenate((top, bot), axis=-2)
        b_size = next_b

    return inv_blocks.squeeze(-3)


def _gdn_chunkwise_mlx(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    alpha: mx.array,
    beta: mx.array,
    chunk_size: int = 64,
) -> mx.array:
    """Strict-FP32 chunkwise parallel Gated DeltaNet (WY representation) for MLX training.

    Shapes:
        q, k, v: (B, H, T, D)
        alpha, beta: (B, H, T)
    """
    b, h, t, d = q.shape
    c = min(chunk_size, t)
    # Round c up to power of 2
    c = 1 << (c - 1).bit_length()
    if t % c != 0:
        raise ValueError(f"Sequence length {t} must be divisible by chunk_size {c}")
    n_chunks = t // c

    q_c = q.astype(mx.float32).reshape(b, h, n_chunks, c, d)
    k_c = k.astype(mx.float32).reshape(b, h, n_chunks, c, d)
    v_c = v.astype(mx.float32).reshape(b, h, n_chunks, c, d)
    log_a = mx.log(mx.maximum(alpha.astype(mx.float32), 1e-6)).reshape(b, h, n_chunks, c)
    g = mx.cumsum(log_a, axis=-1)
    beta_c = beta.astype(mx.float32).reshape(b, h, n_chunks, c)

    idx = mx.arange(c)
    strict_lower = idx[:, None] > idx[None, :]
    causal_lower = idx[:, None] >= idx[None, :]

    g_diff = mx.minimum(g[..., :, None] - g[..., None, :], 0.0)
    decay_strict = mx.exp(mx.where(strict_lower, g_diff, -1e9)) * strict_lower.astype(mx.float32)
    decay_causal = mx.exp(mx.where(causal_lower, g_diff, -1e9)) * causal_lower.astype(mx.float32)

    kk = mx.matmul(k_c, mx.swapaxes(k_c, -1, -2))
    a_mat = beta_c[..., :, None] * decay_strict * kk
    eye = mx.eye(c, dtype=mx.float32)
    inv_l = _invert_unit_lower_triangular_mlx(eye + a_mat)

    exp_g = mx.exp(g)
    w_c = mx.matmul(inv_l, k_c * (beta_c * exp_g)[..., :, None])
    u_c = mx.matmul(inv_l, v_c * beta_c[..., :, None])
    qk = mx.matmul(q_c, mx.swapaxes(k_c, -1, -2)) * decay_causal

    s = mx.zeros((b, h, d, d), dtype=mx.float32)
    chunk_outs = []
    for ci in range(n_chunks):
        q_i = q_c[:, :, ci]
        k_i = k_c[:, :, ci]
        w_i = w_c[:, :, ci]
        u_i = u_c[:, :, ci]
        qk_i = qk[:, :, ci]
        g_i = g[:, :, ci]
        exp_g_i = exp_g[:, :, ci]

        u_eff = u_i - mx.matmul(w_i, s)
        o_inter = mx.matmul(q_i * exp_g_i[..., :, None], s)
        o_intra = mx.matmul(qk_i, u_eff)
        chunk_outs.append((o_inter + o_intra).astype(q.dtype))

        g_last = g_i[:, :, -1:]
        tail_decay = mx.exp(mx.minimum(g_last - g_i, 0.0))
        k_tail = k_i * tail_decay[..., :, None]
        s = s * mx.exp(g_last)[..., :, None] + mx.matmul(mx.swapaxes(k_tail, -1, -2), u_eff)

    return mx.concatenate(chunk_outs, axis=2)


class GatedDeltaNetTrainMLX(nn.Module):
    """Trainable Gated DeltaNet layer in MLX with fused QKVG + BitLinear STE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        head_dim: int = 128,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        *,
        use_subln: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size

        self.qkvg_proj = BitLinearTrainMLX(d_model, 4 * self.inner_dim, use_subln=False)
        self.o_proj = BitLinearTrainMLX(self.inner_dim, d_model, use_subln=use_subln)

        # Gates stay in full precision for stability
        self.ab_weight = mx.random.normal((2 * n_heads, d_model), scale=0.02, dtype=mx.bfloat16)
        self.ab_bias = mx.concatenate((mx.full((n_heads,), 3.0), mx.full((n_heads,), -1.0))).astype(mx.bfloat16)

        self.conv_weight = mx.random.normal((3 * self.inner_dim, conv_kernel), scale=0.02, dtype=mx.bfloat16)
        self.conv_bias = mx.zeros((3 * self.inner_dim,), dtype=mx.bfloat16)
        self.head_norm = nn.RMSNorm(head_dim)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, _ = x.shape
        qkvg = self.qkvg_proj(x)
        qkv = qkvg[:, :, : 3 * self.inner_dim]
        g = qkvg[:, :, 3 * self.inner_dim :]

        # Causal depthwise K-tap conv (left-padded with K-1 zeros)
        pad = mx.zeros((b, self.conv_kernel - 1, 3 * self.inner_dim), dtype=qkv.dtype)
        padded = mx.concatenate((pad, qkv), axis=1)
        acc = padded[:, :t, :] * self.conv_weight[:, 0]
        for tap in range(1, self.conv_kernel):
            acc = acc + padded[:, tap : tap + t, :] * self.conv_weight[:, tap]
        conved = nn.silu(acc + self.conv_bias)

        q, k, v = mx.split(conved, 3, axis=-1)
        q = q.reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        # L2-normalize Q and K in FP32
        q_f = q.astype(mx.float32)
        k_f = k.astype(mx.float32)
        q = (q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)
        k = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)

        ab = mx.sigmoid((mx.matmul(x, self.ab_weight.T) + self.ab_bias).astype(mx.float32))
        alpha = ab[:, :, : self.n_heads].transpose(0, 2, 1)  # (B, H, T)
        beta = ab[:, :, self.n_heads :].transpose(0, 2, 1)   # (B, H, T)

        out = _gdn_chunkwise_mlx(q, k, v, alpha, beta, chunk_size=self.chunk_size)
        out = self.head_norm(out.transpose(0, 2, 1, 3)).reshape(b, t, self.inner_dim)
        return self.o_proj(out * nn.silu(g))


class SlidingWindowAttentionTrainMLX(nn.Module):
    """Trainable Sliding-Window GQA layer with fused QKV BitLinear STE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        sliding_window: int = 256,
        *,
        use_subln: bool = True,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.sliding_window = sliding_window
        self.scale = self.head_dim ** -0.5
        self.rope_base = rope_base

        self.qkv_proj = BitLinearTrainMLX(d_model, d_model + 2 * self.kv_dim, use_subln=False)
        self.o_proj = BitLinearTrainMLX(d_model, d_model, use_subln=use_subln)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, _ = x.shape
        qkv = self.qkv_proj(x)
        q = qkv[:, :, : self.d_model].reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = qkv[:, :, self.d_model : self.d_model + self.kv_dim].reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = qkv[:, :, self.d_model + self.kv_dim :].reshape(b, t, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)

        idx = mx.arange(t)
        diff = idx[:, None] - idx[None, :]
        valid = (diff >= 0) & (diff < self.sliding_window)
        mask = mx.where(valid, mx.array(0.0, dtype=x.dtype), mx.array(-1e4, dtype=x.dtype))[None, None, :, :]

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, t, self.d_model)
        return self.o_proj(attn)


class BitMoETrainMLX(nn.Module):
    """Sparse Top-K ReLU^2 MoE using native Metal `mx.gather_mm` + BitLinear QAT + Shared Expert."""

    def __init__(
        self,
        d_model: int,
        num_experts: int = 8,
        top_k: int = 2,
        d_ff: int = 1024,
        shared_d_ff: int = 1024,
        z_loss_coef: float = 1e-3,
        *,
        use_subln: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_ff = d_ff
        self.z_loss_coef = z_loss_coef

        self.router_weight = mx.random.normal((num_experts, d_model), scale=0.02, dtype=mx.bfloat16)
        self.w_up = mx.random.normal((num_experts, d_ff, d_model), scale=0.02, dtype=mx.bfloat16)
        self.w_down = mx.random.normal((num_experts, d_model, d_ff), scale=0.02, dtype=mx.bfloat16)
        self.expert_subln = nn.RMSNorm(d_ff) if use_subln else None
        self.shared_expert = SquaredReLUMLPTrainMLX(d_model, shared_d_ff, use_subln=use_subln) if shared_d_ff > 0 else None

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        b, t, d = x.shape
        n = b * t
        x_flat = x.reshape(n, d)

        logits = mx.matmul(x_flat, self.router_weight.T).astype(mx.float32)  # (N, E)
        lse = mx.logsumexp(logits, axis=-1)
        z_loss = self.z_loss_coef * mx.mean(lse * lse) if self.z_loss_coef > 0.0 else mx.array(0.0, dtype=mx.float32)

        topk_idx = mx.stop_gradient(mx.argpartition(-logits, kth=self.top_k - 1, axis=-1)[:, : self.top_k])  # (N, K)
        selected = mx.take_along_axis(logits, topk_idx, axis=-1)
        gate_w = mx.softmax(selected, axis=-1).astype(x.dtype)  # (N, K)

        # Sparse fixed-capacity batched Metal GEMM: computes ONLY ~2/E of MoE FLOPs in 2 batched matmuls
        # (zero gather_mm VJP 16 GiB blowup, 3.2x fewer FLOPs than dense 8-expert loop)
        m = n * self.top_k
        cap = max(1, int(((m / self.num_experts) * 1.25) + 0.999))
        flat_exp = topk_idx.reshape(m)
        e_range = mx.arange(self.num_experts, dtype=flat_exp.dtype)
        one_hot = (flat_exp[:, None] == e_range[None, :]).astype(mx.int32)  # (M, E)
        pos_mat = mx.cumsum(one_hot, axis=0) - 1
        slot_pos = mx.stop_gradient(mx.take_along_axis(pos_mat, flat_exp[:, None], axis=-1).squeeze(-1))
        valid = slot_pos < cap
        valid_f = valid.astype(x.dtype)[:, None]

        total_slots = self.num_experts * cap
        dest_idx = mx.stop_gradient(mx.where(valid, flat_exp * cap + mx.minimum(slot_pos, cap - 1), total_slots))

        x_rep = mx.broadcast_to(x_flat[:, None, :], (n, self.top_k, d)).reshape(m, d)
        dispatched_buf = mx.zeros((total_slots + 1, d), dtype=x.dtype).at[dest_idx].add(x_rep * valid_f)
        dispatched = dispatched_buf[:total_slots].reshape(self.num_experts, cap, d)

        x_e = bitlinear_act_quant_mlx(dispatched)
        w_up_q = mx.swapaxes(bitlinear_weight_quant_mlx(self.w_up), -1, -2)      # (E, D, d_ff)
        w_down_q = mx.swapaxes(bitlinear_weight_quant_mlx(self.w_down), -1, -2)  # (E, d_ff, D)

        h_e = nn.relu(mx.matmul(x_e, w_up_q))
        h_e = h_e * h_e
        if self.expert_subln is not None:
            h_e = self.expert_subln(h_e)
        y_e = mx.matmul(bitlinear_act_quant_mlx(h_e), w_down_q)  # (E, C, D)

        y_buf = mx.concatenate((y_e.reshape(total_slots, d), mx.zeros((1, d), dtype=x.dtype)), axis=0)
        y_rep = y_buf[dest_idx] * valid_f
        routed = mx.sum(y_rep.reshape(n, self.top_k, d) * gate_w[:, :, None], axis=1).reshape(b, t, d)

        if self.shared_expert is not None:
            routed = routed + self.shared_expert(x)
        return routed, z_loss


class MTPHeadTrainMLX(nn.Module):
    def __init__(self, d_model: int, d_ff: int, *, use_subln: bool = True):
        super().__init__()
        self.h_norm = nn.RMSNorm(d_model)
        self.e_norm = nn.RMSNorm(d_model)
        self.fuse_proj = BitLinearTrainMLX(2 * d_model, d_model, use_subln=False)
        self.mlp_norm = nn.RMSNorm(d_model)
        self.mlp = SquaredReLUMLPTrainMLX(d_model, d_ff, use_subln=use_subln)
        self.out_norm = nn.RMSNorm(d_model)

    def __call__(self, prev_h: mx.array, next_e: mx.array) -> mx.array:
        fused = mx.concatenate((self.h_norm(prev_h), self.e_norm(next_e)), axis=-1)
        h = self.fuse_proj(fused)
        h = h + self.mlp(self.mlp_norm(h))
        return self.out_norm(h)


class BitMoEBlockTrainMLX(nn.Module):
    def __init__(self, cfg: dict[str, Any], is_swa: bool):
        super().__init__()
        d = int(cfg["d_model"])
        use_subln = bool(cfg.get("use_subln", True))
        self.attn_norm = nn.RMSNorm(d)
        if is_swa:
            self.attn = SlidingWindowAttentionTrainMLX(
                d,
                int(cfg["n_heads"]),
                int(cfg.get("n_kv_heads", cfg["n_heads"])),
                sliding_window=int(cfg.get("sliding_window", 256)),
                use_subln=use_subln,
            )
        else:
            self.attn = GatedDeltaNetTrainMLX(
                d,
                n_heads=int(cfg.get("gdn_n_heads", 4)),
                head_dim=int(cfg.get("gdn_head_dim", 128)),
                conv_kernel=int(cfg.get("gdn_conv_kernel", 4)),
                chunk_size=int(cfg.get("gdn_chunk_size", 64)),
                use_subln=use_subln,
            )
        self.mlp_norm = nn.RMSNorm(d)
        self.mlp = BitMoETrainMLX(
            d,
            num_experts=int(cfg.get("moe_num_experts", 8)),
            top_k=int(cfg.get("moe_top_k", 2)),
            d_ff=int(cfg.get("moe_d_ff", 1024)),
            shared_d_ff=int(cfg.get("moe_shared_d_ff", 1024)),
            z_loss_coef=float(cfg.get("moe_z_loss_coef", 1e-3)),
            use_subln=use_subln,
        )

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = x + self.attn(self.attn_norm(x))
        mlp_out, aux = self.mlp(self.mlp_norm(h))
        return h + mlp_out, aux


class BitMoETrainModelMLX(nn.Module):
    """Full trainable MLX BitMoE + Hybrid GDN/SWA + MTP QAT model."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        v = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        n_layers = int(cfg["n_layers"])
        swa_every = int(cfg.get("hybrid_swa_every", 4))
        use_subln = bool(cfg.get("use_subln", True))

        self.tok_embeddings = mx.random.normal((v, d), scale=0.02, dtype=mx.bfloat16)
        self.layers = [
            BitMoEBlockTrainMLX(cfg, is_swa=((i + 1) % swa_every == 0))
            for i in range(n_layers)
        ]
        self.final_norm = nn.RMSNorm(d)

        self.mtp_num_heads = int(cfg.get("mtp_num_heads", 3))
        self.mtp_loss_weight = float(cfg.get("mtp_loss_weight", 0.3))
        mtp_d_ff = int(cfg.get("mtp_d_ff", cfg.get("moe_d_ff", 1024)))
        self.mtp_heads = [
            MTPHeadTrainMLX(d, mtp_d_ff, use_subln=use_subln)
            for _ in range(self.mtp_num_heads)
        ]

    def hidden_states(self, input_ids: mx.array) -> tuple[mx.array, mx.array]:
        h = self.tok_embeddings[input_ids]
        aux_total = mx.array(0.0, dtype=mx.float32)
        for layer in self.layers:
            h, aux = layer(h)
            aux_total = aux_total + aux
        return self.final_norm(h), aux_total

    def compute_loss(self, input_ids: mx.array, *, ce_chunk_size: int = 512) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Compute total loss = AR CE + MTP CE + MoE z-loss using Metal token-chunked CE."""
        h, aux_loss = self.hidden_states(input_ids)
        emb_dtype = self.tok_embeddings.dtype
        h = h.astype(emb_dtype)
        t = input_ids.shape[1]

        main_tok_loss = token_chunked_projection_cross_entropy(
            h[:, :-1, :], self.tok_embeddings, input_ids[:, 1:], chunk_size=ce_chunk_size
        )
        ce_loss = mx.mean(main_tok_loss)

        mtp_loss = mx.array(0.0, dtype=mx.float32)
        if self.mtp_num_heads > 0 and t > self.mtp_num_heads + 1:
            h_curr = h[:, :-1, :]
            mtp_acc = mx.array(0.0, dtype=mx.float32)
            for k, head in enumerate(self.mtp_heads, start=1):
                h_in = h_curr[:, : t - k - 1, :]
                e_next = self.tok_embeddings[input_ids[:, k : t - 1]]
                h_next = head(h_in, e_next).astype(emb_dtype)
                targets_k = input_ids[:, k + 1 :]
                loss_k = mx.mean(
                    token_chunked_projection_cross_entropy(
                        h_next, self.tok_embeddings, targets_k, chunk_size=ce_chunk_size
                    )
                )
                mtp_acc = mtp_acc + loss_k
                h_curr = h_next
            mtp_loss = self.mtp_loss_weight * (mtp_acc / float(self.mtp_num_heads))

        total_loss = ce_loss + mtp_loss + aux_loss
        return total_loss, ce_loss, mtp_loss, aux_loss
