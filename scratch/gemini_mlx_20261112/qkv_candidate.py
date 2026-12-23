"""
Fused QKV Unpack + Traditional RoPE + [B, H, T, Dh] Transpose (Fwd + VJP)
Target environment: Apple Silicon (M5 Pro), MLX 0.32.2, BF16/FP32 training.
"""

from __future__ import annotations
import os
import time
import math
from typing import Tuple, Optional

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# 1. Precomputed FP32 Cos/Sin Table (32 KiB for T=256, Dh=64)
# ---------------------------------------------------------------------------

_ROPE_CACHE: dict[Tuple[int, int, float, float, int], mx.array] = {}


def get_rope_cos_sin(
   seq_len: int = 256,
   head_dim: int = 64,
   base: float = 10000.0,
   scale: float = 1.0,
   offset: int = 0,
) -> mx.array:
   """
   Returns a row-contiguous float32 tensor of shape [seq_len, head_dim // 2, 2]
   where [..., 0] is cos(theta) and [..., 1] is sin(theta).
   Matches mx.fast.rope(..., traditional=True) frequencies in float32.
   """
   key = (seq_len, head_dim, float(base), float(scale), int(offset))
   cached = _ROPE_CACHE.get(key)
   if cached is not None:
       return cached

   half_dim = head_dim // 2
   # Match MLX traditional RoPE frequency formula: base ^ (-2 * i / dims)
   inner = mx.arange(0, half_dim, dtype=mx.float32) * (2.0 / float(head_dim))
   inv_freqs = mx.power(mx.array(base, dtype=mx.float32), -inner)
   positions = (mx.arange(offset, offset + seq_len, dtype=mx.float32) * float(scale))
   angles = positions[:, None] * inv_freqs[None, :]  # [T, half_dim]
   cos_sin = mx.stack([mx.cos(angles), mx.sin(angles)], axis=-1)  # [T, half_dim, 2]
   mx.eval(cos_sin)
   _ROPE_CACHE[key] = cos_sin
   return cos_sin


# ---------------------------------------------------------------------------
# 2. Custom Metal Kernels (Forward and Backward VJP)
# ---------------------------------------------------------------------------

_FWD_SOURCE = """
   uint elem = thread_position_in_grid.x;
   // Fixed head_dim = 64 -> half_dim = 32 (one SIMD group = 1 full head row!)
   const uint half_dim = 32;
   const uint head_dim = 64;

   if (elem >= qkv_shape[0] * qkv_shape[1] * qkv_shape[2] / 6) return;
   uint T = (uint)qkv_shape[1];
   uint total_qkv = (uint)qkv_shape[2];
   uint H = total_qkv / (3 * head_dim);

   uint p = elem & 31u;                 // pair index 0..31
   uint row_idx = elem >> 5;            // (b * H + h) * T + t
   uint t = row_idx % T;
   uint bh = row_idx / T;
   uint h = bh % H;
   uint b = bh / H;

   uint q_chunk_stride = H * head_dim; // 512 for H=8, Dh=64
   uint qkv_row_base = (b * T + t) * total_qkv;
   uint head_offset = h * head_dim + (p << 1);

   uint q_in_idx = qkv_row_base + head_offset;
   uint k_in_idx = q_in_idx + q_chunk_stride;
   uint v_in_idx = k_in_idx + q_chunk_stride;

   // Load [t, p, 0..1] from cos_sin table: shape [T, 32, 2]
   uint cs_idx = ((t << 5) + p) << 1;
   float c = cos_sin[cs_idx];
   float s = cos_sin[cs_idx + 1];

   // Read Q pair and rotate in FP32
   float q0 = static_cast<float>(qkv[q_in_idx]);
   float q1 = static_cast<float>(qkv[q_in_idx + 1]);
   float q_rot0 = q0 * c - q1 * s;
   float q_rot1 = q0 * s + q1 * c;

   // Read K pair and rotate in FP32
   float k0 = static_cast<float>(qkv[k_in_idx]);
   float k1 = static_cast<float>(qkv[k_in_idx + 1]);
   float k_rot0 = k0 * c - k1 * s;
   float k_rot1 = k0 * s + k1 * c;

   // Read V pair (no rotation, pure coalesced transpose)
   T_io v0 = qkv[v_in_idx];
   T_io v1 = qkv[v_in_idx + 1];

   // Output index in [B, H, T, 64] is simply (elem << 1)
   uint out_idx = elem << 1;
   q_out[out_idx]     = static_cast<T_io>(q_rot0);
   q_out[out_idx + 1] = static_cast<T_io>(q_rot1);
   k_out[out_idx]     = static_cast<T_io>(k_rot0);
   k_out[out_idx + 1] = static_cast<T_io>(k_rot1);
   v_out[out_idx]     = v0;
   v_out[out_idx + 1] = v1;
"""


_BWD_SOURCE = """
   uint elem = thread_position_in_grid.x;
   // Each thread handles one pair (2*p, 2*p+1) for a specific (b, h, t)
   const uint head_dim = 64;

   if (elem >= dq_shape[0] * dq_shape[1] * dq_shape[2] * 32) return;
   uint H = (uint)dq_shape[1];
   uint T = (uint)dq_shape[2];
   uint q_chunk_stride = H * head_dim;
   uint total_qkv = 3 * q_chunk_stride;

   uint p = elem & 31u;
   uint row_idx = elem >> 5;            // (b * H + h) * T + t
   uint t = row_idx % T;
   uint bh = row_idx / T;
   uint h = bh % H;
   uint b = bh / H;

   // Coalesced read from [B, H, T, 64]
   uint in_idx = elem << 1;
   float dq0 = static_cast<float>(dq[in_idx]);
   float dq1 = static_cast<float>(dq[in_idx + 1]);
   float dk0 = static_cast<float>(dk[in_idx]);
   float dk1 = static_cast<float>(dk[in_idx + 1]);
   T_io dv0 = dv[in_idx];
   T_io dv1 = dv[in_idx + 1];

   // Load cos/sin for (t, p)
   uint cs_idx = ((t << 5) + p) << 1;
   float c = cos_sin[cs_idx];
   float s = cos_sin[cs_idx + 1];

   // Inverse rotation (R(theta)^T = R(-theta)) in FP32
   float dq_in0 =  dq0 * c + dq1 * s;
   float dq_in1 = -dq0 * s + dq1 * c;
   float dk_in0 =  dk0 * c + dk1 * s;
   float dk_in1 = -dk0 * s + dk1 * c;

   // Coalesced write into [B, T, 3 * H * 64]
   uint qkv_row_base = (b * T + t) * total_qkv;
   uint head_offset = h * head_dim + (p << 1);

   uint q_out_idx = qkv_row_base + head_offset;
   uint k_out_idx = q_out_idx + q_chunk_stride;
   uint v_out_idx = k_out_idx + q_chunk_stride;

   dqkv[q_out_idx]     = static_cast<T_io>(dq_in0);
   dqkv[q_out_idx + 1] = static_cast<T_io>(dq_in1);
   dqkv[k_out_idx]     = static_cast<T_io>(dk_in0);
   dqkv[k_out_idx + 1] = static_cast<T_io>(dk_in1);
   dqkv[v_out_idx]     = dv0;
   dqkv[v_out_idx + 1] = dv1;
"""

_FWD_KERNEL = None
_BWD_KERNEL = None


def _get_kernels():
   global _FWD_KERNEL, _BWD_KERNEL
   if _FWD_KERNEL is None:
       _FWD_KERNEL = mx.fast.metal_kernel(
           name="telos_qkv_rope_bhtd_fwd",
           input_names=["qkv", "cos_sin"],
           output_names=["q_out", "k_out", "v_out"],
           source=_FWD_SOURCE,
           ensure_row_contiguous=True,
       )
   if _BWD_KERNEL is None:
       _BWD_KERNEL = mx.fast.metal_kernel(
           name="telos_qkv_rope_bhtd_bwd",
           input_names=["dq", "dk", "dv", "cos_sin"],
           output_names=["dqkv"],
           source=_BWD_SOURCE,
           ensure_row_contiguous=True,
       )
   return _FWD_KERNEL, _BWD_KERNEL


# ---------------------------------------------------------------------------
# 3. Autodiff Wrapper (@mx.custom_function + .vjp)
# ---------------------------------------------------------------------------

def reference_qkv_rope_bhtd(
   qkv: mx.array,
   num_heads: int = 8,
   head_dim: int = 64,
   base: float = 10000.0,
   scale: float = 1.0,
   offset: int = 0,
) -> Tuple[mx.array, mx.array, mx.array]:
   """Reference unfused implementation matching current Telos block."""
   B, T, _ = qkv.shape
   D = num_heads * head_dim
   q, k, v = mx.split(qkv, [D, 2 * D], axis=-1)
   q = q.reshape(B, T, num_heads, head_dim).transpose(0, 2, 1, 3)
   k = k.reshape(B, T, num_heads, head_dim).transpose(0, 2, 1, 3)
   v = v.reshape(B, T, num_heads, head_dim).transpose(0, 2, 1, 3)
   q = mx.fast.rope(q, head_dim, traditional=True, base=base, scale=scale, offset=offset)
   k = mx.fast.rope(k, head_dim, traditional=True, base=base, scale=scale, offset=offset)
   return q, k, v


@mx.custom_function
def _fused_qkv_rope_bhtd_impl(
   qkv: mx.array,
   cos_sin: mx.array,
) -> Tuple[mx.array, mx.array, mx.array]:
   B, T, total_qkv = qkv.shape
   head_dim = 64
   H = total_qkv // (3 * head_dim)
   out_shape = (B, H, T, head_dim)
   num_pairs = B * H * T * (head_dim // 2)

   fwd_kernel, _ = _get_kernels()
   q_out, k_out, v_out = fwd_kernel(
       inputs=[qkv, cos_sin],
       template=[("T_io", qkv.dtype)],
       grid=(num_pairs, 1, 1),
       threadgroup=(256, 1, 1),
       output_shapes=[out_shape, out_shape, out_shape],
       output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype],
   )
   return q_out, k_out, v_out


@_fused_qkv_rope_bhtd_impl.vjp
def _fused_qkv_rope_bhtd_vjp(primals, cotangents, outputs):
   # NOTE: Zero saved activations! Only `cos_sin` (32 KiB constant table) and
   # the shape/dtype metadata of `qkv` are referenced. `qkv` and `outputs`
   # data buffers are NOT read in the backward kernel.
   qkv, cos_sin = primals
   dq, dk, dv = cotangents
   B, H, T, head_dim = dq.shape
   num_pairs = B * H * T * (head_dim // 2)
   qkv_shape = (B, T, 3 * H * head_dim)

   _, bwd_kernel = _get_kernels()
   (dqkv,) = bwd_kernel(
       inputs=[dq, dk, dv, cos_sin],
       template=[("T_io", dq.dtype)],
       grid=(num_pairs, 1, 1),
       threadgroup=(256, 1, 1),
       output_shapes=[qkv_shape],
       output_dtypes=[dq.dtype],
   )
   return dqkv, mx.zeros_like(cos_sin)


def fused_qkv_rope_bhtd(
   qkv: mx.array,
   cos_sin: mx.array,
) -> Tuple[mx.array, mx.array, mx.array]:
   """
   Drop-in replacement for split + 3x reshape/transpose + 2x mx.fast.rope.
   Input:
     qkv: [B, T, 1536] (BF16 or FP32)
     cos_sin: [T, 32, 2] (FP32, from get_rope_cos_sin(T, 64))
   Outputs:
     q, k, v: row-contiguous [B, 8, T, 64]
   """
   if not mx.metal.is_available():
       return reference_qkv_rope_bhtd(qkv)
   return _fused_qkv_rope_bhtd_impl(qkv, cos_sin)

