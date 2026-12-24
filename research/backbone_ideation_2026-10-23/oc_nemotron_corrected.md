## Blockwise Residual Factorization with Learned Pivot Selection

**Representation (persistent state per layer).**  
For a sequence of `T` tokens split into `N = ⌈T/B⌉` blocks of size `B × d`:

- Factorized blocks `ℱ = {(U_i, V_i, R_i, P_i)}_{i=1..N}` where  
  `U_i ∈ ℝ^{B×r}`, `V_i ∈ ℝ^{r×d}` (rank-`r` core),  
  `R_i ∈ ℝ^{B×d}` sparse residual non-zero only at pivot indices `P_i ⊂ {1..B}`, `|P_i| = k`.  
- Pivot policy `π_θ: ℝ^{B×d} → Δ(\binom{[B]}{k})` (small MLP, shared across blocks).  
- Conditioning projection `W_c ∈ ℝ^{(k·d)×d}` (shared, fixed size).

No token-level pointers, no local rewriting, no unordered reactions.

---

**Actual operation: process block `i` (single forward step).**

*Input:* raw block `X_i ∈ ℝ^{B×d}`, prior factorizations `ℱ_{<i}`.  
*Output:* updated `ℱ_{≤i}`.

```
# 1. Aggregate prior pivots (fixed-size, independent of i)
P_prior = Concat_{j<i} [ (U_j V_j + R_j)[P_j] ]          # ( (i-1)·k × d )
# If (i-1)·k > K_max, keep most recent K_max/k blocks (sliding window)
C_i = MeanPool(P_prior) W_c                               # (B × d), broadcast mean over B

# 2. Condition
X'_i = X_i + C_i                                          # (B × d)

# 3. Pivot selection
logits = π_θ(MeanPool(X'_i))                              # (B,) → top-k indices
P_i = TopK(logits, k)                                     # set of k indices

# 4. Low-rank factorization (r steps of power iteration)
G = randn(B, r); H = randn(r, d)                          # or learned init
for step in 1..r:
    G = X'_i @ (X'_i.T @ G)                               # (B×r)
    G = QR(G).Q
    H = X'_i.T @ G                                        # (r×d)
U_i, V_i = G, H                                           # rank-r core

# 5. Sparse residual at pivots only
R_i = zeros(B, d)
R_i[P_i] = X'_i[P_i] - (U_i @ V_i)[P_i]                   # (k × d) write

# 6. Store
ℱ_i = (U_i, V_i, R_i, P_i)
```

**Exact FLOP count per block (dominant terms, bfloat16):**  
- Conditioning: `B·k·d + B·d²` (broadcast + proj) — *but `W_c` is `(k·d)×d`, so `B·k·d` for `C_i`*  
- Power iteration: `2r·B·d²` (two matmuls per step, `r` steps)  
- Pivot policy: `B·d·h + h·B` (MLP: `B×d → h → B`, `h ≈ 64`)  
- Residual: `k·d`  

**Total/block ≈ `2r B d² + B k d + B d h`.**  
With `B=64, d=512, r=16, k=4, h=64`:  
`2·16·64·512² ≈ 1.07B` + `64·4·512 ≈ 131K` + `64·512·64 ≈ 2.1M` ≈ **1.07 GFLOPs/block**.

For `N` blocks: `N × 1.07 GFLOPs`. Compare AR layer: `T·d² + T²·d` (FFN + attention). At `T=2048, d=512`: FFN=2.1 GFLOPs, attention=2.1 GFLOPs → **4.2 GFLOPs/layer**.  
Our block layer at same `T` (`N=32`): `32 × 1.07 ≈ 34 GFLOPs` — *worse* unless `r` is smaller or we use fewer layers.

---

**Tentative contribution (unestablished).**  
*If* the pivot policy learns to anchor reasoning-critical positions, *then* downstream blocks condition on `O(k·d)` per prior block instead of `O(B·d)`, and the rank-`r` core replaces the FFN. The **structural difference from low-rank compression (Linformer, Performer, LoRA)** is:  
1. Pivots are *learned per block*, not fixed projections.  
2. Sparse residuals *exactly correct* at pivots, preserving local fidelity where the policy attends.  
3. Conditioning uses a *fixed-size* summary (mean-pooled pivots × `W_c`), not growing context.

This is **not** a repair of COROSred, sheaf diffusion, or Schur recurrence. Novelty unestablished.

---

**Conditions for compute savings (must hold simultaneously).**  
1. `r ≪ d` such that `2r B d² < T d² / L_factor` (factorization cheaper than FFN by `L_factor`).  
   With `L_factor=4` (4× fewer layers): need `r < d / (8B)` → `r < 1` at `B=64, d=512`. **Fails at these dims.**  
   *Requires*: smaller `B` (e.g., 16), smaller `d`, or larger `r` with *much* fewer layers.  
2. Pivot policy entropy > `log₂(B) - ε` (avoids positional collapse).  
3. Downstream task accuracy drop < `δ` vs full AR at *matched total FLOPs* (not per-layer).  
4. Sliding window `K_max` bounds conditioning cost: `K_max · k · d < T · d` for AR KV cache advantage.

**Falsification experiment (minimal).**  
Train on 5-hop synthetic deduction (`T=512, B=16, d=256, r=8, k=4, K_max=8`). Match total FLOPs to 6-layer AR (full attention + FFN). If accuracy gap > 10% or pivot entropy < 2.5 bits/block, mechanism fails. No claim of 90% retention or 1/50 proposal net.

---

**What remains unestablished vs. prior art:**  
| Prior Art | This Mechanism | Gap |
|-----------|----------------|-----|
| Low-rank attention (Linformer) | Learned pivots + sparse residuals + fixed-size conditioning | No proof pivots capture reasoning structure better than random/fixed |
| Neural program synthesis (DreamCoder) | N/A — different paradigm | Not comparable; this is continuous factorization, not discrete search |

**Fable exclusions respected:** No mutable pointer graph, no async local rewriting, no unordered pairwise reactions. State = ordered factorized blocks; operation = global block factorization + pivot sampling.