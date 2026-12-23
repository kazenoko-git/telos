"""Small mathematical probes of the supplied APD-CCN proposal.

These are scalar special cases, not a trained APD-CCN implementation or benchmark.
Run with Python 3; no third-party packages are required.
"""

import json
import math
from pathlib import Path


def scalar_apd(c, b, rho, gamma, eta, steps, nonlinear=False):
    """Proposal's updates with identity proximal map and R=x-b or x*x-b."""
    x, dual = c, 0.0  # The initialization specified in the proposal.
    history = []

    def residual(z):
        return z * z - b if nonlinear else z - b

    for k in range(steps + 1):
        history.append({"k": k, "x": x, "dual": dual, "residual": residual(x)})
        if k == steps:
            break
        jacobian = 2 * x if nonlinear else 1.0
        gradient = c + jacobian * (dual + rho * residual(x))
        new_x = x - eta * gradient
        dual += eta * (residual(2 * new_x - x) - gamma * dual)
        x = new_x
    return history


def standard_cp(steps=100):
    """Convergent scalar CP for min 0 subject to x=0; tau*sigma<1."""
    x, xbar, dual, tau, sigma = 1.0, 1.0, 0.5, 0.25, 0.25
    out = []
    for k in range(steps + 1):
        out.append({"k": k, "x": x, "residual": x})
        if k == steps:
            break
        dual += sigma * xbar
        new_x = x - tau * dual
        xbar = 2 * new_x - x
        x = new_x
    return out


def first_residual_increase(history):
    for a, b in zip(history, history[1:]):
        if abs(b["residual"]) > abs(a["residual"]) + 1e-10:
            return {"before": a, "after": b}
    return None


def main():
    damped = scalar_apd(c=1, b=1, rho=1, gamma=1, eta=0.1, steps=1000)
    assert abs(damped[-1]["x"] - 0.5) < 1e-10
    nonlinear = scalar_apd(c=0, b=1, rho=1, gamma=1, eta=0.1,
                           steps=1000, nonlinear=True)
    assert nonlinear[-1]["x"] == 0.0
    assert nonlinear[-1]["residual"] == -1.0
    undamped = scalar_apd(c=0, b=1, rho=1, gamma=0, eta=0.1, steps=200)
    assert first_residual_increase(undamped) is not None
    cp = standard_cp(steps=500)
    assert first_residual_increase(cp) is not None
    assert abs(cp[-1]["x"]) < 1e-6

    layers, width, prompt = 16, 1024, 512
    nv, nc, dv, dc, rank, degree = 32, 64, 64, 64, 4, 4
    edges = nc * degree
    parameters = 12 * layers * width**2
    # Exactly the report's formulas; these do NOT constitute complete profiling.
    compilation = 4 * width * (nv + nc) * prompt + 2 * (nv + nc) * width * rank * dv
    tick = 4 * edges * rank * dv + 8 * (nv + nc) * dv**2 + 2 * nc * dc
    ar_first_token = 2 * parameters + 4 * layers * width * prompt
    prefill = 2 * parameters * prompt
    ar_24_tokens = sum(2 * parameters + 4 * layers * width * (prompt + t)
                       for t in range(1, 25))

    original_residual, epsilon = 1.0, 1e-6
    original_energy = original_residual**2
    rescaled_energy = (epsilon * original_residual)**2
    rms_epsilon, x = 1e-8, 1e-7
    rms_local_ratio = (x / math.sqrt(x*x + rms_epsilon)) / x
    results = {
        "scope": "Analytical special-case checks; no model training, no AR accuracy benchmark.",
        "damped_equality_counterexample": {
            "settings": "R(x)=x-1, c=1, rho=gamma=1, eta_x=eta_lambda=0.1, P=identity, x0=c",
            "final": damped[-1],
            "interpretation": "A stable limit can retain nonzero hard-constraint violation.",
        },
        "nonlinear_stationary_counterexample": {
            "settings": "R(x)=x^2-1, c=x0=0, rho=gamma=1, eta=0.1, P=identity",
            "final": nonlinear[-1],
            "interpretation": "The Jacobian vanishes at an infeasible point, so more ticks do not solve it.",
        },
        "proposal_residual_nonmonotonicity": first_residual_increase(undamped),
        "standard_convergent_cp_nonmonotonicity": {
            "first_increase": first_residual_increase(cp), "final": cp[-1],
            "interpretation": "Even a convergent convex CP scheme need not decrease raw feasibility residual every tick.",
        },
        "residual_scaling_degeneracy": {
            "before": original_energy, "after": rescaled_energy,
            "epsilon": epsilon, "same_zero_set": True,
            "interpretation": "Absolute residual thresholds and a residual-only regularizer require calibrated scale and grounded semantics.",
        },
        "rmsnorm_not_necessarily_nonexpansive": {
            "epsilon": rms_epsilon, "local_output_to_input_distance_ratio": rms_local_ratio,
        },
        "report_formula_recalculation": {
            "parameter_count_excluding_embeddings": parameters,
            "prefill_excluding_attention": prefill,
            "compilation": compilation,
            "tick_plus_verification": tick,
            "ar_first_reasoning_token": ar_first_token,
            "ar_token_to_tick_cost_ratio": ar_first_token / tick,
            "ticks_in_10_billion_extra_flops_after_compilation": int((10**10 - compilation) // tick),
            "ticks_for_24_ar_tokens_after_compilation": int((ar_24_tokens - compilation) // tick),
            "compilation_plus_64_ticks_fraction_of_shared_prefill": (compilation + 64*tick) / prefill,
            "caveat": "The ratio fields are arithmetic comparisons, not semantic equivalence, measured latency, or accuracy gains.",
        },
    }
    out = Path(__file__).with_name("checks.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
