"""Reproducible CCSTN/PC-NSDS mathematical probes, not trained-model tests.

Run with Python 3 and no third-party dependencies.
"""
import itertools
import json
import math
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mv(a, x):
    return [dot(row, x) for row in a]


def transpose(a):
    return list(map(list, zip(*a)))


def mm(a, b):
    return [[dot(row, col) for col in transpose(b)] for row in a]


def identity(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def power(a, k):
    out = identity(len(a))
    for _ in range(k):
        out = mm(out, a)
    return out


def norm(x):
    return math.sqrt(dot(x, x))


def layer_norm(x, eps=1e-5):
    mean = sum(x) / len(x)
    centered = [v - mean for v in x]
    denominator = math.sqrt(dot(centered, centered) / len(x) + eps)
    return [v / denominator for v in centered]


def main():
    # Signed triangle: s1=s2, s2=s3, s3=-s1. Only the zero global section exists.
    delta = [[1., -1., 0.], [0., 1., -1.], [1., 0., 1.]]
    laplacian = mm(transpose(delta), delta)

    def energy(s):
        ds = mv(delta, s)
        return 0.5 * dot(ds, ds)

    s = [1., 1., 1.]
    initial_energy = energy(s)
    for _ in range(300):
        ls = mv(laplacian, s)
        s = [v - 0.1 * g for v, g in zip(s, ls)]
    assert energy(s) < 1e-20
    unit_sign_min = min(energy(list(signs))
                        for signs in itertools.product([-1., 1.], repeat=3))
    assert unit_sign_min == 2.0

    # Euler diffusion can amplify even though the Laplacian is PSD.
    unstable = [1., -1., 1.]  # Eigenvector of the signed Laplacian at eigenvalue 4.
    unstable_start = energy(unstable)
    for _ in range(20):
        ls = mv(laplacian, unstable)
        unstable = [v - 0.6 * g for v, g in zip(unstable, ls)]
    assert energy(unstable) > unstable_start * 1000

    # Anchoring yields a nonzero residual in a completely elementary case.
    anchored = [1., -1.]
    for _ in range(200):
        difference = anchored[0] - anchored[1]
        gradients = [difference, -difference]
        anchored = [v - 0.1*g + 0.1*(seed-v)
                    for v, g, seed in zip(anchored, gradients, [1., -1.])]
    assert abs(anchored[0] - 1/3) < 1e-12

    # rho(T)=0.9 and U^2=0, but transient amplification peaks after B=2 ticks.
    a, gain, blocks = 0.9, 100., 2
    transition = [[a, gain], [0., a]]
    nilpotent = [[0., gain], [0., 0.]]
    assert power(nilpotent, blocks) == [[0., 0.], [0., 0.]]
    best_k = max(range(1, 101), key=lambda k: abs(power(transition, k)[0][1]))
    amplification = power(transition, best_k)[0][1]
    assert best_k > blocks and amplification > 300

    # Same valid diagonal contraction, but the proposal's LayerNorm destroys contraction.
    eps, gamma, alpha, perturbation = 1e-5, 0.5, 0.5, 1e-9

    def nonlinear_tick(z):
        normalized = layer_norm([gamma * v for v in z], eps)
        return [(1-alpha)*v + alpha*w for v, w in zip(z, normalized)]

    z = [perturbation, -perturbation]
    z_next = nonlinear_tick(z)
    amplification_near_zero = norm(z_next) / norm(z)
    analytic_local_jacobian = 1-alpha + alpha*gamma / math.sqrt(eps)
    assert amplification_near_zero > 70
    for _ in range(100):
        z = nonlinear_tick(z)

    # Symmetric and contractive does not preclude multi-step signal propagation.
    symmetric = [[0.2, 0.2, 0.], [0.2, 0.2, 0.2], [0., 0.2, 0.2]]
    initial = [0., 0., 1.]
    once, twice = mv(symmetric, initial), mv(power(symmetric, 2), initial)
    assert once[0] == 0 and twice[0] > 0

    # Core arithmetic only; excludes encoder, compiler, nonlinear maps, and decoder.
    nodes, edges, ds, de, hypotheses = 64, 256, 32, 32, 4
    sheaf_flops = 8 * edges * ds * de * hypotheses
    maps_generated = 2 * edges * ds * de
    pc_blocks, db, fanout = 32, 16, 4
    pc_edges = sum(min(fanout, pc_blocks - 1 - b) for b in range(pc_blocks))
    pc_core = 2 * pc_blocks * db**2 + 4 * pc_edges * db

    result = {
        "scope": "Small mathematical counterexamples and illustrative core operation counts; no training, no accuracy or latency benchmark.",
        "ccstn_homogeneous_zero_section": {
            "equations": ["s1=s2", "s2=s3", "s3=-s1"],
            "only_unconstrained_global_section": "zero",
            "initial_energy": initial_energy,
            "after_300_plain_heat_ticks": {"state": s, "norm": norm(s), "energy": energy(s)},
            "minimum_energy_with_each_scalar_restricted_to_plus_or_minus_one": unit_sign_min,
            "interpretation": "Vanishing homogeneous energy alone is not a contradiction certificate. A specified nonzero manifold or boundary conditions would change the problem.",
        },
        "ccstn_euler_instability": {
            "lambda_max": 4, "eta": 0.6, "initial_energy": unstable_start,
            "energy_after_20_ticks": energy(unstable),
        },
        "ccstn_anchored_equilibrium": {
            "settings": "single identity edge, eta=beta=0.1, S0=(1,-1), identity projection, Gamma=0",
            "state": anchored, "edge_residual": anchored[0] - anchored[1],
        },
        "pc_nsds_linear_transient": {
            "T": transition, "spectral_radius": a, "B": blocks,
            "U_power_B": power(nilpotent, blocks),
            "T_power_B": power(transition, blocks),
            "maximum_offdiagonal_tick_within_first_100": best_k,
            "offdiagonal_gain_at_that_tick": amplification,
            "interpretation": "Asymptotic spectral stability does not bound finite-time state or gradient amplification, and U^B=0 does not imply a B-tick settling time for D+U.",
        },
        "pc_nsds_layernorm_counterexample": {
            "B": 1, "d_b": 2, "R": "0.5 I", "U": 0, "h": 0,
            "alpha": alpha, "layernorm_epsilon": eps,
            "local_jacobian_on_centered_direction": analytic_local_jacobian,
            "measured_single_tick_perturbation_ratio": amplification_near_zero,
            "perturbed_state_after_100_ticks": z,
            "interpretation": "The zero fixed point of the implemented normalized recurrence is locally unstable despite a stable linear R. Bounded activations do not imply contraction or robustness.",
        },
        "symmetric_contracting_multistep_propagation": {
            "matrix": symmetric, "max_row_sum_bound_on_spectral_norm": 0.6,
            "initial": initial, "after_one_tick": once, "after_two_ticks": twice,
        },
        "illustrative_core_costs": {
            "ccstn_assumptions": {"nodes": nodes, "undirected_edges": edges, "d_s": ds, "d_e": de, "p": hypotheses},
            "ccstn_dense_restriction_delta_and_adjoint_flops_per_tick": sheaf_flops,
            "ccstn_restriction_map_scalars_to_generate": maps_generated,
            "ccstn_direct_1024_to_each_map_scalar_projection_flops": 2 * 1024 * maps_generated,
            "pc_nsds_assumptions": {"B": pc_blocks, "d_b": db, "offdiagonal_edges": pc_edges},
            "pc_nsds_linear_block_matvec_and_rank_one_edges_flops_per_tick": pc_core,
            "caveat": "Partial arithmetic counts under stated implementation choices; not total FLOPs, equivalent reasoning work, speedups, or measured hardware performance.",
        },
    }
    Path(__file__).with_name("other_checks.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
