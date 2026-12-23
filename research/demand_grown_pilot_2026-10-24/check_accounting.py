#!/usr/bin/env python3
"""Untrained topology/parameter accounting only; standard library, no ML runtime.

Run from any directory. Writes accounting_checks.json beside this script.
Authoritative dependencies are read from the frozen JSON, never rerolled here.
"""
import functools
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run():
    config_path = HERE / "FROZEN_CONFIG.json"
    cfg = json.loads(config_path.read_text())
    r, p, base_width = cfg["R"], cfg["P"], cfg["r0"]
    dep = cfg["dependencies_by_level"]
    rows = []
    for n in cfg["structural_capacities"]:
        level = n.bit_length() - 1

        @functools.lru_cache(None)
        def bits(v, l, j):
            # Distinct leaf and internal bits: count lookups separately.
            own = 1 << ((v - 1) * r + j)
            if l == 0:
                return 0, own
            internal, leaves = own, 0
            for a, b in dep[str(l)][j]:
                il, ll = bits(v * 2, l - 1, a)
                ir, lr = bits(v * 2 + 1, l - 1, b)
                internal |= il | ir
                leaves |= ll | lr
            return internal, leaves

        roots = [bits(1, level, j) for j in range(r)]
        bi = bl = 0
        for ii, ll in roots[:base_width]:
            bi |= ii
            bl |= ll
        subset_rows = []
        for mask in range(1 << (r - base_width)):
            ii, ll = bi, bl
            for j in range(r - base_width):
                if mask & (1 << j):
                    ii |= roots[j + base_width][0]
                    ll |= roots[j + base_width][1]
            subset_rows.append((ii.bit_count(), ll.bit_count()))

        # Independently check bitset representation against sets at small size.
        if n == 16:
            @functools.lru_cache(None)
            def explicit(v, l, j):
                out = {(v, j)}
                if l:
                    for a, b in dep[str(l)][j]:
                        out |= explicit(v * 2, l - 1, a)
                        out |= explicit(v * 2 + 1, l - 1, b)
                return frozenset(out)

            for j in range(r):
                nodes = explicit(1, level, j)
                assert sum(v < n for v, _ in nodes) == roots[j][0].bit_count()
                assert sum(v >= n for v, _ in nodes) == roots[j][1].bit_count()

        full = (n - 1) * r
        extras = [(bi | item[0]).bit_count() for item in roots[base_width:]]
        assert len(subset_rows) == 1024
        assert all(i <= full and l <= n * r for i, l in subset_rows)
        assert all(a < base_width and b < base_width
                   for level_deps in dep.values()
                   for channel in level_deps[:base_width] for a, b in channel)
        rows.append({
            "capacity": n,
            "eager_all_internal": full,
            "eager_all_leaf_lookups": n * r,
            "base_internal": bi.bit_count(),
            "base_leaf_lookups": bl.bit_count(),
            "base_plus_one_optional_internal_min": min(extras),
            "base_plus_one_optional_internal_max": max(extras),
            "all_roots_demand_internal": subset_rows[-1][0],
            "all_roots_demand_leaf_lookups": subset_rows[-1][1],
            "subset_count": len(subset_rows),
            "subsets_within_half_eager_internal": sum(i * 2 <= full for i, _ in subset_rows),
            "subsets_by_mask_internal_and_leaf": subset_rows,
        })

    d, v, levels = cfg["D"], cfg["V"], cfg["max_level"]
    h = cfg["router_hidden"]
    router_in = 2 * d + 2 * r + 2
    parameters = {
        "input_embedding": v * r,
        "bilinear_weights_and_biases": levels * r * (p + 1),
        "root_gate_and_evidence_vectors": 2 * r * d,
        "W_q": d * d,
        "vocabulary_head_with_bias": v * d + v,
        "initial_q": d,
        "output_embedding": v * d,
        "GRU_weight_ih_hh_and_two_biases": 6 * d * d + 6 * d,
        "router_with_biases": router_in * h + h + h * r + r,
    }
    inactive = parameters["output_embedding"] + parameters["GRU_weight_ih_hh_and_two_biases"]
    result = {
        "status": "untrained graph enumeration; no accuracy, latency, or model-value parity tests",
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "independent_set_check_capacity": 16,
        "closure_rows": rows,
        "parameter_counts": parameters,
        "parameters_total": sum(parameters.values()),
        "parameters_not_executed_in_one_answer_task": inactive,
        "router_matrix_arithmetic_flops_per_call": 2 * (router_in * h + h * r),
        "vocabulary_matrix_arithmetic_flops_per_answer": 2 * v * d,
        "internal_arithmetic_flops_per_feature": 3 * p,
        "nonlinear_tanh_per_internal_feature": 1,
        "max_capacity_value_cache_bytes_fp32": (2 ** (levels + 1) - 1) * r * 4,
        "omissions_from_cache_byte_number": "validity, tokens, topology, closure bitsets, stacks, activations and allocator overhead",
    }
    (HERE / "accounting_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "checked_capacities": [row["capacity"] for row in rows],
        "all_subsets_per_capacity": 1024,
        "independent_set_check": "passed at capacity 16",
        "parameters_total": result["parameters_total"],
        "parameters_inactive_one_answer_task": inactive,
        "trained": False,
    }))


if __name__ == "__main__":
    run()
