"""Compare automatic Télos Metal dispatch with standalone MLX-LM token generation."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

from benchmark_held_out_moe import EnergyMeter, PROMPTS, alternate, summarize
from telos.inference.generation import TextGenerator
from telos.models.hf_causal import weight_signature


def swapouts():
    stats = subprocess.check_output(["vm_stat"], text=True)
    value = re.search(r"^Swapouts:\s+(\d+)", stats, re.MULTILINE)
    return int(value[1]) if value else None


def benchmark(checkpoint, meter, args):
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    generator, load = meter.measure(lambda: TextGenerator.from_checkpoint(checkpoint))
    engine = getattr(generator.model, "execution_engine", None)
    if (generator.backend, engine) != ("mlx", "mlx-lm"):
        raise RuntimeError(f"Automatic Metal dispatch did not select MLX-LM: {generator.backend}, {engine}")

    prompts = [generator.tokenizer.encode(prompt, add_special_tokens=False).ids for prompt in PROMPTS]
    if generator.bos_id is not None:
        prompts = [[generator.bos_id, *ids] for ids in prompts]

    # Benchmark the same resident weights in both paths. This isolates host
    # decode overhead and avoids requiring a second copy of the larger model.
    model = generator.model.model

    def standalone(ids):
        for token, _ in generate_step(mx.array(ids), model, max_tokens=args.max_tokens):
            yield token

    def telos(ids):
        return generator._mlx_tokens(ids, args.max_tokens, 0.0, 0, 1.0, None, "dynamic")

    runtimes = {"telos_auto_metal": telos, "mlx_lm_metal": standalone}
    if args.include_cpu:
        import torch

        torch.set_num_threads(args.threads)
        cpu = TextGenerator.from_checkpoint(checkpoint, device="cpu")
        cpu.model.model.config.output_router_logits = False
        runtimes["telos_torch_cpu"] = lambda ids: cpu._torch_tokens(
            ids, args.max_tokens, 0.0, 0, 1.0, None, "dynamic",
        )

    def run(runtime):
        outputs, ttft = [], []
        for prompt in prompts:
            started = time.perf_counter()
            tokens = []
            for token in runtime(prompt):
                if not tokens:
                    ttft.append(time.perf_counter() - started)
                tokens.append(token)
                if token in generator.stop_ids:
                    break
            outputs.append(tokens)
        return outputs, statistics.median(ttft)

    first = {}
    for name, runtime in runtimes.items():
        (_, ttft), timing = meter.measure(lambda: run(runtime))
        first[name] = {**timing, "median_ttft_seconds": ttft}

    rows = []
    for index, names in enumerate(alternate(tuple(runtimes), args.pairs)):
        outputs = {}
        for name in names:
            (tokens, ttft), timing = meter.measure(lambda: run(runtimes[name]))
            outputs[name] = tokens
            count = sum(map(len, tokens))
            rows.append({
                "pair": index, "runtime": name, **timing, "tokens": count,
                "median_ttft_seconds": ttft,
                "tokens_per_second": count / timing["seconds"],
                "process_j_per_1000_tokens": timing["process_j"] * 1000 / count,
                "host_gpu_j_per_1000_tokens": timing["host_gpu_j"] * 1000 / count,
                "token_ids_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            })
        for row in rows[-len(names):]:
            row["exact_prompts_vs_mlx_lm"] = sum(
                left == right for left, right in zip(outputs[row["runtime"]], outputs["mlx_lm_metal"], strict=True)
            )
    return {"engine": engine, "auto_load": load, "first_round": first, "rows": rows, "median": summarize(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", default=5, type=int)
    parser.add_argument("--max-tokens", default=48, type=int)
    parser.add_argument("--include-cpu", action="store_true")
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if min(args.pairs, args.max_tokens, args.threads) < 1:
        parser.error("pairs, max-tokens and threads must be positive")

    root = args.checkpoint
    weights = root / "model.safetensors"
    if not weights.is_file():
        weights = root / "model.safetensors.index.json"
    report = {
        "source": args.source, "revision": args.revision, "weight_sha256": weight_signature(weights),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "pairs": args.pairs,
        "energy_scope": "macOS process energy and IOReport host CPU/GPU, reported separately",
        "prompts": list(PROMPTS), "token_budget_per_prompt": args.max_tokens,
        "swapouts_before": swapouts(),
    }
    with tempfile.TemporaryDirectory(prefix="telos-unseen-metal-meter-") as folder:
        report.update(benchmark(root, EnergyMeter(Path(folder)), args))
    report["swapouts_after"] = swapouts()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
