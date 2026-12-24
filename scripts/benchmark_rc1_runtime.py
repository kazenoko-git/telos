"""Paired local tests of frozen Télos runtime paths on held-out model fixtures."""

import argparse
import asyncio
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import httpx
from safetensors.torch import load_file
import torch

from telos.data.tokenizer import load_tokenizer
from telos.inference.generation import TextGenerator
from telos.inference.server import create_app


def custom_model(directory, config, *, dtype=None):
    from transformers import MistralForCausalLM

    model = MistralForCausalLM.from_pretrained(directory, local_files_only=True)
    model.model.layers[0].self_attn.q_proj.register_forward_hook(
        lambda _module, _args, output: torch.tanh(output) + output * 0.125,
    )
    return model if dtype is None else model.to(dtype=dtype)


def reward(_record, completion):
    return float(sum(map(ord, completion)) % 11)


def write_fixtures(root):
    from transformers import MistralConfig, MistralForCausalLM, OPTConfig, OPTForCausalLM

    tokenizer = load_tokenizer()
    vocab = tokenizer.get_vocab_size()
    torch.manual_seed(9173)
    opt = OPTForCausalLM(OPTConfig(
        vocab_size=vocab, hidden_size=48, ffn_dim=96, word_embed_proj_dim=48,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=128,
        dropout=0.0, attention_dropout=0.0, eos_token_id=None,
    ))
    mistral = MistralForCausalLM(MistralConfig(
        vocab_size=vocab, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        head_dim=12, eos_token_id=None,
    ))
    for name, model in (("opt", opt), ("custom", mistral)):
        folder = root / name
        model.save_pretrained(folder)
        tokenizer.save(str(folder / "tokenizer.json"))
    (root / "sft.jsonl").write_text("".join(json.dumps({
        "prompt": "Write one sentence about " + word, "response": "It is worth studying.",
    }) + "\n" for word in ("coffee", "rivers", "forests", "apples")))
    (root / "grpo.jsonl").write_text('{"prompt":"What grows in the garden?"}\n')


def run_training(root, task, candidate, trial):
    model = "custom" if task == "custom_sft" else "opt"
    folder = root / f"{task}-{trial}-{int(candidate)}"
    env = {
        **os.environ, "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
        "TORCHINDUCTOR_COMPILE_THREADS": "1", "TORCHINDUCTOR_CACHE_DIR": str(folder / "compiler"),
        "PYTHONPATH": str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    args = [
        sys.executable, "-m", "telos", "posttrain", "--checkpoint", str(root / model),
        "--data", str(root / ("grpo.jsonl" if task == "grpo" else "sft.jsonl")),
        "--output", str(folder), "--hardware", "cpu", "--finetune", "lora", "--max-length", "32",
        "--batch-size", "1", "--lora-rank", "4", "--max-steps", "6" if task == "grpo" else "4",
        "--save-every", "0",
    ]
    if task == "custom_sft":
        args.extend(("--model-factory", "benchmark_rc1_runtime:custom_model"))
    if task == "grpo":
        args.extend(("--method", "grpo", "--reward", "benchmark_rc1_runtime:reward",
                     "--group-size", "4", "--max-new-tokens", "8"))
        if not candidate:
            args.append("--no-external-rollout-cache")
    else:
        # Keep padding and loss identical in the baseline and tuned runs.
        args.extend(("--padding", "fixed", "--objective", "benchmark_rc1_runtime:objective"))
        if candidate:
            args.append("--autotune-external")
    start = time.perf_counter()
    result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=150)
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    plan = folder / "execution-plan.json"
    return {
        "elapsed_seconds": elapsed,
        "plan": json.loads(plan.read_text()) if plan.is_file() else None,
    }, load_file(folder / "model.adapter.safetensors")


def objective(logits, labels):
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100)


async def serve_trial(generator, active):
    cohorts = []
    collect_batch = generator.collect_greedy_batch

    def observe(streams):
        cohorts.append(len(streams))
        return collect_batch(streams)

    generator.collect_greedy_batch = observe
    try:
        return await _serve_requests(generator, active, cohorts)
    finally:
        generator.collect_greedy_batch = collect_batch


async def _serve_requests(generator, active, cohorts):
    app = create_app(generator, max_active_requests=active)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local",
    ) as client:
        await client.post("/v1/completions", json={"prompt": "Warmup", "max_tokens": 2})
        started = time.perf_counter()

        async def request(index):
            reply = await client.post("/v1/completions", json={
                "prompt": f"Give a brief description of plant {index}.", "max_tokens": 16,
            })
            reply.raise_for_status()
            return reply.json()["choices"][0]["text"], float(reply.headers["x-telos-ttft-ms"])

        results = await asyncio.gather(*(request(index) for index in range(8)))
    timings = sorted(ttft for _, ttft in results)
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "p95_ttft_ms": timings[math.ceil(len(timings) * 0.95) - 1],
        "batched_cohorts": cohorts,
    }, [text for text, _ in results]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"]].append(row)
    result = {}
    for mode, entries in groups.items():
        elapsed = statistics.median(row["elapsed_seconds"] for row in entries)
        result[mode] = {
            "median_seconds": elapsed,
            "modeled_usd_at_1_per_hour": elapsed / 3600,
            "median_p95_ttft_ms": (
                statistics.median(row["p95_ttft_ms"] for row in entries) if "p95_ttft_ms" in entries[0] else None
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workload", choices=("unseen_sft", "custom_sft", "grpo", "serve"), action="append")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__, "device": "cpu", "pairs": args.pairs,
        "cost_method": "Runtime multiplied by an illustrative USD 1/hour; no billed or energy measurement",
        "workloads": {},
    }
    with TemporaryDirectory(prefix="telos-runtime-") as temp:
        root = Path(temp)
        write_fixtures(root)
        for task in (args.workload or ("unseen_sft", "custom_sft", "grpo", "serve")):
            generator = TextGenerator.from_checkpoint(root / "opt", device="cpu") if task == "serve" else None
            rows = []
            for pair in range(args.pairs):
                outputs = {}
                for candidate in ((False, True) if pair % 2 == 0 else (True, False)):
                    mode = "candidate" if candidate else "baseline"
                    if generator is None:
                        metrics, outputs[mode] = run_training(root, task, candidate, pair)
                    else:
                        metrics, outputs[mode] = asyncio.run(serve_trial(generator, 8 if candidate else 1))
                    rows.append({"pair": pair, "mode": mode, **metrics})
                reference, candidate = outputs["baseline"], outputs["candidate"]
                if task == "serve":
                    parity = reference == candidate
                else:
                    parity = reference.keys() == candidate.keys() and all(
                        torch.allclose(reference[key], candidate[key], rtol=1e-4, atol=1e-6)
                        for key in reference
                    )
                for row in rows[-2:]:
                    row["parity"] = parity
            results["workloads"][task] = {"summary": summarize(rows), "trials": rows}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
