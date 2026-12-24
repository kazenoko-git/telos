"""Benchmark a pinned real Mixtral checkpoint and a new objective on its embeddings."""

import argparse
import ctypes
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
from safetensors import safe_open
import torch


PROMPTS = (
    "The names of the planets are",
    "A simple way to grow basil is",
    "In a small town by the river,",
    "An important reason for wearing a seat belt is",
)


class EnergyMeter:
    """Read system CPU/GPU energy counters on an Apple Silicon host."""

    def __init__(self, folder):
        tool = folder / "apple_energy.dylib"
        source = Path(__file__).with_name("benchmarking") / "apple_energy.c"
        subprocess.run(["clang", "-dynamiclib", str(source), "-framework", "CoreFoundation",
                        "-lIOReport", "-o", str(tool)], check=True)
        self.library = ctypes.CDLL(str(tool))
        self.read = self.library.telos_energy_joules
        self.read.argtypes = [ctypes.POINTER(ctypes.c_double)] * 2
        self.read.restype = ctypes.c_int
        self.read_process = self.library.telos_process_energy_joules
        self.read_process.argtypes = [ctypes.POINTER(ctypes.c_double)]
        self.read_process.restype = ctypes.c_int

    def sample(self):
        cpu, gpu, process = (ctypes.c_double() for _ in range(3))
        if self.read(ctypes.byref(cpu), ctypes.byref(gpu)) or self.read_process(ctypes.byref(process)):
            raise RuntimeError("Required energy counters are unavailable")
        return cpu.value, gpu.value, process.value

    def measure(self, function):
        before = self.sample()
        start = time.perf_counter()
        value = function()
        elapsed = time.perf_counter() - start
        after = self.sample()
        cpu, gpu, process = (last - first for first, last in zip(before, after, strict=True))
        if min(cpu, gpu, process) < 0:
            raise RuntimeError("Energy counter reset during the benchmark")
        return value, {"seconds": elapsed, "host_cpu_counter_j": cpu,
                       "host_gpu_j": gpu, "process_j": process}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def alternate(names, count):
    for index in range(count):
        ordered = names[index % len(names):] + names[:index % len(names)]
        yield ordered if index % 2 == 0 else ordered[::-1]


def moe_benchmark(checkpoint, meter, pairs, max_tokens):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from transformers import GenerationConfig
    from telos.inference.generation import TextGenerator

    (mlx_model, mlx_tokenizer), mlx_load = meter.measure(lambda: load(str(checkpoint)))
    generator, torch_load = meter.measure(lambda: TextGenerator.from_checkpoint(checkpoint, device="cpu"))
    hf_model = generator.model.model
    # Router auxiliary losses are training telemetry. Omit them from both
    # inference paths, leaving routed expert computation and logits intact.
    hf_model.config.output_router_logits = False
    prompts = [[generator.bos_id, *generator.tokenizer.encode(prompt, add_special_tokens=False).ids]
               for prompt in PROMPTS]
    eos = sorted(generator.stop_ids)
    sampler = make_sampler(temp=0.0)

    def telos(ids):
        result = []
        for token in generator._torch_tokens(ids, max_tokens, 0, 0, 1, None, "dynamic"):
            result.append(token)
            if token in eos:
                break
        return result

    def transformers(ids):
        generation = GenerationConfig(
            max_new_tokens=max_tokens, do_sample=False, use_cache=True, eos_token_id=eos,
            pad_token_id=eos[0],
        )
        tokens = torch.tensor([ids])
        with torch.inference_mode():
            output = hf_model.generate(
                tokens, generation_config=generation, attention_mask=torch.ones_like(tokens),
                use_cache=True, bos_token_id=generator.bos_id,
            )
        return output[0, len(ids):].tolist()

    def mlx_lm(ids):
        return [result.token for result in stream_generate(
            mlx_model, mlx_tokenizer, ids, max_tokens=max_tokens, sampler=sampler,
        )]

    runtimes = {"telos_torch_cpu": telos, "transformers_cpu": transformers, "mlx_lm_metal": mlx_lm}
    cold = {}
    for name, function in runtimes.items():
        tokens, cold[name] = meter.measure(lambda: function(prompts[0]))
        cold[name]["tokens"] = len(tokens)
    rows = []
    for index, names in enumerate(alternate(tuple(runtimes), pairs)):
        outputs = {}
        for name in names:
            function = runtimes[name]
            values, timing = meter.measure(lambda: [function(prompt) for prompt in prompts])
            outputs[name] = values
            tokens = sum(map(len, values))
            rows.append({"pair": index, "runtime": name, **timing, "tokens": tokens,
                         "tokens_per_second": tokens / timing["seconds"],
                         "process_j_per_1000_tokens": timing["process_j"] * 1000 / tokens,
                         "host_gpu_j_per_1000_tokens": timing["host_gpu_j"] * 1000 / tokens})
        reference = outputs["transformers_cpu"]
        for row in rows[-len(names):]:
            paired = outputs[row["runtime"]]
            row["exact_prompts_vs_transformers"] = sum(a == b for a, b in zip(paired, reference, strict=True))
            row["token_ids_sha256"] = hashlib.sha256(json.dumps(paired).encode()).hexdigest()
    return {"load": {"telos_torch_cpu": torch_load, "mlx_lm_metal": mlx_load},
            "first_request": cold, "prompts": list(PROMPTS), "token_budget_per_prompt": max_tokens, "rows": rows}


def custom_benchmark(checkpoint, meter, pairs, steps):
    import mlx.core as mx
    from telos.models.torch_autotune import tune_torch

    # Optimize a new neighborhood objective on the trained MoE's actual input
    # embeddings. The same dense trainable projection and data feed every backend.
    tokenizer_path = str(checkpoint / "tokenizer.json")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(tokenizer_path)
    ids = [index for prompt in PROMPTS for index in tokenizer.encode(prompt, add_special_tokens=False).ids]
    ids = (ids * (256 // len(ids) + 1))[:256]
    with safe_open(checkpoint / "model.safetensors", framework="np") as file:
        data = file.get_tensor("model.embed_tokens.weight")[ids].copy()
    initial = np.random.default_rng(8031).normal(0, 0.1, (data.shape[1], 96)).astype(np.float32)
    x = torch.from_numpy(data)
    weight = torch.from_numpy(initial).requires_grad_(True)
    mlx_x, mlx_weight = mx.array(data), mx.array(initial)

    def objective(value, projection):
        latent = (value @ projection).tanh()
        adjacent = latent[1:] * latent[:-1]
        local_weight = torch.sigmoid((latent[2:] - latent[:-2]).square().mean(axis=-1))
        return (adjacent[:-1].sum(axis=-1).square() * local_weight).mean() + 0.03 * latent.square().mean()

    def mlx_objective(projection):
        latent = mx.tanh(mlx_x @ projection)
        adjacent = latent[1:] * latent[:-1]
        local_weight = mx.sigmoid(mx.mean(mx.square(latent[2:] - latent[:-2]), axis=-1))
        return mx.mean(mx.square(mx.sum(adjacent[:-1], axis=-1)) * local_weight) + 0.03 * mx.mean(mx.square(latent))

    def torch_call(function):
        loss = function(x, weight)
        return loss, torch.autograd.grad(loss, weight)[0]

    # Compile the direct baseline first. The report labels Télos tuning as
    # cache-warm because these candidates lower the same Torch program.
    def prepare_inductor():
        function = torch.compile(objective, fullgraph=True)
        torch_call(function)
        return function

    def prepare_mlx():
        function = mx.compile(mx.value_and_grad(mlx_objective))
        mx.eval(*function(mlx_weight))
        return function

    inductor, inductor_setup = meter.measure(prepare_inductor)
    (selected, plan), telos_setup = meter.measure(lambda: tune_torch(
        objective, (x, weight), parameters=(weight,), expected_runs=steps * pairs,
    ))
    mlx_compiled, mlx_setup = meter.measure(prepare_mlx)

    def mlx_call():
        value = mlx_compiled(mlx_weight)
        mx.eval(*value)
        return value

    calls = {"telos_auto_cpu": lambda: torch_call(selected), "torch_eager_cpu": lambda: torch_call(objective),
             "torch_inductor_cpu": lambda: torch_call(inductor), "mlx_compiled_metal": mlx_call}
    reference = torch_call(objective)

    def array(value):
        return value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    for execute in calls.values():
        for observed, expected in zip(execute(), reference, strict=True):
            np.testing.assert_allclose(array(observed), array(expected), rtol=5e-4, atol=1e-6)

    rows = []
    for index, names in enumerate(alternate(tuple(calls), pairs)):
        for name in names:
            execute = calls[name]

            def run():
                for _ in range(steps):
                    execute()

            _, timing = meter.measure(run)
            rows.append({"pair": index, "runtime": name, **timing, "steps": steps,
                         "steps_per_second": steps / timing["seconds"],
                         "process_j_per_1000_steps": timing["process_j"] * 1000 / steps,
                         "host_gpu_j_per_1000_steps": timing["host_gpu_j"] * 1000 / steps})
    return {"setup": {"torch_inductor_cpu": inductor_setup, "telos_auto_cpu_cache_warm": telos_setup,
                      "mlx_compiled_metal": mlx_setup}, "plan": asdict(plan), "rows": rows}


def summarize(rows):
    return {name: {key: statistics.median(row[key] for row in rows if row["runtime"] == name)
                   for key in rows[0] if key not in ("pair", "runtime", "token_ids_sha256")}
            for name in dict.fromkeys(row["runtime"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--revision", required=True, help="Pinned source checkpoint revision for provenance")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", default=5, type=int)
    parser.add_argument("--max-tokens", default=48, type=int)
    parser.add_argument("--steps", default=512, type=int)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if min(args.pairs, args.max_tokens, args.steps, args.threads) < 1:
        parser.error("pairs, max-tokens, steps and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    import mlx_lm
    import transformers

    report = {"revision": args.revision, "weight_sha256": sha256(args.checkpoint / "model.safetensors"),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "torch": torch.__version__, "mlx": version("mlx"), "mlx_lm": mlx_lm.__version__,
              "transformers": transformers.__version__, "pairs": args.pairs, "torch_threads": args.threads,
              "energy_scope": ("macOS proc_pid_rusage V6 process energy and IOReport host CPU/GPU counters; "
                               "host GPU includes background activity. Counters are reported separately.")}
    with tempfile.TemporaryDirectory(prefix="telos-bench-meter-") as folder:
        meter = EnergyMeter(Path(folder))
        for name, run in (("moe", lambda: moe_benchmark(args.checkpoint, meter, args.pairs, args.max_tokens)),
                          ("custom", lambda: custom_benchmark(args.checkpoint, meter, args.pairs, args.steps))):
            report[name] = run()
            report[name]["median"] = summarize(report[name]["rows"])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
