# Unseen MoE Metal dispatch

With the Apple Silicon MLX extra installed, Télos keeps its native loaders for
models it already supports and selects the MLX-LM Metal engine for eligible
external models. It uses the engine's installed registry and disables
checkpoint-supplied Python. Neither benchmark needed a Télos model-family
registration or a model-specific patch.

Two released checkpoints exercised different architectures. TinyMoE uses
Mixtral and FP32 weights. OLMoE uses its own architecture and affine 4-bit
weights. Both were outside the native Télos MLX registry. [TinyMoE weights and model card](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained) · [Pinned OLMoE 4-bit weights](https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-4bit/tree/23511b9407e0d69bebdcb091ef5353a59f464a99)

## Paired results

M5 Pro, on AC power, Télos `0e8fd46`, MLX 0.32.5, MLX-LM 0.32.2.
Five alternating rounds used four identical raw prompts at up to 48 greedy
tokens per prompt. TF32 was disabled. The standalone and Télos Metal paths
share the same resident weights and execute the same MLX-LM kernel path.
This isolates dispatch and token-loop overhead. It does not compare
independent Metal implementations.

| Model | Runtime | Tokens/s | Process J per 1,000 tokens | Host GPU J per 1,000 tokens | Exact prompts |
| --- | --- | ---: | ---: | ---: | ---: |
| TinyMoE | Télos auto Metal | 831.09 | 8.196 | 6.553 | 20/20 |
| TinyMoE | Standalone MLX-LM | 843.33 | 8.163 | 7.798 | reference |
| TinyMoE | Télos Torch CPU | 365.10 | 11.146 | 7.699 | 20/20 |
| OLMoE 4-bit | Télos auto Metal | 250.07 | 12.858 | 69.318 | 20/20 |
| OLMoE 4-bit | Standalone MLX-LM | 249.70 | 12.801 | 69.530 | reference |

TinyMoE's automatic path delivered 98.5% of standalone throughput and was
2.28× as fast as the same-run CPU path. It used 26.5% less measured process
energy per token than the CPU path. OLMoE throughput and process energy were
within 1% of standalone. The machine recorded no additional swapouts in
either benchmark.

Process joules come from macOS `proc_pid_rusage`. The system GPU column comes
from IOReport and includes background GPU activity. The columns have different
attribution boundaries. No wall-plug measurement or billable compute was
used.

Quantized OLMoE exposed an ABI mismatch with the previous MLX 0.32.2 lock.
The bridge now checks compatibility before loading quantized weights, and
the optional dependency and lock resolve to the tested implementation.
[MLX gather_qmm signature](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.gather_qmm.html)

[TinyMoE raw trials](tinymoe.json) · [OLMoE raw trials](olmoe.json)

## Reproduction

Install the optional MLX-LM dependencies, download the pinned local
Safetensors checkpoints, and run from the repository root:

```sh
PYTHONPATH="$PWD" MLX_ENABLE_TF32=0 .venv/bin/python scripts/benchmark_unseen_metal.py \
  /path/to/checkpoint --source OWNER/MODEL --revision SHA --output /tmp/telos-metal-results.json
```

Add `--include-cpu` for an unquantized checkpoint to measure the
Transformers path on the same machine.
