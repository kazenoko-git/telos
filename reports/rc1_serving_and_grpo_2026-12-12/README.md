# Télos rc1 streaming and external GRPO

## Loopback streaming on Apple M5 Pro

Télos commit `a77ec6f9` for the serving changes, MLX 0.32.5 and MLX-LM
0.32.2, with TF32 disabled and the machine on AC in High Power mode. Each
server ran in a separate process. Each load used three waves of one, four, or
eight requests with 4 ms between arrivals, mixed prompt lengths, greedy
decoding, and a 24-token cap. A warm-up request ran before timing. Each
request used a fresh HTTP connection.

Both checkpoints use the same upstream Metal model implementation behind
their respective serving paths. The comparison includes HTTP, tokenization,
scheduling, generation and detokenization. Time to first text measures the
first nonempty SSE chunk at the client. Host GPU energy comes from IOReport
and includes background GPU activity. The ratios below describe this
machine and workload. GPU joules do not include the rest of the machine or
express a dollar cost.

| Model | Clients per wave | Output tok/s Télos / MLX-LM | Median first text ms Télos / MLX-LM | p95 complete ms Télos / MLX-LM | Host GPU J/1k tokens Télos / MLX-LM | Exact response matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyMoE | 1 | 641.5 / 449.2 | 8.7 / 11.5 | 37.5 / 56.2 | 12.00 / 12.84 | 3/3 |
| TinyMoE | 4 | 706.4 / 657.3 | 14.1 / 58.0 | 135.7 / 166.6 | 11.06 / 12.19 | 12/12 |
| TinyMoE | 8 | 693.1 / 1204.5 | 23.6 / 58.6 | 277.6 / 159.4 | 10.91 / 7.47 | 24/24 |
| OLMoE 4-bit | 1 | 135.2 / 117.9 | 29.4 / 39.1 | 276.5 / 310.7 | 103.35 / 141.57 | 3/3 |
| OLMoE 4-bit | 4 | 204.8 / 198.0 | 81.7 / 189.8 | 473.7 / 660.3 | 98.62 / 83.92 | 10/12 |
| OLMoE 4-bit | 8 | 206.1 / 297.0 | 141.6 / 240.0 | 933.1 / 669.0 | 99.54 / 73.31 | 18/24 |

The exact response check compares assembled text, both token counts, and
finish reason. All prompt and completion counts and finish reasons matched.
OLMoE differences include leading spaces and different text. In a second
OLMoE run with serial controls, each of Télos's 36 prompts produced the same
text in its loaded and serial runs. MLX-LM matched its own serial text in
33/36 requests. The two serial paths matched on 29/36 prompts, so cross-server
text differences also occur in serial requests. The results contain HTTP
text and usage fields. Raw token-ID parity was measured separately in the
[Metal inference benchmark](../unseen_moe_metal_2026-12-11/README.md).

At load eight Télos had visible overlap in 84/84 stream pairs for both
models, meaning the later stream produced text before the earlier one
finished. The single Télos inference worker interleaves requests. MLX-LM
achieved higher aggregate throughput and lower GPU energy per token at that
load. At load four the OLMoE speed ordering changed in the serial-control
run, whose measured load results were 211.0 vs 241.5 tok/s. Treat close speed
results as workload- and run-sensitive.

[Raw TinyMoE trials](tinymoe.json) · [Raw OLMoE trials](olmoe.json) ·
[OLMoE repeat with serial controls](olmoe-serial-control.json)

To reproduce, install the MLX, MLX-LM and server dependencies and download
the same [TinyMoE revision](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained/tree/0c1d097c964b949bc0092fa8e99c88c325421167)
and [OLMoE revision](https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-4bit/tree/23511b9407e0d69bebdcb091ef5353a59f464a99).
Run the following from the repository root, adding `--serial-controls` to
replay every concurrent prompt serially after each server's measured waves.

```sh
PYTHONPATH="$PWD" MLX_ENABLE_TF32=0 python scripts/benchmark_rc1_serving.py /path/to/tiny-moe /tmp/tinymoe.json
PYTHONPATH="$PWD" MLX_ENABLE_TF32=0 python scripts/benchmark_rc1_serving.py /path/to/olmoe /tmp/olmoe.json --order mlx-lm telos --serial-controls
```

## Post-training and evaluation

Stock Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`
ran two Metal GRPO rollout batches with rank-4 query/value LoRA, two prompts
per batch, four completions per prompt and a five-token completion cap. A
local Python reward exercised custom reward loading and returned a scalar
based on the completion's characters. The result contained 56 nonzero LoRA B
tensors, and all 112 adapter tensors matched exactly after resuming from
step one. The resumed checkpoint loaded and generated text. The reward was
chosen to exercise policy updates. This run gives no evidence about model
quality or competitive GRPO throughput.

The offline `document512` reference replay completed. A separate live
two-case Qwen3 smoke run through the MLX-LM evaluation adapter scored 0/2
direct QA, 1/2 extraction, and 1/2 calculator. Each track completed both
cases.

CUDA QLoRA and GRPO comparisons against Unsloth and TRL, multi-GPU runs
against Axolotl and TorchTitan, and GPU serving comparisons against vLLM
and SGLang need a matched hardware run. Local PyTorch reported zero CUDA
devices. This pass includes no GPU rental cost or competitive CUDA result.
