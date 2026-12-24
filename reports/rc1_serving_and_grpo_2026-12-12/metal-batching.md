# Continuous Metal batching

`telos serve --metal-batching` admits compatible greedy SSE streams into one
Metal decode batch. The scheduler admits new streams during decode and uses the
same text decoder, stop handling, and usage accounting as serial generation.
Sampling and incompatible cache types use the existing path.

Three waves per load, greedy 24-token cap, 4 ms between arrivals, same pinned
checkpoints and M5 Pro as the [earlier serving run](README.md). MLX-LM ran first
in the results below. Throughput includes HTTP. First text and complete times
are measured at the client. IOReport measures system GPU energy including
background GPU activity.

| Model | Clients | Output tok/s Télos / MLX-LM | First text ms Télos / MLX-LM | GPU J/1k tokens Télos / MLX-LM | HTTP response match | Télos batch vs serial token IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyMoE | 1 | 623.9 / 484.3 | 10.1 / 11.3 | 12.51 / 11.64 | 3/3 | 3/3 |
| TinyMoE | 4 | 1024.8 / 759.5 | 27.3 / 53.4 | 6.80 / 11.25 | 12/12 | 12/12 |
| TinyMoE | 8 | 1443.1 / 1297.7 | 42.0 / 49.8 | 7.66 / 7.11 | 24/24 | 24/24 |
| OLMoE 4-bit | 1 | 190.4 / 171.4 | 34.6 / 33.7 | 101.18 / 101.74 | 3/3 | 3/3 |
| OLMoE 4-bit | 4 | 269.5 / 246.2 | 101.1 / 185.3 | 85.06 / 82.72 | 8/12 | 10/12 |
| OLMoE 4-bit | 8 | 353.6 / 312.4 | 170.1 / 229.5 | 71.93 / 74.00 | 18/24 | 24/24 |

TinyMoE repeated the eight-client throughput lead with Télos running first
(1450.1 vs 1273.6 tok/s). TinyMoE used more GPU energy per token at eight
clients in both run orders. OLMoE used 2.8% less at eight clients in the
reported run. Keep Metal batching opt-in because two four-client OLMoE
requests diverged from Télos’s own serial token IDs. Cross-server HTTP
matching also includes tokenizer and text-decoder behavior.

```sh
export PYTHONPATH="$PWD" MLX_ENABLE_TF32=0
python scripts/benchmark_rc1_serving.py /path/to/checkpoint /tmp/serving.json --metal-batching --order mlx-lm telos --serial-controls
python scripts/benchmark_rc1_batch_tokens.py /tmp/serving.json /tmp/token-parity.json
```

External Torch GRPO now accepts `--autotune-external` for the policy loss.
The probe checks loss and gradients and weighs compilation time against
projected savings. The reward callback and rollouts stay outside the probe.
The CPU regression test exercised both the ordinary and tuned paths.
