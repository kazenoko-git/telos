# Inference with the Télos CLI

The detailed reference for `telos generate`, `telos download` and the Python `TextGenerator`, including external checkpoints and Flash-MoE on Apple Silicon. For serving over HTTP, see [hosting](hosting.md); for every flag, run `telos generate --help`.

## Generating text

```bash
telos generate --checkpoint checkpoints/ar-sft --prompt "Explain Lagrange interpolation." \
  --max-new-tokens 128 --temperature 0.7 --top-p 0.9 --seed 42 --stream
```

Use `--prompt-file -` to read from stdin. Output contains only the continuation. Generation is greedy by default. Repeat `--stop` to stop on multiple strings. Generation stops at the checkpoint's context limit, and an overlong prompt raises an error.

Telos resolves the tokenizer from checkpoint metadata. New post-training exports include `tokenizer.json`. For an older checkpoint with a moved custom tokenizer, supply its JSON with `--tokenizer`. Use `--config` for weights exported without the original architecture metadata. Post-trained checkpoints prepend BOS by default, and `--bos` and `--no-bos` override that choice.

```python
from telos.inference import TextGenerator

generator = TextGenerator.from_checkpoint("checkpoints/ar-sft")
for chunk in generator.stream("Explain Lagrange interpolation.", max_new_tokens=128):
    print(chunk, end="", flush=True)
```

Use `generator.generate(...)` to collect the continuation into a string. Inference supports native causal models and raw-text prompts. PyTorch offers reserved KV storage with `--cache static`. Both backends support `--cache dynamic` and `--cache off` for comparisons.

On MLX, `telos generate` can also read full-attention Qwen3 Safetensors checkpoints with dense or MLX affine-quantized weights, including Ternary Bonsai 4B 2-bit. Point `--checkpoint` at a directory with `config.json`, `tokenizer.json`, and the weights. Use `--context-length` to select a smaller context window. Quantized projections operate on the original packed weights.

## Flash-MoE on Apple Silicon

Native Qwen3-MoE and LFM2.5-8B-A1B (`lfm2_moe`) support expert-major MLX Safetensors, including sharded files. `telos generate` and `telos serve` estimate weight, model-state, and workspace requirements before loading the weights. If a resident run exceeds the estimated RAM budget, Telos reads routed experts from the checkpoint as needed. The expert cache uses available budget up to 1 GiB for LFM and 512 MiB for Qwen3-MoE. During decode, LFM's per-layer cache uses access frequency within the current request to decide which experts to keep. Expert reads are read-only. KV and LFM short-convolution state stay in RAM. SSD mode requires dynamic KV caching and disables cross-request prefix retention. LFM also disables cross-request prefix retention in resident mode because its convolution state contains only a short tail.

## Downloading checkpoints

`telos download OWNER/MODEL` downloads Safetensors and their companion files into `~/.cache/telos/models/OWNER/MODEL/COMMIT` and prints the local path. Use `--revision` to select a branch, tag, or commit, `--cache-dir` to choose another storage root, and `--dry-run` to see the download size before fetching weights. `--metadata-only` downloads configuration, tokenizer files, and the shard index for inspection. Downloading a checkpoint does not load it or establish native inference support.

```bash
telos download mlx-community/Inkling-2-Mini-4bit --metadata-only
telos download mlx-community/Qwen3.5-35B-A3B-4bit --metadata-only
telos download mlx-community/gemma-4-26b-a4b-4bit --metadata-only
```

The pinned Inkling 2 Mini MLX conversion supports native text inference with `telos generate` and `telos serve`. Its repeated layers share weights and use separate KV and convolution state for each pass. The resident and SSD paths have been checked on tiny fixtures. The Qwen 3.5 MoE and Gemma 4 checkpoints are candidates for future native loaders.

For native Inkling 2 in SSD mode, pass `--ssd-profile profile.json` to `telos generate` to record prefill and decode timings. `ssd_wait_seconds` sums synchronous reads and time waiting on unfinished asynchronous reads. `mlx_eval_wall_seconds` measures host wall time at existing model evaluation and sampling calls, including dispatch and synchronization overhead. SSD wait excludes reads that finish in the background. The report also records expert-cache hits, misses, and logical packed bytes read.

The default context for these MoE models is at most 2,048 tokens. Use `--context-length` and `--memory-budget-mib` to request a different context or a lower RAM ceiling. The budget is an admission estimate. Telos rejects requests that cannot reserve room for resident weights, generation state, and one expert, and checks macOS memory pressure and cumulative swap-outs during expert reads. In `telos serve`, `/health` reports `weight_storage` as `resident` or `ssd_experts`. Dense architectures and other MoE formats use their existing loader support.

LFM2.5 partitions equal-size expert banks by layer when the cache can hold at least one expert per routed layer. Its SSD path reuses read-only file descriptors and staging buffers within each request. For single-token steps it queues only router-selected misses, using up to four readers and 24 MiB of asynchronous staging.
