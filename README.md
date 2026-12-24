# télos (τέλος)

<p align="center">
  <img src="logos/telos_logo.png" alt="Télos logo" width="300">
</p>

<p align="center">
  <a href="https://telos.wingit.tech"><strong>telos.wingit.tech</strong></a>
  · <a href="https://github.com/kazenoko-git/telos">GitHub</a>
  · <a href="https://pypi.org/project/telos-ml/">PyPI</a>
</p>

**Build, train, fine-tune, test and serve language models in one place.** Télos is a desktop app and a command line over the same engine. Design a model from blocks, prepare data, pretrain it or fine-tune one you have, compare it with other models question by question, then chat with it or serve it. It runs on Apple Silicon (MLX), NVIDIA GPUs (PyTorch/CUDA), Google Cloud TPUs ([TorchTPU](docs/torchtpu.md)) and the CPU.

## Télos Desktop

A native app for the whole workflow, made so that everything you need for a step is in front of you and nothing else is. Each workspace opens in its own tab, like a browser.

| Workspace | What you do there |
| :--- | :--- |
| **Blueprints** | Design an architecture from blocks: drag operators onto a canvas, connect them, see each tensor's shape and the parameter count, then train it on a sample dataset in seconds. Code and graph views edit the same Blueprint. |
| **Datasets** | Search Hugging Face, preview rows before anything downloads, or pick your own files, then turn the text into tokens with a standard or newly trained tokenizer. |
| **Training** | Pretrain a language model, or fine-tune one in four steps (start from, teach it with, how it learns, how long). Choose between copying the answers (SFT), preferring the better answer (DPO), rewards (GRPO) or learning from a teacher, with LoRA or full weights. The same prompts are answered before and after training, so you see what changed. Training can also run on Modal, Lightning AI or Hugging Face GPUs. |
| **Playground** | Chat with up to three models side by side, with the speed of each reply. |
| **Evaluation** | Compare models on bundled tests (maths, science, Python, reading documents): your checkpoints, Hugging Face models or any OpenAI-compatible address. A table ranks them, and every question shows what was wanted and each model's answer. |
| **Benchmarks** and **Verification** | Measure training speed on your hardware, and check that the install works. |
| **Runs** | Every job from every tab, with its charts, settings and outputs. Pick up to four runs to overlay their curves and see only the settings and results that differ. |
| **Library** | Every model, adapter, dataset and result in the workspace, each with the run that made it and what you can do with it next. |
| **Serve**, **Endpoints** and **Accounts** | Serve a model over an OpenAI-compatible API, reserve a hosted endpoint, and see which services you are signed in to. |

Every engine option is still there: each form ends with **More options**, generated from the command's own flags, grouped and searchable. A research assistant panel can use the ChatGPT (Codex), Claude or Gemini command-line tools you already have. Dark mode, a compact layout and small windows are supported.

### Run it

Télos Desktop is a [Tauri](https://tauri.app) app and runs from a source checkout. It is built and tested on macOS. You need Python 3.10 or newer and a [Rust toolchain](https://rustup.rs).

```bash
git clone https://github.com/kazenoko-git/telos.git
cd telos
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mlx,serve]"
```

```bash
cargo build --locked --manifest-path desktop/src-tauri/Cargo.toml
```

```bash
mkdir -p ~/my-telos-project
telos desktop --workspace ~/my-telos-project
```

Leave out `mlx` on a computer without Apple Silicon. The workspace folder holds your data, checkpoints, results and run history; without `--workspace`, the app uses the folder you run it from. See the [Architecture Studio guide](docs/blueprints.md) for Blueprints in depth.

## Command line

Everything the app does, the `telos` command does too.

```bash
pip install --upgrade telos-ml           # add [mlx] on Apple Silicon, [serve] for telos serve
```

Prepare a corpus and pretrain a small autoregressive model:

```bash
telos dataprep --corpus ./my_text_or_code --output data/corpus.bin
telos pretrain --paradigm ar --params 50M --tokens 300M --data data/corpus.bin \
  --checkpoint-dir checkpoints/ar
```

Fine-tune it. SFT records hold `prompt` and `response`; DPO records hold `prompt`, `chosen` and `rejected`; GRPO records hold `prompt` and `answer`:

```bash
telos posttrain --method sft --checkpoint checkpoints/ar \
  --data data/instructions.jsonl --output checkpoints/ar-sft --finetune lora
```

Talk to it, or serve it over an OpenAI-compatible API:

```bash
telos generate --checkpoint checkpoints/ar-sft --prompt "Explain Lagrange interpolation." --stream
telos serve --checkpoint checkpoints/ar-sft --port 8000
```

Test it on bundled suites, and turn the results into an offline report:

```bash
telos eval --checkpoint checkpoints/ar-sft --suite gsm8k --mode functional --output results.json
telos eval report results.json --output report.html
```

| Command | What it does |
| :--- | :--- |
| `telos dataprep` | Text, code folders, JSONL or Hugging Face datasets to a token file, with an existing or newly trained tokenizer ([details](docs/dataprep.md)) |
| `telos pretrain` | Pretraining with autoregressive (AR), masked diffusion (MDLM), uniform-noise diffusion (UNDLM) and COROSred objectives, from a parameter and token budget |
| `telos posttrain` | SFT, DPO, GRPO and distillation, with full weights, LoRA or QLoRA, and complete resume ([details](docs/training.md)) |
| `telos generate`, `telos download` | Native inference for Télos checkpoints and supported Qwen, Llama, Mistral, Phi, LFM and Inkling checkpoints, including MoE models streamed from SSD ([details](docs/inference.md)) |
| `telos serve` | An OpenAI-compatible HTTP/SSE server, with optional hosted tunnels ([details](docs/hosting.md)) |
| `telos eval` | Code, maths, science, reasoning, tool-use, cybersecurity and document suites; sandboxed code execution; external models through Hugging Face, MLX or any OpenAI-compatible API ([reports](docs/evaluation-display.md), [documents](docs/document-evaluation.md)) |
| `telos bench` | A short training-throughput measurement on your hardware |
| `telos blueprint`, `telos desktop` | Inspect, train and sample Blueprints; open the desktop app ([details](docs/blueprints.md)) |
| `telos run`, `telos workflow`, `telos tui` | Budgeted workflows from a JSON plan, workflow presets, and an interactive terminal menu |
| `telos test` | Checks across model contracts, causality and samplers |

Run `telos <command> --help` for every option, or read the [CLI guide](cli/README.md). Some evaluation suites ship with the repository; build the rest with `python scripts/build_evaluation_benchmarks.py --all` from a checkout.

### Python

```python
from telos.models import TelosConfig, TelosTransformer
from telos.inference import TextGenerator

model = TelosTransformer(TelosConfig(vocab_size=8192, d_model=512, n_layers=8, n_heads=8,
                                     n_kv_heads=8, max_seq_len=512, is_causal=True))

generator = TextGenerator.from_checkpoint("checkpoints/ar-sft")
for chunk in generator.stream("Explain Lagrange interpolation.", max_new_tokens=128):
    print(chunk, end="", flush=True)
```

## Hardware

| Hardware | Through | Notes |
| :--- | :--- | :--- |
| Apple Silicon | MLX | Pretraining, post-training, inference and serving. Batch sizes are planned to fit memory ([memory planning](docs/mlx-memory-planning.md)). |
| NVIDIA GPUs | PyTorch/CUDA | Multi-GPU post-training with `torchrun`; distributed pretraining resume checks worker topology. |
| Google Cloud TPUs | [TorchTPU](docs/torchtpu.md) | Single-chip launch is verified. |
| CPU | PyTorch | For compatible workflows and tests. |

Measured gains and their limits are recorded per release in [docs/releases](docs/releases) and the [changelog](CHANGELOG.md). Some physical CUDA, TPU and multi-rank validation is still pending; each release note says which.

## How it compares

Télos overlaps with general training toolkits, end-to-end training projects and Apple Silicon stacks. These are workflow comparisons: matched training runs against these tools have not yet established a Télos speed, memory or quality advantage.

| Tool | Overlap with Télos |
| :--- | :--- |
| [Unsloth](https://unsloth.ai/docs), [Axolotl](https://docs.axolotl.ai/) | Fine-tuning, preference and RL post-training on supported models |
| [LitGPT](https://github.com/Lightning-AI/litgpt) | PyTorch pretraining, fine-tuning and evaluation through LM Evaluation Harness |
| [nanochat](https://github.com/karpathy/nanochat) | An end-to-end GPT-style pipeline from tokenizer to chat |
| [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX Examples](https://github.com/ml-explore/mlx-examples) | Running, fine-tuning and pretraining on Apple Silicon |
| [LM Studio](https://lmstudio.ai) | Local chat and an OpenAI-compatible server |
| [LightEval](https://huggingface.co/docs/lighteval/main/index) | Large public evaluation catalogues |

What Télos adds is the whole path in one tool, with a desktop app on top: designing architectures, discrete-diffusion objectives, its own domain suites with sandboxed code execution, and side-by-side comparison of any models, not only its own.

## Model evaluations

A historical archive of five local models across seven suites, with 3,147 task IDs per model, from the [audited per-task outcomes](reports/public_evaluations_2026-10-28/REPORT.md). **These are recorded success rates, not a controlled pass@1 leaderboard:** some reports include selective retries, and prompts, generation budgets and answer extraction differed between models.

| Suite | Tasks | Apple AFM default | Ternary Bonsai 4B | IBM Granite | LiquidAI LFM | Google Gemma |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval | 164 | 62.80% | 71.95% | 60.37% | 45.73% | 82.32% |
| Télos tool-use | 30 | 73.33% | 63.33% | 70.00% | 63.33% | 80.00% |
| Télos cybersecurity | 50 | 12.00% | 16.00% | 22.00% | 24.00% | 56.00% |
| GPQA Diamond | 198 | 39.39% | 26.77% | 28.79% | 20.71% | 43.94% |
| MMLU Science selection | 833 | 69.75% | 62.55% | 61.82% | 73.11% | 58.58% |
| Competition MATH selection | 700 | 52.00% | 56.71% | 64.71% | 43.57% | 67.14% |
| ARC-Challenge | 1,172 | 85.32% | 54.61% | 86.60% | 59.56% | 66.72% |

Tool-use is Télos's local 30-task suite, not an official BFCL score. MMLU and MATH use selections of their parent benchmarks. The [archive report](reports/public_evaluations_2026-10-28/REPORT.md) covers model identity, quantization, retries and scoring limits. These results measure the models, not Télos against other training systems.

## Research

Télos began as research into discrete diffusion and autoregressive language models: training data budgets, scaling behaviour, positional encodings and evaluation methods. Autoregressive modelling is the current mainline. `telos pretrain routing` runs the experimental comparison of prompt-fixed and token-level expert routing ([synthetic](reports/prompt_routing_2026-11-26/README.md), [Dolly](reports/prompt_routing_hybrid_dolly_2026-11-26/README.md)).

Browse the [research index](research/README.md) for papers, reports and experiment notes, and [benchmark reports](benchmarks/README.md) for model comparisons.

## Guides

| Guide | What it covers |
| :--- | :--- |
| [CLI guide](cli/README.md) | Installation and every command |
| [Training](docs/training.md) | Resuming, SFT, DPO, GRPO, LoRA and QLoRA, MLX performance options |
| [Inference](docs/inference.md) | Generation, external checkpoints, Flash-MoE, downloads |
| [Hosting](docs/hosting.md) | `telos serve`, API keys and hosted endpoints |
| [Architecture Studio](docs/blueprints.md) | Blueprints in the app and the CLI |
| [Data preparation](docs/dataprep.md) | Chunking and memory controls |
| [TPU training](docs/torchtpu.md) | Setting up and training on a Google Cloud TPU VM |

## Citation

```bibtex
@article{samuel2026telos,
  title   = {télos: Exploring Scaling Laws, Hardware Optimizations, and Paradigm Trade-offs in Discrete Diffusion and Autoregressive Language Models},
  author  = {Ivan Samuel},
  journal = {Wing It Research},
  year    = {2026},
  url     = {https://telos.wingit.tech}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
