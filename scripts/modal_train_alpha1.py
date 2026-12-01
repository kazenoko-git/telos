#!/usr/bin/env python3
"""Modal 1x NVIDIA B200 sprint trainer for Telos Alpha 1 (BitMoE-2.25B-A377M).

Resumes seamlessly from the Kaggle TPU v5e-8 Hugging Face relay checkpoint
(`Kazenowoko/telos-alpha1/alpha1-2.25b/relay_state.json`) onto a single Modal
NVIDIA B200 (180 GB HBM3e, ~2,250 TFLOPS dense BF16, 7.7 TB/s) with:
  - Soft/hard CPU & RAM limits: cpu=(2.0, 8.0), memory=(8192, 40960)
    (pays ~$0.06/hr steady-state RAM and bursts to ~28 GiB only during ~60s saves)
  - gradient_checkpointing=false + torch.compile=true for max Blackwell throughput
  - Periodic HF checkpoint uploads every 30 min + clean wall-clock exit at 240 min
    (~4.0 hours ≈ ~$25.70 all-in, staying safely inside Modal's $30 free credit)

One-time setup:
  pip install modal
  modal setup
  modal secret create huggingface-secret HF_TOKEN=hf_YOUR_WRITE_TOKEN

Launch (detached so closing your laptop won't stop training):
  modal run --detach scripts/modal_train_alpha1.py

Optional flags:
  modal run --detach scripts/modal_train_alpha1.py --max-wall-minutes 240 --save-every-minutes 30
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("telos-alpha1-b200")

# Blackwell (sm_100) requires PyTorch built with CUDA 12.8 (cu128)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "datasets",
        "tokenizers",
        "huggingface_hub",
        "pyyaml",
        "numpy",
    )
)


def _run_stream(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


@app.function(
    image=image,
    gpu="B200",
    cpu=(2.0, 8.0),
    memory=(8192, 40960),
    timeout=18000,  # 5h hard cap; relay exits cleanly at max_wall_minutes (default 240m = 4h)
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_alpha1_b200(
    run_id: str = "alpha1-2.25b",
    hf_repo: str = "Kazenowoko/telos-alpha1",
    hf_dataset_repo: str = "Kazenowoko/telos-alpha1-shards",
    num_shards: int = 6,
    max_wall_minutes: float = 240.0,
    save_every_minutes: float = 30.0,
    continue_run: bool = True,
    branch: str = "feat/v1.9.2-bitmoe-hybrid-mtp",
) -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    if "HF_TOKEN" in os.environ:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

    import torch

    print("=" * 76, flush=True)
    print("  TELOS ALPHA 1 — MODAL 1x NVIDIA B200 SPRINT", flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(
            f"  GPU: {props.name} | VRAM: {props.total_memory / (1024 ** 3):.1f} GiB | "
            f"CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}",
            flush=True,
        )
    print(f"  Wall budget: {max_wall_minutes:.0f}m | HF save interval: {save_every_minutes:.0f}m", flush=True)
    print("=" * 76, flush=True)

    repo_dir = Path("/tmp/telos")
    if not repo_dir.exists():
        _run_stream([
            "git", "clone", "--depth", "1",
            "-b", branch,
            "https://github.com/kazenoko-git/telos.git",
            str(repo_dir),
        ])

    _run_stream([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], cwd=repo_dir)

    data_dir = "/tmp/alpha1_shards"
    tokenizer_path = "/tmp/telos/configs/tokenizer_alpha1_32k.json"
    _run_stream([
        sys.executable, "-u", "scripts/build_alpha1_tokenizer_and_shards.py",
        "pack-shards",
        "--tokenizer", tokenizer_path,
        "--out-dir", data_dir,
        "--num-shards", str(num_shards),
        "--tokens-per-shard", "1000000000",
        "--workers", "8",
        "--hf-dataset-repo", hf_dataset_repo,
    ], cwd=repo_dir)

    relay_cmd = [
        sys.executable, "-u", "scripts/run_bitmoe_v5e8_relay.py",
        "--config", "configs/ar/bitmoe_2.25b_a377m_b200.yaml",
        "--data-dir", data_dir,
        "--tokenizer", tokenizer_path,
        "--hf-repo", hf_repo,
        "--run-id", run_id,
        "--device", "cuda",
        "--stage-dir", "/tmp/telos_relay",
        "--save-every-minutes", str(save_every_minutes),
        "--max-wall-minutes", str(max_wall_minutes),
        "--keep-remote-checkpoints", "3",
    ]
    if continue_run:
        relay_cmd.extend(["--continue", "--cross-backend-resume"])

    _run_stream(relay_cmd, cwd=repo_dir)


@app.local_entrypoint()
def main(
    run_id: str = "alpha1-2.25b",
    num_shards: int = 6,
    max_wall_minutes: float = 240.0,
    save_every_minutes: float = 30.0,
    continue_run: bool = True,
) -> None:
    train_alpha1_b200.remote(
        run_id=run_id,
        num_shards=num_shards,
        max_wall_minutes=max_wall_minutes,
        save_every_minutes=save_every_minutes,
        continue_run=continue_run,
    )
