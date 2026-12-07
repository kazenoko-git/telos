#!/usr/bin/env python3
"""Prepare a self-contained staging bundle for AIKosh ("Ready for File Copy" window).

Stages:
  1. Source repo files (`telos/`, `configs/`, `scripts/`, `pyproject.toml`)
  2. Latest checkpoint (`checkpoint_step_7265.pt` or specified) + `relay_state.json` into `local_hub/`
  3. Token shards needed from the current cursor (`shard_0001.bin`, `shard_0002.bin` by default)
  4. Executable `start_aikosh.sh` wrapper (calling `scripts/run_bitmoe_a100_20gb.sh`)

Usage:
  python -u scripts/prep_aikosh_bundle.py \
    --out-dir models/aikosh_bundle \
    --shards 1 2
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
from pathlib import Path

from huggingface_hub import hf_hub_download


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return
    except OSError:
        shutil.copy2(src, dst)


def _copy_repo_subset(repo_root: Path, dest_root: Path) -> None:
    for rel in ("pyproject.toml", "configs", "telos", "scripts"):
        src = repo_root / rel
        dst = dest_root / rel
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
            )
        elif src.is_file():
            shutil.copy2(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage self-contained AIKosh 20 GB A100 training bundle.")
    p.add_argument("--out-dir", default="models/aikosh_bundle", help="Destination staging folder.")
    p.add_argument("--hf-repo", default="Kazenowoko/telos-alpha1", help="HF model repo.")
    p.add_argument("--hf-dataset-repo", default="Kazenowoko/telos-alpha1-shards", help="HF dataset repo.")
    p.add_argument("--run-id", default="alpha1-2.25b", help="Relay run id.")
    p.add_argument(
        "--checkpoint",
        default="models/alpha1-2.25b/checkpoints/checkpoint_step_7265.pt",
        help="Local verified checkpoint path to stage into local_hub.",
    )
    p.add_argument("--shards", type=int, nargs="+", default=[0, 1, 2], help="Contiguous prefix of shard indices starting at 0 so shard_idx aligns.")
    p.add_argument("--skip-shard-download", action="store_true", help="Skip downloading .bin shards (dry-run).")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Copying telos source -> {out_dir}...", flush=True)
    _copy_repo_subset(repo_root, out_dir)

    ckpt_src = Path(args.checkpoint).resolve()
    if not ckpt_src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_src}")

    print(f"[2/4] Fetching {args.run_id}/relay_state.json and linking {ckpt_src.name}...", flush=True)
    baton_dl = Path(
        hf_hub_download(
            repo_id=args.hf_repo,
            filename=f"{args.run_id}/relay_state.json",
            repo_type="model",
            force_download=True,
        )
    )
    hub_run = out_dir / "local_hub" / args.run_id
    hub_run.mkdir(parents=True, exist_ok=True)
    shutil.copy2(baton_dl, hub_run / "relay_state.json")
    _link_or_copy(ckpt_src, hub_run / "checkpoints" / ckpt_src.name)

    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_shard_download:
        print(f"[3/4] Downloading shards {args.shards} from {args.hf_dataset_repo}...", flush=True)
        for idx in args.shards:
            fname = f"shard_{idx:04d}.bin"
            # Remote dataset paths live under shards/ in Kazenowoko/telos-alpha1-shards.
            for remote_name in (f"shards/{fname}.json", f"shards/{fname}"):
                dl = Path(
                    hf_hub_download(
                        repo_id=args.hf_dataset_repo,
                        filename=remote_name,
                        repo_type="dataset",
                        local_dir=str(out_dir),
                    )
                )
            print(f"  Staged {fname} ({dl.stat().st_size / 1e9:.2f} GB)", flush=True)
    else:
        print("[3/4] Skipped shard downloads (--skip-shard-download).", flush=True)

    launcher = out_dir / "start_aikosh.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "HERE=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
        "exec bash \"$HERE/scripts/run_bitmoe_a100_20gb.sh\" \"$@\"\n",
        encoding="utf-8",
    )
    for exe in (launcher, out_dir / "scripts" / "run_bitmoe_a100_20gb.sh"):
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"[4/4] Bundle ready at {out_dir} -> run ./start_aikosh.sh inside AIKosh!", flush=True)


if __name__ == "__main__":
    main()
