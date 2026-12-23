"""Generate Kaggle TPU notebooks. Run this script from any directory."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Source digests from the PyPI wheel SHA256 544ecac5fdbf3d1441fb975b61cee0b2f291e03441060430fc822ee501c8647d.
TRAINER_SHA = '3ef10a7ce793c9817ba4361d6f3799934b3c55263a02af822264cd2738450d43'
CLI_SHA = 'c77ce5448e58ffbbf315d610f48d619cdacfb3152dc49ffc138b31cbf2fde8ae'


SETUP = r'''# Published package, preserving Kaggle's preinstalled Torch/XLA pair.
import os
import sys
import json
import time
import shutil
import hashlib
import subprocess
from pathlib import Path
from importlib.metadata import version, distribution

RUN_GROUP = "__GROUP__"
BASE = Path("/kaggle/working") / RUN_GROUP
BASE.mkdir(parents=True, exist_ok=True)
os.chdir(BASE)
os.environ.update({
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2", "OMP_WAIT_POLICY": "PASSIVE",
    "PJRT_DEVICE": "TPU", "PYTHONUNBUFFERED": "1",
    # Avoid allocating a second large dataset chunk cache on this small disk.
    "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
})
for key in ["TPU_PROCESS_ADDRESSES", "CLOUD_TPU_TASK_ID",
            "XLA_PERSISTENT_CACHE_PATH", "LIBTPU_INIT_ARGS",
            "XLA_USE_BF16", "XLA_DOWNCAST_BF16", "XLA_USE_SPMD"]:
    os.environ.pop(key, None)

stock_pair = {name: version(name) for name in ["torch", "torch-xla"]}
constraints = BASE / "preserve_torch.txt"
constraints.write_text("".join(f"{name}=={v}\n" for name, v in stock_pair.items()))
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q", "--no-deps",
    "--force-reinstall", "telos-ml==1.2.0",
], check=True)
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints),
    "huggingface-hub==0.36.2", "tokenizers>=0.21.0", "datasets>=3.0.0",
    "pyyaml>=6.0.0", "tqdm>=4.66.0", "numpy>=1.26.0", "safetensors>=0.4.0",
], check=True)
assert stock_pair == {name: version(name) for name in stock_pair}, "Torch/XLA changed"
assert version("telos-ml") == "1.2.0"

# The wheel fixes rank lookup. Confirm the installed source is the audited wheel.
trainer_path = Path(distribution("telos-ml").locate_file("telos/training/trainer_pytorch.py"))
cli_path = Path(distribution("telos-ml").locate_file("telos/train/cli.py"))
assert hashlib.sha256(trainer_path.read_bytes()).hexdigest() == "__TRAINER_SHA__"
assert hashlib.sha256(cli_path.read_bytes()).hexdigest() == "__CLI_SHA__"
assert "self.rank = int(xr.global_ordinal())" in trainer_path.read_text()

# 1.2.0 still silently falls back to one core if xmp.spawn fails. Refuse that.
old = '            print(f"  [Notice] Multi-core xmp.spawn skipped ({e}). Proceeding on single core.")'
new = '            raise RuntimeError("Eight-core TPU launch failed; refusing single-core fallback.") from e'
source = cli_path.read_text()
assert source.count(old) == 1, "Unexpected CLI source; compatibility patch not applied"
cli_path.write_text(source.replace(old, new, 1))
# Invalidate bytecode even if filesystem timestamps have coarse resolution.
for cache in cli_path.parent.glob("__pycache__/cli.*.pyc"):
    cache.unlink()
compile(cli_path.read_text(), str(cli_path), "exec")

runtime = {"run_group": RUN_GROUP, "python": sys.version,
           "packages": {name: version(name) for name in [
               "telos-ml", "torch", "torch-xla", "numpy", "huggingface-hub",
               "tokenizers", "datasets", "safetensors"]},
           "trainer_sha256": hashlib.sha256(trainer_path.read_bytes()).hexdigest(),
           "patched_cli_sha256": hashlib.sha256(cli_path.read_bytes()).hexdigest(),
           "patch": "Refuse silent single-core fallback; no training math changes"}
(BASE / "runtime.json").write_text(json.dumps(runtime, indent=2))
subprocess.run([
    sys.executable, "-c",
    "import torch_xla.runtime as xr; "
    "assert callable(xr.global_ordinal); "
    "import telos.train.cli; print('Telos imports and XLA rank API ready')",
], check=True, cwd=BASE)
print(json.dumps(runtime, indent=2))
print("Free disk GiB:", round(shutil.disk_usage(BASE).free / 1024**3, 2))
'''

PREFLIGHT = r'''# Check every actual CLI argument/config without initializing TPU or model weights.
RUNS = __RUNS__
REPO_ID = "Kazenowoko/telos"
DATA_REVISION = "d728840aada52094748903ddc56256807a0bfd61"
DATA_FILE = "data/python_corpus_5b.bin"
DATA_SHA256 = "3941fb8594155c1049feff0e3f2be3415aa05de86905f649a43f2ab7e6bb7ebe"
DATA_BYTES = 10005585546
bin_path = BASE / DATA_FILE

def checkpoint_dir(run):
    parent = BASE / "checkpoints" / run["paradigm"]
    if run["paradigm"] == "corosred":
        parent = parent / "unified"
    return parent / run["run_id"]

def launch_command(run):
    cmd = [sys.executable, "-m", "telos.cli", "train",
           "--paradigm", run["paradigm"], "--params", run["params"],
           "--d-model", str(run["d_model"]), "--n-layers", "14",
           "--vocab-size", "8192", "--seq-len", "512", "--tokens", run["tokens"],
           "--effective-batch", "384", "--batch-size", "48", "--grad-accum", "1",
           "--hardware", "xla", "--devices", "8", "--default-cadence", "1",
           "--sched-step", "1", "--lr-cadence", "1", "--cadence", "1",
           "--seed", "42", "--data", str(bin_path),
           "--checkpoint-dir", str(checkpoint_dir(run)), "--save-every", "4000"]
    if run["paradigm"] == "corosred":
        cmd += ["--causal-ratio", "0.65", "--mask-prob", "0.20",
                "--hold-frac", "0.20", "--alpha-min", "0.6", "--beta-max", "0.35"]
    return cmd

# This invokes the real wheel's argparse and build_config; only train() is intercepted.
config_probe = BASE / "verify_cli_config.py"
config_probe.write_text("""import json, sys
import telos.train.cli as cli
from telos.configs import build_config

def capture(**kwargs):
    cfg = build_config(**kwargs)
    assert cfg['_backend'] == 'pytorch' and cfg['_device'] == 'xla'
    assert cfg['_device_count'] == 8
    t = cfg['training']
    assert (t['batch_size'], t['gradient_accumulation']) == (48, 1)
    assert t['precision'] == 'bf16' and t['seed'] == 42
    assert all(t[k] == 1 for k in ['default_cadence', 'sched_cadence', 'lr_cadence', 'cadence'])
    expected = 12716 if cfg['model']['d_model'] == 512 else 25432
    assert t['max_steps'] == expected
    assert cfg['checkpoint']['save_every_steps'] == 4000
    if cfg['paradigm'] == 'corosred':
        c = cfg['corosred']
        assert c['unified'] and c['alpha_min'] == 0.6 and c['causal_ratio'] == 0.65
        assert c['mask_prob'] == 0.20 and c['hold_fraction'] == 0.20 and c['beta_max'] == 0.35
    print(json.dumps(cfg))

cli.train = capture
cli.main()
""")
for run in RUNS:
    if checkpoint_dir(run).exists() and any(checkpoint_dir(run).iterdir()):
        raise RuntimeError(f"Nonempty checkpoint directory: {checkpoint_dir(run)}")
    cmd = launch_command(run)
    result = subprocess.run([sys.executable, str(config_probe), *cmd[4:]],
                            cwd=BASE, check=True, text=True, capture_output=True)
    cfg = json.loads(result.stdout)
    (BASE / f"{run['run_id']}.resolved_config.json").write_text(json.dumps(cfg, indent=2))
    print(run["run_id"], "CLI verified:", cfg["training"]["max_steps"], "steps")

# Exercise the same eight-worker XLA launch before downloading data or training.
# This is a separate process, so the notebook kernel never owns the TPU runtime.
import tempfile
rank_dir = Path(tempfile.mkdtemp(prefix="tpu_rank_check_", dir=BASE))
rank_probe = BASE / "verify_tpu_workers.py"
rank_probe.write_text("""import json, sys
from pathlib import Path
import torch_xla.distributed.xla_multiprocessing as xmp

def worker(index, output_dir):
    import torch_xla.runtime as xr
    from telos.training.xla_utils import get_xla_device, get_xla_world_size, is_xla_master, get_xla_spmd_mesh
    device = get_xla_device()
    rank, world = int(xr.global_ordinal()), int(get_xla_world_size())
    assert xr.device_type() == 'TPU', 'A TPU accelerator is required'
    assert world == 8 and 0 <= rank < 8, (world, rank)
    assert get_xla_spmd_mesh() is None, 'Expected replicated xmp training, not SPMD'
    record = {'rank': rank, 'world_size': world, 'is_master': bool(is_xla_master())}
    with (Path(output_dir) / f'rank_{rank}.json').open('x') as handle:
        json.dump(record, handle)

if __name__ == '__main__':
    xmp.spawn(worker, args=(sys.argv[1],), nprocs=None)
""")
subprocess.run([sys.executable, str(rank_probe), str(rank_dir)], check=True, cwd=BASE)
rank_records = [json.loads(path.read_text()) for path in rank_dir.glob("rank_*.json")]
assert sorted(record["rank"] for record in rank_records) == list(range(8)), rank_records
assert [record["rank"] for record in rank_records if record["is_master"]] == [0], rank_records
(BASE / "tpu_workers_verified.json").write_text(json.dumps(rank_records, indent=2))
print("Physical TPU launch verified: ranks 0 through 7, exactly one master.")

# Establish HF write access now, before spending hours training.
def retry_transfer(operation):
    for attempt in range(1, 5):
        try:
            return operation()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            # Authentication/permission errors need intervention, not repeated requests.
            if status in (400, 401, 403, 404, 422) or attempt == 4:
                raise
            print(f"HF transfer attempt {attempt} failed ({type(exc).__name__}); retrying", flush=True)
            time.sleep(5 * attempt)


from huggingface_hub import HfApi, hf_hub_download
from kaggle_secrets import UserSecretsClient
HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=HF_TOKEN)
retry_transfer(lambda: api.whoami())  # Validate without printing credentials.
for run in RUNS:
    preflight = {"status": "preflight_only", "run_id": run["run_id"],
                 "note": "Training has not completed. See final upload_verified record.",
                 "runtime": runtime}
    retry_transfer(lambda: api.upload_file(path_or_fileobj=json.dumps(preflight, indent=2).encode(),
                    path_in_repo=run["remote_path"] + "/run_preflight.json",
                    repo_id=REPO_ID, repo_type="model",
                    commit_message=f"preflight: {run['run_id']} write access"))
print("HF authentication and destination write access verified.")
'''

DATA = r'''# Download once; both AR models reuse these bytes.
def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

info = retry_transfer(lambda: api.model_info(REPO_ID, revision=DATA_REVISION, files_metadata=True))
remote = next(f for f in info.siblings if f.rfilename == DATA_FILE)
assert remote.size == DATA_BYTES
required_download = max(0, DATA_BYTES - (bin_path.stat().st_size if bin_path.exists() else 0))
# 4 GiB covers the largest 100M checkpoint set with save-every=4000 and save overhead.
if shutil.disk_usage(BASE).free < required_download + 4 * 1024**3:
    raise RuntimeError("Insufficient disk for corpus plus checkpoint reserve")
bin_path = Path(retry_transfer(lambda: hf_hub_download(
    repo_id=REPO_ID, filename=DATA_FILE, revision=DATA_REVISION,
    repo_type="model", token=HF_TOKEN, local_dir=str(BASE),
)))
assert bin_path.stat().st_size == DATA_BYTES, "Dataset size mismatch"
actual_hash = sha256_file(bin_path)
assert actual_hash == DATA_SHA256, "Pinned dataset SHA256 mismatch"
metadata = {"dtype": "uint16", "vocab_size": 8192}
bin_path.with_suffix(".json").write_text(json.dumps(metadata) + "\n")
# The trainer checks both sidecar naming conventions; ensure no stale competing one exists.
Path(str(bin_path) + ".json").write_text(json.dumps(metadata) + "\n")
(BASE / "dataset_source.json").write_text(json.dumps({
    "repo_id": REPO_ID, "revision": info.sha, "filename": DATA_FILE,
    "bytes": DATA_BYTES, "sha256": actual_hash, **metadata,
}, indent=2))
print("Dataset hash verified:", bin_path)
print("Free disk GiB:", round(shutil.disk_usage(BASE).free / 1024**3, 2))
'''

TRAIN = r'''# Sequential runs. Upload + verify each before reclaiming its checkpoint directory.
import re
from huggingface_hub.errors import HfHubHTTPError


for run in RUNS:
    run_id = run["run_id"]
    ckpt = checkpoint_dir(run)
    if ckpt.exists() and any(ckpt.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing local output: {ckpt}")
    ckpt.mkdir(parents=True, exist_ok=True)
    for name in ["runtime.json", "dataset_source.json", "tpu_workers_verified.json", f"{run_id}.resolved_config.json"]:
        shutil.copy2(BASE / name, ckpt / name)
    cmd = launch_command(run)
    (ckpt / "launch_command.json").write_text(json.dumps(cmd, indent=2))
    log_path = BASE / f"{run_id}.train.log"
    print(f"Starting {run_id}; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=BASE, env=os.environ.copy(),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"{run_id} failed ({return_code}); preserving {ckpt}")
    # Preserve the log remotely as well as in the small local output record.
    shutil.copy2(log_path, ckpt / "train.log")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    ranks = {(int(world), int(rank)) for world, rank in re.findall(
        r"TPU Topology \((\d+) Cores, Rank (\d+)\)", log_text)}
    if ranks != {(8, rank) for rank in range(8)}:
        raise RuntimeError(f"Expected eight distinct TPU ranks; saw {sorted(ranks)}. Outputs preserved: {ckpt}")
    final = ckpt / "checkpoint_final.pt"
    config = ckpt / "config.json"
    if not final.is_file() or final.stat().st_size == 0 or not config.is_file():
        raise RuntimeError(f"Final checkpoint/config incomplete; preserving {ckpt}")
    saved_cfg = json.loads(config.read_text())
    expected_steps = 12716 if run["params"] == "50M" else 25432
    if saved_cfg["training"]["max_steps"] != expected_steps:
        raise RuntimeError("Final artifact configuration has the wrong training duration")
    if "PyTorch Training Complete!" not in log_text:
        raise RuntimeError("Training did not report normal completion; outputs retained")
    manifest = {
        str(path.relative_to(ckpt)): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(ckpt.rglob("*")) if path.is_file()
    }
    manifest_file = ckpt / "artifact_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2))
    commit = retry_transfer(lambda: api.upload_folder(
        folder_path=str(ckpt), path_in_repo=run["remote_path"], repo_id=REPO_ID,
        repo_type="model", commit_message=f"complete: {run_id} TPU v5e-8 run",
    ))
    uploaded = retry_transfer(lambda: api.model_info(
        REPO_ID, revision=commit.oid, files_metadata=True))
    remote_files = {f.rfilename: f for f in uploaded.siblings}
    verify_manifest = dict(manifest)
    verify_manifest[manifest_file.name] = {"bytes": manifest_file.stat().st_size,
                                           "sha256": sha256_file(manifest_file)}
    for relative, meta in verify_manifest.items():
        key = run["remote_path"] + "/" + relative
        remote = remote_files.get(key)
        if remote is None or remote.size != meta["bytes"]:
            raise RuntimeError(f"Remote verification failed for {key}; local output retained")
        lfs = remote.lfs
        remote_sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if remote_sha is not None and remote_sha != meta["sha256"]:
            raise RuntimeError(f"Remote LFS hash mismatch for {key}; local output retained")
    result = {"status": "completed_and_verified", "run_id": run_id,
              "revision": commit.oid, "commit_url": commit.commit_url,
              "remote_path": run["remote_path"], "verified_ranks": sorted(ranks),
              "files": verify_manifest}
    result_path = BASE / f"{run_id}.upload_verified.json"
    result_path.write_text(json.dumps(result, indent=2))
    retry_transfer(lambda: api.upload_file(
        path_or_fileobj=str(result_path), path_in_repo=run["remote_path"] + "/upload_verified.json",
        repo_id=REPO_ID, repo_type="model", commit_message=f"verify: {run_id} uploaded artifacts",
    ))
    print("Remote files verified:", commit.commit_url, flush=True)
    # Only this generated directory is removed, after remote size/hash verification succeeds.
    shutil.rmtree(ckpt)
    print("Reclaimed checkpoint space. Free GiB:", round(shutil.disk_usage(BASE).free / 1024**3, 2), flush=True)
print("All requested runs completed and remotely verified.")
'''


def build():
    for filename, group, paradigm, sizes in [
        ('ar_50m_then_100m.ipynb', 'telos_ar_r50_tpu_v5e8_20261021', 'ar', ['50M', '100M']),
        ('corosred_50m.ipynb', 'telos_corosred_r50_tpu_v5e8_20261021', 'corosred', ['50M']),
    ]:
        runs = []
        for size in sizes:
            run_id = f'{size.lower()}_r50_tpu_v5e8_seed42_cad1_v120_20261021'
            parent = 'checkpoints/corosred/unified' if paradigm == 'corosred' else 'checkpoints/ar'
            runs.append(dict(run_id=run_id, paradigm=paradigm, params=size,
                             d_model=512 if size == '50M' else 768,
                             tokens='2.5B' if size == '50M' else '5B', remote_path=f'{parent}/{run_id}'))
        description = f'''# Telos: {paradigm.upper()} on TPU v5e-8

Select **TPU v5e-8**, enable **Internet**, and enable the existing **HF_TOKEN** secret in Add-ons → Secrets.
Use **Save Version → Save & Run All** for a background run.

- Package: `telos-ml==1.2.0`, preserving Kaggle's Torch/XLA versions.
- Per-worker batch 48 × eight workers × accumulation 1 = effective batch 384; sequence length 512.
- All four cadence settings 1. COROSred uses unified training with alpha-min 0.6.
- Nominal 50M: 2.5B tokens; nominal 100M: 5B tokens. AR executes 50M then 100M sequentially.
- Checkpoints every 4,000 updates plus final; each model uploads, verifies, then frees its local checkpoint directory.
- Runtime/config/data manifests and training logs are retained. HF write access and CLI configuration are checked before training.

The nine-hour session limit still depends on actual Kaggle throughput and network availability. These cells have been checked against the published wheel; physical TPU execution is a separate check.
'''
        cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': description.splitlines(True)}]
        sources = [SETUP.replace('__GROUP__', group).replace('__TRAINER_SHA__', TRAINER_SHA).replace('__CLI_SHA__', CLI_SHA),
                   PREFLIGHT.replace('__RUNS__', repr(runs)), DATA, TRAIN]
        for index, source in enumerate(sources):
            compile(source, f'{filename}:cell{index + 1}', 'exec')
            cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': source.splitlines(True)})
        for index, cell in enumerate(cells):
            cell['id'] = f'telos-{index}'
        notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
        path = ROOT/filename
        path.write_text(json.dumps(notebook, indent=1) + '\n')
        print(path)

if __name__ == '__main__':
    build()
