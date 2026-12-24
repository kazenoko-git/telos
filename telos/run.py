"""Execute a local, budgeted Télos workflow from a JSON plan."""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

from telos.training.checkpoint import atomic_write


COMMANDS = frozenset({"dataprep", "pretrain", "posttrain", "generate", "eval", "bench"})
RESUMABLE = frozenset({"pretrain", "posttrain"})


def _write_state(path, state):
    atomic_write(path, lambda temporary: Path(temporary).write_text(json.dumps(state, indent=2) + "\n"))


def _validate_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("A run plan must be a JSON object")
    budget = plan.get("max_seconds")
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("max_seconds must be positive and finite")
    rate = plan.get("usd_per_hour", 0)
    cost_limit = plan.get("max_estimated_usd")
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
        raise ValueError("usd_per_hour must be finite and nonnegative")
    if cost_limit is not None:
        if type(cost_limit) not in (int, float) or not math.isfinite(cost_limit) or rate <= 0 or cost_limit <= 0:
            raise ValueError("max_estimated_usd requires positive finite cost and rate")
        budget = min(budget, cost_limit / rate * 3600)
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("A run plan needs at least one step")
    names = set()
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Each step must be a JSON object")
        name = step.get("name")
        args = step.get("args")
        outputs = step.get("outputs", [])
        retries = step.get("retries", 0)
        resume = step.get("resume_checkpoint")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Step names must be unique nonempty strings")
        names.add(name)
        if not isinstance(args, list) or not args or not all(isinstance(arg, str) for arg in args) or args[0] not in COMMANDS:
            raise ValueError(f"Invalid Télos command for {name}")
        if args[0] == "pretrain" and args[1:2] == ["routing"] and resume is not None:
            raise ValueError("Routing experiments do not support automatic resume")
        if not isinstance(outputs, list) or not all(isinstance(path, str) and path for path in outputs):
            raise ValueError(f"Invalid output paths for {name}")
        checks = step.get("checks", [])
        if not isinstance(checks, list) or not all(
            isinstance(check, dict) and check.get("file") in outputs and
            isinstance(check.get("field"), str) and all(check["field"].split(".")) and
            check.get("op") in (">=", "<=") and
            type(check.get("value")) in (int, float) and math.isfinite(check["value"])
            for check in checks
        ):
            raise ValueError(f"Invalid result checks for {name}")
        if type(retries) is not int or retries < 0:
            raise ValueError(f"Invalid retry limit for {name}")
        if resume is not None and (
            args[0] not in RESUMABLE or not isinstance(resume, str) or not resume
            or any(arg == "--resume" or arg.startswith("--resume=") for arg in args[1:])
        ):
            raise ValueError(f"Invalid resume checkpoint for {name}")
    return float(budget), float(rate), steps


def _output_digests(directory, step):
    digests = {}
    for name in step.get("outputs", []):
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty output for {step['name']}: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[name] = digest.hexdigest()
    for check in step.get("checks", []):
        value = json.loads((directory / check["file"]).read_text())
        for key in check["field"].split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid result metric {check['field']} for {step['name']}")
        threshold = check["value"]
        if (check["op"] == ">=" and value < threshold) or (check["op"] == "<=" and value > threshold):
            raise ValueError(f"{step['name']}: metric {check['field']}={value} fails {check['op']} {threshold}")
    return digests


def _run_worker(directory, args, seconds):
    process = subprocess.Popen(
        [sys.executable, "-m", "telos", *args], cwd=directory, start_new_session=True,
    )
    try:
        return process.wait(timeout=seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        import os

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise


def run_plan(plan_path, state_path, *, workspace=None):
    """Run approved CLI steps and verify artifacts before marking them complete."""
    plan_path, state_path = Path(plan_path).resolve(), Path(state_path).resolve()
    if plan_path == state_path:
        raise ValueError("The run state must be separate from the plan")
    directory = Path(workspace).resolve() if workspace is not None else plan_path.parent
    if not directory.is_dir():
        raise ValueError(f"Run workspace is not a directory: {directory}")
    raw = plan_path.read_bytes()
    budget, rate, steps = _validate_plan(json.loads(raw))
    identity = {"plan_sha256": hashlib.sha256(raw).hexdigest(), "directory": str(directory)}
    state_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = state_path.with_name(state_path.name + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This run already has an active controller") from exc
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["identity"] != identity:
                raise ValueError("Run state belongs to a different plan")
        else:
            state = {"identity": identity, "elapsed_seconds": 0.0, "steps": {}}
        _execute(directory, state_path, state, steps, budget, rate)
    return state


def _execute(directory, state_path, state, steps, budget, rate):
    for step in steps:
        name = step["name"]
        progress = state["steps"].setdefault(name, {"status": "pending", "attempts": 0})
        if progress["status"] == "complete":
            if progress["outputs"] != _output_digests(directory, step):
                raise ValueError(f"Outputs changed after completing {name}")
            continue
        if progress["status"] == "running":
            raise ValueError(f"The previous worker for {name} has an unknown outcome")
        limit = 1 + step.get("retries", 0)
        while progress["attempts"] < limit:
            remaining = budget - state["elapsed_seconds"]
            if remaining <= 0:
                raise TimeoutError("Run exhausted its wall-time budget")
            args = step["args"].copy()
            checkpoint = step.get("resume_checkpoint")
            if progress["attempts"] and checkpoint and (directory / checkpoint).is_file():
                args.extend(("--resume", str(directory / checkpoint)))
            progress.update(status="running", attempts=progress["attempts"] + 1)
            _write_state(state_path, state)
            started = time.monotonic()
            try:
                code = _run_worker(directory, args, remaining)
                if code:
                    progress.update(status="failed", error=f"Exited with status {code}")
                else:
                    progress.update(status="complete", outputs=_output_digests(directory, step))
                    progress.pop("error", None)
            except BaseException as exc:
                progress.update(status="failed", error=str(exc))
                raise
            finally:
                state["elapsed_seconds"] += time.monotonic() - started
                state["estimated_usd"] = state["elapsed_seconds"] / 3600 * rate
                _write_state(state_path, state)
            if progress["status"] == "complete":
                break
        if progress["status"] != "complete":
            raise RuntimeError(f"{name}: {progress['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--workspace", type=Path, help="Directory for relative workflow paths")
    args = parser.parse_args()
    state = args.state or args.plan.with_suffix(".run.json")
    try:
        run_plan(args.plan, state, workspace=args.workspace)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Run failed: {exc}\n")
    print(f"Run complete. State: {state}")
