"""Measure matched OpenAI completion streams on Télos and MLX-LM over loopback."""

import argparse
import asyncio
from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import httpx

from benchmark_held_out_moe import EnergyMeter


TOPICS = ("basil", "bridges", "guitars", "whales", "comets", "clocks", "orchids", "glaciers")


@contextmanager
def server(engine, checkpoint, folder, *, metal_batching=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    args = ["--host", "127.0.0.1", "--port", str(port)]
    if engine == "telos":
        args = ["-m", "telos", "serve", "--checkpoint", str(checkpoint),
                "--max-active-requests", "8", "--log-level", "error", *args]
        if metal_batching:
            args.append("--metal-batching")
    else:
        args = ["-m", "mlx_lm", "server", "--model", str(checkpoint), "--log-level", "ERROR", *args]
    base = f"http://127.0.0.1:{port}"
    logfile = folder / f"{engine}.log"
    with logfile.open("wb") as log:
        process = subprocess.Popen([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            with httpx.Client(trust_env=False) as client:
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        endpoint = "/v1/models" if engine == "telos" else "/health"
                        response = client.get(base + endpoint, timeout=1)
                        if response.status_code == 503:
                            time.sleep(0.25)
                            continue
                        response.raise_for_status()
                    except httpx.TransportError:
                        time.sleep(0.25)
                    else:
                        model = response.json()["data"][0]["id"] if engine == "telos" else str(checkpoint.resolve())
                        try:
                            yield base, model
                        except Exception as exc:
                            exc.add_note(f"{engine} server log:\n{logfile.read_text()}")
                            raise
                        return
            raise RuntimeError(f"{engine} failed to start:\n{logfile.read_text()}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


async def request(client, model, prompt, limit, arrival_delay=0):
    if arrival_delay:
        await asyncio.sleep(arrival_delay)
    start = time.perf_counter()
    first = None
    parts = []
    usage = None
    finish = None
    done = False
    async with client.stream("POST", "/v1/completions", headers={"Connection": "close"}, json={
        "model": model, "prompt": prompt, "max_tokens": limit, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }) as response:
        if response.is_error:
            raise RuntimeError(f"{response.status_code} for {model}: {(await response.aread()).decode()}")
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                if choice["text"]:
                    if first is None:
                        first = time.perf_counter()
                    parts.append(choice["text"])
                finish = choice.get("finish_reason") or finish
    if not done or usage is None or finish is None:
        raise RuntimeError(f"Incomplete stream for {prompt!r}: {usage}, {finish}, {done}")
    return {
        "first": first, "end": time.perf_counter(), "start": start, "text": "".join(parts),
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
        "finish": finish,
    }


async def exercise(base, model, meter, rounds, limit):
    results = {}
    limits = httpx.Limits(max_keepalive_connections=0)
    async with httpx.AsyncClient(base_url=base, timeout=120, trust_env=False, limits=limits) as client:
        await request(client, model, "Start writing a story about clouds:", limit)
        for concurrency in (1, 4, 8):
            waves = []
            for trial in range(rounds):
                prompts = [
                    f"{topic.title()} exercise {trial}-{concurrency}. " +
                    ("This explanatory passage is for a science class. " * (index % 4)) +
                    f"Write a short educational passage about {topic}:"
                    for index, topic in enumerate(TOPICS[:concurrency])
                ]
                _, before, _ = meter.sample()
                start = time.perf_counter()
                rows = await asyncio.gather(*(
                    request(client, model, prompt, limit, index * 0.004)
                    for index, prompt in enumerate(prompts)
                ))
                elapsed = time.perf_counter() - start
                _, after, _ = meter.sample()
                gpu_j = after - before
                if gpu_j < 0:
                    raise RuntimeError("Host GPU energy counter reset")
                visible = [row for row in rows if row["first"] is not None]
                waves.append({
                    "seconds": elapsed, "host_gpu_j": gpu_j,
                    "overlap": sum(
                        max(a["first"], b["first"]) < min(a["end"], b["end"])
                        for index, a in enumerate(visible) for b in visible[index + 1:]
                    ),
                    "requests": [{
                        "prompt": prompt, "text": row["text"], "finish": row["finish"],
                        "prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
                        "first_text_seconds": None if row["first"] is None else row["first"] - row["start"],
                        "seconds": row["end"] - row["start"],
                    } for prompt, row in zip(prompts, rows, strict=True)],
                })
            requests = [row for wave in waves for row in wave["requests"]]
            tokens = sum(row["completion_tokens"] for row in requests)
            first_text = [row["first_text_seconds"] for row in requests if row["first_text_seconds"] is not None]
            pairs = rounds * concurrency * (concurrency - 1) // 2
            results[str(concurrency)] = {
                "output_tokens_per_second": tokens / sum(w["seconds"] for w in waves),
                "host_gpu_j_per_output_token": sum(w["host_gpu_j"] for w in waves) / tokens,
                "median_first_text_seconds": statistics.median(first_text) if first_text else None,
                "p95_request_seconds": statistics.quantiles(
                    [row["seconds"] for row in requests], n=100, method="inclusive"
                )[94] if len(requests) > 1 else requests[0]["seconds"],
                "overlapping_visible_stream_pairs": sum(w["overlap"] for w in waves),
                "total_possible_pairs": pairs, "waves": waves,
            }
    return results


async def serial_controls(base, model, rows, limit):
    """Replay the load-test prompts one at a time outside the measured waves."""
    controls = {}
    async with httpx.AsyncClient(base_url=base, timeout=120, trust_env=False) as client:
        for load, summary in rows.items():
            if load == "1":
                continue
            for wave in summary["waves"]:
                for row in wave["requests"]:
                    replay = await request(client, model, row["prompt"], limit)
                    controls[row["prompt"]] = replay["text"]
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--order", nargs=2, choices=("telos", "mlx-lm"), default=("telos", "mlx-lm"))
    parser.add_argument("--serial-controls", action="store_true")
    parser.add_argument("--metal-batching", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.max_tokens < 1 or len(set(args.order)) != 2:
        parser.error("Use positive rounds and max-tokens and run each engine once")
    data = {
        "checkpoint": str(args.checkpoint.resolve()), "rounds": args.rounds,
        "max_tokens": args.max_tokens, "order": args.order,
        "arrival_spacing_seconds": 0.004,
        "telos_metal_batching": args.metal_batching,
        "telos_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "os": platform.mac_ver()[0],
        "power": subprocess.check_output(["pmset", "-g"], text=True),
        "versions": {pkg: version(pkg) for pkg in ("mlx", "mlx-lm", "httpx")},
        "engines": {},
    }
    controls = {}
    with tempfile.TemporaryDirectory(prefix="telos-serving-bench-") as temporary:
        folder = Path(temporary)
        meter = EnergyMeter(folder)
        for engine in args.order:
            print(f"Measuring {engine} on {args.checkpoint}", flush=True)
            with server(engine, args.checkpoint, folder, metal_batching=args.metal_batching) as (base, model):
                data["engines"][engine] = asyncio.run(exercise(base, model, meter, args.rounds, args.max_tokens))
                if args.serial_controls:
                    controls[engine] = asyncio.run(
                        serial_controls(base, model, data["engines"][engine], args.max_tokens)
                    )
    data["comparisons"] = {}
    for load, telos in data["engines"]["telos"].items():
        upstream = data["engines"]["mlx-lm"][load]
        rows = ([row for wave in item["waves"] for row in wave["requests"]] for item in (telos, upstream))
        fields = ("prompt_tokens", "completion_tokens", "finish", "text")
        pairs = list(zip(*rows, strict=True))
        data["comparisons"][load] = {
            "requests": len(pairs),
            "matching_fields": {field: sum(a[field] == b[field] for a, b in pairs) for field in fields},
            "all_fields_match": sum(all(a[field] == b[field] for field in fields) for a, b in pairs),
        }
        if controls and load != "1":
            scores = data["comparisons"][load]
            scores["serial_text_match"] = sum(
                controls["telos"][a["prompt"]] == controls["mlx-lm"][b["prompt"]] for a, b in pairs
            )
            scores["load_text_matches_own_serial"] = {
                "telos": sum(a["text"] == controls["telos"][a["prompt"]] for a, _ in pairs),
                "mlx-lm": sum(b["text"] == controls["mlx-lm"][b["prompt"]] for _, b in pairs),
            }
    if controls:
        data["serial_controls"] = controls
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
