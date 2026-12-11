"""Compare eager and compiled execution without consuming an optimizer step."""

from dataclasses import dataclass
import statistics
import time

import torch


@dataclass(frozen=True)
class Trial:
    selected: str
    eager_seconds: float
    compiled_seconds: float | None
    compile_seconds: float
    reason: str


def tune_torch(function, args, *, parameters=(), buffers=(), repeats=3, expected_runs=None, compiler=None):
    """Select a faster full-graph candidate after checking outputs and gradients.

    Call with a side-effect-free tensor function. The probe preserves Torch RNG
    state and uses autograd.grad, so existing gradients and optimizer state
    remain untouched.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    device = args[0].device
    snapshots = tuple(buffer.detach().clone() for buffer in buffers)
    accelerator = device.type == "cuda"
    devices = [device.index] if accelerator else []

    def measure(call):
        if accelerator:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = call(*args)
        outputs = (result,)
        if parameters:
            outputs += torch.autograd.grad(result, parameters, allow_unused=True)
        if accelerator:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        return tuple(x.detach() if x is not None else None for x in outputs), elapsed

    backend = compiler or (lambda fn: torch.compile(fn, fullgraph=True))
    with torch.random.fork_rng(devices=devices):
        cpu_seed = torch.get_rng_state()
        cuda_seed = torch.cuda.get_rng_state(device) if accelerator else None

        def reset_probe():
            torch.set_rng_state(cpu_seed)
            if accelerator:
                torch.cuda.set_rng_state(cuda_seed, device)
            with torch.no_grad():
                for buffer, snapshot in zip(buffers, snapshots, strict=True):
                    buffer.copy_(snapshot)

        expected, _ = measure(function)
        reset_probe()
        _, eager_probe = measure(function)
        if compiler is None and expected_runs is not None and eager_probe * expected_runs < 1.0:
            reset_probe()
            return function, Trial("eager", eager_probe, None, 0.0, "eager execution is projected under one second")
        setup = time.perf_counter()
        try:
            compiled = backend(function)
            reset_probe()
            candidate, _ = measure(compiled)
            compile_seconds = time.perf_counter() - setup
            for left, right in zip(expected, candidate, strict=True):
                if left is None and right is None:
                    continue
                if left is None or right is None:
                    raise AssertionError("Gradient availability differs")
                torch.testing.assert_close(left, right)
        except Exception as exc:
            reset_probe()
            _, eager_seconds = measure(function)
            reset_probe()
            return function, Trial("eager", eager_seconds, None, time.perf_counter() - setup,
                                   f"candidate rejected: {type(exc).__name__}")

        eager_times, compiled_times = [], []
        for attempt in range(repeats):
            order = ((function, eager_times), (compiled, compiled_times))
            for call, timings in order if attempt % 2 == 0 else reversed(order):
                reset_probe()
                _, elapsed = measure(call)
                timings.append(elapsed)
        eager_seconds = statistics.median(eager_times)
        compiled_seconds = statistics.median(compiled_times)
        reset_probe()
        if compiled_seconds >= eager_seconds * 0.95:
            return function, Trial("eager", eager_seconds, compiled_seconds, compile_seconds, "no measured gain")
        if expected_runs is not None and (eager_seconds - compiled_seconds) * expected_runs <= compile_seconds:
            return function, Trial("eager", eager_seconds, compiled_seconds, compile_seconds, "compile cost exceeds projected savings")
        return compiled, Trial("compiled", eager_seconds, compiled_seconds, compile_seconds, "verified faster")
