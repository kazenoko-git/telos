"""Local capacity advice for a proposed dense Télos transformer."""
import json
import platform
import sys

from telos.configs.solver import parse_human_number, solve_transformer_geometry
from telos.training.mlx_memory import GIB, plan_training_batch, training_memory_budget


def local_device():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        import mlx.core as mx
        from telos.training.hardware import detect_apple_silicon_profile
        device = detect_apple_silicon_profile()
        info = mx.device_info()
        return device.device_name + " · MLX", info["memory_size"], info.get("max_recommended_working_set_size")
    import torch
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        return device.name + " · CUDA", device.total_memory, None
    import psutil
    return "CPU", psutil.virtual_memory().total, None


def recommend(size, context, batch, vocab):
    target = parse_human_number(size)
    if not (1 <= target <= 10**12 and 1 <= context <= 1048576
            and 1 <= batch <= 1048576 and 1 <= vocab <= 10**7):
        raise ValueError("Check parameter count, context, batch and vocabulary.")
    model = solve_transformer_geometry(size, vocab_size=vocab)
    if not model or abs(model["actual_params"] - target) > target * .2:
        raise ValueError("No close dense geometry for this size and vocabulary. Adjust the target.")
    model["seq_len"] = context
    name, total, recommended = local_device()
    result = dict(device=name, memory=total, params=model["actual_params"])
    for label, capacity, cap in [(name, total, recommended)] + [
            (f"{n} GiB device", n * GIB, None) for n in (8, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256, 512)]:
        try:
            budget = training_memory_budget(capacity, recommended_bytes=cap)
            plan = plan_training_batch(result["params"], model, batch, budget)
        except (RuntimeError, ValueError):
            continue
        return dict(result, choice=label, **plan)
    return dict(result, choice=None)


if __name__ == "__main__":
    try:
        print(json.dumps(recommend(**json.load(sys.stdin))))
    except (ValueError, TypeError, KeyError, ImportError) as exc:
        sys.exit(str(exc))
