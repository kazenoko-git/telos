"""Native TorchTPU runtime. Configuration discovery never initializes a device."""
import os


def in_tpu_environment():
    from telos.training.xla_utils import is_tpu_environment
    return is_tpu_environment() or any(os.getenv(key) for key in (
        "TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES", "TPU_ACCELERATOR_TYPE"
    )) or os.path.exists("/dev/accel0")


def world_size():
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size < 1:
        raise ValueError("TorchTPU requires a positive WORLD_SIZE")
    return size


def tpu_device():
    import torch
    try:
        import torch_tpu  # noqa: F401 - registers the native PyTorch backend
    except (ImportError, OSError) as exc:
        raise RuntimeError("TorchTPU unavailable. Install 'telos-ml[tpu]' on a TPU VM.") from exc
    size = world_size()
    if size > 1:
        dist = torch.distributed
        if not dist.is_initialized():
            if not all(os.getenv(k) for k in ("RANK", "MASTER_ADDR", "MASTER_PORT")):
                raise RuntimeError("Launch one worker per TPU with torchrun after configuring the TPU topology.")
            dist.init_process_group(backend="tpu_dist")
        if dist.get_world_size() != size or dist.get_backend() != "tpu_dist":
            raise RuntimeError("TorchTPU needs a tpu_dist process group matching WORLD_SIZE")
    device = torch.device("tpu")
    if not torch.tpu.is_available():
        raise RuntimeError("TorchTPU is installed but no TPU is available on this host.")
    return device


def synchronize():
    import torch
    torch.accelerator.synchronize()
