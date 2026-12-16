"""
Check native TorchTPU arithmetic or explicitly launch legacy XLA workers.
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

def _check_core_worker(index):
    import torch_xla.core.xla_model as xm
    dev = xm.xla_device()
    world = getattr(xm, "xworld_size", getattr(xm, "xrt_world_size", None))
    if callable(world):
        world = world()
    else:
        try:
            import torch_xla.runtime as xr
            world = xr.world_size()
        except Exception:
            world = "unknown"
    print(f"  [Core {index}] Online! Binding device: {dev}, Total World Size: {world}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", choices=("tpu", "xla"), default="tpu")
    if parser.parse_args().hardware == "tpu":
        import torch
        from telos.tpu import tpu_device, synchronize
        device = tpu_device()
        result = torch.ones(4, device=device).sum()
        synchronize()
        if result.device.type != "tpu" or result.item() != 4:
            raise RuntimeError("Native TPU arithmetic check failed")
        print(f"TorchTPU verified on {device}. Visible devices: {torch.tpu.device_count()}")
        return

    from telos.training.xla_utils import clean_tpu_environment
    clean_tpu_environment()
    import torch_xla.distributed.xla_multiprocessing as xmp
    xmp.spawn(_check_core_worker, args=(), nprocs=None)
    print("XLA worker check completed.")


if __name__ == "__main__":
    main()
