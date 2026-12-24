# Native TPU training

On a supported Google Cloud TPU VM, install CPU PyTorch and the Télos TPU extra from this checkout. Use a clean environment to avoid conflicting accelerator plugins.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[tpu]'
python -m telos pretrain --hardware tpu --paradigm ar --params 12M --synthetic --seq-len 64 --effective-batch 2 --max-steps 2 --checkpoint-dir smoke-tpu
```

The smoke run uses random tokens. Replace `--synthetic` with `--data path/to/tokens.bin` for training on prepared data. The native backend is available through pretraining, native post-training, benchmarks and native model evaluation. Desktop's TPU control requires a TPU host. It does not provision remote compute.

For a single multi-chip host, follow the [TorchTPU topology setup](https://github.com/google-pytorch/torch_tpu/blob/main/docs/distributed_support.md) before starting one worker per device. For example, after exporting the topology and world size, run

```sh
torchrun --nproc-per-node="$WORLD_SIZE" --module telos pretrain --hardware tpu --synthetic --max-steps 2 --checkpoint-dir smoke-distributed
```

The training process group uses `tpu_dist`. Include all workers in the effective batch. An explicit device count must match the launcher's world size. The legacy `--hardware xla` route remains available for older environments. XLA-specific SPMD configuration is separate from TorchTPU DDP.

This migration has local routing and CPU-backed tests. Physical TPU performance, multi-worker synchronization and resume still require hardware validation.
