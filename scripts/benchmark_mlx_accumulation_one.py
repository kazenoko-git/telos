"""Compare completed GA=1 updates against the parent training-step source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import types

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from telos.configs.solver import solve_transformer_geometry
from telos.models.mlx_transformer import MLXTelosTransformer
from telos.training.trainer_mlx import UnifiedMLXTrainer
from telos.training.mlx_step import MLXTrainingStep
from scripts.profile_mlx_training import system_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', default='f558146')
    p.add_argument('--variant', choices=['reference', 'candidate'], required=True)
    p.add_argument('--asynchronous', action='store_true')
    p.add_argument('--steps', type=int, default=160)
    p.add_argument('--warmup', type=int, default=16)
    p.add_argument('--microbatch', type=int, default=8)
    p.add_argument('--data', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.steps < 1 or args.warmup < 1 or args.microbatch < 1:
        p.error('steps, warmup and microbatch must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = subprocess.check_output(['git', 'show', f'{args.reference}:telos/training/mlx_step.py'], text=True)
    module = types.ModuleType('telos.training._reference_step')
    module.__package__ = 'telos.training'
    exec(compile(source, '<reference-step>', 'exec'), module.__dict__)
    cls = module.MLXTrainingStep if args.variant == 'reference' else MLXTrainingStep
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(128 * 1024**2)
    initial_system = system_sample()
    if initial_system['memory_free_percent'] <= 12 or initial_system['swap_free_mb'] <= 512:
        raise RuntimeError('Insufficient system memory headroom')
    mx.random.seed(42)
    geo = solve_transformer_geometry('50M')
    geo.update(seq_len=256, is_causal=True)
    model = MLXTelosTransformer(**geo)
    trainer = UnifiedMLXTrainer('ar', model, dict(model=geo, training=dict(precision='bfloat16', seed=42)))
    fn, state = trainer._setup_training_functions()
    fn = mx.compile(fn, inputs=state, outputs=state)
    opt = optim.AdamW(4e-4, weight_decay=.01, betas=[.9, .95], bias_correction=True)
    step = cls(model, opt, fn)
    corpus = np.memmap(args.data, dtype=np.uint16, mode='r')
    tokens = args.microbatch * 256
    if corpus.size < (args.steps + args.warmup) * tokens:
        raise ValueError('Corpus is too short for the requested comparison')
    times, losses = [], []
    started = None
    for i in range(args.warmup + args.steps):
        if i == args.warmup:
            step.synchronize()
            started = time.perf_counter()
        begin = time.perf_counter()
        opt.learning_rate = 4e-4 * (1 - .5 * i / (args.warmup + args.steps))
        batch = mx.array(np.asarray(corpus[i*tokens:(i+1)*tokens], dtype=np.int32).reshape(args.microbatch, 256))
        loss, _ = step([batch], asynchronous=args.asynchronous)
        if i >= args.warmup:
            times.append(time.perf_counter() - begin)
        if i == args.warmup + args.steps - 1:
            step.synchronize()
            elapsed = time.perf_counter() - started
            losses.append(loss.item())
        if i % 32 == 0:
            sample = system_sample()
            if sample['memory_free_percent'] <= 12 or sample['swap_free_mb'] <= 512:
                raise RuntimeError('System memory headroom guard')
        if mx.get_peak_memory() > 4 * 1024**3:
            raise RuntimeError('MLX allocation guard')
    tree_started = time.perf_counter()
    for _ in range(200):
        targets = [model.parameters(), opt.state, (loss, loss), opt.master_params]
        arrays = [v for _, v in tree_flatten(targets)]
    host_tree_seconds = (time.perf_counter() - tree_started) / 200
    tensors = {k: v for k, v in tree_flatten([model.parameters(), opt.state, opt.master_params, mx.random.state]) if isinstance(v, mx.array)}
    mx.save_safetensors(str(args.output.with_suffix('.safetensors')), tensors)
    result = dict(variant=args.variant, asynchronous=args.asynchronous, steps=args.steps,
                  warmup=args.warmup, microbatch=args.microbatch, sequence_length=256,
                  elapsed=elapsed, tokens_per_second=args.steps*tokens/elapsed,
                  host_step_seconds=times, final_loss=losses[-1], peak_mlx_bytes=mx.get_peak_memory(),
                  mlx_version=mx.__version__, reference=args.reference,
                  initial_system=initial_system, final_system=system_sample(),
                  reference_target_harvest_seconds=host_tree_seconds,
                  reference_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  candidate_sha256=hashlib.sha256(Path('telos/training/mlx_step.py').read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'host_step_seconds'}), flush=True)


if __name__ == '__main__':
    main()
