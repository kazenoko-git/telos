"""Isolated audit/train coordinator; never modifies the installed MLX runtime."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path('/private/tmp/telos-v1.3.2-release/source')
LOCAL = Path(__file__).resolve().parent
RUNTIMES = {'0322': '', '0324': '/private/tmp/telos-mlx-0.32.4'}


def worker(qkv):
    sys.path.insert(0, str(SNAPSHOT))
    if os.environ.get('TELOS_AUDIT_MLX_PATH'):
        sys.path.insert(0, os.environ['TELOS_AUDIT_MLX_PATH'])
    import mlx.core as mx
    from telos.models.mlx_components import MLXBlock
    if qkv:
        from qkv_candidate import get_rope_cos_sin, fused_qkv_rope_bhtd
        table = get_rope_cos_sin(256)
        original = MLXBlock.__call__
        def fused_call(model, x, mask_override=None):
            if model.head_dim != 64 or model.n_heads != model.n_kv_heads or x.shape[1] != 256:
                return original(model, x, mask_override)
            q, k, v = fused_qkv_rope_bhtd(model.qkv_proj(model.norm1(x)), table)
            if mask_override is True or mask_override == 'causal':
                mask = 'causal'
            elif mask_override is False or (mask_override is None and not model.is_causal):
                mask = None
            elif model.is_causal:
                mask = 'causal'
            else:
                mask = mask_override
            kwargs = {'scale': 0.125}
            if mask is not None:
                kwargs['mask'] = mask
            if model.force_fused_attention:
                kwargs['force_fused'] = True
            a = mx.fast.scaled_dot_product_attention(q, k, v, **kwargs)
            x = x + model.out(a.transpose(0, 2, 1, 3).reshape(x.shape))
            return x + model.mlp(model.norm2(x))
        MLXBlock.__call__ = fused_call
    sys.argv = [str(SNAPSHOT / 'scripts/profile_mlx_training.py'), *sys.argv[sys.argv.index('--')+1:]]
    runpy.run_path(str(SNAPSHOT / 'scripts/profile_mlx_training.py'), run_name='__main__')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['audit', 'train', 'baseline-tests'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--updates', type=int, default=64)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(exist_ok=False, parents=True)
    if args.mode == 'baseline-tests':
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(SNAPSHOT)
        environment.pop('TELOS_AUDIT_MLX_PATH', None)
        command = [sys.executable, '-m', 'pytest',
                   str(SNAPSHOT/'tests/test_mlx_checkpoint_gradients.py'),
                   '--import-mode=importlib', '-q']
        proc = subprocess.run(command, cwd=SNAPSHOT, env=environment, capture_output=True, text=True)
        (output/'pytest.txt').write_text(proc.stdout+proc.stderr)
        print(proc.stdout+proc.stderr, flush=True)
        raise SystemExit(proc.returncode)
    env = os.environ.copy()
    env.update(MLX_MAX_OPS_PER_BUFFER='16', MLX_MAX_MB_PER_BUFFER='16')
    for key in ['MLX_METAL_FAST_SYNCH', 'MLX_SDPA_VJP_FALLBACK']:
        env.pop(key, None)
    (output / 'power.txt').write_text(subprocess.check_output(['pmset', '-g', 'custom'], text=True))
    results = []
    sequence = [(r, False) for r in RUNTIMES] if args.mode == 'audit' else [
        ('0322', False), ('0322', True), ('0324', False), ('0324', True),
        ('0324', True), ('0324', False), ('0322', True), ('0322', False)]
    for index, (runtime, qkv) in enumerate(sequence):
        name = f'{index:02d}_mlx{runtime}_' + ('qkv' if qkv else 'reference')
        target = output / name
        child_env = {**env, 'TELOS_AUDIT_MLX_PATH': RUNTIMES[runtime]}
        print('Starting', name, args.mode, flush=True)
        if args.mode == 'audit':
            command = [sys.executable, str(LOCAL/'audit.py'), '--output', str(target)]
        else:
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--qkv' if qkv else '--reference', '--',
                       '--output', str(target), '--tokens', str(args.updates*16384),
                       '--compiled-accumulation', '--force-fused-attention', '--experimental-packed-swiglu',
                       '--max-mlx-gib', '3.2', '--critical-memory-free-percent', '30',
                       '--critical-swap-free-mib', '768', '--data', str(ROOT/'data/english_corpus_5b.bin')]
        with (output / f'{name}.log').open('w') as log:
            proc = subprocess.run(command, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        if proc.returncode:
            raise RuntimeError(f'{name} failed; inspect its log. Remaining trials cancelled.')
        if args.mode == 'train':
            metadata = json.loads((target/'metadata.json').read_text())
            summary = json.loads((target/'summary.json').read_text())
            rows = [json.loads(line) for line in (target/'steps.jsonl').read_text().splitlines()]
            assert summary['status'] == 'complete' and len(rows) == args.updates, summary
            warmed = rows[12:]
            item = {'name': name, 'mlx_version': metadata['mlx_version'], 'qkv': qkv,
                    'tokens_per_second': len(warmed)*16384/sum(r['training_step_seconds'] for r in warmed),
                    'peak_mlx_gib': max(r['mlx_peak_bytes'] for r in rows)/1024**3, 'summary': summary}
        else:
            item = json.loads((target/'audit.json').read_text())
        results.append(item)
        (output/'results.json').write_text(json.dumps(results, indent=2)+'\n')
        print(json.dumps({k: v for k, v in item.items() if k not in ['parity', 'block_parity', 'block_timings_seconds', 'block_peak_bytes']}), flush=True)


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker('--qkv' in sys.argv)
    else:
        main()
