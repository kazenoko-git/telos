# Candidate benchmark assessment — 2026-11-20

Ran Gemini's unmodified `exp_v18x_candidates.py` twice, including full 50M AR CE ABBA training trials. Both processes exited successfully. No production code was edited, committed, or released.

Environment: Apple M5 Pro, 24 GB unified memory, macOS 27.2, Python 3.13.14, MLX 0.32.2, PyTorch 2.13.0. Checkout: `3eb97d4d`. Harness SHA-256: `d9befb927ae0825ce9597db1455c727d814ef5150dacb94fb795b7ab8a4d2a4f`.

Raw outputs: `exp_v18x_results.json` and `exp_v18x_results_repeat.json`. Captured stdout/stderr: `exp_v18x_run.log` and `exp_v18x_run_repeat.log`.

## Measurements

The harness's microbenchmark percentage is elapsed-time reduction; its training percentage is throughput increase. Positive means better within the measured setup. These are two runs, without clock/thermal matching or statistical confidence intervals.

| Candidate | Run 1 | Run 2 | Assessment |
| --- | ---: | ---: | --- |
| MLX CE forward + backward | +10.47% | +15.32% | Repeatable isolated improvement at the tested shape |
| MLX CE 50M AR training | +0.12% | -0.38% | No demonstrated end-to-end improvement |
| MLX SwiGLU | -51.30% | -0.04% | No demonstrated improvement |
| MLX QKV + RoPE | +8.58% | +0.52% | Gain did not hold at similar magnitude; first run had substantial within-ABBA drift |
| MLX FP32 clipping + AdamW | -22.86% | -22.99% | Consistent regression |
| MLX reliability metrics | +5.08% | +5.53% | Promising diagnostic timing; requires controlled memory/timing follow-up |
| PyTorch RMSNorm (MPS) | +4.33% | +3.32% | Small local forward improvement; CUDA/XLA untested |
| PyTorch single-shot CE (CPU) | +1.21% | +7.98% | Local forward measurement; CUDA/XLA untested |
| PyTorch topk (MPS) | +0.35% | +32.47% | Highly variable; CUDA/XLA untested |
| int32 CPU staging copy | +49.76% | +55.09% | Faster local NumPy copy; actual pinned staging/PCIe pipeline untested |
| PyTorch GQA expand + reshape (MPS) | +0.77% | +19.97% | Highly variable; CUDA/XLA untested |

## Numerical observations and acceptance gaps

- Isolated CE scalar mean loss matched exactly; maximum BF16 gradient difference was `3.725290298461914e-09` in both runs. Only one random input/shape and a mean-loss VJP were checked.
- Training final mean loss was reproducibly `5.384612` for baseline and `5.382908` for candidate, a difference of about `0.001704`. The harness reports only rounded final losses, with no parameter/optimizer-state comparison or acceptance threshold. This establishes a trajectory difference, not its cause or practical significance.
- SwiGLU and QKV reported zero scalar-sum output and gradient differences. Their output checks compare reduced sums rather than full output tensors, and their VJPs use all-ones upstream gradients; this is weaker than elementwise output and arbitrary-cotangent validation.
- The optimizer candidate has no numerical parity check. It repeatedly updates optimizer moments against the same input master weights rather than carrying returned parameters into subsequent benchmark calls. It also leaves moments in the initialization dtype, whereas production casts moments after its first step. This is not a full training comparison.
- Reliability metrics matched exactly on the generated input, but reported process-wide peak memory rose from `2104.9 MB` to `2443.4 MB` in both runs. Those peaks include other live experiment allocations and require fresh-process confirmation. This test uses baseline-then-candidate order, not ABBA.
- RMSNorm forward maximum difference was `4.76837158203125e-07`; CPU CE scalar losses matched; topk selected sets matched; GQA outputs matched. PyTorch backward parity was not tested. Routing ties and the complete refresh operation were not tested.
- The staging buffers in this harness are ordinary CPU tensors, not pinned buffers, and there is no CUDA transfer or downstream int32 compatibility test.
- End-to-end peak memory increased across later ABBA trials, including the final baseline, so the raw training peaks do not isolate candidate memory cost.
- There are no pass/fail assertions in the harness: successful execution means measurements completed, not that numerical acceptance passed.

## Disposition

No candidate is established by these runs as a release-ready, end-to-end training upgrade. Retain CE as an isolated-kernel lead and reliability metrics as a diagnostic-performance lead for further controlled validation. Do not infer CUDA or XLA performance from MPS/CPU measurements. Do not promote the clipping or SwiGLU changes on this evidence.
