"""Native projection must preserve CE gradients and private state ownership."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal required", allow_module_level=True)

if not mx.device_info(mx.gpu).get("architecture", "").startswith("applegpu_g17"):
    pytest.skip("M5 required", allow_module_level=True)

from telos.training.mlx_native_projection import extension_path, native_projection_cross_entropy
from telos.training.mlx_losses import cross_entropy

if not extension_path().is_file():
    pytest.skip("Build the optional native projection extension", allow_module_level=True)


@pytest.mark.parametrize("rows,width,vocab", [(1, 2, 1), (15, 17, 41), (129, 64, 259), (33, 64, 2053)])
def test_native_loss_and_vjp_match_standard(rows, width, vocab):
    mx.random.seed(71)
    hidden = mx.random.normal((rows, width)).astype(mx.bfloat16)
    weight = (mx.random.normal((vocab, width)) * 0.125).astype(mx.bfloat16)
    targets = mx.arange(rows, dtype=mx.int32) * 313 % vocab
    cotangent = mx.linspace(-0.7, 1.0, rows)

    def evaluate(function):
        def loss(h, w):
            values = function(h, w, targets)
            return mx.sum(values * cotangent), values
        return mx.compile(mx.value_and_grad(loss, argnums=(0, 1)))(hidden, weight)

    (_, expected), reference = evaluate(lambda h, w, t: cross_entropy(h @ w.T, t))
    (_, actual), gradients = evaluate(native_projection_cross_entropy)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=5e-6, rtol=2e-6)
    for a, b in zip(reference, gradients):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        relative = mx.sqrt(mx.sum((a - b) ** 2) / mx.maximum(mx.sum(a ** 2), 1e-30)).item()
        assert relative < 0.015


def test_native_confident_target_gradient():
    hidden = mx.array([[1., 0.]], dtype=mx.bfloat16)
    weight = mx.zeros((257, 2), dtype=mx.bfloat16).at[0, 0].add(30.)
    target = mx.array([0])
    loss, gradient = mx.value_and_grad(
        lambda w: native_projection_cross_entropy(hidden, w, target).sum()
    )(weight)
    expected = np.log1p(256 * np.exp(-30))
    assert loss.item() == pytest.approx(expected, rel=5e-6)
    assert gradient[0, 0].item() == pytest.approx(-expected, rel=0.005)


def test_compiled_invocations_preserve_previous_gradients():
    mx.random.seed(42)
    hidden = mx.random.normal((33, 64)).astype(mx.bfloat16)
    weight = mx.random.normal((2053, 64)).astype(mx.bfloat16)
    targets = mx.arange(33, dtype=mx.int32)
    function = mx.compile(mx.value_and_grad(
        lambda h, w, cot: mx.sum(native_projection_cross_entropy(h, w, targets) * cot),
        argnums=(0, 1),
    ))
    first = function(hidden, weight, mx.ones((33,)) / 33)
    mx.eval(first)
    snapshots = [np.array(x.astype(mx.float32)) for x in first[1]]
    second = function(hidden, weight, mx.full((33,), -0.5) / 33)
    mx.eval(second)
    for old, current, later in zip(snapshots, first[1], second[1]):
        np.testing.assert_array_equal(old, np.array(current.astype(mx.float32)))
        np.testing.assert_allclose(np.array(later.astype(mx.float32)), -old * 0.5, rtol=0.015, atol=1e-6)


def test_native_ar_resume_replays_all_training_arrays(tmp_path):
    import copy
    from mlx.utils import tree_flatten
    from telos.models.mlx_transformer import MLXTelosTransformer
    from telos.training.trainer_mlx import UnifiedMLXTrainer
    from telos.training.checkpoint import read_resume

    data = tmp_path / "tokens.bin"
    (np.arange(80 * 16, dtype=np.uint16) % 93 + 4).tofile(data)
    config = dict(
        paradigm="ar",
        model=dict(vocab_size=97, d_model=64, n_layers=1, n_heads=2,
                   n_kv_heads=2, seq_len=16, is_causal=True),
        training=dict(max_steps=4, warmup_steps=1, batch_size=2,
                      gradient_accumulation=2, precision="bf16", max_lr=0.001,
                      min_lr=0.0001, seed=17, fused_vocab_loss=True,
                      fused_vocab_chunk_axis="native"),
        data=dict(train_path=str(data)),
        checkpoint=dict(checkpoint_dir=str(tmp_path / "control"), save_every_steps=2),
    )

    def trainer(settings):
        mx.random.seed(17)
        model = MLXTelosTransformer(97, 64, 1, 2, is_causal=True)
        return UnifiedMLXTrainer("ar", model, copy.deepcopy(settings))

    trainer(config).train()
    expected = read_resume(tmp_path / "control/checkpoint_final.resume.npz")
    config["checkpoint"]["checkpoint_dir"] = str(tmp_path / "resumed")
    resumed = trainer(config)
    resumed.load_checkpoint(tmp_path / "control/checkpoint_step_2.resume.npz")
    resumed.train()
    actual = read_resume(tmp_path / "resumed/checkpoint_final.resume.npz")
    for group in ("model", "master_params", "optimizer", "mlx_rng"):
        reference = dict(tree_flatten(expected[group]))
        found = dict(tree_flatten(actual[group]))
        assert reference.keys() == found.keys()
        for key in reference:
            assert mx.array_equal(reference[key], found[key]).item(), (group, key)
    assert expected["global_step"] == actual["global_step"] == 4
    assert expected["next_row"] == actual["next_row"]
