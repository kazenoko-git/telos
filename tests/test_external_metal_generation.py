"""Exercise the generic Metal path without model-specific Télos code."""

import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from telos.inference.generation import TextGenerator
from telos.models.checkpoint import EXTERNAL_MLX_ARCHITECTURES
from telos.models.mlx_lm_causal import metal_bridge_available


@pytest.fixture
def metal_moe(tmp_path):
    pytest.importorskip("mlx_lm")
    if not metal_bridge_available():
        pytest.skip("MLX Metal required")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.mixtral import Model, ModelArgs

    config = {
        "model_type": "mixtral",
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 32,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    model = Model(ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    vocabulary = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, **{f"t{i}": i for i in range(3, 32)}}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_unseen_moe_auto_dispatch_and_token_parity(metal_moe):
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    assert "mixtral" not in EXTERNAL_MLX_ARCHITECTURES
    generator = TextGenerator.from_checkpoint(metal_moe, prefix_cache_entries=2)
    assert generator.backend == "mlx"
    assert generator.model.execution_engine == "mlx-lm"
    assert generator.prefix_cache.max_entries == 0
    ids = [3, 4, 5]
    reference = [token for token, _ in generate_step(mx.array(ids), generator.model.model, max_tokens=8)]
    assert list(generator._mlx_tokens(ids, 8, 0.0, 0, 1.0, None, "dynamic")) == reference
    options = dict(temperature=0.7, top_k=5, top_p=0.9, seed=12, max_new_tokens=5)
    first = generator.generate("t3 t4", **options)
    assert first == generator.generate("t3 t4", **options)
    assert generator.generate("t3 t4", max_new_tokens=4, cache="off") == generator.generate(
        "t3 t4", max_new_tokens=4,
    )


def test_late_metal_stream_fills_batch_and_preserves_tokens(metal_moe):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import aclosing

    from telos.inference.metal_batch import MetalBatch

    generator = TextGenerator.from_checkpoint(metal_moe)
    requests = [("t3 t4", 10), ("t6 t7 t8", 5)]
    expected = [generator.generate_with_stats(prompt, max_new_tokens=count) for prompt, count in requests]

    async def run():
        with ThreadPoolExecutor(max_workers=1) as worker:
            async def run_inference(fn, *args):
                return await asyncio.get_running_loop().run_in_executor(worker, fn, *args)

            batch = MetalBatch.create(generator, 2, run_inference)
            assert batch is not None
            first_token = asyncio.Event()
            histories = [[], []]

            async def collect(index):
                prompt, count = requests[index]
                stream = generator.stream_with_stats(prompt, max_new_tokens=count)
                decode = stream.decode_batch_token

                def record(token, ready):
                    histories[index].append(token)
                    if index == 0:
                        first_token.set()
                    return decode(token, ready)

                stream.decode_batch_token = record
                async with aclosing(batch.stream(stream)) as chunks:
                    text = "".join([chunk async for chunk in chunks])
                return text, stream.stats

            try:
                first = asyncio.create_task(collect(0))
                await asyncio.wait_for(first_token.wait(), 5)
                results = await asyncio.gather(first, collect(1))
            finally:
                await batch.close()
            return results, histories

    results, histories = asyncio.run(run())
    for (prompt, count), baseline, (text, stats), actual_ids in zip(requests, expected, results, histories, strict=True):
        ids = generator.tokenizer.encode(prompt, add_special_tokens=False).ids
        serial = []
        for token in generator.model.tokens(ids, count):
            serial.append(token)
            if token in generator.stop_ids:
                break
        assert actual_ids == serial
        assert (text, stats.finish_reason, stats.completion_tokens) == (
            baseline.text, baseline.stats.finish_reason, baseline.stats.completion_tokens,
        )


def test_external_metal_rejects_unenforceable_budget_before_loading(metal_moe, monkeypatch):
    from telos.models.mlx_lm_causal import MLXLMCausalGeneration

    def load(*args):
        pytest.fail("Weights must not load when the configured budget cannot be enforced")

    monkeypatch.setattr(MLXLMCausalGeneration, "from_checkpoint", load)
    with pytest.raises(ValueError, match="cannot enforce"):
        TextGenerator.from_checkpoint(metal_moe, device="mlx", memory_budget_mib=1)


def test_quantized_metal_reports_missing_gather_capability(metal_moe, monkeypatch):
    import mlx.core as mx

    config_path = metal_moe / "config.json"
    config = json.loads(config_path.read_text())
    config["quantization"] = {"bits": 4, "group_size": 32}
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(mx, "gather_qmm", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="requires MLX 0.32.5"):
        TextGenerator.from_checkpoint(metal_moe, device="mlx")
