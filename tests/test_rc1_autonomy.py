import json

import pytest
import torch
from safetensors.torch import load_file

from telos.data.tokenizer import load_tokenizer
from telos.inference.generation import TextGenerator
from telos.models.hf_causal import weight_signature
from telos.posttrain.trainer import posttrain
from telos.run import run_plan


def objective(logits, labels):
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100)


def custom_model(directory, config, *, dtype=None):
    from transformers import GPTNeoXForCausalLM

    model = GPTNeoXForCausalLM.from_pretrained(directory, local_files_only=True)
    model.gpt_neox.layers[0].attention.query_key_value.register_forward_hook(
        lambda _module, _args, output: output * 0.75,
    )
    return model if dtype is None else model.to(dtype=dtype)


@pytest.fixture
def external_model(tmp_path):
    transformers = pytest.importorskip("transformers")
    base = tmp_path / "base"
    tokenizer = load_tokenizer()
    model = transformers.GPTNeoXForCausalLM(transformers.GPTNeoXConfig(
        vocab_size=tokenizer.get_vocab_size(), hidden_size=16, num_attention_heads=2,
        num_hidden_layers=1, intermediate_size=32, max_position_embeddings=32,
        eos_token_id=tokenizer.token_to_id("[EOS]"),
    ))
    model.save_pretrained(base)
    tokenizer.save(str(base / "tokenizer.json"))
    return base


def test_external_custom_training_resumes_and_reloads(tmp_path, monkeypatch, external_model):
    from telos.training import inkling2_window_distill

    data = tmp_path / "examples.jsonl"
    data.write_text('{"prompt":"Hello","response":"world"}\n{"prompt":"Hi","response":"there"}\n')
    kwargs = dict(hardware="cpu", finetune="lora", max_steps=2, max_length=16,
                  save_every=1, batch_size=1, objective=f"{__name__}:objective",
                  model_factory=f"{__name__}:custom_model")
    reference = posttrain(external_model, data, tmp_path / "reference", **kwargs)
    output = tmp_path / "interrupted"

    def interrupted(*args, **options):
        raise RuntimeError("interrupted after checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(inkling2_window_distill, "export_adapter", interrupted)
        with pytest.raises(RuntimeError, match="interrupted after checkpoint"):
            posttrain(external_model, data, output, **kwargs)
    resumed = posttrain(external_model, data, output, resume=output / "training.resume.pt", **kwargs)
    expected, actual = load_file(reference), load_file(resumed)
    assert expected.keys() == actual.keys()
    assert all(torch.equal(expected[name], actual[name]) for name in expected)
    with pytest.raises(ValueError, match="same explicitly selected model factory"):
        TextGenerator.from_checkpoint(output, device="cpu")
    generator = TextGenerator.from_checkpoint(output, device="cpu", model_factory=kwargs["model_factory"])
    off = generator.generate_with_stats("Hello", max_new_tokens=2, cache="off")
    cached = generator.generate_with_stats("Hello", max_new_tokens=2, cache="dynamic")
    assert off.text == cached.text
    assert off.stats.completion_tokens > 0


def test_external_qlora_dpo_exports(tmp_path, external_model):
    data = tmp_path / "preferences.jsonl"
    data.write_text('{"prompt":"Hello","chosen":"world","rejected":"moon"}\n')
    adapter = posttrain(external_model, data, tmp_path / "dpo", hardware="cpu",
                        method="dpo", finetune="qlora", max_steps=1, max_length=16, batch_size=1)
    assert load_file(adapter)
    assert TextGenerator.from_checkpoint(adapter.parent, device="cpu").generate_with_stats("Hello", max_new_tokens=1).stats.completion_tokens


def test_external_cuda_qlora_stages_base_on_cpu(monkeypatch, external_model):
    from telos.posttrain import trainer

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    config = json.loads((external_model / "config.json").read_text())
    model = trainer._load_external_hf_torch(
        external_model, config, "bf16", torch.device("cuda:0"), quantize_on_cpu=True,
    )
    parameter = next(model.parameters())
    assert parameter.device.type == "cpu"
    assert parameter.dtype == torch.bfloat16


def test_external_cuda_requires_one_device(tmp_path, monkeypatch, external_model):
    from telos.posttrain import trainer

    monkeypatch.setattr(trainer, "_resolve_backend", lambda _: "cuda")
    with pytest.raises(ValueError, match="External CUDA post-training requires a single device"):
        posttrain(external_model, tmp_path / "data.jsonl", tmp_path / "out",
                  hardware="cuda", devices=2, finetune="qlora")
    assert not (tmp_path / "out").exists()


def test_sharded_weight_identity_checks_each_shard(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "a.safetensors"}}))
    shard = tmp_path / "a.safetensors"
    shard.write_bytes(b"one")
    original = weight_signature(index)
    shard.write_bytes(b"two")
    assert original != weight_signature(index)
    index.write_text(json.dumps({"weight_map": {"a": "../a.safetensors"}}))
    with pytest.raises(ValueError, match="shard path"):
        weight_signature(index)


def test_workflow_retries_then_verifies_outputs(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"max_seconds": 10, "steps": [{
        "name": "train", "args": ["posttrain", "--output", "out"], "retries": 1,
        "resume_checkpoint": "training.resume.pt", "outputs": ["model.safetensors"],
    }]}))
    state = tmp_path / "state.json"
    calls = []

    def worker(directory, args, seconds):
        calls.append(args)
        if len(calls) == 1:
            (directory / "training.resume.pt").write_bytes(b"checkpoint")
            return 1
        assert args[-2:] == ["--resume", str(directory / "training.resume.pt")]
        (directory / "model.safetensors").write_bytes(b"trained")
        return 0

    monkeypatch.setattr("telos.run._run_worker", worker)
    assert run_plan(plan, state)["steps"]["train"]["attempts"] == 2
    run_plan(plan, state)
    assert len(calls) == 2
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Outputs changed"):
        run_plan(plan, state)


def test_workflow_enforces_quality_and_uses_the_smaller_budget(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"max_seconds": 90, "usd_per_hour": 36, "max_estimated_usd": 0.3, "steps": [{
        "name": "eval", "args": ["eval"], "outputs": ["results.json"],
        "checks": [{"file": "results.json", "field": "summary.score", "op": ">=", "value": 0.8}],
    }]}))
    state = tmp_path / "state.json"

    def worker(directory, args, seconds):
        assert seconds == pytest.approx(30)
        (directory / "results.json").write_text('{"summary":{"score":0.7}}')
        return 0

    monkeypatch.setattr("telos.run._run_worker", worker)
    with pytest.raises(ValueError, match="score=0.7 fails"):
        run_plan(plan, state)
    result = json.loads(state.read_text())
    assert result["steps"]["eval"]["status"] == "failed"
    assert result["estimated_usd"] > 0


def test_real_dataprep_passes_vocab_and_tokenizer_into_pretraining(tmp_path):
    from telos.configs.builder import build_config
    from telos.dataprep.prepare import prepare_dataset

    source = tmp_path / "sample.txt"
    source.write_text("Hello world\n" * 20)
    tokenizer = tmp_path / "tokenizer.json"
    load_tokenizer().save(str(tokenizer))
    corpus = tmp_path / "corpus.bin"
    prepare_dataset(source, corpus, tokenizer_path=tokenizer)
    config = build_config("ar", d_model=16, n_layers=1, data_path=corpus, hardware="cpu", devices=1)
    assert config["model"]["vocab_size"] == load_tokenizer().get_vocab_size()
    assert config["data"]["tokenizer"] == str(tokenizer)


@pytest.mark.parametrize("autotune", [False, True])
def test_external_grpo_updates_and_reloads(tmp_path, external_model, autotune):
    data = tmp_path / "rewards.jsonl"
    data.write_text('{"prompt":"Hello","answer":"world"}\n{"prompt":"Hi","answer":"moon"}\n')
    path = posttrain(external_model, data, tmp_path / "grpo", hardware="cpu", method="grpo",
                     finetune="lora", max_steps=2, max_length=16, batch_size=2,
                     group_size=3, max_new_tokens=2, policy_updates=2, beta=0.1, save_every=1,
                     autotune_external=autotune)
    assert load_file(path)
    assert (path.parent / "training.resume.pt").is_file()
    if autotune:
        plan = json.loads((path.parent / "execution-plan.json").read_text())
        assert plan["selected"] in {"eager", "compiled"}
        assert plan["eager_seconds"] > 0
    assert TextGenerator.from_checkpoint(path.parent, device="cpu").generate_with_stats(
        "Hello", max_new_tokens=1,
    ).stats.completion_tokens


def test_tuner_checks_gradients_and_preserves_rng():
    from telos.models.torch_autotune import tune_torch

    weight = torch.nn.Parameter(torch.tensor(2.0))
    weight.grad = torch.tensor(8.0)
    inputs = torch.ones(2)

    def objective(ids):
        return (weight * ids).sum()

    def wrong_gradient(function):
        def execute(ids):
            value = function(ids)
            return value.detach() + 2 * (value - value.detach())
        return execute

    rng = torch.get_rng_state().clone()
    selected, trial = tune_torch(objective, (inputs,), parameters=(weight,), compiler=wrong_gradient)
    assert selected is objective
    assert "rejected" in trial.reason
    assert torch.equal(torch.get_rng_state(), rng)
    assert weight.grad.item() == 8.0


def test_server_interleaves_concurrent_completions():
    import asyncio
    import time
    from types import SimpleNamespace

    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from telos.inference.generation import GenerationStats, GenerationStream
    from telos.inference.server import create_app

    order = []

    def stream(prompt, **options):
        def tokens():
            for _ in range(9):
                order.append(prompt)
                time.sleep(0.01)
                yield prompt
        return GenerationStream(tokens(), lambda: GenerationStats(1, 9, "length", 0.01, 0.09))

    generator = SimpleNamespace(
        model=SimpleNamespace(), backend="pytorch", max_seq_len=32,
        checkpoint_dir=None, stream_with_stats=stream,
    )
    app = create_app(generator, max_active_requests=2)

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            responses = await asyncio.gather(*[
                client.post("/v1/completions", json={"prompt": prompt, "max_tokens": 9})
                for prompt in ("a", "b")
            ])
            assert [response.json()["choices"][0]["text"] for response in responses] == ["a" * 9, "b" * 9]

    asyncio.run(requests())
    assert len(set(order[:8])) == 2


def test_external_greedy_batch_matches_serial_tokens(external_model):
    generator = TextGenerator.from_checkpoint(external_model, device="cpu")
    prompts = ("Hello", "Hello")
    streams = [generator.stream_with_stats(prompt, max_new_tokens=5) for prompt in prompts]
    expected = [generator.generate_with_stats(prompt, max_new_tokens=5) for prompt in prompts]
    actual = generator.collect_greedy_batch(streams)
    assert actual == [item.text for item in expected]
    assert [stream.stats.completion_tokens for stream in streams] == [
        item.stats.completion_tokens for item in expected
    ]
    assert all(stream.stats.ttft_seconds is not None for stream in streams)


def test_automatic_warmup_is_never_more_than_a_tenth_of_the_run():
    from telos.configs.builder import build_config
    warmup = lambda steps: build_config("ar", max_steps=steps, hardware="cpu")["training"]["warmup_steps"]
    # Short runs reach their full learning rate; from 500 steps on, the rule is as before.
    assert [warmup(5), warmup(100), warmup(500), warmup(10_000), warmup(200_000)] == [1, 10, 50, 200, 2000]
