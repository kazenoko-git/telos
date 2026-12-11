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
