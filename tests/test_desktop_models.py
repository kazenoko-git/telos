import json

import pytest

from telos import desktop_models as models

GiB = 2**30
QWEN = {"id": "Qwen/Qwen3-0.6B", "pipeline_tag": "text-generation", "downloads": 9, "gated": False,
        "config": {"model_type": "qwen3"}, "cardData": {"license": "apache-2.0"},
        "safetensors": {"total": 750_000_000, "parameters": {"BF16": 750_000_000}}}


def test_a_small_supported_model_fits_and_says_so():
    found = models.card(QWEN, {"qwen3"}, 24 * GiB)
    assert (found["fits"], found["license"], found["bytes"]) == ("yes", "apache-2.0", 1_500_000_000)
    assert "refusal" not in found and "24 GB" in found["words"]


def test_a_large_model_falls_back_to_four_bit_or_does_not_fit():
    big = {**QWEN, "safetensors": {"total": 8 * 10**9, "parameters": {"BF16": 8 * 10**9}}}
    assert models.card(big, {"qwen3"}, 16 * GiB)["finetune"] == "qlora"
    huge = {**QWEN, "safetensors": {"total": 70 * 10**9, "parameters": {"BF16": 70 * 10**9}}}
    assert models.card(huge, {"qwen3"}, 16 * GiB)["fits"] == "no"


def test_mlx_four_bit_models_are_sized_from_their_bits():
    small = {**QWEN, "config": {"model_type": "qwen3", "quantization_config": {"bits": 4}},
             "safetensors": {"total": 600_000_000, "parameters": {"U32": 600_000_000}}}
    assert models.card(small, {"qwen3"}, 24 * GiB)["bytes"] < 400_000_000


@pytest.mark.parametrize("change, words", [
    ({"config": {"model_type": "bert"}}, "cannot fine-tune bert"),
    ({"pipeline_tag": "feature-extraction"}, "feature extraction"),
    ({"safetensors": None}, "no Safetensors"),
    ({"config": {"model_type": "qwen3", "quantization_config": {"quant_method": "awq", "bits": 4}}}, "awq"),
])
def test_models_telos_cannot_use_say_why(change, words):
    assert words in models.card({**QWEN, **change}, {"qwen3"}, 24 * GiB)["refusal"]


def test_search_puts_usable_models_first(monkeypatch):
    bert = {**QWEN, "id": "org/bert", "config": {"model_type": "bert"}}
    monkeypatch.setattr(models, "_get", lambda url: [bert, QWEN])
    monkeypatch.setattr(models, "architectures", lambda: {"qwen3"})
    found = models.search("qwen")["models"]
    assert [item["id"] for item in found] == ["Qwen/Qwen3-0.6B", "org/bert"]


def test_download_reports_progress_and_marks_where_it_came_from(monkeypatch, tmp_path, capsys):
    from telos.models import download as hub_download
    monkeypatch.setattr(hub_download, "plan", lambda repo: (repo, "a" * 40, {"config.json": 2, "model.safetensors": 4}))

    def fetch(repo, revision, selected, destination):
        (destination / "config.json").write_text("{}")
        (destination / "model.safetensors").write_bytes(b"1234")
        return destination
    monkeypatch.setattr(hub_download, "fetch", fetch)
    models.download("Qwen/Qwen3-0.6B", tmp_path)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    folder = tmp_path / "models" / "Qwen--Qwen3-0.6B"
    assert lines[0]["state"] == "starting" and lines[0]["total"] == 6
    assert lines[-1] == {"state": "done", "done": 6, "total": 6, "path": str(folder)}
    assert json.loads((folder / "telos-download.json").read_text())["repo"] == "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize("repo", ["../etc", "no-owner", "a/b/c"])
def test_download_refuses_names_that_are_not_owner_and_model(repo, tmp_path):
    with pytest.raises(ValueError):
        models.download(repo, tmp_path)


def test_bytes_are_counted_from_the_hub_progress_bars():
    import sys
    import huggingface_hub.utils  # noqa: F401
    module = sys.modules["huggingface_hub.utils.tqdm"]
    original, counted = module.tqdm, [0]
    restore = models._count_bytes(counted)
    with module.tqdm(unit="B", total=10, initial=2, disable=True) as bar:
        bar.update(5)
    with module.tqdm(total=3, disable=True) as files:
        files.update(3)
    restore()
    assert counted[0] == 7 and module.tqdm is original
