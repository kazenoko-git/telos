import json
import math
from types import SimpleNamespace

import pytest

from telos import desktop_perplexity as dp


class Words:
    """A tokenizer that makes one token per word, with character offsets like the real ones."""
    def encode(self, text, add_special_tokens=False):
        import re
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        return SimpleNamespace(ids=list(range(1, len(spans) + 1)), offsets=spans)


def fake(bos=0, context=1024):
    return SimpleNamespace(tokenizer=Words(), bos_id=bos, max_seq_len=context, backend="fake", vocab_size=100)


def test_every_token_costs_its_surprise_and_bits_per_byte_divide_by_the_text(monkeypatch):
    # Each token is given probability 1/2: one bit apiece.
    monkeypatch.setattr(dp, "_token_logprobs", lambda generator, ids: [math.log(0.5)] * (len(ids) - 1))
    text = "one two three four"
    found = dp.score(fake(), text, 100)
    assert found["tokens"] == 4 and found["perplexity"] == 2.0
    assert found["bits_per_byte"] == round(4 / len(text.encode()), 4)
    assert found["map"][0] == [0, 3, 1.0]
    assert found["blind_bits_per_byte"] == round(4 * math.log2(100) / len(text.encode()), 4)


def test_a_model_with_no_start_token_cannot_be_scored_on_its_first_token(monkeypatch):
    seen = []
    monkeypatch.setattr(dp, "_token_logprobs", lambda generator, ids: seen.append(list(ids)) or [math.log(0.5)] * (len(ids) - 1))
    found = dp.score(fake(bos=None), "one two three four", 100)
    assert found["tokens"] == 3 and seen == [[1, 2, 3, 4]]


def test_long_text_is_read_in_windows_the_model_fits(monkeypatch):
    seen = []
    monkeypatch.setattr(dp, "_token_logprobs", lambda generator, ids: seen.append(len(ids)) or [math.log(0.5)] * (len(ids) - 1))
    found = dp.score(fake(context=4), " ".join(["w"] * 10), 100)
    assert seen == [4, 4, 4, 2] and found["tokens"] == 10  # three words and the start token per window
    assert dp.score(fake(context=4), " ".join(["w"] * 10), 5)["tokens"] == 5


def test_passages_keep_short_paragraphs_and_cut_long_ones_at_sentences():
    text = "A short one.\n\n" + "This is a sentence. " * 40
    found = dp.passages(text)
    assert text[slice(*found[0])] == "A short one."
    assert all(end - start <= dp.PASSAGE for start, end in found)
    assert all(text[slice(*span)].strip().endswith(".") for span in found[1:-1])


def test_the_hardest_passage_is_the_one_it_was_most_surprised_by(monkeypatch):
    text = "easy easy easy.\n\nweird zork qux."
    costs = {"easy": 0.1, "easy.": 0.1, "weird": 3.0, "zork": 3.0, "qux.": 3.0}
    words = text.split()
    monkeypatch.setattr(dp, "_token_logprobs", lambda generator, ids: [-costs[words[i - 1]] for i in ids[1:]])
    found = dp.score(fake(), text, 100)
    easy, weird = found["passages"]
    assert weird["bits_per_byte"] > easy["bits_per_byte"]


def test_a_text_test_is_saved_once_and_read_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.jsonl").write_text(json.dumps({"text": "First note about the weather today."}) + "\n"
                                          + json.dumps({"text": "Second note about the sea.", "id": 3}) + "\n")
    assert dp.preview(str(tmp_path / "notes.jsonl"))["start"] == "First note about the weather today.\n\nSecond note about the sea."
    made = dp.make("Notes", path=str(tmp_path / "notes.jsonl"))
    assert made["path"].endswith("tests/notes.json") and dp.load(made["path"])["source"] == "notes.jsonl"
    pasted = dp.make("Notes", text="A pasted paragraph, long enough to measure.")
    assert pasted["path"].endswith("tests/notes-2.json") and dp.load(pasted["path"])["source"] == "Pasted in Télos"
    with pytest.raises(ValueError, match="too short"):
        dp.make("Tiny", text="hi")
    with pytest.raises(ValueError, match="name"):
        dp.make(" ", text="long enough text for a test here")


def test_models_that_only_send_text_are_explained_not_crashed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = dp.make("Notes", text="A pasted paragraph, long enough to measure.")
    with pytest.raises(ValueError, match="not how likely"):
        dp.run({"kind": "endpoint", "url": "http://x/v1", "model": "m"}, made["path"], 8)
    with pytest.raises(ValueError, match="Download"):
        dp.run({"kind": "hub", "id": "org/model"}, made["path"], 8)


def test_seen_in_training_finds_text_in_the_tokens_file(tmp_path):
    import json
    import numpy as np
    from telos.desktop_perplexity import seen_in_training
    corpus = np.arange(1000, dtype="uint16")
    (tmp_path / "train.bin").write_bytes(corpus.tobytes())
    (tmp_path / "train.bin.json").write_text(json.dumps({"dtype": "uint16"}))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"data": {"train_path": str(tmp_path / "train.bin")}}))
    assert seen_in_training(str(model), list(range(100, 300))) == 1.0
    assert seen_in_training(str(model), [5000 + i for i in range(200)]) == 0.0
    # Half the text from training, half new.
    assert 0 < seen_in_training(str(model), list(range(100, 200)) + [5000 + i for i in range(100)]) < 1
    # No tokens file named, or too short to tell.
    (model / "config.json").write_text(json.dumps({}))
    assert seen_in_training(str(model), list(range(100, 300))) is None
