import pytest

from telos import desktop_hub as hub


def fake_hub(monkeypatch, pages):
    def get(url):
        for prefix, page in pages.items():
            if url.startswith(prefix):
                if isinstance(page, Exception):
                    raise page
                return page
        raise hub.HubError(404, "missing")
    monkeypatch.setattr(hub, "_get", get)


STORY = {"id": "org/stories", "downloads": 9, "gated": False, "tags": ["license:mit", "language:en", "size_categories:1K<n<10K"]}


def test_preview_reads_size_columns_samples_and_problems(monkeypatch):
    fake_hub(monkeypatch, {
        f"{hub.API}/datasets/org/stories": STORY,
        f"{hub.ROWS}/splits": {"splits": [{"config": "default", "split": "test"}, {"config": "default", "split": "train"}]},
        f"{hub.ROWS}/first-rows": {"features": [{"name": "id", "type": {"dtype": "int64"}}, {"name": "story", "type": {"dtype": "string"}}],
                                   "rows": [{"row": {"id": 1, "story": "Once upon a time."}}, {"row": {"id": 2, "story": ""}},
                                            {"row": {"id": 3, "story": "Once upon a time."}}]},
        f"{hub.ROWS}/size": {"size": {"dataset": {"num_rows": 3, "num_bytes_parquet_files": 120}}},
    })
    found = hub.preview("org/stories")
    assert (found["split"], found["text_column"], found["format"], found["license"]) == ("train", "story", "plain text", "mit")
    assert found["samples"] == ["Once upon a time.", "Once upon a time."]
    assert found["problems"] == {"empty": 1, "repeated": 1}
    assert (found["rows"], found["bytes"]) == (3, 120)


def test_gated_and_missing_datasets_explain_themselves(monkeypatch):
    fake_hub(monkeypatch, {f"{hub.API}/datasets/org/locked": {**STORY, "id": "org/locked", "gated": "manual"},
                           f"{hub.ROWS}/splits": hub.HubError(401, "gated")})
    locked = hub.preview("org/locked")
    assert locked["gated"] and locked["needs_access"]
    assert locked["url"] == "https://huggingface.co/datasets/org/locked"
    with pytest.raises(ValueError, match="no public dataset called org/none"):
        hub.preview("org/none")
    with pytest.raises(ValueError, match="org/name"):
        hub.preview("stories")


def test_text_column_is_only_asked_for_when_unclear():
    features = [{"name": name, "type": {"dtype": "string"}} for name in ("question", "answer", "tag")]
    rows = [{"question": "q" * 300, "answer": "a" * 400, "tag": "x"}]
    assert hub.text_column(features, rows) == ("answer", ["answer", "question", "tag"])
    assert hub.text_column(features[2:], [{"tag": "x"}]) == ("tag", [])
    assert hub.text_column([{"name": "Text", "type": {"dtype": "string"}}], []) == ("Text", [])


def test_formats_are_recognised_from_columns():
    assert hub.data_format(["messages"]) == "chat"
    assert hub.data_format(["prompt", "chosen", "rejected"]) == "preference pairs"
    assert hub.data_format(["instruction", "output"]) == "prompt and response"
    assert hub.data_format(["text"]) == "plain text"


def test_search_returns_cards(monkeypatch):
    fake_hub(monkeypatch, {f"{hub.API}/datasets?": [STORY]})
    assert hub.search("stories")["results"][0] == {"id": "org/stories", "downloads": 9, "likes": 0, "gated": False,
                                                    "license": "mit", "languages": ["en"], "size": "1K<n<10K"}
    assert hub.search("  ") == {"results": []}
