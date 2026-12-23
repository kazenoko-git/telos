import json

import pytest

from telos import desktop_hub_examples as hub

ALPACA = [{"instruction": "Add the numbers.", "input": "2 and 3", "output": "5"},
          {"instruction": "Say hi.", "input": "", "output": "Hi!"}]
CHAT = [{"prompt": "x", "messages": [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hello?"},
                                     {"role": "assistant", "content": "Hi there."}]}]
SHAREGPT = [{"conversations": [{"from": "human", "value": "Name a colour."}, {"from": "gpt", "value": "Blue."},
                               {"from": "human", "value": "Another?"}, {"from": "gpt", "value": "Green."}]}]
PAIRS = [{"chosen": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "Good."}],
          "rejected": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "Bad."}]}]
TRANSCRIPTS = [{"chosen": "\n\nHuman: Help?\n\nAssistant: Sure, gladly.", "rejected": "\n\nHuman: Help?\n\nAssistant: No."}]
MATHS = [{"question": "1 + 1?", "answer": "One and one make 2.\n#### 2"}]


def examples(rows, method):
    mapping = hub.propose(rows, method)
    return [hub.build(row, method, mapping) for row in rows]


def test_instructions_join_their_input():
    assert examples(ALPACA, "sft") == [{"prompt": "Add the numbers.\n\n2 and 3", "response": "5"},
                                       {"prompt": "Say hi.", "response": "Hi!"}]


def test_a_chat_ends_in_its_last_assistant_turn():
    assert examples(CHAT, "sft") == [{"prompt": "Hello?", "response": "Hi there."}]
    assert examples(SHAREGPT, "sft") == [{"prompt": "User: Name a colour.\nAssistant: Blue.\nUser: Another?\nAssistant:",
                                          "response": "Green."}]


def test_preference_pairs_share_their_opening_as_the_prompt():
    assert examples(PAIRS, "dpo") == [{"prompt": "Q?", "chosen": "Good.", "rejected": "Bad."}]
    assert examples(TRANSCRIPTS, "dpo") == [{"prompt": "Human: Help?\n\nAssistant:", "chosen": "Sure, gladly.", "rejected": "No."}]


def test_a_checked_answer_keeps_only_the_final_number():
    assert examples(MATHS, "grpo") == [{"prompt": "1 + 1?", "answer": "2"}]


def test_a_chosen_column_overrides_the_guess():
    rows = [{"q": "Why?", "a": "Because.", "notes": "x"}]
    assert hub.propose(rows, "sft")["response"] is None
    assert hub.build(rows[0], "sft", {"prompt": "q", "response": "a"}) == {"prompt": "Why?", "response": "Because."}


def fake_rows(monkeypatch, rows):
    def get(url):
        if "/splits?" in url:
            return {"splits": [{"config": "default", "split": "train"}]}
        if "/rows?" in url:
            offset = int(url.split("offset=")[1].split("&")[0])
            length = int(url.split("length=")[1].split("&")[0])
            return {"rows": [{"row": row} for row in rows[offset:offset + length]], "num_rows_total": len(rows)}
        return {"cardData": {"license": "mit"}}
    monkeypatch.setattr(hub, "_get", get)


def test_match_says_what_is_missing(monkeypatch):
    fake_rows(monkeypatch, [{"title": "A", "body": "B"}])
    found = hub.match("org/notes", "sft")
    assert found["missing"] == ["prompt", "response"] and found["usable"] == 0 and found["license"] == "mit"


def test_save_writes_only_rows_that_make_examples(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    rows = [*ALPACA * 150, {"instruction": "", "input": "", "output": "lost"}]
    fake_rows(monkeypatch, rows)
    saved = hub.save("org/alpaca", "sft", {"prompt": "instruction + input", "response": "output"}, "default", "train", limit=250)
    lines = [json.loads(line) for line in open(saved["path"], encoding="utf-8")]
    assert saved["count"] == len(lines) == 250 and saved["path"].endswith("data/alpaca-sft.jsonl")
    assert lines[0] == {"prompt": "Add the numbers.\n\n2 and 3", "response": "5"}


def test_save_refuses_a_match_that_makes_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    fake_rows(monkeypatch, [{"title": "A"}])
    with pytest.raises(ValueError, match="Choose other columns"):
        hub.save("org/notes", "sft", {"prompt": "title", "response": "body"}, "default", "train")
    assert not list((tmp_path / "data").iterdir())


@pytest.mark.parametrize("name", ["../x", "nobody", "a/b/c"])
def test_dataset_names_are_owner_and_name(name):
    with pytest.raises(ValueError):
        hub.match(name, "sft")
