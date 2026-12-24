import json

import pytest

from telos import desktop_eval as de


def fake_evaluate(checkpoint, suite, **options):
    assert options.pop("output_path").endswith("report.json")
    if checkpoint == "broken":
        raise RuntimeError("Out of memory\nCould not load broken")
    if suite == "document512":
        return {"tracks": {"direct_qa": {"records": [
            {"case_id": "a", "prompt": "Doc?", "raw_completion": checkpoint, "grade": {"answer_correct": checkpoint == "/m/good"}}]}}}
    assert options["mode"] == "functional" and options["benchmark_type"] == "math"
    return {"math": {"tasks": [{"id": "q1", "prompt": "1+1?", "answer": "2" if checkpoint == "/m/good" else "3",
                                "expected": "2", "outcome": "PASSED" if checkpoint == "/m/good" else "FAILED_ASSERTION"}]}}


def test_every_model_answers_every_suite_side_by_side(tmp_path):
    out = tmp_path / "r.json"
    contenders = [{"kind": "local", "path": "/m/good"}, {"kind": "local", "path": "/x/good"}, {"kind": "local", "path": "broken"}]
    lines = []
    de.run(contenders, ["gsm8k", "document512"], 4, str(out), evaluate=fake_evaluate, say=lambda text, **_: lines.append(text))
    saved = json.loads(out.read_text())
    assert [model["name"] for model in saved["models"]] == ["good", "good (2)", "broken"]
    assert saved["scores"]["good"] == {"gsm8k": {"correct": 1, "total": 1}, "document512": {"correct": 1, "total": 1}}
    assert saved["scores"]["broken"]["gsm8k"] == {"error": "Could not load broken"}
    row = saved["cases"]["gsm8k"][0]
    assert row["expected"] == "2" and row["answers"]["good"] == {"text": "2", "correct": True}
    assert row["answers"]["good (2)"]["correct"] is False and "broken" not in row["answers"]
    assert lines[0] == "Testing good on grade-school maths (1 of 6)" and lines[-1].startswith("Saved comparison to")
    with pytest.raises(FileExistsError):
        de.run(contenders, ["gsm8k"], 4, str(out), evaluate=fake_evaluate, say=lambda *a, **k: None)


def test_contenders_turn_into_engine_options():
    assert de._engine_options({"kind": "endpoint", "url": "http://h/v1/", "model": "m"}) == ("m", {"backend": "openai_api", "api_base": "http://h/v1"})
    assert de._engine_options({"kind": "local", "path": "/p"}) == ("/p", {})
    with pytest.raises(ValueError, match="URL"):
        de._engine_options({"kind": "endpoint", "url": "http://h"})
    with pytest.raises(ValueError, match="test"):
        de.run([{"kind": "local", "path": "/p"}], ["nope"], 1, "x.json")


def test_bundled_suites_are_listed_with_their_sizes():
    found = {suite["id"]: suite for suite in de.suites()}
    assert found["gsm8k"]["count"] > 100 and found["gsm8k"]["title"] == "Grade-school maths"


def test_every_bundled_suite_is_grouped_sourced_and_honest_about_what_it_needs(monkeypatch):
    found = {suite["id"]: suite for suite in de.suites()}
    assert set(found) == set(de.SUITES)
    for suite in found.values():
        assert suite["group"] in de.GROUPS and suite["source"] and suite["count"] > 0
    assert found["gpqa_diamond"]["source"].startswith("GPQA Diamond")
    assert "C#" in found["humaneval_cs"]["unavailable"] and "React" in found["react"]["unavailable"]
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert de.suites()[[s["id"] for s in de.suites()].index("humaneval_java")]["unavailable"] == "Needs a Java JDK, which is not installed."
    with pytest.raises(ValueError, match="test"):
        de.run([{"kind": "local", "path": "/p"}], ["react"], 1, "x.json")


def test_your_own_test_runs_beside_the_bundled_ones(tmp_path, monkeypatch):
    from telos import desktop_owntest as ot
    monkeypatch.chdir(tmp_path)
    ot.make("Capitals", {"how": "exact"}, cases=[{"prompt": "France?", "answer": "Paris"}])

    class Fake:
        def __init__(self, contender): self.right = contender["path"] == "/m/good"
        def ask(self, prompt, tokens): return ("Paris" if self.right else "Lyon"), 0.2, 30.0
    monkeypatch.setattr(ot, "Asker", Fake)
    lines = []
    found = de.run([{"kind": "local", "path": "/m/good"}, {"kind": "local", "path": "/m/bad"}], ["test:tests/capitals.json", "gsm8k"],
                   5, str(tmp_path / "r.json"), evaluate=fake_evaluate, say=lambda text, **_: lines.append(text))
    assert found["suites"][0] == {"id": "test:tests/capitals.json", "title": "Capitals"}
    assert found["scores"]["good"]["test:tests/capitals.json"] == {"correct": 1, "total": 1}
    answer = found["cases"]["test:tests/capitals.json"][0]["answers"]["bad"]
    assert answer == {"text": "Lyon", "correct": False, "why": "Not the same answer", "seconds": 0.2, "per_second": 30.0}
    assert lines[0] == "Testing good on Capitals (1 of 4)"
