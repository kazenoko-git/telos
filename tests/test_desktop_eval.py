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
    from telos import desktop_owntest as owntest
    monkeypatch.chdir(tmp_path)
    owntest.make("Capitals", {"how": "exact"}, cases=[{"prompt": "France?", "answer": "Paris"}])

    class Fake:
        def __init__(self, contender): self.right = contender["path"] == "/m/good"
        def ask(self, prompt, tokens): return ("Paris" if self.right else "Lyon"), 0.2, 30.0
    monkeypatch.setattr(owntest, "Asker", Fake)
    lines = []
    found = de.run([{"kind": "local", "path": "/m/good"}, {"kind": "local", "path": "/m/bad"}], ["test:tests/capitals.json", "gsm8k"],
                   5, str(tmp_path / "r.json"), evaluate=fake_evaluate, say=lambda text, **_: lines.append(text))
    assert found["suites"][0] == {"id": "test:tests/capitals.json", "title": "Capitals"}
    assert found["scores"]["good"]["test:tests/capitals.json"] == {"correct": 1, "total": 1}
    answer = found["cases"]["test:tests/capitals.json"][0]["answers"]["bad"]
    assert answer == {"text": "Lyon", "correct": False, "why": "Not the same answer", "seconds": 0.2, "per_second": 30.0}
    assert lines[0] == "Testing good on Capitals (1 of 4)"


def test_a_text_is_measured_in_bits_per_byte_beside_the_question_tests(tmp_path, monkeypatch):
    import json as _json
    from telos import desktop_eval, desktop_perplexity
    monkeypatch.chdir(tmp_path)
    made = desktop_perplexity.make("Our emails", text="Dear team. The build is green.\n\nThanks for the patience.")
    suite = "test:tests/our-emails.json"
    from telos import desktop_owntest
    assert [t["grade"] for t in desktop_owntest.listing()] == ["text"]

    def measure(contender, path, max_tasks):
        assert path == "tests/our-emails.json"
        return {"bits_per_byte": 1.5 if contender["path"] == "a" else 2.0, "perplexity": 9.0, "tokens": 12, "bytes": 52,
                "seconds": 0.1, "passages": [{"start": 0, "end": 30, "bits_per_byte": 1.2}], "map": [[0, 4, 3.1]]}
    monkeypatch.setattr(desktop_perplexity, "run", measure)
    out = tmp_path / "c.json"
    said = []
    desktop_eval.run([{"kind": "local", "path": "a"}, {"kind": "local", "path": "b"}], [suite], 8, str(out),
                     say=lambda line, **_: said.append(line))
    result = _json.loads(out.read_text())
    assert result["suites"] == [{"id": suite, "title": "Our emails"}]
    assert result["scores"]["a"][suite]["bits_per_byte"] == 1.5 and "correct" not in result["scores"]["a"][suite]
    assert result["texts"][suite]["text"].startswith("Dear team.")
    assert result["texts"][suite]["models"]["b"]["passages"] == [[0, 30, 1.2]]
    assert suite not in result["cases"] and "Score: a · " + suite + " · 1.5 bits per byte" in said
    assert made["characters"] == 56


def test_every_model_that_ran_is_timed_the_same_way_and_a_failed_timing_keeps_the_scores(tmp_path, monkeypatch):
    import json as _json
    from telos import desktop_eval
    monkeypatch.setattr(desktop_eval, "evaluate_pair", lambda contender, suite, max_tasks, evaluate=None:
                        [{"id": "1", "prompt": "q", "expected": "a", "answer": "a", "correct": True}]
                        if contender["path"] != "broken" else (_ for _ in ()).throw(ValueError("cannot load")))

    def timer(contender):
        if contender["path"] == "slow":
            raise RuntimeError("Network error\nConnection refused")
        return {"words_per_second": 120.5, "first_seconds": 0.2, "seconds": 0.6}
    said = []
    out = tmp_path / "c.json"
    desktop_eval.run([{"kind": "local", "path": "fast"}, {"kind": "local", "path": "slow"}, {"kind": "local", "path": "broken"}],
                     ["gsm8k"], 1, str(out), say=lambda line, **_: said.append(line), time_model=timer)
    result = _json.loads(out.read_text())
    assert result["speed"] == {"fast": {"words_per_second": 120.5, "first_seconds": 0.2, "seconds": 0.6},
                               "slow": {"error": "Connection refused"}}
    assert result["scores"]["slow"]["gsm8k"] == {"correct": 1, "total": 1}
    assert "Speed: fast · 120.5 words a second" in said and "Timing broken" not in said


def test_blueprint_classifiers_are_compared_on_examples_they_never_saw(tmp_path, monkeypatch):
    import json as _json
    from telos import desktop_eval, desktop_blueprint_eval
    seen = []

    def fake(path, max_tasks, dataset=None):
        seen.append((path, max_tasks, dataset))
        return {"kind": "classifier", "correct": 83, "total": 100, "seen": "fresh", "common": {"name": "circle", "accuracy": 0.25},
                "classes": ["circle"], "confusion": [[83]], "per_class": [], "wrong": [], "wrong_count": 17}
    monkeypatch.setattr(desktop_blueprint_eval, "evaluate", fake)
    out = tmp_path / "c.json"
    desktop_eval.run([{"kind": "blueprint", "path": "checkpoints/blueprint-a", "name": "Shape spotter"},
                      {"kind": "local", "path": "ar"}], ["unseen", "unseen:/data/t.csv"], 8, str(out), time_model=lambda c: 1 / 0)
    result = _json.loads(out.read_text())
    assert result["suites"][0]["title"] == "Examples it never saw" and result["suites"][1]["title"] == "t.csv"
    assert result["scores"]["Shape spotter"]["unseen"] == {"correct": 83, "total": 100, "seen": "fresh", "common": {"name": "circle", "accuracy": 0.25}}
    assert result["classified"]["unseen"]["Shape spotter"]["wrong_count"] == 17
    assert seen == [("checkpoints/blueprint-a", 8, None), ("checkpoints/blueprint-a", 8, "/data/t.csv")]
    assert "Examples it never saw are for Blueprint" in result["scores"]["ar"]["unseen"]["error"]
    assert "speed" not in result  # classifiers are not timed, and ar ran nothing


def test_forecasters_are_compared_by_how_far_off_they_were(tmp_path, monkeypatch):
    import json as _json
    from telos import desktop_eval, desktop_blueprint_eval
    monkeypatch.setattr(desktop_blueprint_eval, "evaluate", lambda path, max_tasks, dataset=None: {
        "kind": "forecaster", "seen": "held out", "total": 20, "mean_error": 0.04, "naive_error": 0.08, "skill": 0.5,
        "better": 18, "columns": ["temp"], "lines": [], "worst": []})
    out = tmp_path / "c.json"
    desktop_eval.run([{"kind": "blueprint", "path": "checkpoints/blueprint-f", "name": "Weather"}], ["unseen"], 8, str(out))
    result = _json.loads(out.read_text())
    assert result["scores"]["Weather"]["unseen"] == {"mean_error": 0.04, "naive_error": 0.08, "skill": 0.5, "better": 18, "total": 20, "seen": "held out"}
    assert result["forecasts"]["unseen"]["Weather"]["columns"] == ["temp"]


def test_cleaners_and_makers_are_kept_with_their_examples(tmp_path, monkeypatch):
    import json as _json
    from telos import desktop_eval, desktop_blueprint_eval
    answers = {"checkpoints/blueprint-c": {"kind": "cleaner", "seen": "fresh", "total": 32, "mean_error": 0.002, "naive_error": 0.01,
                                           "baseline": "doing nothing", "skill": 0.8, "better": 32, "examples": [{"rank": "best"}]},
               "checkpoints/blueprint-m": {"kind": "maker", "seen": "held out", "total": 48, "real": 4, "looks_real": 0.5,
                                           "variety": 0.25, "copies": 2, "reference": None, "made_samples": []}}
    monkeypatch.setattr(desktop_blueprint_eval, "evaluate", lambda path, max_tasks, dataset=None: answers[path])
    out = tmp_path / "c.json"
    desktop_eval.run([{"kind": "blueprint", "path": path, "name": path[-1]} for path in answers], ["unseen"], 8, str(out))
    result = _json.loads(out.read_text())
    assert result["scores"]["c"]["unseen"]["baseline"] == "doing nothing" and result["cleaned"]["unseen"]["c"]["examples"]
    assert result["scores"]["m"]["unseen"] == {"looks_real": 0.5, "variety": 0.25, "copies": 2, "total": 48, "real": 4,
                                               "seen": "held out", "reference": None}
    assert "made" in result and "m" in result["made"]["unseen"]
