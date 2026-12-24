import json
import shutil
import sys

import pytest

from telos import desktop_owntest as owntest


def test_exact_ignores_case_spacing_and_end_punctuation_and_reads_the_first_line():
    case = {"answer": "Paris"}
    assert owntest.grade(case, "  paris.", "exact")[0]
    assert owntest.grade(case, "Paris\nIt is the capital and largest city.", "exact")[0]
    assert owntest.grade(case, "**Paris**", "exact")[0]
    assert owntest.grade(case, "Lyon", "exact") == (False, "Not the same answer")


def test_contains_and_pattern():
    assert owntest.grade({"answer": "blue whale"}, "The largest animal is the Blue  Whale.", "contains")[0]
    assert not owntest.grade({"answer": "blue whale"}, "An elephant.", "contains")[0]
    assert owntest.grade({}, "Call me at 555-1234", "pattern", {"pattern": r"\d{3}-\d{4}"})[0]
    assert owntest.grade({}, "no number", "pattern", {"pattern": r"\d{3}-\d{4}"}) == (False, "Does not match the pattern")


@pytest.mark.parametrize("reply, right", [
    ("She has 72 clips in all.", True), ("#### 72", True), ("The answer is $72.00", True),
    ("\\boxed{72} after checking 3 cases", True), ("1,000 minus 928 is 72", True), ("It is 71.", False),
    ("<think>maybe 70</think> 72", True),
])
def test_number_reads_the_last_number(reply, right):
    assert owntest.grade({"answer": "72"}, reply, "number")[0] is right


def test_number_handles_fractions_and_no_number():
    assert owntest.grade({"answer": "0.5"}, "It is 1/2", "number")[0]
    assert owntest.grade({"answer": "3"}, "I do not know", "number") == (False, "No number in the reply")


@pytest.mark.parametrize("reply, right", [("B", True), ("(B) Mars", True), ("The answer is B.", True),
                                          ("Answer: b", True), ("A. Venus", False), ("Mars is red", False)])
def test_choice_reads_the_letter(reply, right):
    case = {"answer": "B", "choices": ["Venus", "Mars", "Pluto"]}
    assert owntest.grade(case, reply, "choice")[0] is right


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="needs an OS sandbox")
def test_code_runs_the_reply_against_the_tests():
    case = {"prompt": "def add(a, b):\n", "tests": "assert add(2, 3) == 5"}
    assert owntest.grade(case, "```python\ndef add(a, b):\n    return a + b\n```", "code")[0]
    assert owntest.grade(case, "    return a + b\n", "code")[0]  # a reply that finishes the signature
    assert not owntest.grade(case, "def add(a, b):\n    return a - b", "code")[0]


def test_judge_asks_another_model_for_a_verdict():
    class Judge:
        def __init__(self, verdict): self.verdict, self.asked = verdict, []
        def ask(self, prompt, tokens): self.asked.append(prompt); return self.verdict, 0.1, None
    yes, no = Judge("RIGHT."), Judge("Wrong: it misses the point")
    case = {"prompt": "Why is the sky blue?", "answer": "Rayleigh scattering"}
    assert owntest.grade(case, "Short light scatters more.", "judge", {"how": "judge"}, yes)[0]
    assert "Rayleigh scattering" in yes.asked[0] and "Short light" in yes.asked[0]
    assert owntest.grade(case, "Because of the ocean.", "judge", {"how": "judge"}, no) == (False, "The judge said it is wrong")


def test_choices_are_written_into_the_question():
    asked = owntest.question_for({"prompt": "Red planet?", "choices": ["Venus", "Mars"]}, "choice")
    assert "A. Venus\nB. Mars" in asked and asked.endswith("letter of the right choice.")


def test_files_of_every_shape_are_read_and_matched(tmp_path):
    csv_file = tmp_path / "capitals.csv"
    csv_file.write_text("question,answer\nCapital of France?,Paris\nCapital of Peru?,Lima\n")
    found = owntest.preview(str(csv_file))
    assert found["mapping"] == {"prompt": "question", "answer": "answer"} and found["grade"] == "exact"
    assert found["cases"][0] == {"prompt": "Capital of France?", "answer": "Paris"}

    mmlu = tmp_path / "mmlu.jsonl"
    mmlu.write_text(json.dumps({"question": "Red planet?", "choices": ["Venus", "Mars"], "answer": 1}) + "\n")
    found = owntest.preview(str(mmlu))
    assert found["grade"] == "choice" and found["cases"][0] == {"prompt": "Red planet?", "choices": ["Venus", "Mars"], "answer": "B"}

    arc = tmp_path / "arc.json"
    arc.write_text(json.dumps([{"question": "Q?", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "A"}]))
    assert owntest.preview(str(arc))["cases"][0]["choices"] == ["x", "y"]

    gsm = tmp_path / "gsm.jsonl"
    gsm.write_text(json.dumps({"question": "2+2?", "answer": "Two and two.\n#### 4"}) + "\n")
    found = owntest.preview(str(gsm))
    assert found["grade"] == "number" and found["cases"][0]["answer"] == "4"

    mbpp = tmp_path / "mbpp.jsonl"
    mbpp.write_text(json.dumps({"text": "Add two numbers.", "test_list": ["assert add(1, 2) == 3"]}) + "\n")
    found = owntest.preview(str(mbpp))
    assert found["grade"] == "code" and found["cases"][0]["tests"] == "assert add(1, 2) == 3"

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"q": 1}\nnot json\n')
    with pytest.raises(ValueError, match="Line 2"):
        owntest.read_rows(str(bad))


def test_a_test_is_written_once_under_tests_and_checked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = owntest.make("Capitals", {"how": "exact"}, cases=[{"prompt": "France?", "answer": "Paris"}, {"prompt": "", "answer": "x"}])
    assert made["count"] == 1 and made["path"].endswith("tests/capitals.json")
    again = owntest.make("Capitals", {"how": "exact"}, cases=[{"prompt": "Peru?", "answer": "Lima"}])
    assert again["path"].endswith("tests/capitals-2.json")
    test = owntest.load(made["path"])
    assert test["schema"] == owntest.SCHEMA and test["cases"] == [{"prompt": "France?", "answer": "Paris"}]
    with pytest.raises(ValueError, match="no answer"):
        owntest.make("X", {"how": "number"}, cases=[{"prompt": "Q?"}])
    with pytest.raises(ValueError, match="letters A to B"):
        owntest.make("X", {"how": "choice"}, cases=[{"prompt": "Q?", "choices": ["a", "b"], "answer": "D"}])
    with pytest.raises(ValueError, match="regular expression"):
        owntest.make("X", {"how": "pattern", "pattern": "("}, cases=[{"prompt": "Q?"}])
    with pytest.raises(ValueError, match="judges"):
        owntest.make("X", {"how": "judge"}, cases=[{"prompt": "Q?", "answer": "a"}])


def test_run_asks_every_case_and_grades_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = owntest.make("Sums", {"how": "number"}, cases=[{"prompt": "1+1?", "answer": "2"}, {"prompt": "2+2?", "answer": "4"}])

    class Fake:
        def ask(self, prompt, tokens):
            return ("It is 2" if "1+1" in prompt else "5"), 0.5, 20.0
    cases = owntest.run({"kind": "local", "path": "x"}, made["path"], 0, asker=Fake())
    assert [case["correct"] for case in cases] == [True, False]
    assert cases[1]["why"] == "Said 5" and cases[0]["expected"] == "2" and cases[0]["per_second"] == 20.0


def test_hub_shaped_rows_match_their_answer_columns():
    arc = [{"question": "Q?", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "B"}]
    assert owntest.case_of(arc[0], owntest.propose(arc)) == {"prompt": "Q?", "choices": ["x", "y"], "answer": "B"}
    truthful = [{"question": "Seeds?", "best_answer": "Nothing happens", "correct_answers": ["Nothing", "Fine"]}]
    assert owntest.propose(truthful) == {"prompt": "question", "answer": "best_answer"}
    mbpp = [{"text": "Remove a character.", "test_list": ["assert f(1) == 2"], "challenge_test_list": ["assert f(2) == 3", "assert f(3) == 4"]}]
    assert owntest.propose(mbpp) == {"prompt": "text", "tests": "test_list"}
    case = owntest.case_of(mbpp[0], owntest.propose(mbpp))
    assert "Your code should pass this test:\nassert f(1) == 2" in owntest.question_for(case, "code")
    assert "should pass" not in owntest.question_for({"prompt": "def f(x):\n", "tests": "assert f(1)"}, "code")


def test_the_workspace_tests_are_listed_newest_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    owntest.make("Old", {"how": "exact"}, cases=[{"prompt": "a?", "answer": "a"}])
    owntest.make("New", {"how": "contains"}, cases=[{"prompt": "b?", "answer": "b"}, {"prompt": "c?", "answer": "c"}])
    (tmp_path / "tests" / "junk.json").write_text("{}")
    found = owntest.listing()
    assert [item["title"] for item in found] == ["New", "Old"]
    assert found[0]["id"] == "test:tests/new.json" and found[0]["count"] == 2 and found[0]["grade"] == "contains"


def test_a_question_too_long_for_a_model_counts_against_it_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = owntest.make("Mixed", {"how": "exact"}, cases=[{"prompt": "long " * 50, "answer": "x"}, {"prompt": "short", "answer": "y"}])

    class Small:
        def ask(self, prompt, tokens):
            if len(prompt) > 100:
                raise ValueError("Prompt has 960 tokens. Checkpoint limit is 512.")
            return "y", 0.1, None
    cases = owntest.run({"kind": "local", "path": "x"}, made["path"], 0, asker=Small())
    assert cases[0]["why"] == "Too long for this model: 960 tokens, and it reads 512" and not cases[0]["correct"]
    assert cases[1]["correct"]
    with pytest.raises(ValueError, match="other"):
        owntest._too_long(ValueError("other trouble"), "x")
