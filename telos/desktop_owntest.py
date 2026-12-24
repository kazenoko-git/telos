"""Your own tests: questions with answers, and a way to grade what a model says.

A test is one JSON file in the workspace's tests/ folder:

    {"schema": "telos.test.v1", "title": "Capitals", "source": "data/capitals.csv",
     "grade": {"how": "exact"},
     "cases": [{"prompt": "Capital of France?", "answer": "Paris"}, ...]}

Ways to grade ("how"):
    exact     the answer, ignoring case, spaces and end punctuation (the first line counts too)
    contains  the answer appears anywhere in the reply
    number    the last number in the reply equals the answer
    choice    the letter chosen (A, B, C…) matches; the case lists its "choices"
    pattern   the reply matches grade["pattern"], a regular expression
    code      the Python in the reply passes the case's "tests"
    judge     another model, grade["judge"], says whether the reply matches the answer

    python -m telos.desktop_owntest read   (stdin {"path": ...})            columns and a few rows of a file
    python -m telos.desktop_owntest make   (stdin {"title", "grade", ...})  write a test from a file or rows
"""

import csv
import io
import json
import math
import os
import re
import sys
import time

SCHEMA = "telos.test.v1"
HOWS = ("exact", "contains", "number", "choice", "pattern", "code", "judge")
LETTERS = "ABCDEFGHIJ"
TEXT_LIMIT = 4000
JUDGED_LIMIT = 1500  # characters of a reply the judge reads; a rambling reply would not fit a small judge
# How long a reply each way of grading needs; longer replies only take longer.
REPLY_TOKENS = {"exact": 64, "contains": 192, "number": 384, "choice": 64, "pattern": 192, "code": 512, "judge": 256}
COLUMN_NAMES = {
    "prompt": ("prompt", "question", "input", "query", "problem", "instruction", "text"),
    "answer": ("answer", "answerkey", "answer_key", "best_answer", "correct_answer", "expected", "gold", "output",
               "target", "label", "solution", "response"),
    "choices": ("choices", "options"),
    "tests": ("tests", "test", "test_list", "asserts"),
}


# --- reading files -----------------------------------------------------------------------------

def read_rows(path):
    """Rows of a JSONL, JSON or CSV file, as dictionaries."""
    with open(path, encoding="utf-8-sig") as stream:
        text = stream.read()
    lower = path.lower()
    if lower.endswith((".csv", ".tsv")):
        dialect = "excel-tab" if lower.endswith(".tsv") else csv.Sniffer().sniff(text[:4096], delimiters=",;\t") if text.strip() else "excel"
        return [dict(row) for row in csv.DictReader(io.StringIO(text), dialect=dialect)]
    stripped = text.lstrip()
    if stripped.startswith("["):
        rows = json.loads(stripped)
    elif stripped.startswith("{") and '"cases"' in stripped[:2000] and lower.endswith(".json"):
        rows = json.loads(stripped).get("cases", [])
    else:
        rows = []
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    raise ValueError(f"Line {number} is not JSON.") from None
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Each row must be an object with named fields.")
    return rows


def _choices_of(value):
    """A list of choice texts from a list, an ARC-style {"text": [...]} or a "A) x; B) y" string."""
    if isinstance(value, dict):
        value = value.get("text") or value.get("choices")
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = None
        else:
            value = [part.strip() for part in re.split(r"\s*(?:\||;|\n)\s*", text) if part.strip()]
            value = [re.sub(r"^[A-J][).:]\s*", "", part) for part in value]
    if isinstance(value, list) and 2 <= len(value) <= len(LETTERS) and all(isinstance(item, (str, int, float)) for item in value):
        return [str(item) for item in value]
    return None


def propose(rows):
    """Which column holds each part, by name and then by what the values look like."""
    names = list(dict.fromkeys(name for row in rows for name in row))
    lower = {name.lower(): name for name in names}
    found = {}
    for part, wanted in COLUMN_NAMES.items():
        taken = set(found.values())
        found[part] = next((lower[w] for w in wanted if w in lower and lower[w] not in taken), None)
    if not found["choices"]:
        # Any other list of short texts, unless its name says it is tests or more answers.
        found["choices"] = next((name for name in names if name not in found.values()
                                 and not re.search(r"test|answer|label|id$", name, re.I)
                                 and any(isinstance(row.get(name), (list, dict)) and _choices_of(row.get(name)) for row in rows)), None)
    return {part: column for part, column in found.items() if column}


def guess_grade(cases):
    """The way of grading these answers most likely wants."""
    if cases and all(case.get("tests") for case in cases):
        return "code"
    if cases and all(case.get("choices") for case in cases):
        return "choice"
    answers = [str(case.get("answer", "")) for case in cases if case.get("answer") not in (None, "")]
    if answers and all(_number(answer) is not None and len(answer) < 24 for answer in answers):
        return "number"
    if answers and sum(len(answer.split()) for answer in answers) / len(answers) > 6:
        return "judge"
    return "exact"


def case_of(row, mapping):
    """One test case from one row, or None when the row has no question."""
    prompt = row.get(mapping.get("prompt"))
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    case = {"prompt": prompt.strip()}
    choices = _choices_of(row.get(mapping["choices"])) if mapping.get("choices") else None
    answer = row.get(mapping.get("answer")) if mapping.get("answer") else None
    if choices:
        case["choices"] = choices
        if isinstance(answer, (int, float)) and not isinstance(answer, bool) and 0 <= int(answer) < len(choices):
            answer = LETTERS[int(answer)]  # MMLU keeps the index of the right choice
        elif isinstance(answer, str) and answer.strip() in choices and len(answer.strip()) > 1:
            answer = LETTERS[choices.index(answer.strip())]
    if isinstance(answer, str) and "####" in answer:
        answer = answer.rsplit("####", 1)[1]  # GSM8K's working, then its final number
    if answer is not None and not isinstance(answer, (list, dict)):
        case["answer"] = str(answer).strip()
    tests = row.get(mapping.get("tests")) if mapping.get("tests") else None
    if isinstance(tests, list):
        tests = "\n".join(str(line) for line in tests)
    if isinstance(tests, str) and tests.strip():
        case["tests"] = tests.strip()
    return case


def preview(path, mapping=None):
    rows = read_rows(path)
    if not rows:
        raise ValueError("This file has no rows.")
    mapping = {**propose(rows), **{k: v for k, v in (mapping or {}).items() if v is not None}}
    mapping = {k: v for k, v in mapping.items() if v}
    cases = [case for case in (case_of(row, mapping) for row in rows[:200]) if case]
    return {"path": os.path.abspath(path), "rows": len(rows), "columns": list(dict.fromkeys(n for r in rows[:200] for n in r)),
            "mapping": mapping, "grade": guess_grade(cases), "cases": cases[:3]}


# --- tests from Hugging Face ------------------------------------------------------------------

# Each was checked to preview on the Hub; shown before anything is searched.
SUGGESTED = [
    ("cais/mmlu", "all", "test", "Multiple choice across 57 subjects, from law to physics."),
    ("openai/gsm8k", "main", "test", "Grade-school maths with a number for an answer."),
    ("allenai/ai2_arc", "ARC-Easy", "test", "School science, multiple choice."),
    ("google-research-datasets/mbpp", "full", "test", "Short Python tasks, checked by running them."),
    ("truthfulqa/truthful_qa", "generation", "validation", "Questions people often answer wrongly; judged by a model."),
]


def _hub_rows(dataset, config=None, split=None, count=200):
    from telos.desktop_hub import API, HubError, _get
    from telos.desktop_hub_examples import _location, _page, _quoted
    import urllib.parse
    dataset = _quoted(dataset)
    try:
        info = _get(f"{API}/datasets/{urllib.parse.quote(dataset, safe='/')}")
        # A test is better read from the part a model did not train on.
        if split is None:
            _, _, _, names = _location(dataset, config, None)
            split = next((name for name in ("test", "validation", "dev") if name in names), None)
        config, split, configs, splits = _location(dataset, config, split)
        rows, total = [], None
        while len(rows) < count and (total is None or len(rows) < total):
            page, total = _page(dataset, config, split, len(rows), min(100, count - len(rows)))
            if not page:
                break
            rows.extend(page)
    except HubError as error:
        if error.status in (401, 403):
            raise ValueError(f"{dataset} needs you to accept its terms on Hugging Face first.") from None
        if error.status == 404:
            raise ValueError(f"There is no public dataset called {dataset}.") from None
        raise ValueError(str(error) or "Télos could not read this dataset from Hugging Face.") from None
    return dataset, config, split, configs, splits, total, rows, (info.get("cardData") or {}).get("license")


def hub_preview(dataset, config=None, split=None, mapping=None):
    dataset, config, split, configs, splits, total, rows, licence = _hub_rows(dataset, config, split, 20)
    if not rows:
        raise ValueError("This part of the dataset has no rows.")
    mapping = {**propose(rows), **{k: v for k, v in (mapping or {}).items() if v is not None}}
    mapping = {k: v for k, v in mapping.items() if v}
    cases = [case for case in (case_of(row, mapping) for row in rows) if case]
    return {"dataset": dataset, "config": config, "split": split, "configs": configs, "splits": splits, "rows": total,
            "columns": list(dict.fromkeys(n for r in rows for n in r)), "mapping": mapping, "grade": guess_grade(cases),
            "cases": cases[:3], "license": licence, "url": f"https://huggingface.co/datasets/{dataset}"}


def hub_make(dataset, config, split, mapping, title, grade, limit=100):
    limit = max(1, min(int(limit or 100), 1000))
    dataset, config, split, _, _, _, rows, _ = _hub_rows(dataset, config, split, limit)
    cases = [case for case in (case_of(row, mapping or propose(rows)) for row in rows) if case]
    return make(title or dataset.split("/")[1], grade, cases=cases, source=f"{dataset} · {config} · {split}")


# --- writing tests ---------------------------------------------------------------------------

def _check_grade(grade):
    how = (grade or {}).get("how")
    if how not in HOWS:
        raise ValueError("Choose how answers are graded.")
    if how == "pattern":
        try:
            re.compile(str(grade.get("pattern") or ""))
        except re.error as error:
            raise ValueError(f"The pattern is not a regular expression: {error}.") from None
        if not grade.get("pattern"):
            raise ValueError("Write the pattern a right answer matches.")
    if how == "judge" and not isinstance(grade.get("judge"), dict):
        raise ValueError("Choose the model that judges the answers.")
    return {key: value for key, value in grade.items() if key in ("how", "pattern", "judge", "rubric")}


def _check_cases(cases, how):
    if not cases:
        raise ValueError("A test needs at least one question.")
    for number, case in enumerate(cases, 1):
        if how == "code" and not case.get("tests"):
            raise ValueError(f"Question {number} has no tests for its code.")
        if how == "choice" and not case.get("choices"):
            raise ValueError(f"Question {number} has no choices.")
        if how not in ("code", "pattern") and not case.get("answer"):
            raise ValueError(f"Question {number} has no answer.")
        if how == "choice" and str(case["answer"]).strip().upper()[:1] not in LETTERS[:len(case["choices"])]:
            raise ValueError(f"Question {number}'s answer should be one of the letters A to {LETTERS[len(case['choices']) - 1]}.")


def make(title, grade, cases=None, path=None, mapping=None, source=None, limit=None):
    """Write tests/<title>.json from written cases or from a file's rows, and return where it went."""
    from telos.desktop_tools import _slug, fresh
    title = str(title or "").strip()
    if not title:
        raise ValueError("Give the test a name.")
    grade = _check_grade(grade)
    if cases is None:
        if not path:
            raise ValueError("Choose a file, or write the questions.")
        rows = read_rows(path)
        mapping = mapping or propose(rows)
        cases = [case for case in (case_of(row, mapping) for row in rows) if case]
        source = source or os.path.relpath(os.path.abspath(path))
    else:
        cases = [case for case in (case_of(row, {k: k for k in COLUMN_NAMES}) for row in cases) if case]
    if limit:
        cases = cases[:int(limit)]
    _check_cases(cases, grade["how"])
    os.makedirs("tests", exist_ok=True)
    target = fresh(f"tests/{_slug(title)}.json")
    with open(target, "x", encoding="utf-8") as stream:
        json.dump({"schema": SCHEMA, "title": title, "source": source or "Written in Télos", "grade": grade,
                   "created_at": time.time(), "cases": cases}, stream, ensure_ascii=False, indent=1)
    return {"path": os.path.abspath(target), "title": title, "count": len(cases), "grade": grade["how"]}


def listing():
    """The tests in the workspace, newest first, with what the Evaluation screen shows of each."""
    found = []
    for name in os.listdir("tests") if os.path.isdir("tests") else []:
        path = os.path.join("tests", name)
        if not name.endswith(".json"):
            continue
        try:
            test = load(path)
        except (OSError, ValueError):
            try:  # a text to measure lives here too
                from telos.desktop_perplexity import load as load_text
                text = load_text(path)
            except (OSError, ValueError):
                continue
            found.append({"id": "test:" + path, "path": os.path.abspath(path), "title": text["title"], "source": text.get("source", ""),
                          "grade": "text", "count": len(text["text"]), "created_at": text.get("created_at", 0)})
            continue
        found.append({"id": "test:" + path, "path": os.path.abspath(path), "title": test["title"], "source": test.get("source", ""),
                      "grade": test["grade"]["how"], "count": len(test["cases"]), "created_at": test.get("created_at", 0)})
    return sorted(found, key=lambda item: -item["created_at"])


def load(path):
    with open(path, encoding="utf-8") as stream:
        test = json.load(stream)
    if not isinstance(test, dict) or test.get("schema") != SCHEMA:
        raise ValueError(f"{os.path.basename(path)} is not a Télos test.")
    _check_grade(test.get("grade"))
    return test


# --- asking ----------------------------------------------------------------------------------

def question_for(case, how):
    """What the model is asked: the prompt, and the choices written out when there are some."""
    prompt = case["prompt"]
    if case.get("choices"):
        lines = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(case["choices"]))
        prompt = f"{prompt}\n\n{lines}\n\nAnswer with the letter of the right choice."
    elif how == "code" and "```" not in prompt:
        # A task that does not name its function (MBPP) shows the first test, as MBPP itself does.
        first = next((line for line in str(case.get("tests", "")).splitlines() if line.strip()), "")
        named = re.match(r"\s*(def |class )", prompt)
        prompt = f"{prompt}\n\n" + (f"Your code should pass this test:\n{first}\n\n" if first and not named else "") + "Write the Python code."
    return prompt


class Asker:
    """One model, loaded once, answering one question at a time the way the Playground does."""

    def __init__(self, contender):
        kind = contender.get("kind")
        self.chat = False
        if kind == "local":
            from telos.inference.chat import ChatTemplateRenderer
            from telos.inference.generation import TextGenerator
            self.generator = TextGenerator.from_checkpoint(str(contender["path"]))
            self.renderer = ChatTemplateRenderer.from_checkpoint_dir(self.generator.checkpoint_dir)
            self.chat = bool(self.renderer.template)
            self.adapter = None
        else:
            from telos.eval.adapters.registry import load_adapter
            if kind == "endpoint":
                self.adapter = load_adapter(str(contender["model"]), backend="openai_api", api_base=str(contender["url"]).rstrip("/"), concurrency=1)
            elif kind == "hub":
                self.adapter = load_adapter(str(contender["id"]), backend="mlx_lm" if sys.platform == "darwin" else "huggingface", concurrency=1)
            else:
                raise ValueError("Unknown kind of model")

    def ask(self, prompt, max_new_tokens):
        """The reply and how long it took: (text, seconds, tokens per second or None)."""
        start = time.perf_counter()
        if self.adapter is not None:
            text = self.adapter.generate(prompt=prompt, max_new_tokens=max_new_tokens, temperature=0.0)
            return text, time.perf_counter() - start, None
        if self.chat:
            text = self.renderer.render([{"role": "user", "content": prompt}], add_generation_prompt=True)
            stops = ()
        else:
            # A model with no chat template continues text, so it is given a place to answer.
            text, stops = f"{prompt}\nAnswer:", ("\nQuestion:", "\n\n\n")
        result = self.generator.generate_with_stats(text, max_new_tokens=max_new_tokens, temperature=0.0, stop=stops)
        return result.text, time.perf_counter() - start, result.stats.tokens_per_second


# --- grading ---------------------------------------------------------------------------------

def _plain(text):
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    text = re.sub(r"[*_`]", "", text)
    return re.sub(r"\s+", " ", text).strip().strip(".!?。").strip().casefold()


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?|-?\.\d+")


def _number(text):
    text = str(text).replace("$", "").replace("%", "")
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    found = _NUMBER.findall(boxed[-1] if boxed else text)
    if not found:
        return None
    value = found[-1].replace(",", "")
    try:
        if "/" in value:
            top, bottom = value.split("/")
            return float(top) / float(bottom)
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def _letter(reply, count):
    letters = LETTERS[:count]
    text = re.sub(r"<think>.*?</think>", "", str(reply), flags=re.S)
    said = re.search(rf"(?:answer|choice)\s*(?:is|:)?\s*\(?([{letters}])\b", text, re.I)
    if said:
        return said.group(1).upper()
    first = re.search(rf"^\W*\(?([{letters}])(?:[).:\s]|$)", text.strip())
    return first.group(1).upper() if first else None


def _code_of(reply):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", str(reply), re.S)
    return max(blocks, key=len) if blocks else str(reply)


def _too_long(error, who):
    """A prompt past a model's context, in words; other errors are not this one's to explain."""
    found = re.search(r"Prompt has (\d+) tokens\. Checkpoint limit is (\d+)", str(error))
    if not found:
        raise error
    return f"Too long for {who}: {found.group(1)} tokens, and it reads {found.group(2)}"


def grade(case, reply, how, rule=None, judge=None):
    """Whether the reply is right, and in a few words why not."""
    expected = str(case.get("answer", ""))
    if how == "exact":
        first = next((line for line in str(reply).splitlines() if line.strip()), "")
        ok = _plain(expected) in (_plain(reply), _plain(first))
        return ok, "" if ok else "Not the same answer"
    if how == "contains":
        ok = bool(_plain(expected)) and _plain(expected) in _plain(reply)
        return ok, "" if ok else "The answer is not in the reply"
    if how == "number":
        want, got = _number(expected), _number(reply)
        if got is None:
            return False, "No number in the reply"
        ok = want is not None and math.isclose(want, got, rel_tol=1e-6, abs_tol=1e-9)
        return ok, "" if ok else f"Said {got:g}"
    if how == "choice":
        got = _letter(reply, len(case.get("choices") or LETTERS))
        if got is None:
            return False, "No choice in the reply"
        ok = got == expected.strip().upper()[:1]
        return ok, "" if ok else f"Chose {got}"
    if how == "pattern":
        ok = re.search(str(rule.get("pattern")), str(reply), re.I | re.S) is not None
        return ok, "" if ok else "Does not match the pattern"
    if how == "code":
        from telos.eval.executor import execute_code_sandboxed
        prompt = case["prompt"]
        code = _code_of(reply)
        # A prompt that is itself the start of the code (a signature) is kept in front of the reply.
        if re.match(r"\s*(def |class |import |from )", prompt) and not re.search(r"^\s*(def|class) ", code, re.M):
            code = prompt + code
        result, detail = execute_code_sandboxed(code, case["tests"], timeout_seconds=5.0)
        ok = getattr(result, "value", str(result)) == "PASSED"
        return ok, "" if ok else str(getattr(result, "value", result)).replace("_", " ").capitalize()
    if how == "judge":
        rubric = (rule or {}).get("rubric") or "The reply is right if it gives the same answer as the reference, in any words."
        question = (f"You are grading an answer.\n\nQuestion:\n{case['prompt']}\n\nReference answer:\n{expected}\n\n"
                    f"Answer to grade:\n{str(reply).strip()[:JUDGED_LIMIT]}\n\n{rubric}\n\n"
                    "Reply with one word: RIGHT or WRONG.")
        try:
            verdict, _, _ = judge.ask(question, 16)
        except ValueError as error:
            return False, _too_long(error, "the judge")
        words = re.findall(r"right|wrong|correct|incorrect|yes|no", _plain(verdict))
        ok = bool(words) and words[0] in ("right", "correct", "yes")
        return ok, "" if ok else ("The judge said it is wrong" if words else "The judge gave no verdict")
    raise ValueError("Unknown way of grading")


def run(contender, path, max_tasks, asker=None, judge=None):
    """Every case asked and graded, as the comparison reads cases."""
    test = load(path)
    rule = test["grade"]
    how = rule["how"]
    asker = asker or Asker(contender)
    if how == "judge" and judge is None:
        judge = asker if rule["judge"] == contender else Asker(rule["judge"])
    cases = []
    for number, case in enumerate(test["cases"][:max_tasks] if max_tasks else test["cases"], 1):
        try:
            reply, seconds, speed = asker.ask(question_for(case, how), REPLY_TOKENS[how])
            ok, why = grade(case, reply, how, rule, judge)
        except ValueError as error:
            # One question too long for this model counts against it; the rest are still asked.
            reply, seconds, speed, ok, why = "", 0.0, None, False, _too_long(error, "this model")
        expected = case.get("answer") or (f"Matches {rule['pattern']}" if how == "pattern" else "Passes its tests")
        # What a person reads: the question and its choices, without the instruction added for the model.
        shown = case["prompt"] + ("\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(case["choices"])) if case.get("choices") else "")
        cases.append({"id": str(number), "prompt": question_for(case, how), "question": shown, "expected": expected, "answer": reply,
                      "correct": ok, "why": why, "seconds": round(seconds, 2), "per_second": round(speed, 1) if speed else None})
    return cases


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        request = json.loads(sys.stdin.read() or "{}")
        if action == "read":
            print(json.dumps(preview(str(request.get("path") or ""), request.get("mapping"))))
        elif action == "hub_read":
            print(json.dumps(hub_preview(request.get("dataset"), request.get("config"), request.get("split"), request.get("mapping"))))
        elif action == "hub_make":
            print(json.dumps(hub_make(request.get("dataset"), request.get("config"), request.get("split"), request.get("mapping"),
                                      request.get("title"), request.get("grade"), request.get("limit"))))
        elif action == "suggested":
            print(json.dumps([{"id": repo, "config": config, "split": split, "blurb": blurb} for repo, config, split, blurb in SUGGESTED]))
        elif action == "list":
            print(json.dumps(listing()))
        elif action == "make":
            print(json.dumps(make(request.get("title"), request.get("grade"), cases=request.get("cases"),
                                  path=request.get("path"), mapping=request.get("mapping"), limit=request.get("limit"))))
        else:
            raise ValueError("Unknown action")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
