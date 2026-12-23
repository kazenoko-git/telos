"""Evaluation as the desktop app runs it: several models on several suites, one results file.

    python -m telos.desktop_eval run --contenders='[...]' --suites=gsm8k,arc --max-tasks=8 --output=results/x.json
    python -m telos.desktop_eval suites            (the suites, in plain words, with their sizes)

A contender is {"kind": "local", "path": ...}, {"kind": "hub", "id": "org/name"} or
{"kind": "endpoint", "url": "http://…/v1", "model": "name"}. Every model answers the same
questions with the same settings, and the file keeps each answer beside the others.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

TEXT = 600
# Each suite: its words, the engine's benchmark type, and where its questions are bundled.
SUITES = {
    "gsm8k": ("Grade-school maths", "Word problems with a number for an answer.", "math", "gsm8k_suite.json"),
    "arc": ("Science questions", "Multiple-choice science questions from school exams.", "science", "arc_challenge_suite.json"),
    "mmlu": ("Science knowledge", "Multiple-choice questions across the sciences.", "science", "mmlu_science_suite.json"),
    "humaneval": ("Python functions", "Write a function that passes hidden tests.", "code", "humaneval_suite.json"),
    "mbpp": ("Short Python tasks", "Small programming problems, checked by running them.", "code", "mbpp_suite.json"),
    "document512": ("Reading documents", "Answer questions about a short document.", None, None),
}
BENCHMARKS = Path(__file__).resolve().parent.parent / "evals" / "benchmarks"


def suites():
    found = []
    for key, (title, text, _, file) in SUITES.items():
        count = 512
        if file:
            try:
                count = len(json.loads((BENCHMARKS / file).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        found.append({"id": key, "title": title, "text": text, "count": count})
    return found


def name_of(contender):
    if contender.get("kind") == "endpoint":
        return str(contender.get("model") or contender.get("url"))
    if contender.get("kind") == "hub":
        return str(contender.get("id"))
    return Path(str(contender.get("path", ""))).name or str(contender.get("path"))


def _engine_options(contender):
    kind = contender.get("kind")
    if kind == "endpoint":
        if not contender.get("url") or not contender.get("model"):
            raise ValueError("An address needs both its URL and the model name it serves.")
        return str(contender["model"]), {"backend": "openai_api", "api_base": str(contender["url"]).rstrip("/")}
    if kind == "hub":
        backend = "mlx_lm" if sys.platform == "darwin" else "huggingface"
        return str(contender["id"]), {"backend": backend}
    if kind == "local":
        return str(contender["path"]), {}
    raise ValueError("Unknown kind of model")


def _clip(text):
    text = "" if text is None else str(text)
    return text if len(text) <= TEXT else text[:TEXT] + "…"


def _cases(report, suite):
    """The engine's report for one suite, as a list of case records in one shape."""
    if suite == "document512":
        runs = report.get("runs") or [report]
        records = [record for run in runs for track in (run.get("tracks") or {}).values() for record in track.get("records", [])]
        return [{"id": str(r.get("case_id")), "prompt": r.get("prompt", ""), "expected": r.get("reference_answer") or r.get("expected", ""),
                 "answer": r.get("raw_completion", ""), "correct": bool((r.get("grade") or {}).get("answer_correct"))} for r in records]
    section = report.get(SUITES[suite][2]) or {}
    if "tasks" not in section:
        section = section.get("functional") or section
    return [{"id": str(t.get("id")), "prompt": t.get("prompt", ""), "expected": t.get("expected", ""),
             "answer": t.get("answer", ""), "correct": t.get("outcome") == "PASSED"} for t in section.get("tasks", [])]


def evaluate_pair(contender, suite, max_tasks, evaluate=None):
    if evaluate is None:
        from telos.eval.runner import evaluate
    model, options = _engine_options(contender)
    # The engine saves a report wherever it is told, or else among the project's logs; the
    # comparison file is the one that is kept, so each pair's report goes to a folder that is removed.
    with tempfile.TemporaryDirectory(prefix="telos-compare-") as folder:
        report_path = os.path.join(folder, "report.json")
        if suite == "document512":
            report = evaluate(checkpoint=model, suite=suite, max_tasks=max_tasks, track="direct_qa", output_path=report_path, **options)
        else:
            report = evaluate(checkpoint=model, suite=suite, mode="functional", benchmark_type=SUITES[suite][2],
                              max_tasks=max_tasks, prompt_mode="base", output_path=report_path, **options)
    return _cases(report, suite)


def run(contenders, suite_ids, max_tasks, output, evaluate=None, say=print):
    if not contenders:
        raise ValueError("Choose at least one model.")
    unknown = [suite for suite in suite_ids if suite not in SUITES]
    if unknown or not suite_ids:
        raise ValueError("Choose at least one test from the list.")
    names = []
    for contender in contenders:
        name = name_of(contender)
        while name in names:  # two models with the same folder name stay apart
            name += " (2)"
        names.append(name)
    result = {"schema": "telos.desktop.comparison.v1", "started_at": time.time(), "max_tasks": max_tasks,
              "models": [{"name": name, **contender} for name, contender in zip(names, contenders)],
              "suites": [{"id": suite, "title": SUITES[suite][0]} for suite in suite_ids], "scores": {}, "cases": {}}
    total, done = len(contenders) * len(suite_ids), 0
    for suite in suite_ids:
        table = result["cases"].setdefault(suite, {})
        for name, contender in zip(names, contenders):
            done += 1
            say(f"Testing {name} on {SUITES[suite][0].lower()} ({done} of {total})", flush=True)
            try:
                cases = evaluate_pair(contender, suite, max_tasks, evaluate)
            except Exception as error:  # one model failing leaves the others' scores standing
                message = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
                result["scores"].setdefault(name, {})[suite] = {"error": message}
                say(f"Error: {name} on {suite}: {message}", flush=True)
                continue
            correct = sum(case["correct"] for case in cases)
            result["scores"].setdefault(name, {})[suite] = {"correct": correct, "total": len(cases)}
            say(f"Score: {name} · {suite} · {correct}/{len(cases)}", flush=True)
            for case in cases:
                row = table.setdefault(case["id"], {"id": case["id"], "prompt": _clip(case["prompt"]),
                                                    "expected": _clip(case["expected"]), "answers": {}})
                row["answers"][name] = {"text": _clip(case["answer"]), "correct": case["correct"]}
    result["cases"] = {suite: list(rows.values()) for suite, rows in result["cases"].items()}
    result["finished_at"] = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
    say(f"Saved comparison to {os.path.abspath(output)}", flush=True)
    return result


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "suites":
        print(json.dumps(suites()))
        return
    parser = argparse.ArgumentParser(prog="telos.desktop_eval run")
    parser.add_argument("action", choices=["run"])
    parser.add_argument("--contenders", required=True)
    parser.add_argument("--suites", required=True)
    parser.add_argument("--max-tasks", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        contenders = json.loads(args.contenders)
        if not isinstance(contenders, list) or not all(isinstance(item, dict) for item in contenders):
            raise ValueError("The models must be a list.")
        run(contenders, [suite for suite in args.suites.split(",") if suite], max(1, args.max_tasks), args.output)
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
