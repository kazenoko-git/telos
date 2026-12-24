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
# Each suite: its group, words, where it comes from, the engine's benchmark type and its bundled file.
# The ids are the engine's own suite names, so older results files keep reading.
SUITES = {
    "gsm8k": ("Maths", "Grade-school maths", "Word problems with a number for an answer.", "GSM8K · OpenAI, 2021", "math", "gsm8k_suite.json"),
    "competition_math": ("Maths", "Competition maths", "Algebra, geometry and number theory from maths competitions, in five levels.", "MATH · Hendrycks et al., 2021", "math", "competition_math_suite.json"),
    "arc": ("Science", "School science", "Multiple-choice science questions from school exams.", "ARC-Challenge · Allen Institute for AI, 2018", "science", "arc_challenge_suite.json"),
    "mmlu": ("Science", "Science knowledge", "Multiple-choice questions across the sciences, up to university level.", "MMLU science · Hendrycks et al., 2020", "science", "mmlu_science_suite.json"),
    "gpqa_diamond": ("Science", "Expert science", "Graduate questions in biology, chemistry and physics that experts get right and searching does not.", "GPQA Diamond · Rein et al., 2023", "science", "gpqa_diamond_suite.json"),
    "humaneval": ("Code", "Python functions", "Write a function from its description; hidden tests check it.", "HumanEval · OpenAI, 2021", "code", "humaneval_suite.json"),
    "mbpp": ("Code", "Short Python tasks", "Small programming problems, checked by running them.", "MBPP · Google, 2021", "code", "mbpp_suite.json"),
    "private_unseen": ("Code", "Unseen Python problems", "Problems written for Télos and never published, so no model has trained on them.", "Made for Télos", "code", "private_unseen_suite.json"),
    "humaneval_js": ("Code", "JavaScript functions", "HumanEval's problems in JavaScript, run with Node.", "HumanEval translated · MultiPL-E, 2022", "code", "humaneval_js_suite.json"),
    "humaneval_ts": ("Code", "TypeScript functions", "HumanEval's problems in TypeScript.", "HumanEval translated · MultiPL-E, 2022", "code", "humaneval_ts_suite.json"),
    "humaneval_java": ("Code", "Java functions", "HumanEval's problems in Java.", "HumanEval translated · MultiPL-E, 2022", "code", "humaneval_java_suite.json"),
    "humaneval_cs": ("Code", "C# functions", "HumanEval's problems in C#.", "HumanEval translated · MultiPL-E, 2022", "code", "humaneval_csharp_suite.json"),
    "humaneval_rust": ("Code", "Rust functions", "HumanEval's problems in Rust.", "HumanEval translated · MultiPL-E, 2022", "code", "humaneval_rust_suite.json"),
    "react": ("Code", "React components", "Build small React components that tests render and click.", "Made for Télos", "code", "react_javascript_suite.json"),
    "tooluse": ("Tools", "Calling tools", "Pick the right tool for a request and fill in its arguments.", "Made for Télos", "tooluse", "tooluse_suite.json"),
    "cyber": ("Security", "Fixing security flaws", "Find and repair vulnerable code, each case named by its CWE weakness.", "Made for Télos", "cyber", "cybersecurity_suite.json"),
    "document512": ("Documents", "Reading documents", "Answer questions about a short document.", "Made for Télos", None, None),
}
GROUPS = ["Maths", "Science", "Code", "Tools", "Security", "Documents"]
# What a code suite runs its answers with. Without it every answer would fail, so the suite
# says what is missing instead of being offered.
NEEDS = {"humaneval_js": ("node", "Node.js"), "humaneval_ts": ("node", "Node.js 22.18 or later"),
         "humaneval_java": ("javac", "a Java JDK"), "humaneval_rust": ("rustc", "Rust")}
NOT_YET = {"humaneval_cs": "Télos cannot run C# answers yet.",
           "react": "Télos cannot render React components yet."}
BENCHMARKS = Path(__file__).resolve().parent.parent / "evals" / "benchmarks"


def suites():
    import shutil
    found = []
    for key, (group, title, text, source, _, file) in SUITES.items():
        count = 512
        if file:
            try:
                count = len(json.loads((BENCHMARKS / file).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        entry = {"id": key, "group": group, "title": title, "text": text, "source": source, "count": count}
        if key in NOT_YET:
            entry["unavailable"] = NOT_YET[key]
        elif key in NEEDS and not shutil.which(NEEDS[key][0]):
            entry["unavailable"] = f"Needs {NEEDS[key][1]}, which is not installed."
        found.append(entry)
    return found


def name_of(contender):
    if contender.get("kind") == "blueprint":
        return str(contender.get("name") or Path(str(contender.get("path", ""))).name)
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
    section = report.get(SUITES[suite][4]) or {}
    if "tasks" not in section:
        section = section.get("functional") or section
    return [{"id": str(t.get("id")), "prompt": t.get("prompt", ""), "expected": t.get("expected", ""),
             "answer": t.get("answer", ""), "correct": t.get("outcome") == "PASSED"} for t in section.get("tasks", [])]


OWN = "test:"  # a suite id that is one of your own tests: "test:tests/capitals.json"
UNSEEN = "unseen"  # a Blueprint classifier on examples it never saw; "unseen:<table>" tests it on a table you choose


def is_text(suite):
    """Whether an own test is a text to measure, not questions to ask."""
    if not suite.startswith(OWN):
        return False
    try:
        with open(suite[len(OWN):], encoding="utf-8") as stream:
            from telos.desktop_perplexity import SCHEMA
            return json.load(stream).get("schema") == SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


def suite_title(suite):
    if suite == UNSEEN:
        return "Examples it never saw"
    if suite.startswith(UNSEEN + ":"):
        return Path(suite[len(UNSEEN) + 1:]).name
    if is_text(suite):
        from telos.desktop_perplexity import load as load_text
        return load_text(suite[len(OWN):]).get("title") or Path(suite).stem
    if suite.startswith(OWN):
        from telos.desktop_owntest import load
        return load(suite[len(OWN):]).get("title") or Path(suite).stem
    return SUITES[suite][1]


def evaluate_pair(contender, suite, max_tasks, evaluate=None):
    blueprint = contender.get("kind") == "blueprint"
    if blueprint != (suite == UNSEEN or suite.startswith(UNSEEN + ":")):
        raise ValueError("A Blueprint model is tested on examples it never saw, and a language model on questions or texts."
                         if blueprint else "Examples it never saw are for Blueprint classifiers.")
    if blueprint:
        from telos.desktop_blueprint_eval import evaluate as test_classifier
        return test_classifier(contender["path"], max_tasks, dataset=suite[len(UNSEEN) + 1:] or None)
    if is_text(suite):
        from telos.desktop_perplexity import run as measure
        return measure(contender, suite[len(OWN):], max_tasks)
    if suite.startswith(OWN):
        from telos.desktop_owntest import run as run_own
        return run_own(contender, suite[len(OWN):], max_tasks)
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
            report = evaluate(checkpoint=model, suite=suite, mode="functional", benchmark_type=SUITES[suite][4],
                              max_tasks=max_tasks, prompt_mode="base", output_path=report_path, **options)
    return _cases(report, suite)


def _keep_text(result, suite, name, found):
    """The text as far as any model read it, and for each model how it fared on each passage and early token."""
    from telos.desktop_perplexity import MAP_CHARACTERS, load as load_text
    texts = result.setdefault("texts", {})
    entry = texts.setdefault(suite, {"text": "", "models": {}})
    reach = max([MAP_CHARACTERS] + [p["end"] for p in found["passages"]])
    if len(entry["text"]) < min(reach, TEXT_SHOWN):
        entry["text"] = load_text(suite[len(OWN):])["text"][:min(reach, TEXT_SHOWN)]
    entry["models"][name] = {"passages": [[p["start"], p["end"], p["bits_per_byte"]] for p in found["passages"] if p["start"] < TEXT_SHOWN],
                             "map": found["map"]}


TEXT_SHOWN = 20000  # characters of a measured text a comparison keeps to show its passages


def run(contenders, suite_ids, max_tasks, output, evaluate=None, say=print, time_model=None):
    if not contenders:
        raise ValueError("Choose at least one model.")
    unknown = [suite for suite in suite_ids if not suite.startswith((OWN, UNSEEN)) and (suite not in SUITES or suite in NOT_YET)]
    if unknown or not suite_ids:
        raise ValueError("Choose at least one test from the list.")
    titles = {suite: suite_title(suite) for suite in suite_ids}
    names = []
    for contender in contenders:
        name = name_of(contender)
        while name in names:  # two models with the same folder name stay apart
            name += " (2)"
        names.append(name)
    result = {"schema": "telos.desktop.comparison.v1", "started_at": time.time(), "max_tasks": max_tasks,
              "models": [{"name": name, **contender} for name, contender in zip(names, contenders)],
              "suites": [{"id": suite, "title": titles[suite]} for suite in suite_ids], "scores": {}, "cases": {}}
    total, done = len(contenders) * len(suite_ids), 0
    for suite in suite_ids:
        table = result["cases"].setdefault(suite, {})
        for name, contender in zip(names, contenders):
            done += 1
            say(f"Testing {name} on {titles[suite][:1].lower() + titles[suite][1:] if suite in SUITES else titles[suite]} ({done} of {total})", flush=True)
            try:
                cases = evaluate_pair(contender, suite, max_tasks, evaluate)
            except Exception as error:  # one model failing leaves the others' scores standing
                message = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
                result["scores"].setdefault(name, {})[suite] = {"error": message}
                say(f"Error: {name} on {suite}: {message}", flush=True)
                continue
            if isinstance(cases, dict) and cases.get("kind") == "classifier":  # examples it never saw
                result["scores"].setdefault(name, {})[suite] = {"correct": cases["correct"], "total": cases["total"],
                                                                "seen": cases["seen"], "common": cases["common"]}
                result.setdefault("classified", {}).setdefault(suite, {})[name] = cases
                say(f"Score: {name} · {suite} · {cases['correct']}/{cases['total']}", flush=True)
                continue
            if isinstance(cases, dict) and cases.get("kind") == "maker":  # no right answer: beside real examples
                keep = ("looks_real", "variety", "copies", "total", "real", "seen", "reference")
                result["scores"].setdefault(name, {})[suite] = {key: cases[key] for key in keep}
                result.setdefault("made", {}).setdefault(suite, {})[name] = cases
                say(f"Score: {name} · {suite} · {round(100 * (cases['looks_real'] or 0))}% look real", flush=True)
                continue
            if isinstance(cases, dict) and cases.get("kind") in ("forecaster", "cleaner"):  # a right answer it never saw
                keep = ("mean_error", "naive_error", "skill", "better", "total", "seen", "baseline")
                result["scores"].setdefault(name, {})[suite] = {key: cases[key] for key in keep if key in cases}
                where = "forecasts" if cases["kind"] == "forecaster" else "cleaned"
                result.setdefault(where, {}).setdefault(suite, {})[name] = cases
                say(f"Score: {name} · {suite} · {cases['mean_error']:g} off on average", flush=True)
                continue
            if isinstance(cases, dict):  # a text measured: how surprised the model was, and where
                keep = ("bits_per_byte", "blind_bits_per_byte", "perplexity", "tokens", "bytes", "seconds", "seen_in_training")
                result["scores"].setdefault(name, {})[suite] = {key: cases[key] for key in keep if key in cases}
                _keep_text(result, suite, name, cases)
                say(f"Score: {name} · {suite} · {cases['bits_per_byte']} bits per byte", flush=True)
                continue
            correct = sum(case["correct"] for case in cases)
            result["scores"].setdefault(name, {})[suite] = {"correct": correct, "total": len(cases)}
            say(f"Score: {name} · {suite} · {correct}/{len(cases)}", flush=True)
            for case in cases:
                row = table.setdefault(case["id"], {"id": case["id"], "prompt": _clip(case["prompt"]),
                                                    "expected": _clip(case["expected"]), "answers": {}})
                if case.get("question"):
                    row["question"] = _clip(case["question"])
                answer = {"text": _clip(case["answer"]), "correct": case["correct"]}
                answer.update({key: case[key] for key in ("why", "seconds", "per_second") if case.get(key) not in (None, "")})
                row["answers"][name] = answer
    # Speed: every model that ran at all gets the same timed request, so speeds compare.
    if time_model is None:
        from telos.desktop_speed import measure as time_model
    for name, contender in zip(names, contenders):
        if contender.get("kind") == "blueprint" or not any("error" not in score for score in result["scores"].get(name, {}).values()):
            continue  # speed is timed for language models; a classifier answers in a blink
        say(f"Timing {name}", flush=True)
        try:
            found = time_model(contender)
        except Exception as error:  # a slow or broken timing leaves the scores standing
            message = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
            result.setdefault("speed", {})[name] = {"error": message}
            continue
        result.setdefault("speed", {})[name] = found
        say(f"Speed: {name} · {found['words_per_second']} words a second", flush=True)
    result["cases"] = {suite: list(rows.values()) for suite, rows in result["cases"].items() if rows or not is_text(suite)}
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
