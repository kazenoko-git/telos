"""Each language's runner passes a right answer and fails a wrong one, inside the sandbox."""
import json
import shutil
import sys
from pathlib import Path

import pytest

from telos.eval.polyglot_eval import execute_polyglot_task

SUITES = Path(__file__).resolve().parent.parent / "evals" / "benchmarks"
JS = ("  for (let i = 0; i < numbers.length; i++) for (let k = i + 1; k < numbers.length; k++)"
      " if (Math.abs(numbers[i] - numbers[k]) < threshold) return true;\n  return false;\n}\n")
CASES = {
    "javascript": ("humaneval_js_suite.json", "node", JS, "  return false;\n}\n"),
    "typescript": ("humaneval_ts_suite.json", "node", JS, "  return false;\n}\n"),
    "java": ("humaneval_java_suite.json", "javac",
             "        for (int i = 0; i < numbers.size(); i++) for (int k = i + 1; k < numbers.size(); k++)"
             " if (Math.abs(numbers.get(i) - numbers.get(k)) < threshold) return true;\n        return false;\n",
             "        return false;\n"),
    "rust": ("humaneval_rust_suite.json", "rustc",
             "    for i in 0..numbers.len() { for k in (i+1)..numbers.len() {"
             " if (numbers[i]-numbers[k]).abs() < threshold { return true; } } }\n    false\n",
             "    false\n"),
}


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="needs an OS sandbox")
@pytest.mark.parametrize("language", list(CASES))
def test_right_answers_pass_and_wrong_ones_fail(language):
    file, program, right, wrong = CASES[language]
    if not shutil.which(program):
        pytest.skip(f"{program} is not installed")
    task = json.loads((SUITES / file).read_text())[0]
    assert execute_polyglot_task(language, task["prompt"], right, task["test_harness"])[0].name == "PASSED"
    assert execute_polyglot_task(language, task["prompt"], wrong, task["test_harness"])[0].name == "FAILED_ASSERTION"


@pytest.mark.skipif(not shutil.which("javac"), reason="no Java JDK")
def test_java_answers_can_use_javatuples_pairs():
    task = next(t for t in json.loads((SUITES / "humaneval_java_suite.json").read_text()) if "sumProduct" in t["prompt"])
    answer = "        long s = 0, q = 1; for (long n : numbers) { s += n; q *= n; } return Pair.with(s, q);\n"
    assert execute_polyglot_task("java", task["prompt"], answer, task["test_harness"])[0].name == "PASSED"


@pytest.mark.skipif(not shutil.which("javac"), reason="no Java JDK")
def test_java_answers_may_not_exit_the_test():
    task = json.loads((SUITES / "humaneval_java_suite.json").read_text())[0]
    result, _ = execute_polyglot_task("java", task["prompt"], "        System.exit(0); return true;\n", task["test_harness"])
    assert result.name != "PASSED"


def test_rust_links_with_the_compiler_a_cc_link_ends_at(tmp_path, monkeypatch):
    from telos.eval import polyglot_eval
    gcc = tmp_path / "gcc"
    gcc.write_text("")
    cc = tmp_path / "cc"
    cc.symlink_to(gcc)
    monkeypatch.setattr(polyglot_eval.sys, "platform", "linux")
    monkeypatch.setattr(polyglot_eval, "_tool_output", lambda *command: "")
    monkeypatch.setattr(polyglot_eval.shutil, "which", lambda name: str(cc) if name == "cc" else None)
    _, linker, extra, _, _ = polyglot_eval._rust_toolchain()
    assert linker == str(gcc.resolve()) and linker in extra
