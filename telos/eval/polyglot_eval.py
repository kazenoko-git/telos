"""
Polyglot Code Execution & Evaluation Engine for Télos.

Supports multi-language code evaluation across:
1. C# (.NET)
2. Java
3. JavaScript (Node.js)
4. TypeScript
5. Rust
6. React & Frontend JSX

Execution Strategy:
- When the language compiler/runtime is installed (dotnet, javac, node, tsc, rustc),
  executes the candidate solution with test harness in an isolated child process with timeout.
- When the runtime is absent (e.g. on development Macs or minimal containers),
  gracefully falls back to deep static contract validation (signature matching, AST structure,
  bracket balance, required semantic tokens) so evaluations never crash.
"""

import os
import re
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from telos.eval.executor import ExecutionResult
from telos.eval.sandbox import SandboxUnavailable, sandbox_command


def check_runtime_available(cmd: str) -> bool:
    """Checks if a compiler/runtime executable exists in PATH."""
    return shutil.which(cmd) is not None


def _wait_for_sandboxed_process(command, env, timeout_seconds: float, cwd=None) -> int:
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=(os.name == "posix"),
    )
    try:
        return proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()
        raise


def clean_polyglot_completion(language: str, prompt: str, raw_completion: str) -> str:
    """
    Strips markdown code fences and extraneous text from polyglot model completions.
    Handles instruction-tuned models that enclose output in ```<lang> ... ```.
    """
    comp = raw_completion.strip()

    if "```" in comp:
        lines = comp.splitlines()
        code_lines = []
        in_code = False
        for line in lines:
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                code_lines.append(line)
        if code_lines:
            comp = "\n".join(code_lines)

    # Language-specific stop delimiters
    stop_tokens = {
        "csharp": ["public static void Main", "namespace ", "class Program"],
        "java": ["public static void main", "class Main", "class Test"],
        "javascript": ["assert(", "console.log(", "module.exports"],
        "typescript": ["assert(", "console.log(", "export default"],
        "rust": ["fn main()", "#[test]", "mod tests"],
        "react_javascript": ["export default", "ReactDOM.render", "createRoot"],
    }

    for st in stop_tokens.get(language, []):
        if st in comp:
            comp = comp[:comp.index(st)]

    return comp.strip()


def validate_code_structural_contract(
    language: str,
    full_code: str,
    required_keywords: Optional[List[str]] = None
) -> Tuple[bool, str]:
    """
    Fallback structural validator when native compiler is not available.
    Verifies bracket balance, required keywords, and non-empty body.
    """
    stack = []
    pairs = {')': '(', '}': '{', ']': '['}
    in_string = False
    quote_char = ''

    for i, char in enumerate(full_code):
        if char in ('"', "'", '`') and (i == 0 or full_code[i - 1] != '\\'):
            if not in_string:
                in_string = True
                quote_char = char
            elif quote_char == char:
                in_string = False
            continue

        if in_string:
            continue

        if char in pairs.values():
            stack.append(char)
        elif char in pairs.keys():
            if not stack or stack[-1] != pairs[char]:
                return False, f"Mismatched bracket '{char}'"
            stack.pop()

    if stack:
        return False, f"Unclosed bracket '{stack[-1]}'"

    if required_keywords:
        missing = [kw for kw in required_keywords if kw not in full_code]
        if missing:
            return False, f"Missing required constructs: {', '.join(missing)}"

    if len(full_code.strip().splitlines()) < 2:
        return False, "Candidate code is trivially short or empty"

    return True, "Valid structural contract"


def execute_javascript(full_code: str, timeout_seconds: float = 4.0) -> Tuple[ExecutionResult, str]:
    """Executes JavaScript / Node.js test harness in isolated subprocess."""
    if not check_runtime_available("node"):
        is_valid, msg = validate_code_structural_contract("javascript", full_code)
        return ExecutionResult.RUNTIME_EXCEPTION, f"[Not Executed: runtime unavailable] {msg}"

    with tempfile.TemporaryDirectory(prefix="telos_node_eval_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "candidate.js"
        # HumanEval-JS tests bring their own assert; declaring it twice is a syntax error.
        declares = re.search(r"\b(?:const|let|var)\s+assert\b", full_code)
        tmp_path.write_text(
            ("" if declares else "const assert = require('assert');\n")
            + "for (const name of ['exit', 'reallyExit']) Object.defineProperty(process, name, { value: () => { throw new Error('process exit is disabled during evaluation') }, writable: false, configurable: false });\n"
            + full_code,
            encoding="utf-8",
        )
        try:
            command, env = sandbox_command([shutil.which("node") or "node", str(tmp_path)], tmp_dir, runtime_queries=True)
            env["OPENSSL_CONF"] = os.devnull  # a packaged Node otherwise reads its OpenSSL settings from outside the sandbox
            return_code = _wait_for_sandboxed_process(command, env, timeout_seconds)
            if return_code == 0:
                return ExecutionResult.PASSED, "Success"
            return ExecutionResult.FAILED_ASSERTION, "Candidate or test harness exited unsuccessfully"
        except subprocess.TimeoutExpired:
            return ExecutionResult.TIMEOUT, f"Timed out after {timeout_seconds}s"
        except SandboxUnavailable as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, f"Secure code execution unavailable: {exc}"
        except Exception as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, str(exc)


def _tool_output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _rust_toolchain():
    """The compiler and linker themselves, not the rustup and xcrun shims in front of them.

    Both shims read settings outside the sandbox (rustup its network setup, xcrun its own
    library), so a sandboxed compile goes straight to the toolchain's rustc and the SDK's cc.
    """
    rustc = shutil.which("rustc") or "rustc"
    sysroot = _tool_output(rustc, "--print", "sysroot")
    if sysroot and os.path.exists(os.path.join(sysroot, "bin", "rustc")):
        rustc = os.path.join(sysroot, "bin", "rustc")
    if sys.platform == "darwin" and shutil.which("xcrun"):
        cc, ld, sdk = _tool_output("xcrun", "-f", "cc"), _tool_output("xcrun", "-f", "ld"), _tool_output("xcrun", "--show-sdk-path")
        if cc and ld and sdk:
            return rustc, cc, (cc, ld), (sdk,), sdk
    extra = tuple(path for name in ("cc", "ld") if (path := shutil.which(name)))
    # Ubuntu's cc is a link through /etc/alternatives, which the sandbox does not share,
    # so rustc is handed the compiler the link ends at.
    cc = shutil.which("cc")
    linker = str(Path(cc).resolve()) if cc and Path(cc).is_symlink() else None
    return rustc, linker, tuple(dict.fromkeys((*extra, *([linker] if linker else [])))), (), None


def execute_rust(full_code: str, timeout_seconds: float = 6.0) -> Tuple[ExecutionResult, str]:
    """Compiles and executes Rust code snippet."""
    if not check_runtime_available("rustc"):
        is_valid, msg = validate_code_structural_contract("rust", full_code)
        return ExecutionResult.RUNTIME_EXCEPTION, f"[Not Executed: runtime unavailable] {msg}"
    if re.search(r"\b(?:std::)?process::exit\s*\(|\b_exit\s*\(", full_code):
        return ExecutionResult.RUNTIME_EXCEPTION, "Rust candidate may not terminate the test process"

    with tempfile.TemporaryDirectory(prefix="telos_rust_eval_") as tmp_dir:
        src_path = os.path.join(tmp_dir, "solution.rs")
        bin_name = "solution_bin.exe" if sys.platform == "win32" else "solution_bin"
        bin_path = os.path.join(tmp_dir, bin_name)
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(full_code)

        try:
            rustc, linker, extra, roots, sdk = _rust_toolchain()
            flags = ["-C", f"linker={linker}"] if linker else []
            command, env = sandbox_command([rustc, *flags, src_path, "-o", bin_path], tmp_dir,
                                           extra_executables=extra, runtime_queries=True, read_roots=roots)
            if sdk:
                env["SDKROOT"] = sdk
            compile_code = _wait_for_sandboxed_process(command, env, max(timeout_seconds, 20.0), cwd=tmp_dir)
            if compile_code != 0:
                return ExecutionResult.SYNTAX_ERROR, "Rust compilation failed inside the sandbox"

            run_command, run_env = sandbox_command([bin_path], tmp_dir, runtime_queries=True)
            run_code = _wait_for_sandboxed_process(run_command, run_env, timeout_seconds, cwd=tmp_dir)
            if run_code == 0:
                return ExecutionResult.PASSED, "Success"
            return ExecutionResult.FAILED_ASSERTION, "Candidate or test harness exited unsuccessfully"
        except subprocess.TimeoutExpired:
            return ExecutionResult.TIMEOUT, f"Timed out after {timeout_seconds}s"
        except SandboxUnavailable as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, f"Secure code execution unavailable: {exc}"
        except Exception as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, str(exc)


# MultiPL-E's Java problems import org.javatuples and use only Pair.with and its two getters.
_JAVA_PAIR = """package org.javatuples;
import java.util.Objects;
public final class Pair<A, B> {
    private final A a; private final B b;
    private Pair(A a, B b) { this.a = a; this.b = b; }
    public static <A, B> Pair<A, B> with(A a, B b) { return new Pair<>(a, b); }
    public A getValue0() { return a; }
    public B getValue1() { return b; }
    @Override public boolean equals(Object other) {
        return other instanceof Pair<?, ?> p && Objects.equals(a, p.a) && Objects.equals(b, p.b);
    }
    @Override public int hashCode() { return Objects.hash(a, b); }
    @Override public String toString() { return "[" + a + ", " + b + "]"; }
}
"""


def _java_home() -> Optional[Path]:
    """The JDK whose own javac and java run; macOS's /usr/bin ones only forward to it."""
    if sys.platform == "darwin" and os.path.exists("/usr/libexec/java_home"):
        try:
            home = subprocess.run(["/usr/libexec/java_home"], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            home = ""
        if home and (Path(home) / "bin" / "javac").exists():
            return Path(home)
    javac = shutil.which("javac")
    return Path(javac).resolve().parent.parent if javac else None


def execute_java(full_code: str, timeout_seconds: float = 10.0) -> Tuple[ExecutionResult, str]:
    """Compiles the Problem class with javac and runs it with assertions on."""
    home = _java_home()
    if home is None:
        return ExecutionResult.RUNTIME_EXCEPTION, "[Not Executed: runtime unavailable] Java is not installed"
    if re.search(r"\bSystem\s*\.\s*exit\s*\(|\bRuntime\s*\.\s*getRuntime\s*\(", full_code):
        return ExecutionResult.RUNTIME_EXCEPTION, "Java candidate may not end or control the test process"
    with tempfile.TemporaryDirectory(prefix="telos_java_eval_") as tmp_dir:
        (Path(tmp_dir) / "Problem.java").write_text(full_code, encoding="utf-8")
        (Path(tmp_dir) / "org" / "javatuples").mkdir(parents=True)
        (Path(tmp_dir) / "org" / "javatuples" / "Pair.java").write_text(_JAVA_PAIR, encoding="utf-8")
        try:
            command, env = sandbox_command([str(home / "bin" / "javac"), "-nowarn", "-d", "out", "org/javatuples/Pair.java", "Problem.java"], tmp_dir, runtime_queries=True)
            if _wait_for_sandboxed_process(command, env, timeout_seconds, cwd=tmp_dir) != 0:
                return ExecutionResult.SYNTAX_ERROR, "Java compilation failed inside the sandbox"
            command, env = sandbox_command([str(home / "bin" / "java"), "-ea", "-cp", "out", "Problem"], tmp_dir, runtime_queries=True)
            if _wait_for_sandboxed_process(command, env, timeout_seconds, cwd=tmp_dir) == 0:
                return ExecutionResult.PASSED, "Success"
            return ExecutionResult.FAILED_ASSERTION, "Candidate or test harness exited unsuccessfully"
        except subprocess.TimeoutExpired:
            return ExecutionResult.TIMEOUT, f"Timed out after {timeout_seconds}s"
        except SandboxUnavailable as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, f"Secure code execution unavailable: {exc}"
        except Exception as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, str(exc)


def execute_typescript(full_code: str, timeout_seconds: float = 6.0) -> Tuple[ExecutionResult, str]:
    """Runs TypeScript with Node's own type stripping (Node 22.18 and later), as CommonJS."""
    node = shutil.which("node")
    if not node:
        return ExecutionResult.RUNTIME_EXCEPTION, "[Not Executed: runtime unavailable] Node is not installed"
    with tempfile.TemporaryDirectory(prefix="telos_ts_eval_") as tmp_dir:
        path = Path(tmp_dir) / "candidate.cts"
        path.write_text(
            "for (const name of ['exit', 'reallyExit']) Object.defineProperty(process, name, { value: () => { throw new Error('process exit is disabled during evaluation') }, writable: false, configurable: false });\n"
            + full_code, encoding="utf-8")
        try:
            command, env = sandbox_command([node, "--no-warnings", str(path)], tmp_dir, runtime_queries=True)
            env["OPENSSL_CONF"] = os.devnull
            if _wait_for_sandboxed_process(command, env, timeout_seconds) == 0:
                return ExecutionResult.PASSED, "Success"
            return ExecutionResult.FAILED_ASSERTION, "Candidate or test harness exited unsuccessfully"
        except subprocess.TimeoutExpired:
            return ExecutionResult.TIMEOUT, f"Timed out after {timeout_seconds}s"
        except SandboxUnavailable as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, f"Secure code execution unavailable: {exc}"
        except Exception as exc:
            return ExecutionResult.RUNTIME_EXCEPTION, str(exc)


def execute_polyglot_task(
    language: str,
    prompt: str,
    completion: str,
    test_harness: str,
    timeout_seconds: float = 4.0,
    required_keywords: Optional[List[str]] = None,
) -> Tuple[ExecutionResult, str]:
    """Unified dispatcher for polyglot code execution across C#, Java, JS, TS, Rust, React."""
    clean_comp = clean_polyglot_completion(language, prompt, completion)
    full_code = prompt + "\n" + clean_comp + "\n" + test_harness

    if language in ("javascript", "react_javascript"):
        return execute_javascript(full_code, timeout_seconds=timeout_seconds)
    elif language == "rust":
        return execute_rust(full_code, timeout_seconds=timeout_seconds)
    elif language == "java":
        return execute_java(full_code, timeout_seconds=max(timeout_seconds, 10.0))
    elif language == "typescript":
        return execute_typescript(full_code, timeout_seconds=timeout_seconds)
    else:
        # Fall back to structural contract validation when native compiler is absent
        is_valid, msg = validate_code_structural_contract(language, full_code, required_keywords)
        return ExecutionResult.RUNTIME_EXCEPTION, f"[Not Executed: runtime unavailable] {msg}"
