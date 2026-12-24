"""OS-level launch helpers for evaluating untrusted generated code."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


class SandboxUnavailable(RuntimeError):
    """Raised when this host has no supported OS sandbox backend."""


_SYSTEM_LIBRARIES = ("/usr/lib/", "/System/")


def _linked_library_folders(executable: str, seen: set[str] | None = None) -> set[str]:
    """Folders of the non-system libraries a macOS executable loads, and theirs in turn.

    A runtime from Homebrew or similar (Node, for one) links libraries kept outside its own
    folder, and dyld must read them before the program starts.
    """
    seen = set() if seen is None else seen
    try:
        listing = subprocess.run(["otool", "-L", executable], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    folders = set()
    for line in listing.splitlines()[1:]:
        library = line.strip().split(" (", 1)[0]
        if not library.startswith("/") or library.startswith(_SYSTEM_LIBRARIES):
            continue
        resolved = str(Path(library).resolve())
        if resolved in seen or not os.path.exists(resolved):
            continue
        seen.add(resolved)
        folders.update({str(Path(library).parent), str(Path(resolved).parent)})
        # dyld reads each symlink on the way (Homebrew's opt/name -> Cellar/name/version).
        folders.update(str(parent) for parent in Path(library).parents if parent.is_symlink())
        folders.update(_linked_library_folders(resolved, seen))
    return folders


def sandbox_command(
    command: list[str],
    scratch_dir: str | Path,
    *,
    extra_executables: tuple[str, ...] = (),
    runtime_queries: bool = False,
    read_roots: tuple[str, ...] = (),
) -> tuple[list[str], dict[str, str]]:
    """Wrap a command in a network-denying, scratch-only OS sandbox.

    Supported hosts must provide macOS ``sandbox-exec`` or Linux ``bwrap``.
    The function fails closed if neither backend is available. ``runtime_queries`` lets a
    managed runtime such as the JVM read system settings and look up file attributes (never
    file contents) on macOS, which it needs to start.
    """
    # Resolve the entry point before applying a restrictive read policy. A
    # virtualenv can traverse intermediate symlinks outside its runtime roots.
    command = list(command)
    entry = shutil.which(command[0]) or command[0]
    command[0] = str(Path(entry).resolve())
    scratch = Path(scratch_dir).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    executable_paths = tuple(dict.fromkeys(
        executable
        for path in (command[0], *extra_executables)
        for executable in (str(Path(path).absolute()), str(Path(path).resolve()))
    ))
    safe_env = {
        "PATH": os.pathsep.join(dict.fromkeys(str(Path(path).parent) for path in executable_paths)),
        "HOME": str(scratch),
        "TMPDIR": str(scratch),
        "TEMP": str(scratch),
        "TMP": str(scratch),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }

    if sys.platform == "darwin":
        sandbox_exec = shutil.which("sandbox-exec")
        if not sandbox_exec:
            raise SandboxUnavailable("macOS sandbox-exec is unavailable")
        extra_read_roots = read_roots
        read_roots = {
            "/System/Library",
            "/usr/lib",
            "/usr/share",
            "/Library/Apple/usr/lib",
            str(Path(sysconfig.get_path("stdlib")).resolve()),
            str(Path(sysconfig.get_path("platstdlib")).resolve()),
            str(Path(sysconfig.get_config_var("LIBDIR") or "/usr/lib").resolve()),
            str(Path(sys.executable).resolve().parent),
            str(scratch),
        }
        for executable in executable_paths:
            read_roots.add(str(Path(executable).parent))
            read_roots.add(str(Path(executable).parent.parent))
            read_roots.update(_linked_library_folders(executable))
        read_roots.update(str(Path(root).resolve()) for root in extra_read_roots)
        rules = ["(version 1)", "(deny default)", "(deny network*)"]
        if runtime_queries:
            rules.extend(["(allow sysctl-read)", "(allow file-read-metadata)"])
        if extra_executables:
            rules.append("(allow process-fork)")
        rules.extend(f"(allow file-read* (subpath {json.dumps(root)}))" for root in sorted(read_roots))
        rules.extend([
            # dyld opens the root directory as an anchor for runtime lookup.
            # A literal permits this directory only, never its descendants.
            '(allow file-read-data (literal "/"))',
            '(allow file-read* (literal "/dev/null"))',
            '(allow file-write* (literal "/dev/null"))',
            f"(allow file-write* (subpath {json.dumps(str(scratch))}))",
        ])
        rules.extend(
            f"(allow process-exec (literal {json.dumps(path)}))"
            for path in executable_paths
        )
        return [sandbox_exec, "-p", " ".join(rules), *command], safe_env

    if sys.platform.startswith("linux"):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise SandboxUnavailable("Linux bwrap is unavailable")
        wrapper = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-all",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/bin", "/bin",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--bind", str(scratch), str(scratch),
            "--chdir", str(scratch),
        ]
        for root in ("/lib", "/lib64"):
            if Path(root).exists():
                wrapper.extend(["--ro-bind", root, root])
        for executable in executable_paths:
            resolved = Path(executable)
            if not any(str(resolved).startswith(root + os.sep) for root in ("/usr", "/bin", "/lib", "/lib64")):
                runtime_root = resolved.parent.parent if resolved.parent.name in {"bin", "sbin"} else resolved.parent
                if runtime_root.exists():
                    wrapper.extend(["--ro-bind", str(runtime_root), str(runtime_root)])
        return [*wrapper, *command], safe_env

    raise SandboxUnavailable(f"No supported OS sandbox backend for {sys.platform}")
