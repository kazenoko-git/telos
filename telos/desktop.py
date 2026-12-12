"""Launch the native Télos Architecture Studio."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        parser.error("workspace must be an existing directory")
    project = Path(__file__).resolve().parents[1]
    configured = os.environ.get("TELOS_DESKTOP_BIN")
    executable = Path(configured).expanduser() if configured else next((
        path for profile in ("release", "debug")
        if (path := project / "desktop" / "src-tauri" / "target" / profile / "telos-desktop").is_file()
    ), None)
    if executable is None or not executable.is_file():
        parser.error("Build Desktop with cargo build --locked --manifest-path desktop/src-tauri/Cargo.toml "
                     "or set TELOS_DESKTOP_BIN to the built executable.")
    env = dict(os.environ, TELOS_PYTHON=sys.executable, TELOS_WORKSPACE=str(workspace))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(project), env.get("PYTHONPATH"))))
    os.execve(executable.resolve(), [str(executable)], env)
