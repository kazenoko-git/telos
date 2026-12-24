"""Launch the native Télos Architecture Studio."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Explicit project folder for this session")
    args = parser.parse_args()
    configured = os.environ.get("TELOS_DESKTOP_BIN")
    if sys.platform == "darwin" and not configured:
        app = Path.home() / "Applications/Télos Desktop.app/Contents/MacOS/telos-desktop"
        support = Path.home() / "Library/Application Support/Telos Desktop"
        if app.is_file() and (support / "runtime/bin/python").is_file():
            workspace = args.workspace.resolve() if args.workspace else support / "Workspace"
            if args.workspace is None:
                workspace.mkdir(parents=True, exist_ok=True)
            if not workspace.is_dir():
                parser.error("workspace must be an existing directory")
            env = dict(os.environ, TELOS_WORKSPACE=str(workspace))
            for key in ("TELOS_PYTHON", "PYTHONPATH", "OLDPWD"):
                env.pop(key, None)
            os.chdir(workspace)
            env["PWD"] = str(workspace)
            os.execve(app, [str(app)], env)
    workspace = (args.workspace or Path.cwd()).resolve()
    if not workspace.is_dir():
        parser.error("workspace must be an existing directory")
    project = Path(__file__).resolve().parents[1]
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
