"""Account clients own credentials. Only coarse status crosses the desktop bridge."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .assistant_agents import agent_env
from .desktop_tools import tool_args

# executable, interactive login, read-only status, job list
CLIENTS = {
    "Modal": ("modal", "token new", "token info", "app list"),
    "Lightning AI": ("lightning", "login", "auth whoami", "job list"),
    "Hugging Face": ("hf", "auth login", "auth whoami", "jobs ps -a"),
    "Claude": ("claude", "auth login", "auth status --json", None),
    "ChatGPT": ("codex", "login", "login status", None),
    "Gemini": ("gemini", "", None, None),
}
MACHINES = {"Modal": "T4", "Hugging Face": "t4-small", "Lightning AI": "T4"}


def environment():
    env = agent_env()
    base = Path.home() / ".local/share/telos"
    env["PATH"] = os.pathsep.join(
        [str(base / "lightning-bin"), env["PATH"], str(base / "cloud-cli/bin")]
    )
    return env


def check(provider, binary):
    """(state, words): state is connected, signed-out or unknown; the words are shown as they are."""
    args = CLIENTS[provider][2]
    if not args:
        return "unknown", "Checks sign-in when you use it"
    try:
        result = subprocess.run(
            [binary, *args.split()],
            cwd=Path.home(),
            env=environment(),
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            timeout=12,
            text=True,
        )
        text = (result.stdout + result.stderr).lower()
        if result.returncode or "not logged in" in text or "not authenticated" in text:
            return "signed-out", "Not signed in, or offline"
        if provider == "Claude":
            info = json.loads(result.stdout)
            if not info.get("loggedIn"):
                return "signed-out", "Not signed in"
            if info.get("authMethod") != "claude.ai":
                return "connected", "Signed in with an API key"
        if provider == "ChatGPT" and "chatgpt" not in text:
            return "connected", "Signed in with an API key"
        return "connected", "Signed in"
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "unknown", "Could not check"


def plan(provider, request):
    if provider not in MACHINES or request.get("tool") not in ("pretrain", "posttrain"):
        raise ValueError("Choose a training task and compute provider.")
    image = request["image"].strip()
    if not re.fullmatch(r"[a-z0-9][a-zA-Z0-9./:_-]{0,199}", image):
        raise ValueError("Enter a registry image with Télos and CUDA installed.")
    fields = dict(request["fields"], hardware="cuda")
    if request["tool"] == "pretrain":
        fields["checkpoint-dir"] = fields.get("checkpoint-dir") or "/work/checkpoints"
    else:
        fields["output"] = fields.get("output") or "/work/adapter"
    destination = fields["checkpoint-dir" if request["tool"] == "pretrain" else "output"]
    if not destination.startswith("/work/") or not destination[6:].strip("./"):
        raise ValueError("Save remote training results in a folder under /work so they persist.")
    for k in ("checkpoint", "data", "config", "output", "checkpoint-dir"):
        if fields.get(k) and (
            not re.fullmatch(r"/[A-Za-z0-9_./-]+", fields[k])
            or ".." in fields[k].split("/")
            or fields[k].startswith(("/Users/", "/private/", "/Volumes/"))
        ):
            raise ValueError(
                "Use absolute container paths without spaces for inputs and output."
            )
    args = ["telos", *tool_args(request["tool"], fields)]
    gpu = MACHINES[provider]
    volume = request.get("volume", "").strip()
    if volume and not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]*(/[a-zA-Z0-9][a-zA-Z0-9_.-]*)?", volume
    ):
        raise ValueError("Invalid storage name.")
    if provider == "Hugging Face":
        if "/" not in volume:
            raise ValueError("Enter an existing writable bucket as owner/name.")
        return [
            "jobs",
            "run",
            "--flavor",
            gpu,
            "--timeout",
            "30m",
            "--volume",
            f"hf://buckets/{volume}:/work:rw",
            image,
            *args,
        ], None
    if provider == "Lightning AI":
        if not volume or "/" in volume:
            raise ValueError("Enter your Lightning data connection name.")
        return [
            "job",
            "run",
            "--machine",
            gpu,
            "--image",
            image,
            "--max-run-attempts",
            "1",
            "--path-mapping",
            "/work:" + volume,
            "telos-" + os.urandom(4).hex(),
            shlex.join(["timeout", "1800", *args]),
        ], None
    if not volume or "/" in volume:
        raise ValueError("Enter an existing Modal volume.")
    code = f"""import modal, subprocess
app = modal.App('telos-training')
volume = modal.Volume.from_name({volume!r}, create_if_missing=False)
@app.function(image=modal.Image.from_registry({image!r}, add_python='3.12'), gpu='T4', timeout=1800, volumes={{'/work':volume}})
def train():
    subprocess.run({args!r},check=True)
    volume.commit()
@app.local_entrypoint()
def main():
    train.remote()
"""
    return ["run", "train.py"], code


def terminal(binary, args, source=None, paid=False):
    if sys.platform != "darwin":
        raise ValueError("Interactive CLI launch requires macOS.")
    root = Path(tempfile.mkdtemp(prefix="telos-cli-"))
    if source:
        (root / "train.py").write_text(source)
    script = root / "connect.command"
    cmd = shlex.join([binary, *args])
    lines = [
        "#!/bin/sh",
        "set -eu",
        "cd " + shlex.quote(str(root)),
        "export PATH=" + shlex.quote(environment()["PATH"]),
        'rm -f -- "$0"',
    ]
    if paid:
        lines += [
            "printf '%s\\n' " + shlex.quote((source or "") + "\n" + cmd),
            "printf 'Billable remote job. Local budget does not apply. Type RUN to submit: '",
            "read -r answer",
            '[ "$answer" = RUN ] || exit 0',
        ]
    script.write_text("\n".join([*lines, "exec " + cmd, ""]))
    script.chmod(0o700)
    subprocess.run(
        ["/usr/bin/open", "-a", "Terminal", str(script)],
        check=True,
        capture_output=True,
    )
    return {"status": "Review in Terminal" if paid else "Opened Terminal"}


def dispatch(req):
    provider = req["provider"]
    exe, login, _, jobs = CLIENTS[provider]
    binary = shutil.which(exe, path=environment()["PATH"])
    if not binary:
        return {"status": f"Not installed · needs the {exe} command", "state": "missing", "missing": True}
    action = req["action"]
    if action == "check":
        state, status = check(provider, binary)
        return {"status": status, "state": state}
    if action == "login":
        return terminal(binary, login.split())
    if action == "jobs" and jobs:
        return terminal(binary, jobs.split())
    if action == "review" and jobs:
        args, source = plan(provider, req)
        if provider == "Lightning AI":
            help_text = subprocess.run(
                [binary, "job", "run", "--help"],
                capture_output=True,
                check=False,
                text=True,
                timeout=8,
            )
            if (
                "temporarily unavailable"
                in (help_text.stdout + help_text.stderr).lower()
            ):
                raise ValueError(
                    "Lightning reports job submission temporarily unavailable. Check platform.lightning.ai/recovery."
                )
        return terminal(binary, args, source, True)
    raise ValueError("Unknown provider action.")


if __name__ == "__main__":
    try:
        print(json.dumps(dispatch(json.load(sys.stdin))))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
    except (OSError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        print(
            json.dumps({"error": "Check your CLI installation and training settings."})
        )
