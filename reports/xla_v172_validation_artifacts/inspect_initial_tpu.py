#!/usr/bin/env python3
"""Initial hardware & environment inspection before PJRT initialization.

Critically, this script must NOT import torch_xla or call xm.xla_device(),
ensuring PJRT is never initialized in the inspection process or locks /dev/vfio.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd):
    try:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return {"returncode": res.returncode, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}
    except Exception as e:
        return {"error": str(e)}


def inspect_initial_environment(output_path="/content/initial_provenance.json"):
    data = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "uname": list(platform.uname()),
        "env": dict(os.environ),
        "vfio_devices": run_cmd("ls -la /dev/vfio*"),
        "accel_devices": run_cmd("ls -la /dev/accel*"),
        "lscpu": run_cmd("lscpu"),
        "meminfo": run_cmd("cat /proc/meminfo"),
        "pip_list": run_cmd(f"{sys.executable} -m pip list"),
    }
    
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(f"Initial environment and hardware provenance saved to {out}")


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "/content/initial_provenance.json"
    inspect_initial_environment(out_file)
