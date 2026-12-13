# Télos Architecture Studio

A Blueprint specifies an ML architecture. It describes input tensors, model
operators, their connections, and named outputs. An architecture Blueprint
builds a PyTorch module that can run forward passes and participate in
autograd.

## Desktop

Build and open the Tauri app from a checkout with Télos installed in the
active Python environment:

```sh
cargo build --locked --manifest-path desktop/src-tauri/Cargo.toml
telos desktop --workspace /path/to/project
```

**Graph** provides an operator library, a draggable canvas, a connection and
parameter inspector, and editable example input shapes. Select an input
port, then choose its source from the selector or click **Pick on graph**.
The output node binds named model outputs. **Test forward pass** builds and
executes the architecture with example tensors and displays tensor shapes
and parameter counts. Save and reopen the graph as JSON.

**Code** accepts Python that declares `INPUTS` and a `build_model()` function
returning your implementation of `torch.nn.Module`. For example:

```python
from torch import nn

INPUTS = {"features": {"shape": [2, 64], "dtype": "float32"}}


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 10))

    def forward(self, features):
        return self.layers(features)


def build_model():
    return Classifier()
```

Python can also expose an `ARCHITECTURE` dictionary. In a graph, a
`custom` operator refers to a Python factory via `module:function`. This
lets a graph combine built-in operators and arbitrary PyTorch modules.
Python runs only after an explicit trust confirmation, in the selected
workspace and through the installed Télos Python environment.

The visual editor supports feed-forward graphs with branches, residual
connections, and multiple outputs. Recurrent or other control flow can live
inside a module. Tuple outputs are referenced as `node:0`, `node:1`, and
so on. Graph connections are validated for cycles and unknown sources;
shape errors are reported during the example forward pass.

## CLI and TUI

```sh
telos blueprint studio
telos blueprint inspect architecture.json
telos blueprint inspect architecture.py --trusted-python
```

Agents can consume the JSON output or instantiate
`telos.blueprints.Architecture` directly. The terminal command menu
`telos tui` covers general Télos commands. Execution recipes remain
separate as `telos workflow` and `telos run`.

The Tauri application is built separately from the Python wheel. Set
`TELOS_DESKTOP_BIN` to launch a build outside the checkout’s default target
directory. See [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
for host toolchain requirements.

## Desktop workspace tabs

Desktop opens on **Generate**. **Serve** starts and stops a local endpoint.
**Datasets** prepares token files. **Training** has pretraining and
post-training forms, step progress, and loss. **Evaluation** shows scores
and can replay the packaged document benchmark. **Benchmarks** and **Verification** show hardware measurements and individual verification results. **Blueprints** remains a
separate architecture workspace.

Each tool has structured controls and a results panel. Troubleshooting
output is available under **Details** and saved under
`.telos/desktop-tools/` in the selected workspace. The app runs one local
task at a time; switching tabs preserves its latest results.

Open a workspace from **+**, close it with **×**, drag tabs to reorder, or
use the tab menu to rename the selected tab. Desktop remembers the tab
strip and retains form and blueprint drafts independently while the app
is open.

Open **Accounts** to sign in with email and password or use an existing
Télos CLI session, view verification status, and manage consumer API
keys. Provider sign-in and account creation are available through **Open
web account**. Desktop and CLI share the local hosting session.

Open **Endpoints** to see owned models, reserve a name, copy an API base
URL, check connectivity, change sharing, or send a short prompt to an
online endpoint. **Serve from this computer** opens a Serve tab with the
model ID and reserved tunnel name filled in. Select your local checkpoint
before starting it.

## Research assistant

Use **Research** in the top toolbar to open the optional side panel beside
any workspace. It follows the active tab. Close it with **×** or the same
toolbar button to reclaim the full window. Closing the panel leaves the
job and session limit running.

- **Live run** follows Desktop tool output. Choose **Follow log** to monitor a
  local JSONL or text file instead. Choose **Follow Desktop** to release it.
  All Research tabs use the same source. The visible monitor samples the last
  90 KB about every 1.2 seconds and plots up to 48 values per metric. Reopen
  the file if the writer replaces it. Two consecutive loss increases or a
  zero-advantage fraction of at least 0.5 trigger review suggestions.
- **Hardware** estimates full training for a dense transformer with tied
  embeddings. It tests local capacity first and then single-device memory
  tiers. The MLX estimate reserves at least 1 GiB below a 60% memory ceiling
  and preserves effective batch through accumulation. Use Benchmarks to
  measure performance before committing to hardware.
- **Compare** imports two snapshots and estimates four trials in A/B/B/A
  order. Its forecast does not set a limit.
- **Budget** sets a shared time allowance for subsequent Desktop tool jobs
  based on total USD divided by USD per hour. Idle time does not count.
  The native watchdog stops the job without waiting for a checkpoint,
  reserving 100 ms for shutdown. Less than one second left blocks new jobs.
  Resetting replaces the allowance. Changes require an idle runner. Exiting
  Desktop clears the allowance. The limit does not control external jobs,
  hosted API charges, billing minimums or charges for an allocated machine
  that remains online. Use provider controls for those costs.
