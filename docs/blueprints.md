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

- **Ask** uses a hosted model through an agent or a provider key. Choose
  **Codex ACP** or **agy ACP** and click **Load agent models** to discover
  available models. Codex uses read-only mode and agy uses plan mode.
  **Codex CLI** takes a hosted model ID directly. Sign in with the agent first.
  For BYOK choose OpenAI, Anthropic, Gemini, OpenRouter, Groq or DeepSeek,
  enter the model ID and use **Use session key**. Forget the key from the
  same menu or quit the app. No local inference fallback runs.
- **Live** follows Desktop tool output. Choose **Follow log** to monitor a
  local JSONL or text file instead. Choose **Follow Desktop** to release it.
  The Live source follows you across tabs. The visible monitor samples the last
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


### Asking about a run

Ask reads the active tool's most recent output or a log selected with
**Attach log**. The Live file selection stays independent. For example, ask
“Why did loss spike at step 150?” Desktop compares adjacent observations in
the last 90 KB and extracts numeric evidence on your Mac. Send shares your
question, up to three recent turns from the same tab, tool and model, a
summary of settings and the extracted evidence. Raw logs and credentials
do not enter the prompt. Text you type is sent as written. Agent and
provider usage falls outside the Desktop job budget.

Review the proposed value before choosing **Apply**. This changes one
numeric form field for the next launch. It does not write YAML, launch
training or alter a running optimizer. Edits cover MLX diagnostics,
warmup, step limits, evaluation case limits, benchmark duration and
generation length. If the active configuration has changed, ask again.

Each agent turn starts in a temporary directory. The ACP client declines
permission requests and offers no filesystem or terminal capabilities.
Use an installed `agy` with ACP support or a `codex-acp` executable on PATH.
For the adapter version tested on macOS, install it for the current user
with the following command.

```sh
npm install --prefix "$HOME/.local/share/telos/agents" --ignore-scripts --save-exact @agentclientprotocol/codex-acp@2.14.1
```

## Train and sample an image Blueprint

Open `examples/blueprints/image_ddpm.json` in Desktop from the repository
workspace to use the Graph version. Open `examples/blueprints/image_ddpm.py`
for the equivalent Code version. In the Blueprint toolbar, open the
overflow menu and choose **Train and sample…**. Leave Training images empty
to use the built-in Shapes dataset, or choose a folder of PNG, JPEG or WebP
images. Approve local Python for the active Blueprint, train from scratch,
then select **Generate image**. Desktop saves the weights and PNG under the
workspace and shows the generated image. To reuse weights, select the
checkpoint under **Checkpoint and sampler** with the same Blueprint source.

Graph custom operators accept a workspace Python factory, any number of
positional inputs, and declared output ports. A connection can reference
a whole value, a tuple index such as `block:0`, or a dictionary output
such as `diffusion:loss`. Put recurrence, branching, or dynamic execution
inside a custom module. Python Code can implement the entire architecture
as a PyTorch module.

The image runner accepts an `images` input with shape
`[batch, 3, size, size]` and passes pixels scaled to `[-1, 1]`. The
model must return a scalar differentiable `loss`. Sampling calls
`sample()` on the Code model or the selected Graph node. It expects RGB
pixels in `[0, 1]` with shape `[batch, 3, height, width]`. This runner
uses local CPU training and AdamW. Other modalities and objectives require
their own execution adapters. Graph files that reference Python modules
also need those modules in the workspace.
