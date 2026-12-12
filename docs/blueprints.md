# Télos Desktop and blueprints

Open the desktop app with `telos desktop --workspace /path/to/project`. An
installed Télos package also provides `telos-desktop`. The desktop app needs
a Python installation with Tk support and a graphical session. It runs
workflows on the selected local machine.

The Builder uses forms for data preparation, pretraining, post-training,
text generation, document evaluation and hardware benchmarking. Open the
built-in document benchmark replay to check the workflow without a model
or a network connection. The Code view can edit the same blueprint as JSON
or Python. When you apply Python, Desktop asks before executing it in a
child process. Use Python blueprints from sources you trust.

The Run monitor shows the current stage and streams CLI output. Each run
writes its compiled plan, state and full log under `.telos/runs/` in the
workspace. Outputs use paths relative to the selected workspace. Training
configuration, checkpoints and artifacts are managed by the underlying
Télos commands.

## Agent and script entry points

```sh
telos blueprint sample --output blueprint.json
telos blueprint validate blueprint.json
telos blueprint compile blueprint.json --output plan.json
telos run plan.json --workspace /path/to/project
```

A code blueprint exports a `BLUEPRINT` mapping. For example:

```python
BLUEPRINT = {
    "version": 1,
    "name": "Measure CPU throughput",
    "max_seconds": 90,
    "steps": [
        {
            "name": "Run hardware benchmark",
            "kind": "bench",
            "fields": {"hardware": "cpu", "duration": "10", "params": "12M"},
        },
    ],
}
```

`telos blueprint freeze blueprint.py --trusted-python --output blueprint.json`
executes the trusted Python file and produces a portable blueprint. Use
`kind: "cli"` with an `args` array for advanced Télos flags and local hooks.
Workflow steps can declare `outputs`, `checks`, `retries` or a
`resume_checkpoint`; these use the existing `telos run` contract.

`telos tui` opens a lightweight terminal command menu for interactive
generation, serving, training, evaluation, and related commands. Agents
can invoke the CLI directly with structured arguments and read the plan,
run state, and artifacts from disk.
