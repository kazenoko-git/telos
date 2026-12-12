"""Desktop editor and local run monitor for Télos blueprints."""

import argparse
from copy import deepcopy
import codecs
from datetime import datetime
import json
import os
from pathlib import Path
from pprint import pformat
import signal
import subprocess
import sys
import tempfile
import uuid

from telos.blueprints import STAGES, compile_blueprint, read_blueprint, sample_blueprint, write_json


class BlueprintWindow:
    def __init__(self, root, tk, ttk, dialogs, messages, workspace):
        self.root, self.tk, self.ttk = root, tk, ttk
        self.dialogs, self.messages = dialogs, messages
        self.workspace = workspace
        self.current_file = None
        self.blueprint = sample_blueprint()
        self.index = None
        self.fields = {}
        self.run = None
        self.close_requested = False
        self.source_type = "json"
        self.source_path = None
        root.title("Télos Desktop")
        root.geometry("1060x720")
        root.minsize(780, 580)
        root.protocol("WM_DELETE_WINDOW", self.close_window)
        self.name = tk.StringVar()
        self.budget = tk.StringVar()
        self.status = tk.StringVar(value="Ready")
        self.workspace_label = tk.StringVar(value=str(workspace))
        self._layout()
        self._load(self.blueprint)

    def _layout(self):
        tk, ttk = self.tk, self.ttk
        shell = ttk.Frame(self.root, padding=(18, 14))
        shell.pack(fill="both", expand=True)
        top = ttk.Frame(shell)
        top.pack(fill="x", pady=(0, 12))
        self.logo = tk.PhotoImage(file=Path(__file__).with_name("assets") / "telos_logo.png").subsample(11, 11)
        ttk.Label(top, text="Desktop", image=self.logo, compound="left", padding=(0, 0, 8, 0),
                  font=("TkDefaultFont", 19, "bold")).pack(side="left")
        for label, action in (
            ("Open", self.open_file), ("Save", self.save_file), ("Workspace", self.choose_workspace),
            ("Run", self.start_run), ("Stop", self.stop_run),
        ):
            ttk.Button(top, text=label, command=action).pack(side="left", padx=(8, 0))
        ttk.Label(shell, textvariable=self.workspace_label).pack(anchor="w", pady=(0, 8))
        self.tabs = ttk.Notebook(shell)
        self.tabs.pack(fill="both", expand=True)

        builder = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(builder, text="Builder")
        config = ttk.Frame(builder)
        config.pack(fill="x", pady=(0, 12))
        ttk.Label(config, text="Blueprint name").pack(side="left")
        ttk.Entry(config, textvariable=self.name).pack(side="left", fill="x", expand=True, padx=(8, 16))
        ttk.Label(config, text="Time limit (s)").pack(side="left")
        ttk.Entry(config, width=10, textvariable=self.budget).pack(side="left", padx=(8, 0))
        panels = ttk.Frame(builder)
        panels.pack(fill="both", expand=True)
        steps = ttk.Frame(panels)
        steps.pack(side="left", fill="y", padx=(0, 15))
        ttk.Label(steps, text="Steps", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        self.step_list = tk.Listbox(steps, width=25, exportselection=False, activestyle="none")
        self.step_list.pack(fill="both", expand=True, pady=7)
        self.step_list.bind("<<ListboxSelect>>", self._selected)
        self.step_type = tk.StringVar(value=STAGES["prepare"].label)
        ttk.Combobox(steps, values=[stage.label for stage in STAGES.values()], state="readonly",
                     textvariable=self.step_type, width=24).pack(fill="x")
        ttk.Button(steps, text="Add step", command=self.add_step).pack(fill="x", pady=(5, 5))
        step_buttons = ttk.Frame(steps)
        step_buttons.pack(fill="x")
        for label, fn in (("Up", lambda: self.move_step(-1)), ("Down", lambda: self.move_step(1)),
                          ("Remove", self.remove_step)):
            ttk.Button(step_buttons, text=label, command=fn).pack(side="left")
        self.form = ttk.Frame(panels, padding=(16, 0))
        self.form.pack(side="left", fill="both", expand=True)
        self.form.columnconfigure(1, weight=1)

        source = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(source, text="Code")
        source_bar = ttk.Frame(source)
        source_bar.pack(fill="x", pady=(0, 8))
        for label, action in (("From builder as JSON", lambda: self.load_source("json")),
                              ("From builder as Python", lambda: self.load_source("python")),
                              ("Apply source", self.apply_source)):
            ttk.Button(source_bar, text=label, command=action).pack(side="left", padx=(0, 8))
        self.source_hint = tk.StringVar(value="JSON source")
        ttk.Label(source, textvariable=self.source_hint).pack(anchor="w", pady=(0, 6))
        self.editor = self._text(source)

        monitor = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(monitor, text="Run monitor")
        ttk.Label(monitor, textvariable=self.status, font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        self.log = self._text(monitor)
        self.log.configure(state="disabled")
        self.tabs.bind("<<NotebookTabChanged>>", self._tab_changed)
        ttk.Label(shell, textvariable=self.status).pack(anchor="w", pady=(8, 0))

    def _text(self, parent):
        frame = self.ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = self.tk.Text(frame, wrap="word", undo=True, font="TkFixedFont", padx=12, pady=10)
        scroll = self.ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return text

    def _tab_changed(self, _event):
        if self.tabs.index("current") == 1 and not self.editor.get("1.0", "end-1c").strip():
            self.load_source("json")

    def _load(self, blueprint):
        self.blueprint = deepcopy(blueprint)
        self.name.set(blueprint["name"])
        self.budget.set(str(blueprint["max_seconds"]))
        self.index = None
        self._render_steps(0)

    def _capture_step(self):
        if self.index is None or self.index >= len(self.blueprint["steps"]):
            return
        step = self.blueprint["steps"][self.index]
        step["name"] = self.fields["name"].get()
        if step["kind"] != "cli":
            step["fields"] = {key: field.get() for key, field in self.fields.items() if key != "name"}

    def _document(self):
        self._capture_step()
        self.blueprint["name"] = self.name.get()
        self.blueprint["max_seconds"] = float(self.budget.get())
        compile_blueprint(self.blueprint)
        return self.blueprint

    def _render_steps(self, selection=None):
        self.step_list.delete(0, "end")
        for step in self.blueprint["steps"]:
            self.step_list.insert("end", step["name"])
        if selection is not None and 0 <= selection < self.step_list.size():
            self.step_list.selection_set(selection)
        else:
            selection = None
        self._render_form(selection)

    def _selected(self, _event):
        selected = self.step_list.curselection()
        if selected and self.index != selected[0]:
            self._capture_step()
            self._render_steps(selected[0])

    def _render_form(self, selected):
        for child in self.form.winfo_children():
            child.destroy()
        self.index = selected
        self.fields = {}
        if selected is None:
            self.ttk.Label(self.form, text="Add a step to design a workflow.").grid(sticky="w")
            return
        step = self.blueprint["steps"][selected]
        definition = STAGES.get(step["kind"])
        self.ttk.Label(self.form, text=definition.label if definition else "Custom CLI step",
                       font=("TkDefaultFont", 15, "bold")).grid(row=0, columnspan=2, sticky="w", pady=(0, 9))
        self._field(1, "name", "Step name", step["name"])
        if definition is None:
            args = "\n".join(str(value) for value in step.get("args", []))
            self.ttk.Label(self.form, text="Edit arguments in the code view.").grid(row=2, columnspan=2, sticky="w")
            self.ttk.Label(self.form, text=args, font="TkFixedFont").grid(row=3, columnspan=2, sticky="w")
            return
        for index, field in enumerate(definition.fields, 2):
            self._field(index, field.key, field.label, step.get("fields", {}).get(field.key, field.default), field.choices)

    def _field(self, row, key, label, value, choices=()):
        variable = self.tk.StringVar(value=value)
        self.fields[key] = variable
        self.ttk.Label(self.form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        control = (self.ttk.Combobox(self.form, values=choices, state="readonly", textvariable=variable)
                   if choices else self.ttk.Entry(self.form, textvariable=variable))
        control.grid(row=row, column=1, sticky="ew", pady=5)

    def add_step(self):
        self._capture_step()
        kind, stage = next((key, stage) for key, stage in STAGES.items() if stage.label == self.step_type.get())
        names = {step["name"] for step in self.blueprint["steps"]}
        name, counter = stage.label, 2
        while name in names:
            name = f"{stage.label} {counter}"
            counter += 1
        self.blueprint["steps"].append({"name": name, "kind": kind, "fields": {}})
        self._render_steps(len(self.blueprint["steps"]) - 1)

    def move_step(self, direction):
        if self.index is None:
            return
        steps = self.blueprint["steps"]
        destination = self.index + direction
        if 0 <= destination < len(steps):
            self._capture_step()
            steps.insert(destination, steps.pop(self.index))
            self._render_steps(destination)

    def remove_step(self):
        if self.index is not None:
            self.blueprint["steps"].pop(self.index)
            self._render_steps(min(self.index, len(self.blueprint["steps"]) - 1))

    def choose_workspace(self):
        folder = self.dialogs.askdirectory(initialdir=self.workspace, parent=self.root)
        if folder:
            self.workspace = Path(folder)
            self.workspace_label.set(folder)

    def open_file(self):
        selected = self.dialogs.askopenfilename(
            parent=self.root, initialdir=self.workspace, filetypes=[("Blueprints", ("*.json", "*.py"))],
        )
        if not selected:
            return
        source = Path(selected)
        try:
            if source.suffix.lower() == ".py":
                self._set_source("python", source.read_text(encoding="utf-8"))
                self.source_path = source
                self.tabs.select(1)
                return
            self._load(read_blueprint(source))
            self.current_file = source
            self.workspace = source.parent
            self.workspace_label.set(str(self.workspace))
            self._set_source("json", "")
            self.tabs.select(0)
        except (ValueError, OSError) as error:
            self.messages.showerror("Open blueprint", str(error), parent=self.root)

    def save_file(self):
        try:
            document = self._document()
            selected = self.dialogs.asksaveasfilename(
                parent=self.root, initialdir=self.workspace, defaultextension=".json",
                initialfile=self.current_file.name if self.current_file else "blueprint.json",
            )
            if selected:
                self.current_file = Path(selected)
                write_json(self.current_file, document)
                self.status.set(f"Saved {self.current_file.name}")
        except (ValueError, OSError) as error:
            self.messages.showerror("Save blueprint", str(error), parent=self.root)

    def _set_source(self, language, text):
        self.source_type = language
        self.source_path = None
        self.source_hint.set("JSON source" if language == "json" else "Python source · executes only when you apply it")
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)

    def load_source(self, language):
        try:
            document = self._document()
            text = (json.dumps(document, indent=2) if language == "json"
                    else "BLUEPRINT = " + pformat(document, sort_dicts=False))
            self._set_source(language, text + "\n")
        except ValueError as error:
            self.messages.showerror("Open code view", str(error), parent=self.root)

    def apply_source(self):
        text = self.editor.get("1.0", "end-1c")
        try:
            if self.source_type == "json":
                document = json.loads(text)
                compile_blueprint(document)
            else:
                if not self.messages.askyesno("Execute local Python", "Run the Python currently in this editor?",
                                              parent=self.root):
                    return
                with tempfile.TemporaryDirectory(prefix="telos-blueprint-") as folder:
                    source = Path(folder) / "blueprint.py"
                    output = Path(folder) / "blueprint.json"
                    source.write_text(text, encoding="utf-8")
                    workdir = self.source_path.parent if self.source_path else self.workspace
                    result = subprocess.run(
                        [sys.executable, "-m", "telos", "blueprint", "freeze",
                         str(source), "--trusted-python", "--output", str(output)],
                        cwd=workdir, capture_output=True, text=True, timeout=20, check=False,
                    )
                    if result.returncode:
                        raise ValueError(result.stderr.strip() or "Python blueprint did not produce a workflow")
                    document = read_blueprint(output)
                    if self.source_path:
                        self.workspace = workdir
                        self.workspace_label.set(str(self.workspace))
            self._load(document)
            self.tabs.select(0)
            self.status.set("Applied blueprint source")
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            self.messages.showerror("Apply blueprint", str(error), parent=self.root)

    def start_run(self):
        if self.run is not None:
            self.status.set("A blueprint run is already active")
            return
        try:
            plan = compile_blueprint(self._document())
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:7]
            directory = self.workspace / ".telos" / "runs" / run_id
            directory.mkdir(parents=True)
            plan_file, state_file = directory / "plan.json", directory / "state.json"
            write_json(plan_file, plan)
            with (directory / "run.log").open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "telos", "run", str(plan_file), "--state", str(state_file),
                     "--workspace", str(self.workspace)],
                    cwd=self.workspace, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
            self.run = (process, directory, (directory / "run.log").open("rb"),
                        codecs.getincrementaldecoder("utf-8")(errors="replace"))
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.configure(state="disabled")
            self.tabs.select(2)
            self.status.set("Running " + self.blueprint["name"])
            self.root.after(150, self.poll_run)
        except (ValueError, OSError) as error:
            self.messages.showerror("Run blueprint", str(error), parent=self.root)

    def poll_run(self):
        process, directory, log, decoder = self.run
        code = process.poll()
        output = decoder.decode(log.read(), final=code is not None)
        if output:
            self.log.configure(state="normal")
            self.log.insert("end", output)
            last = int(self.log.index("end-1c").split(".")[0])
            if last > 3000:
                self.log.delete("1.0", f"{last - 3000}.0")
            self.log.see("end")
            self.log.configure(state="disabled")
        if code is None:
            state_file = directory / "state.json"
            if state_file.exists():
                state = json.loads(state_file.read_text(encoding="utf-8"))
                active = [name for name, step in state["steps"].items() if step["status"] == "running"]
                if active:
                    self.status.set("Running · " + ", ".join(active))
            self.root.after(150, self.poll_run)
            return
        log.close()
        self.run = None
        outcome = "Complete" if code == 0 else "Stopped" if code in (-signal.SIGINT, 130) else f"Failed (exit {code})"
        self.status.set(f"{outcome} · {directory}")
        if self.close_requested:
            self.root.destroy()

    def stop_run(self):
        if self.run and self.run[0].poll() is None:
            self.run[0].send_signal(signal.SIGINT)
            self.status.set("Stopping")

    def close_window(self):
        if self.run:
            if not self.messages.askyesno("Stop the run?", "Stop the current workflow and close Télos Desktop?",
                                          parent=self.root):
                return
            self.close_requested = True
            self.stop_run()
            return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if not args.workspace.is_dir():
        parser.error("workspace must be an existing directory")
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        root = tk.Tk()
    except ImportError as error:
        parser.exit(1, f"Télos Desktop requires Tk support in Python. {error}\n")
    except tk.TclError as error:
        parser.exit(1, f"Télos Desktop could not open a window. {error}\n")
    BlueprintWindow(root, tk, ttk, filedialog, messagebox, args.workspace.resolve())
    root.mainloop()
