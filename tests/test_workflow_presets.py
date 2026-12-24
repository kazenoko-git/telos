import json

import pytest

from telos.workflow_presets import compile_blueprint, read_blueprint, sample_blueprint
from telos.run import run_plan


def test_blueprint_compiles_typed_steps_and_preserves_raw_args():
    blueprint = sample_blueprint()
    blueprint["steps"] += [{
        "name": "Generate", "kind": "generate",
        "fields": {"checkpoint": "a model", "prompt": "-a prompt; with punctuation"},
    }, {
        "name": "Custom", "kind": "cli", "args": ["posttrain", "--objective", "module:loss"],
    }]
    plan = compile_blueprint(blueprint)
    assert plan["steps"][0]["args"] == ["eval", "documents", "export", "--output=document-suite.json"]
    assert plan["steps"][1]["outputs"] == ["document-results.json", "document-report.html"]
    assert "--checkpoint=a model" in plan["steps"][2]["args"]
    assert "--prompt=-a prompt; with punctuation" in plan["steps"][2]["args"]
    assert plan["steps"][3]["args"] == ["posttrain", "--objective", "module:loss"]
    blueprint["steps"][3]["args"] = ["sh", "sleep 1"]
    with pytest.raises(ValueError, match="Invalid Télos command"):
        compile_blueprint(blueprint)


def test_python_blueprint_requires_explicit_execution(tmp_path):
    side_effect = tmp_path / "ran"
    source = tmp_path / "blueprint.py"
    source.write_text(
        f"from pathlib import Path\nPath({str(side_effect)!r}).touch()\n"
        f"BLUEPRINT = {sample_blueprint()!r}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="trusted-python"):
        read_blueprint(source)
    assert not side_effect.exists()
    assert read_blueprint(source, execute_python=True) == sample_blueprint()
    assert side_effect.exists()


def test_compiled_plan_resolves_artifacts_against_selected_workspace(tmp_path, monkeypatch):
    from telos import run

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    storage = tmp_path / "storage"
    storage.mkdir()
    plan = storage / "plan.json"
    plan.write_text(json.dumps(compile_blueprint(sample_blueprint())), encoding="utf-8")

    def run_worker(directory, args, _seconds):
        assert directory == workspace
        for flag in ("--output=", "--html-report="):
            for name in (arg.removeprefix(flag) for arg in args if arg.startswith(flag)):
                (directory / name).write_text("verified", encoding="utf-8")
        return 0

    monkeypatch.setattr(run, "_run_worker", run_worker)
    state_file = storage / "state.json"
    state = run_plan(plan, state_file, workspace=workspace)
    assert all(step["status"] == "complete" for step in state["steps"].values())
    assert (workspace / "document-report.html").is_file()
    with pytest.raises(ValueError, match="different plan"):
        run_plan(plan, state_file)
