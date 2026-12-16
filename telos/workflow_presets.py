"""Validate and compile portable Télos blueprints into local run plans."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import sys

from telos.run import _validate_plan
from telos.training.checkpoint import atomic_write


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    default: str = ""
    choices: tuple[str, ...] = ()
    required: bool = True


@dataclass(frozen=True)
class Stage:
    label: str
    command: tuple[str, ...]
    fields: tuple[Field, ...]
    outputs: tuple[str, ...] = ()


HARDWARE = ("auto", "cpu", "mlx", "cuda", "tpu", "xla")
STAGES = {
    "prepare": Stage("Prepare dataset", ("dataprep",), (
        Field("corpus", "Corpus path"), Field("text-key", "JSONL text field", "content"),
        Field("tokenizer", "Tokenizer path", required=False), Field("output", "Token file", "dataset.bin"),
    ), ("output",)),
    "pretrain": Stage("Pretrain from configuration", ("pretrain",), (
        Field("config", "YAML configuration"), Field("hardware", "Backend", "auto", HARDWARE),
    )),
    "posttrain": Stage("Post-train a model", ("posttrain",), (
        Field("checkpoint", "Checkpoint path"), Field("data", "Training JSONL"),
        Field("output", "Output directory", "adapter"),
        Field("method", "Method", "sft", ("sft", "dpo", "grpo", "distill")),
        Field("finetune", "Fine-tuning mode", "lora", ("full", "lora", "qlora")),
        Field("hardware", "Backend", "auto", HARDWARE), Field("max-steps", "Update limit", "25"),
    )),
    "generate": Stage("Generate a sample", ("generate",), (
        Field("checkpoint", "Checkpoint path"), Field("prompt", "Prompt"),
        Field("max-new-tokens", "Output token limit", "48"),
    )),
    "document_export": Stage("Export document suite", ("eval", "documents", "export"), (
        Field("output", "Suite file", "document-suite.json"),
    ), ("output",)),
    "document_replay": Stage("Replay document benchmark", ("eval", "documents", "replay", "--reference"), (
        Field("output", "Result file", "document-results.json"),
        Field("html-report", "HTML report", "document-report.html"),
    ), ("output", "html-report")),
    "bench": Stage("Benchmark hardware", ("bench",), (
        Field("hardware", "Backend", "auto", HARDWARE),
        Field("duration", "Duration in seconds", "15"),
        Field("params", "Parameter budget", "12M"),
    )),
}


def sample_blueprint():
    return {
        "version": 1, "name": "Document benchmark replay", "max_seconds": 120,
        "steps": [
            {"name": "Export suite", "kind": "document_export", "fields": {"output": "document-suite.json"}},
            {"name": "Score saved responses", "kind": "document_replay",
             "fields": {"output": "document-results.json", "html-report": "document-report.html"}},
        ],
    }


def compile_blueprint(blueprint):
    if not isinstance(blueprint, dict) or type(blueprint.get("version")) is not int or blueprint["version"] != 1:
        raise ValueError("Use a version 1 Télos blueprint")
    name = blueprint.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Blueprint name is required")
    steps = blueprint.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Add at least one blueprint step")

    plan = {key: value for key, value in blueprint.items() if key in {
        "max_seconds", "usd_per_hour", "max_estimated_usd",
    }}
    compiled = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Each blueprint step must be an object")
        kind = step.get("kind")
        if not isinstance(kind, str):
            raise ValueError("Each blueprint step needs a kind")
        entry = {key: step[key] for key in ("name", "retries", "checks", "resume_checkpoint") if key in step}
        if kind == "cli":
            entry["args"] = step.get("args")
            entry["outputs"] = step.get("outputs", [])
        else:
            if kind not in STAGES:
                raise ValueError(f"Unknown blueprint step: {kind}")
            definition = STAGES[kind]
            fields = step.get("fields", {})
            if not isinstance(fields, dict) or set(fields) - {field.key for field in definition.fields}:
                raise ValueError(f"Invalid fields for {definition.label}")
            args = list(definition.command)
            for field in definition.fields:
                value = fields.get(field.key, field.default)
                if not isinstance(value, str) or (field.required and not value.strip()):
                    raise ValueError(f"{definition.label} needs {field.label.lower()}")
                if field.choices and value not in field.choices:
                    raise ValueError(f"{field.label} must be one of {', '.join(field.choices)}")
                if value:
                    args.append(f"--{field.key}={value}")
            entry["args"] = args
            entry["outputs"] = step.get("outputs", [
                fields.get(key, next(field.default for field in definition.fields if field.key == key))
                for key in definition.outputs
            ])
        compiled.append(entry)
    plan["steps"] = compiled
    _validate_plan(plan)
    return plan


def read_blueprint(source, *, execute_python=False):
    source = Path(source)
    if source.suffix.lower() == ".py":
        if not execute_python:
            raise ValueError("Use --trusted-python to execute a trusted local Python blueprint")
        namespace = runpy.run_path(str(source), run_name="__telos_blueprint__")
        blueprint = namespace.get("BLUEPRINT")
    else:
        blueprint = json.loads(source.read_text(encoding="utf-8"))
    compile_blueprint(blueprint)
    return blueprint


def write_json(path, data):
    path = Path(path)
    atomic_write(path, lambda tmp: Path(tmp).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("validate", "compile", "freeze"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("--trusted-python", action="store_true")
        if name in {"compile", "freeze"}:
            command.add_argument("--output", type=Path, required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "sample":
            result = sample_blueprint()
        else:
            blueprint = read_blueprint(args.source, execute_python=args.trusted_python)
            if args.action == "compile":
                result = compile_blueprint(blueprint)
            elif args.action == "freeze":
                result = blueprint
            else:
                result = {"valid": True, "name": blueprint["name"], "steps": len(blueprint["steps"])}
        if getattr(args, "output", None):
            write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2))
    except (ValueError, OSError) as error:
        print(f"Blueprint error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
