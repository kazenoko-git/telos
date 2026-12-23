"""Structured task forms shared by the desktop app and its CLI bridge."""

import argparse
import json
import os
import re
import sys


def field(key, label, value="", *, choices=(), kind="text", required=False):
    return {"key": key, "label": label, "default": value, "choices": choices,
            "kind": kind, "required": required}


HARDWARE = ("auto", "cpu", "mlx", "cuda", "tpu")
CHECKPOINT = field("checkpoint", "Model", kind="path", required=True)
DEVICE = field("device", "Run on", "auto", choices=("auto", "cpu", "mlx", "cuda"))
ENGINE = field("hardware", "Run on", "auto", choices=HARDWARE)

TOOLS = {
    "generate": {
        "label": "Generate", "view": "Playground", "description": "Ask a saved model something and read its reply.",
        "fields": [CHECKPOINT, field("prompt", "Prompt", kind="textarea", required=True),
                   DEVICE, field("max-new-tokens", "Reply length (tokens)", "128", kind="number")],
        "argv": ["generate", "--stream"],
    },
    "serve": {
        "label": "Serve", "view": "Serve", "description": "Let other apps use a saved model, through an OpenAI-compatible address.",
        "fields": [CHECKPOINT, DEVICE, field("port", "Port", "8000", kind="number"),
                   field("model-name", "Name apps call it"), field("tunnel", "Public link name")],
        "argv": ["serve"],
    },
    "dataprep": {
        "label": "Prepare data", "view": "Datasets", "description": "Turn text into tokens a model can learn from.",
        "fields": [field("corpus", "Text to learn from", kind="path"), field("dataset", "Hugging Face dataset"),
                   field("text-key", "Text column"), field("split", "Part of the dataset", "train"),
                   field("tokens", "How much text", "", choices=("", "1000000", "10000000", "100000000")),
                   field("tokenizer-choice", "Tokenizer", "standard", choices=("standard", "train", "file")),
                   field("tokenizer", "Tokenizer file", kind="path"),
                   field("output", "Save tokens as")],
        "argv": ["dataprep"],
    },
    "pretrain": {
        "label": "Pretrain", "view": "Training", "description": "Train a new language model from scratch and watch it learn.",
        "fields": [field("source", "Train on", "tokens", choices=("tokens", "synthetic", "yaml")),
                   field("data", "Tokens", kind="path"),
                   field("config", "Settings file (YAML)", kind="path"),
                   field("paradigm", "Objective", "ar", choices=("ar", "mdlm", "undlm")),
                   field("params", "Model size", "12M", choices=("1M", "12M", "25M", "50M", "100M", "500M")),
                   ENGINE, field("seq-len", "Context length", "512", kind="number"),
                   field("effective-batch", "Batch size", kind="number"),
                   field("checkpoint-dir", "Save model to", kind="path"),
                   field("mlx-log-every", "MLX diagnostics interval (steps)", kind="number"),
                   field("warmup-steps", "Warmup steps", kind="number"),
                   field("max-steps", "Step limit", kind="number")],
        "argv": ["pretrain"],
    },
    "posttrain": {
        "label": "Fine-tune", "view": "Training", "description": "Teach a saved model new behaviour from examples, preferences or rewards.",
        "fields": [CHECKPOINT, field("data", "Examples (JSONL)", kind="path", required=True),
                   field("output", "Save changes to"),
                   field("method", "Method", "sft", choices=("sft", "dpo", "grpo", "distill")),
                   field("finetune", "Weights to train", "lora", choices=("full", "lora", "qlora")),
                   field("max-steps", "Step limit", "25", kind="number"), ENGINE],
        "argv": ["posttrain"],
    },
    "eval": {
        "label": "Compare models", "view": "Evaluation", "description": "Ask several models the same questions and see who answers best.",
        # contenders is a JSON list of models (see telos.desktop_eval); suites is a comma-separated list.
        "fields": [field("contenders", "Models", required=True), field("suites", "Tests", "gsm8k,arc", required=True),
                   field("max-tasks", "Questions per test", "8", kind="number"), field("output", "Save scores as")],
        "argv": ["eval"],
    },
    "document_replay": {
        "label": "Replay document scores", "view": "Evaluation", "description": "Grade the bundled document results again, offline.",
        "fields": [field("output", "Save scores as"), field("html-report", "HTML report")],
        "argv": ["eval", "documents", "replay", "--reference"],
    },
    "bench": {
        "label": "Benchmark", "view": "Benchmarks", "description": "Measure how fast this computer trains a model.",
        "fields": [ENGINE, field("duration", "Run for (seconds)", "10", kind="number"),
                   field("params", "Model size", "12M"), field("paradigm", "Objective", "ar", choices=("ar", "mdlm", "undlm"))],
        "argv": ["bench"],
    },
    "test": {
        "label": "Verify Télos", "view": "Verification", "description": "Run the unified checks and inspect each suite result.",
        "fields": [], "argv": ["test"],
    },
}

COMMANDS = tuple(dict.fromkeys(tool["argv"][0] for tool in TOOLS.values()))


# Words that say nothing about a file, so its folder names it instead.
_GENERIC = {"input", "train", "data", "corpus", "text", "dataset", "all", "model", "checkpoint_final"}


def _slug(text):
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return slug[:40].strip("-") or "run"


def _name_of(path):
    path = os.path.normpath(str(path).rstrip("/\\"))
    # A folder keeps its whole name (Qwen3-0.6B is not a file ending in .6B), and a Hub
    # download drops its owner (models/Qwen--Qwen3-0.6B).
    name = os.path.basename(path)
    stem = name if os.path.isdir(path) or "--" in name else os.path.splitext(name)[0]
    stem = stem.split("--")[-1]
    parent = os.path.basename(os.path.dirname(path))
    return _slug(parent if stem.lower() in _GENERIC and parent else stem)


def fresh(path):
    """The path itself if nothing is there yet, otherwise the first free name-2, name-3…"""
    root, ext = os.path.splitext(path)
    if not ext or os.path.isdir(path):
        root, ext = path, ""
    candidate, number = path, 2
    while os.path.lexists(candidate):
        candidate, number = f"{root}-{number}{ext}", number + 1
    return candidate


def _automatic_outputs(name, values):
    """Where each run saves when the form leaves it blank: a new name every time, never an old file."""
    get = lambda key: str(values.get(key) or "").strip()
    if name == "dataprep" and not get("output"):
        source = get("corpus") or get("dataset").split("/")[-1]
        return {"output": fresh(f"data/{_name_of(source) if get('corpus') else _slug(source)}.bin")}
    if name == "pretrain" and not get("checkpoint-dir") and values.get("source", "yaml" if get("config") else "tokens") != "yaml":
        kind = "practice" if values.get("source") == "synthetic" else values.get("paradigm") or "ar"
        return {"checkpoint-dir": fresh(f"checkpoints/{kind}-{_slug(values.get('params') or '12M')}")}
    if name == "posttrain" and not get("output"):
        return {"output": fresh(f"adapters/{values.get('method') or 'sft'}-{_name_of(get('checkpoint'))}")}
    if name == "eval" and not get("output"):
        try:
            first = json.loads(values.get("contenders") or "[]")[0]
            who = _slug(str(first.get("path") or first.get("id") or first.get("model") or "model").rstrip("/\\").split("/")[-1])
        except (ValueError, IndexError, AttributeError, TypeError):
            who = "models"
        return {"output": fresh(f"results/compare-{who}.json")}
    if name == "document_replay" and not get("output"):
        scores = fresh("results/document-results.json")
        return {"output": scores, "html-report": scores[:-len(".json")].replace("-results", "-report") + ".html"}
    return {}


SAVED_AS = {"output": "Saving to", "checkpoint-dir": "Saving model to", "html-report": "Saving report to"}


def tool_args(name, values, chosen=None):
    """The engine command for a form. Blank outputs get fresh names, reported through `chosen`."""
    if name not in TOOLS or not isinstance(values, dict):
        raise ValueError("Unknown desktop tool")
    tool = TOOLS[name]
    fields = {item["key"]: item for item in tool["fields"]}
    # "more" holds the More options panel: engine flags the form does not show, as {flag: value}.
    more = values.get("more") or ""
    values = {key: value for key, value in values.items() if key != "more"}
    if values.keys() - fields.keys():
        raise ValueError("Unknown form field")
    automatic = _automatic_outputs(name, values)
    values = {**values, **automatic}
    if chosen is not None:
        chosen.update(automatic)
    args = tool["argv"].copy()
    if name == "pretrain":
        source = values.get("source", "yaml" if values.get("config") else "tokens")
        if source not in fields.pop("source")["choices"]:
            raise ValueError("Unknown training input")
        if source == "yaml":
            if not values.get("config", "").strip():
                raise ValueError("Choose a configuration file")
            for key in ("paradigm", "params", "seq-len", "effective-batch"):
                fields.pop(key)
        else:
            fields.pop("config")
        if source != "tokens":
            fields.pop("data")
        elif not values.get("data", "").strip():
            raise ValueError("Choose a token dataset or use practice data")
        if source == "synthetic":
            args.append("--synthetic")
            if not values.get("max-steps"):
                args.append("--max-steps=5")
    if name == "dataprep":
        # The tokenizer is a choice; only "file" reads the path, and "train" saves one beside the tokens.
        choice = values.get("tokenizer-choice", "standard")
        if choice not in fields.pop("tokenizer-choice")["choices"]:
            raise ValueError("Select a valid tokenizer")
        if choice == "train":
            args.append("--train-tokenizer")
        if choice != "file":
            fields.pop("tokenizer")
        elif not str(values.get("tokenizer") or "").strip():
            raise ValueError("Choose a tokenizer file")
    if name == "serve" and os.environ.get("TELOS_ACCOUNT_URL"):
        args.append("--account-url=" + os.environ["TELOS_ACCOUNT_URL"])
    for key, item in fields.items():
        value = values.get(key, item["default"])
        if not isinstance(value, str) or (item["required"] and not value.strip()):
            raise ValueError(f"{item['label']} is required")
        if item["choices"] and value not in item["choices"]:
            raise ValueError(f"Select a valid {item['label'].lower()}")
        if item["kind"] == "number" and value:
            if not value.isascii() or not value.isdecimal() or int(value) < 1:
                raise ValueError(f"{item['label']} must be a positive integer")
        if value:
            args.append(f"--{key}={value}")
    if more:
        from telos.desktop_options import arguments
        try:
            chosen_more = json.loads(more)
        except ValueError:
            raise ValueError("More options are not readable") from None
        args.extend(arguments(name, chosen_more, skip={item["key"] for item in tool["fields"]}))
    if name == "dataprep" and bool(values.get("corpus")) == bool(values.get("dataset")):
        raise ValueError("Choose one local corpus or Hugging Face dataset")
    if name == "dataprep" and "output" not in automatic and os.path.lexists(values["output"]):
        raise ValueError("This token file already exists. Choose a new output name to keep both datasets.")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=[*TOOLS, "project"])
    parser.add_argument("values", help="JSON object with form values")
    args = parser.parse_args()
    try:
        if args.tool == "project":
            values = json.load(sys.stdin) if args.values == "-" else json.loads(args.values)
            from telos.blueprint_runner import run
            result = run({**values, "action": "train"}, managed=True)
            print("Checkpoint:", result["checkpoint"])
            return
        chosen = {}
        argv = tool_args(args.tool, json.loads(args.values), chosen)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    # The app reads these lines to find what the run made.
    for key, path in chosen.items():
        print(f"{SAVED_AS[key]} {os.path.abspath(path)}", flush=True)
    if args.tool == "eval":
        # Several models on several tests, answered side by side in one results file.
        os.execv(sys.executable, [sys.executable, "-m", "telos.desktop_eval", "run", *argv[1:]])
    if argv[0] == "posttrain":
        # The same training, with the prompts answered before and after it for comparison.
        os.execv(sys.executable, [sys.executable, "-m", "telos.desktop_finetune", "run", *argv[1:]])
    os.execv(sys.executable, [sys.executable, "-m", "telos", *argv])


if __name__ == "__main__":
    main()
