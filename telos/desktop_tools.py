"""Structured task forms shared by the desktop app and its CLI bridge."""

import argparse
import json
import os
import sys


def field(key, label, value="", *, choices=(), kind="text", required=False):
    return {"key": key, "label": label, "default": value, "choices": choices,
            "kind": kind, "required": required}


HARDWARE = ("auto", "cpu", "mlx", "cuda", "tpu")
CHECKPOINT = field("checkpoint", "Checkpoint", kind="path", required=True)
DEVICE = field("device", "Device", "auto", choices=("auto", "cpu", "mlx", "cuda"))
ENGINE = field("hardware", "Hardware", "auto", choices=HARDWARE)

TOOLS = {
    "generate": {
        "label": "Generate", "view": "Generate", "description": "Prompt a local checkpoint and read its response.",
        "fields": [CHECKPOINT, field("prompt", "Prompt", kind="textarea", required=True),
                   DEVICE, field("max-new-tokens", "Maximum output tokens", "128", kind="number")],
        "argv": ["generate", "--stream"],
    },
    "serve": {
        "label": "Serve", "view": "Serve", "description": "Start an OpenAI-compatible endpoint for a local checkpoint.",
        "fields": [CHECKPOINT, DEVICE, field("port", "Local port", "8000", kind="number"),
                   field("model-name", "Model ID"), field("tunnel", "Reserved tunnel name")],
        "argv": ["serve"],
    },
    "dataprep": {
        "label": "Prepare data", "view": "Datasets", "description": "Turn text, JSONL, or a local directory into a token file.",
        "fields": [field("corpus", "Local corpus", kind="path"), field("dataset", "Hugging Face dataset"),
                   field("text-key", "Text field", "content"), field("tokenizer", "Tokenizer", kind="path"),
                   field("output", "Output token file", "data/dataset.bin", required=True)],
        "argv": ["dataprep"],
    },
    "pretrain": {
        "label": "Pretrain", "view": "Training", "description": "Start a model pretraining run and inspect its progress.",
        "fields": [field("source", "Training input", "tokens", choices=("tokens", "synthetic", "yaml")),
                   field("data", "Token dataset", kind="path"),
                   field("config", "Import YAML", kind="path"),
                   field("paradigm", "Objective", "mdlm", choices=("mdlm", "ar", "undlm")),
                   field("params", "Target model size", "12M", choices=("1M", "12M", "25M", "50M", "100M", "500M")),
                   ENGINE, field("seq-len", "Context length", "512", kind="number"),
                   field("effective-batch", "Effective batch size", kind="number"),
                   field("checkpoint-dir", "Checkpoint folder", kind="path"),
                   field("mlx-log-every", "MLX diagnostics interval (steps)", kind="number"),
                   field("warmup-steps", "Warmup steps", kind="number"),
                   field("max-steps", "Step limit", kind="number")],
        "argv": ["pretrain"],
    },
    "posttrain": {
        "label": "Post-train", "view": "Training", "description": "Fine-tune a checkpoint with a supervised, preference, or reward objective.",
        "fields": [CHECKPOINT, field("data", "Training JSONL", kind="path", required=True),
                   field("output", "Output directory", "adapter"),
                   field("method", "Method", "sft", choices=("sft", "dpo", "grpo", "distill")),
                   field("finetune", "Weights to train", "lora", choices=("full", "lora", "qlora")),
                   field("max-steps", "Step limit", "25", kind="number"), ENGINE],
        "argv": ["posttrain"],
    },
    "eval": {
        "label": "Evaluate a model", "view": "Evaluation", "description": "Run a model against an evaluation suite and export its scores.",
        "fields": [field("model", "Model ID or checkpoint", required=True),
                   field("backend", "Runtime", "auto", choices=("auto", "telos_native", "openai_api", "huggingface", "mlx_lm")),
                   field("suite", "Suite", "document512", choices=("document512", "humaneval", "mbpp", "gsm8k", "arc", "mmlu")),
                   field("max-tasks", "Case limit", "8", kind="number"), field("output", "Results JSON", "evaluation.json")],
        "argv": ["eval"],
    },
    "document_replay": {
        "label": "Replay document scores", "view": "Evaluation", "description": "Recompute grades for the packaged document results offline.",
        "fields": [field("output", "Results JSON", "document-results.json"),
                   field("html-report", "HTML report", "document-report.html")],
        "argv": ["eval", "documents", "replay", "--reference"],
    },
    "bench": {
        "label": "Benchmark", "view": "Benchmarks", "description": "Measure training throughput and latency on the selected hardware.",
        "fields": [ENGINE, field("duration", "Duration in seconds", "10", kind="number"),
                   field("params", "Model size", "12M"), field("paradigm", "Paradigm", "ar", choices=("ar", "mdlm", "undlm"))],
        "argv": ["bench"],
    },
    "test": {
        "label": "Verify Télos", "view": "Verification", "description": "Run the unified checks and inspect each suite result.",
        "fields": [], "argv": ["test"],
    },
}

COMMANDS = tuple(dict.fromkeys(tool["argv"][0] for tool in TOOLS.values()))


def tool_args(name, values):
    if name not in TOOLS or not isinstance(values, dict):
        raise ValueError("Unknown desktop tool")
    tool = TOOLS[name]
    fields = {item["key"]: item for item in tool["fields"]}
    if values.keys() - fields.keys():
        raise ValueError("Unknown form field")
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
    if name == "dataprep" and bool(values.get("corpus")) == bool(values.get("dataset")):
        raise ValueError("Choose one local corpus or Hugging Face dataset")
    if name == "dataprep":
        output = values.get("output", fields["output"]["default"])
        if os.path.lexists(output):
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
        argv = tool_args(args.tool, json.loads(args.values))
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    os.execv(sys.executable, [sys.executable, "-m", "telos", *argv])


if __name__ == "__main__":
    main()
