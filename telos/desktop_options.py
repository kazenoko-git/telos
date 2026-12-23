"""The desktop's "More options": every flag of a tool's engine command, read from its own parser.

    python -m telos.desktop_options pretrain   -> [{"key": "lora-rank", "label": "LoRA rank", ...}, ...]

The parser is built and caught just before it parses, so the list is always the CLI's own:
a new flag appears in the app without any change here, under a group its name suggests.
"""

import argparse
import importlib
import json
import re
import sys
from functools import lru_cache

COMMANDS = {
    "pretrain": "telos.train.cli",
    "posttrain": "telos.posttrain.cli",
    "dataprep": "telos.dataprep.prepare",
    "serve": "telos.inference.serve_cli",
    "bench": "telos.bench.runner",
    "test": "telos.testing.suite",
}
# Flags the app sets itself, or that do not belong in a form (secrets, other modes of a command).
HANDLED = {"help", "api-key", "account-url", "benchmark", "benchmark-duration", "synthetic", "train-tokenizer", "corpus", "dataset"}
GROUPS = [
    ("LoRA", r"^lora-"),
    ("Reward training", r"^(group-size|max-new-tokens|policy-updates|clip-epsilon|reward|external-rollout-cache)$"),
    ("Distillation", r"^(teacher|distill-|window-|router-training|selector-rank)"),
    ("Preference training", r"^(beta|cache-reference|reference-cache-size)$"),
    ("Model shape", r"^(params|d-model|n-layers|vocab-size|seq-len|packed-projections|self-cond|context-length|max-length)"),
    ("Learning rate and schedule", r"^(max-lr|min-lr|learning-rate|warmup-steps|weight-decay|seed|tokens|sched-step|(default-|lr-)?cadence)$"),
    ("Objective schedule", r"^(phase|legacy-phases|alpha-|beta-m|gamma-|hold-frac|decay-power|acc-gate|causal-ratio|mask-prob|routing-cache-steps|adaptive-rebalance|eval-policy|objective|response-only-sft)"),
    ("Speed", r"^autotune-external$"),
    ("Batches and memory", r"^(batch-size|grad-accum|effective-batch|autotune|gradient-checkpointing|memory-budget-mib|max-batch-chars|chunk-chars|max-active-requests)"),
    ("Speed", r"^(fused-|compile|experimental-|async-|force-|metal-batching|cache$|prefix-cache-entries|padding|precision|warmup$|dtype)"),
    ("Hardware", r"^(hardware|devices?|mlx-log-every)$"),
    ("Saving and resuming", r"^(save-every|checkpoint-dir|resume|init-checkpoint|output)$"),
    ("Files", r"^(tokenizer|config|data|checkpoint|model-factory|chat-template|split|text-key)$"),
    ("Server", r"^(host|port|model-name|tunnel|log-level)$"),
    ("Checks", r"^(backend|paradigm)$"),
]
WORDS = {"lr": "learning rate", "lora": "LoRA", "mlx": "MLX", "kv": "KV", "qkv": "QKV", "rope": "RoPE", "swiglu": "SwiGLU",
         "mib": "(MiB)", "gb": "(GB)", "sft": "SFT", "dpo": "DPO", "grpo": "GRPO", "moe": "MoE", "id": "ID", "d": "width",
         "n": "number of", "cov": "coverage", "frac": "fraction", "prob": "probability", "max": "max", "min": "min", "acc": "accuracy",
         "cond": "conditioning", "grad": "gradient", "accum": "accumulation", "cfg": "settings", "ckpt": "checkpoint", "dtype": "storage type", "chars": "characters", "seq": "sequence", "len": "length"}


def label_of(key):
    words = [WORDS.get(part, part) for part in key.split("-")]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def group_of(key):
    return next((name for name, pattern in GROUPS if re.search(pattern, key)), "Other")


class _Caught(Exception):
    pass


@lru_cache(maxsize=None)
def parser_for(tool):
    """The engine command's parser, built by its own main() and caught before it parses anything."""
    if tool not in COMMANDS:
        raise ValueError("This tool has no engine options")
    original = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args

    def catch(self, *args, **kwargs):
        raise _Caught(self)

    argparse.ArgumentParser.parse_args = argparse.ArgumentParser.parse_known_args = catch
    saved = sys.argv
    sys.argv = ["telos " + tool]
    try:
        importlib.import_module(COMMANDS[tool]).main()
    except _Caught as caught:
        return caught.args[0]
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = original
        sys.argv = saved
    raise RuntimeError(f"{COMMANDS[tool]} did not build a parser")


def _kind(action):
    if isinstance(action, argparse.BooleanOptionalAction):
        return "toggle"
    if isinstance(action, argparse._StoreTrueAction):
        return "switch"
    if type(action) is not argparse._StoreAction or action.nargs not in (None, "?"):
        return None  # counts, constants and lists stay on the command line
    if action.choices:
        return "choice"
    return {int: "int", float: "float"}.get(action.type, "text")


def _help(action):
    text = (action.help or "").replace("%(default)s", str(action.default)).replace("%%", "%")
    if text == argparse.SUPPRESS:
        return ""
    # The box already shows the default, so the help need not repeat it.
    return re.sub(r"\s*\((?:default|defaults to)[:=]?\s*[^()]*\)", "", text, flags=re.I).strip()


def options(tool, skip=()):
    """Every flag the form does not already show, with its kind, default, help and group."""
    found = []
    for action in parser_for(tool)._actions:
        flags = [flag for flag in action.option_strings if flag.startswith("--")]
        if not flags:
            continue
        key = flags[0][2:]
        kind = _kind(action)
        if kind is None or key in HANDLED or key in skip:
            continue
        default = action.default
        if default is not None and not isinstance(default, (str, int, float, bool)):
            default = str(default)
        found.append({"key": key, "label": label_of(key), "help": _help(action), "kind": kind, "default": default,
                      "choices": [str(choice) for choice in action.choices] if action.choices else None,
                      "group": group_of(key), "required": bool(action.required)})
    order = [name for name, _ in GROUPS] + ["Other"]
    return sorted(found, key=lambda item: order.index(item["group"]))


def arguments(tool, chosen, skip=()):
    """Command-line arguments for options chosen in the app, each checked against its parser entry."""
    if not isinstance(chosen, dict):
        raise ValueError("More options must be a set of values")
    known = {item["key"]: item for item in options(tool, skip)}
    args = []
    for key, value in chosen.items():
        item = known.get(key)
        if item is None:
            raise ValueError(f"Unknown option: {key}")
        kind, value = item["kind"], str(value).strip()
        if kind in ("switch", "toggle"):
            if value not in ("true", "false"):
                raise ValueError(f"{item['label']} is on or off")
            if kind == "switch" and value == "true":
                args.append(f"--{key}")
            elif kind == "toggle":
                args.append(f"--{key}" if value == "true" else f"--no-{key}")
            continue
        if not value:
            continue
        if kind == "choice" and value not in item["choices"]:
            raise ValueError(f"{item['label']} must be one of {', '.join(item['choices'])}")
        if kind in ("int", "float"):
            try:
                (int if kind == "int" else float)(value)
            except ValueError:
                raise ValueError(f"{item['label']} must be a {'whole ' if kind == 'int' else ''}number") from None
        args.append(f"--{key}={value}")
    return args


def main():
    tool = sys.argv[1] if len(sys.argv) > 1 else ""
    skip = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else set()
    try:
        print(json.dumps(options(tool, skip)))
    except (ValueError, RuntimeError, ImportError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
