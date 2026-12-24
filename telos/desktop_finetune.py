"""Fine-tuning as the desktop app runs it: check the examples, save ones written in the app,
and show the same prompts answered before and after training.

    python -m telos.desktop_finetune check   < {"path": ...}
    python -m telos.desktop_finetune fits    < {"path": ...}
    python -m telos.desktop_finetune save    < {"rows": [...], "name": ...}
    python -m telos.desktop_finetune hub_match < {"dataset": ..., "method": ..., "mapping": {...}}
    python -m telos.desktop_finetune hub_save  < {"dataset": ..., "method": ..., "mapping": ..., "config": ..., "split": ..., "limit": ...}
    python -m telos.desktop_finetune run --checkpoint=… --data=… --output=… [posttrain options]
"""

import json
import os
import sys

# What each method reads from an example, and its name in plain words.
METHOD_FIELDS = {
    "sft": ("prompt", "response"),
    "dpo": ("prompt", "chosen", "rejected"),
    "grpo": ("prompt", "answer"),
    "distill": ("prompt", "response"),
}
SAMPLES = 3
REPLY_TOKENS = 48


def _rows(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"Line {number} is not a JSON object.") from None
            if not isinstance(row, dict):
                raise ValueError(f"Line {number} is not a JSON object.")
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def _weights(path):
    """The numbers a model stores and the bytes they take, read from its weight files' headers."""
    import struct
    from telos.desktop_models import DTYPE_BYTES
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    files = [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.endswith(".safetensors")]
    numbers = size = 0
    for name in files:
        with open(name, "rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            count = 1
            for side in tensor["shape"]:
                count *= side
            numbers += count
            size += count * DTYPE_BYTES.get(tensor["dtype"], 2)
    if not files:
        # A Télos checkpoint keeps 32-bit numbers in one .pt file.
        weights = [os.path.join(folder, name) for name in os.listdir(folder) if name.endswith(".pt") and "resume" not in name]
        size = max((os.path.getsize(name) for name in weights), default=0)
        numbers = size // 4
    return numbers, size


def fits(path):
    """Whether fine-tuning this model fits in this computer's memory, as the Hub list says it."""
    from telos.desktop_models import fit, memory_bytes
    if not os.path.exists(path):
        raise ValueError("There is no model at " + os.path.basename(path) + ".")
    numbers, size = _weights(path)
    return {"parameters": numbers, "bytes": size, **fit(numbers, size, memory_bytes())}


def check(path):
    """How many examples there are, what fields they share, and which methods can use them."""
    if not os.path.isfile(path):
        raise ValueError("There is no file at " + os.path.basename(path) + ".")
    rows = _rows(path)
    if not rows:
        raise ValueError("The file has no examples.")
    shared = set(rows[0]).intersection(*rows[1:]) if len(rows) > 1 else set(rows[0])
    methods = [method for method, needed in METHOD_FIELDS.items()
               if all(key in shared and all(isinstance(row[key], str) for row in rows) for key in needed)]
    first = rows[0]
    reply = next((key for key in ("response", "chosen", "answer") if key in first), None)
    return {"count": len(rows), "fields": sorted(shared), "methods": methods,
            "example": {"prompt": str(first.get("prompt", ""))[:200], "reply": str(first.get(reply, ""))[:200] if reply else ""},
            "empty": sum(not str(row.get("prompt", "")).strip() for row in rows)}


def save(rows, name="examples"):
    """Examples written in the app, saved under data/ with a name no earlier file has."""
    from telos.desktop_tools import _slug, fresh
    clean = [{"prompt": str(row.get("prompt", "")).strip(), "response": str(row.get("response", "")).strip()}
             for row in rows if isinstance(row, dict)]
    clean = [row for row in clean if row["prompt"] and row["response"]]
    if not clean:
        raise ValueError("Write at least one prompt with its answer.")
    os.makedirs("data", exist_ok=True)
    path = fresh(f"data/{_slug(name)}.jsonl")
    with open(path, "x", encoding="utf-8") as stream:
        for row in clean:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": os.path.abspath(path), "count": len(clean)}


def _option(argv, name):
    for index, arg in enumerate(argv):
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
        if arg == f"--{name}" and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _replies(checkpoint, prompts, device):
    from telos.inference.generation import TextGenerator
    generator = TextGenerator.from_checkpoint(checkpoint, device=device)
    return [generator.generate(prompt, max_new_tokens=REPLY_TOKENS, temperature=0.0).strip() for prompt in prompts]


def _say(stage, prompts, replies, wanted=()):
    # One line per sample; the app reads these into the before-and-after panel.
    for number, (prompt, reply) in enumerate(zip(prompts, replies), 1):
        sample = {"prompt": prompt, "reply": reply}
        if number <= len(wanted) and wanted[number - 1]:
            sample["wanted"] = wanted[number - 1]
        print(f"Sample {stage} {number}: " + json.dumps(sample, ensure_ascii=False), flush=True)


def run(argv):
    checkpoint, data, output = (_option(argv, key) for key in ("checkpoint", "data", "output"))
    device = {"mlx": "mlx", "cuda": "cuda", "cpu": "cpu"}.get(_option(argv, "hardware") or "auto", "auto")
    rows = [row for row in _rows(data, SAMPLES) if row.get("prompt")] if data else []
    prompts = [str(row["prompt"]) for row in rows]
    # The answer each example asks for, so the change can be judged against it.
    wanted = [str(next((row[key] for key in ("response", "chosen", "answer") if row.get(key)), "")).strip() for row in rows]
    # The comparison is a view onto training, never a reason for it to fail.
    if prompts:
        try:
            _say("before", prompts, _replies(checkpoint, prompts, device), wanted)
        except Exception as error:
            print(f"Could not show replies before training: {error}", flush=True)
            prompts = []
    from telos.posttrain.cli import main as posttrain_main
    sys.argv = ["telos posttrain", *argv]
    posttrain_main()
    if prompts and output and os.path.isdir(output):
        try:
            _say("after", prompts, _replies(output, prompts, device))
        except Exception as error:
            print(f"Could not show replies after training: {error}", flush=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    action = sys.argv[1]
    try:
        if action == "run":
            run(sys.argv[2:])
            return
        request = json.load(sys.stdin)
        if action == "check":
            result = check(str(request.get("path", "")))
        elif action == "fits":
            result = fits(str(request.get("path", "")))
        elif action == "save":
            result = save(request.get("rows") or [], request.get("name") or "examples")
        elif action in ("hub_match", "hub_save", "hub_suggested"):
            from telos import desktop_hub_examples as hub
            method = str(request.get("method") or "sft")
            if action == "hub_suggested":
                result = hub.suggested(method)
            elif action == "hub_match":
                result = hub.match(request.get("dataset", ""), method, request.get("mapping"),
                                   request.get("config"), request.get("split"))
            else:
                result = hub.save(request.get("dataset", ""), method, request.get("mapping") or {},
                                  request.get("config"), request.get("split"), request.get("limit") or 1000)
        else:
            raise ValueError("Unknown fine-tuning action")
    except (OSError, ValueError, TypeError) as error:
        sys.exit(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
