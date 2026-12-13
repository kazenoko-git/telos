"""Offline Desktop conversation. Model prose never grants permission to edit a form."""

import json
import math
import os
from pathlib import Path
import re
import sys

# Only numeric controls without paths, credentials or executable content.
OPTIONS = {
    "pretrain": {
        "mlx-log-every": "diagnostic interval",
        "warmup-steps": "warmup",
        "max-steps": "step limit",
    },
    "posttrain": {"max-steps": "step limit"},
    "generate": {"max-new-tokens": "output tokens"},
    "bench": {"duration": "duration"},
}
NUMBER = r"([-+0-9.eE]+)"


def observations(log):
    rows = []
    for line in log.splitlines():
        if line.lstrip().startswith("{"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
        else:
            record = {}
            for key, label in (
                ("step", r"\bstep\s+"),
                ("loss", r"\bloss:\s*"),
                ("ce", r"\bCE:\s*"),
                ("lr", r"\bLR:\s*"),
                ("mean_weight", r"Mean 1/t:\s*"),
                ("max_weight", r"Max 1/t:\s*"),
            ):
                match = re.search(label + NUMBER, line, re.I)
                if match:
                    record[key] = match[1]
            record["mdlm"] = "[MDLM]" in line
        row = {}
        for key in ("step", "loss", "ce", "lr", "mean_weight", "max_weight"):
            try:
                value = float(record[key])
                if math.isfinite(value):
                    row[key] = value
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        if "loss" in row and "step" in row:
            if rows and row["step"] <= rows[-1]["step"]:
                rows.clear()
            rows.append(dict(row, mdlm=record.get("mdlm") is True))
    return rows


def investigate(rows, question, selected=None):
    if len(rows) < 2:
        return "Need at least two logged steps with loss. Run training here or attach a training log."
    step = re.search(r"\bstep\s*#?\s*(\d+)", question, re.I)
    if step:
        i = next((i for i, r in enumerate(rows) if r["step"] == int(step[1])), None)
        if i is None or not i:
            return "That step or its preceding observation is missing from the log."
    else:
        i = max(
            range(1, len(rows)), key=lambda j: rows[j]["loss"] - rows[j - 1]["loss"]
        )
        if rows[i]["loss"] <= rows[i - 1]["loss"]:
            return f"No loss increase across {len(rows)} logged steps. Loss went from {rows[0]['loss']:g} to {rows[-1]['loss']:g}."
    if selected is not None:
        selected.append(i)
    a, b = rows[i - 1 : i + 1]
    lines = [f"Steps {a['step']:g} → {b['step']:g}"]
    for key, label in (
        ("loss", "Loss"),
        ("ce", "Unweighted CE"),
        ("lr", "Learning rate"),
        ("mean_weight", "Mean 1/t"),
        ("max_weight", "Max 1/t"),
    ):
        if key in a and key in b:
            delta = f" ({100 * (b[key] / a[key] - 1):+.1f}%)" if a[key] else ""
            lines.append(f"{label}  {a[key]:g} → {b[key]:g}{delta}")
    if i + 1 < len(rows):
        c = rows[i + 1]
        lines.append(f"Next sample at step {c['step']:g}: loss {c['loss']:g}.")
    if b["mdlm"]:
        lines.append(
            "MDLM weights each example by 1/t. Low-noise samples can amplify loss even if unweighted CE barely moves."
        )
        if "mean_weight" not in b:
            lines.append(
                "The log omits timestep weights. This explanation is plausible, unconfirmed."
            )
    return "\n".join(lines)


def proposed_change(tool, question, evidence, previous, fields):
    allowed = OPTIONS.get(tool, {})
    for key, label in allowed.items():
        pattern = {
            "mlx-log-every": r"(?:log(?:ging)?(?: every)?|diagnostic interval|interval)",
            "max-steps": r"(?:max(?:imum)? steps|step limit|stop after)",
            "max-new-tokens": r"(?:output tokens|max new tokens|token limit)",
        }.get(key, label)
        match = re.search(
            r"\b" + pattern + r"\s*(?:to|=|of|at)?\s*(\d+)\b(?!\.)", question, re.I
        )
        if match:
            return key, int(match[1])
    follow = re.fullmatch(
        r"(?:try|use|make it|how about)\s+(\d+)(?: instead)?[?.!]?",
        question.strip(),
        re.I,
    )
    if follow and previous in allowed:
        return previous, int(follow[1])
    if (
        tool == "pretrain"
        and fields.get("hardware") in ("auto", "mlx")
        and "Loss  " in evidence
        and re.search(r"loss|spik|diagnos|investigat|suggest|change", question, re.I)
    ):
        return "mlx-log-every", 5
    return None, None


def local_answer(request, evidence, proposal):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub.constants import HF_HUB_CACHE

    path = os.getenv("TELOS_ASSISTANT_MODEL")
    if not path:
        snapshots = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3-0.6B" / "snapshots"
        path = next(
            p
            for p in sorted(snapshots.glob("*"))
            if (p / "model.safetensors").is_file()
        )
    if not Path(path).is_dir():
        raise FileNotFoundError(path)
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype="auto"
    ).eval()
    system = (
        "You are the local Télos ML assistant. Answer the user's question concisely in plain text. "
        "Explain uncertainty. Do not invent metrics, causes or actions. No commands. "
        "You cannot execute changes. Only the user can approve the proposed form edit. "
        "Suggest one discriminating test and explain why. Context: "
        + json.dumps(request.get("context", {}))
        + "\nMeasured evidence: "
        + evidence
        + "\nAvailable proposal: "
        + str(proposal)
    )
    messages = [dict(role="system", content=system)]
    for turn in request.get("history", [])[-3:]:
        messages.extend(
            [
                dict(role="user", content=turn["question"][:600]),
                dict(role="assistant", content=turn["answer"][:700]),
            ]
        )
    messages.append(dict(role="user", content=request["question"][:1600]))
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=160, do_sample=False, max_time=24)
    result = tokenizer.decode(
        ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
    return re.sub(r"<think>.*?</think>", "", result, flags=re.S).strip()


def respond(request):
    context = request["context"]
    tool, fields = context.get("tool"), context.get("fields", {})
    question = request["question"]
    rows = observations(request.get("log", "")[-90000:])
    selected = []
    evidence = (
        investigate(rows, question, selected)
        if rows or re.search(r"loss|spik", question, re.I)
        else ""
    )
    key, value = proposed_change(
        tool, question, evidence, request.get("previous"), fields
    )
    proposal = None
    if key and 1 <= value <= 1000000 and str(value) != fields.get(key):
        if key != "mlx-log-every" or fields.get("hardware") in ("auto", "mlx"):
            proposal = {"key": key, "value": str(value)}
    diagnostic = bool(re.search(r"loss|spik|diagnos", question, re.I))
    if diagnostic and evidence:
        answer = "I can’t isolate a cause from these samples alone."
        if selected:
            i = selected[0]
            a, b = rows[i - 1], rows[i]
            if i + 1 < len(rows) and rows[i + 1]["loss"] <= a["loss"] < b["loss"]:
                answer = "The jump reversed by the next logged step. I’d check batch variation before changing the learning rate."
            if (
                b["mdlm"]
                and b["loss"] > a["loss"]
                and a.get("ce", 0) > 0
                and b.get("ce", 0) > 0
                and a["loss"] > 0
            ):
                if b["loss"] / a["loss"] > b["ce"] / a["ce"]:
                    answer += " Weighted loss rose faster than raw cross-entropy. Compare mean and maximum 1/t against CE on the same batches."
            if proposal and proposal["key"] == "mlx-log-every":
                answer += f" On the next MLX run, log every {value} steps. This adds synchronization overhead."
        return dict(
            answer=answer,
            evidence=evidence,
            proposal=proposal,
            samples=len(rows),
            source="Log analysis",
        )
    try:
        answer = local_answer(request, evidence, proposal)
    except Exception as error:
        print(f"Local inference unavailable: {error}", file=sys.stderr)
        answer = ""
    return dict(
        answer=answer,
        evidence=evidence,
        proposal=proposal,
        samples=len(rows),
        source="Local model" if answer else "Model unavailable",
    )


if __name__ == "__main__":
    print(json.dumps(respond(json.load(sys.stdin))))
