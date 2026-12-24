#!/usr/bin/env python3
"""Measure frozen COROSred proposal coverage on fresh paired MBPP drafts."""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.diagnose_oracle_single_token_repair import get_eligible_executable_tokens
from scripts.evaluate_corosred_retained_dev import (
    AR_WEIGHTS,
    DIFF_WEIGHTS,
    MASK_TOKEN_ID,
    TOKENIZER_FILE,
    candidate_source,
    evaluate_candidate,
    generate_ar_draft,
    load_qwen3_06b_model,
)


def select_tasks(output):
    suite = json.loads((ROOT / "evals/benchmarks/mbpp_suite.json").read_text())
    seen = set()
    for pattern in ("*.json", "*.jsonl"):
        for path in (ROOT / "research").rglob(pattern):
            if not path.is_relative_to(output):
                seen.update(re.findall(r"MBPP/\d+", path.read_text(errors="replace")))
    pool = [task for task in suite[100:] if task["id"] not in seen]
    return random.Random(20261210).sample(pool, 60)


@torch.inference_mode()
def audit_task(task, tokenizer, drafter, editor, device):
    prompt = task["prompt"]
    tests = task["test_harness"]
    draft, tokens, confidence, generation_seconds = generate_ar_draft(
        drafter, tokenizer, prompt, device
    )
    baseline = evaluate_candidate(prompt, draft, tests)
    eligible, _, _, _ = get_eligible_executable_tokens(tokenizer, draft, prompt)
    if tokenizer.encode(draft, add_special_tokens=False).ids != tokens:
        eligible = []
    ranked = sorted(eligible, key=lambda index: -confidence[index]["entropy"])
    pairs = [index for index in ranked if index + 1 in eligible]
    spans = [(index, 1) for index in ranked[:8]]
    spans.extend((index, 2) for index in pairs[:4])
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    outcomes = {baseline[3]: baseline}
    edits = {}
    editor_seconds = 0.0
    for index, length in spans:
        candidate = tokens.copy()
        candidate[index:index + length] = [MASK_TOKEN_ID] * length
        start = len(prompt_ids) + index
        started = time.monotonic()
        logits = editor(torch.tensor([prompt_ids + candidate], device=device), is_causal=False)
        replacement = logits[0, start:start + length].argmax(dim=-1).tolist()
        del logits
        editor_seconds += time.monotonic() - started
        candidate[index:index + length] = replacement
        text = tokenizer.decode(candidate)
        if text == draft:
            continue
        source = candidate_source(prompt, text)
        if source == baseline[3]:
            continue
        if source not in outcomes:
            result = evaluate_candidate(prompt, text, tests)
            outcomes[source] = result
            edits[source] = {
                "source": source, "passed": result[0], "ast_valid": result[1],
                "outcome": result[2], "delta": int(result[0]) - int(baseline[0]),
                "proposals": [],
            }
        edits[source]["proposals"].append({
            "index": index, "length": length,
            "original": tokens[index:index + length], "replacement": replacement,
        })
    return {
        "task_id": task["id"], "draft": draft, "source": baseline[3],
        "passed": baseline[0], "ast_valid": baseline[1], "outcome": baseline[2],
        "eligible_tokens": len(eligible), "editor_queries": len(spans),
        "generation_seconds": generation_seconds, "editor_seconds": editor_seconds,
        "edits": list(edits.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = select_tasks(output)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    drafter = load_qwen3_06b_model(AR_WEIGHTS, device=device)
    editor = load_qwen3_06b_model(DIFF_WEIGHTS, device=device)
    with (output / "results.jsonl").open("x") as stream:
        for number, task in enumerate(tasks, 1):
            row = audit_task(task, tokenizer, drafter, editor, device)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(number, len(tasks), row["task_id"], row["outcome"], len(row["edits"]), flush=True)


if __name__ == "__main__":
    main()
