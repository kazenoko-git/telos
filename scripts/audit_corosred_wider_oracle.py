#!/usr/bin/env python3
"""Evaluate wider masked-span proposals on the saved paired-audit drafts."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_corosred_paired_oracle import (
    AR_WEIGHTS, DIFF_WEIGHTS, MASK_TOKEN_ID, TOKENIZER_FILE,
    candidate_source, evaluate_candidate, get_eligible_executable_tokens,
    load_qwen3_06b_model,
)


@torch.inference_mode()
def audit(row, task, tokenizer, drafter, editor, device):
    prompt, draft = task["prompt"], row["draft"]
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    tokens = tokenizer.encode(draft, add_special_tokens=False).ids
    eligible, _, _, _ = get_eligible_executable_tokens(tokenizer, draft, prompt)
    eligible = set(eligible)
    spans = []
    if eligible:
        logits = drafter(torch.tensor([prompt_ids + tokens], device=device), is_causal=True)
        offset = len(prompt_ids) - 1
        log_probs = logits[0, offset:offset + len(tokens)].float().log_softmax(dim=-1)
        entropy = (
            -(log_probs.exp() * log_probs).sum(dim=-1)
        ).tolist()
        del logits, log_probs
        for length in (1, 2, 3, 4, 6):
            starts = [
                index for index in sorted(eligible)
                if all(position in eligible for position in range(index, index + length))
            ]
            starts.sort(key=lambda index: -max(entropy[index:index + length]))
            spans.extend((index, length) for index in starts[:12])
    edits = {}
    editor_seconds = 0.0
    for index, length in spans:
        masked = tokens.copy()
        masked[index:index + length] = [MASK_TOKEN_ID] * length
        start = len(prompt_ids) + index
        began = time.monotonic()
        logits = editor(torch.tensor([prompt_ids + masked], device=device), is_causal=False)
        scores, ids = logits[0, start:start + length].float().topk(2, dim=-1)
        weakest = int((scores[:, 0] - scores[:, 1]).argmin().item())
        options = ids.tolist()
        del logits
        editor_seconds += time.monotonic() - began
        greedy = [choices[0] for choices in options]
        alternate = greedy.copy()
        alternate[weakest] = options[weakest][1]
        for rank, replacement in enumerate((greedy, alternate), 1):
            candidate = tokens.copy()
            candidate[index:index + length] = replacement
            text = tokenizer.decode(candidate)
            source = candidate_source(prompt, text)
            if source == row["source"]:
                continue
            if source not in edits:
                passed, valid, outcome, _ = evaluate_candidate(prompt, text, task["test_harness"])
                edits[source] = {
                    "source": source, "passed": passed, "ast_valid": valid, "outcome": outcome,
                    "delta": int(passed) - int(row["passed"]), "proposals": [],
                }
            edits[source]["proposals"].append({
                "index": index, "length": length, "rank": rank,
                "original": tokens[index:index + length], "replacement": replacement,
            })
    return {
        **row, "eligible_tokens": len(eligible), "editor_queries": len(spans),
        "editor_seconds": editor_seconds, "generation_seconds": 0.0,
        "edits": list(edits.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    suite = json.loads((ROOT / "evals/benchmarks/mbpp_suite.json").read_text())
    tasks = {task["id"]: task for task in suite}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
    drafter = load_qwen3_06b_model(AR_WEIGHTS, device=device)
    editor = load_qwen3_06b_model(DIFF_WEIGHTS, device=device)
    with args.output.open("x") as stream:
        for number, row in enumerate(rows, 1):
            result = audit(row, tasks[row["task_id"]], tokenizer, drafter, editor, device)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            print(number, row["task_id"], result["editor_queries"], len(result["edits"]), flush=True)


if __name__ == "__main__":
    main()
