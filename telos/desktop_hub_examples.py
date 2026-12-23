"""Fine-tuning examples from a Hugging Face dataset: match its columns to what a method reads,
show the match as readable examples, and save the rows as a JSONL file in the workspace so
the run can be repeated without the Hub.

Datasets come in a few shapes, all handled here:
  columns         a prompt column and an answer column (Alpaca, GSM8K)
  chat            a list of {role, content} or {from, value} turns (No Robots, ShareGPT)
  chat pairs      chosen and rejected conversations that share their opening (UltraFeedback)
  transcripts     chosen and rejected text that share their opening ("Human: … Assistant:", HH-RLHF)
"""

import json
import os
import re
import urllib.parse

from telos.desktop_finetune import METHOD_FIELDS
from telos.desktop_hub import API, ROWS, HubError, _get

# Column names that usually hold each part, best first.
NAMES = {
    "prompt": ("prompt", "instruction", "question", "query", "problem", "input", "context", "text"),
    "response": ("response", "output", "answer", "completion", "solution", "target", "chosen"),
    "answer": ("answer", "final_answer", "solution", "label", "target", "output"),
    "chosen": ("chosen", "preferred", "better", "response_j"),
    "rejected": ("rejected", "dispreferred", "worse", "response_k"),
}
CHAT_NAMES = ("messages", "conversations", "conversation", "chat", "dialog")
# Shown before anything is searched, one per method; each was checked to preview on the Hub.
SUGGESTED = {
    "sft": [("yahma/alpaca-cleaned", "Instructions with answers, 52 thousand of them."),
            ("HuggingFaceH4/no_robots", "Conversations written by people, not models.")],
    "distill": [("yahma/alpaca-cleaned", "Instructions with answers, 52 thousand of them.")],
    "dpo": [("trl-lib/ultrafeedback_binarized", "Two answers to each prompt, the better one marked.")],
    "grpo": [("openai/gsm8k", "Grade-school maths problems with a number for an answer.")],
}
LIMIT = 5000
PAGE = 100
USER_ROLES = {"user", "human"}
ASSISTANT_ROLES = {"assistant", "gpt", "bot", "model"}


def _turns(value):
    """A chat column's value as [(role, text)], or None when it is not a chat."""
    if not isinstance(value, list) or not value or not all(isinstance(turn, dict) for turn in value):
        return None
    turns = []
    for turn in value:
        role = str(turn.get("role", turn.get("from", ""))).lower()
        text = turn.get("content", turn.get("value"))
        if not role or not isinstance(text, str):
            return None
        turns.append(("user" if role in USER_ROLES else "assistant" if role in ASSISTANT_ROLES else role, text))
    return turns


def _conversation(turns):
    """Earlier turns written out, the last user turn bare when it is the only one."""
    if len(turns) == 1:
        return turns[0][1]
    names = {"user": "User", "assistant": "Assistant", "system": "System"}
    return "\n".join(f"{names.get(role, role.title())}: {text}" for role, text in turns) + "\nAssistant:"


def _split_chat(turns):
    """(prompt, reply): everything before the last assistant turn, and that turn."""
    last = max((i for i, (role, _) in enumerate(turns) if role == "assistant"), default=None)
    if not last:
        return None
    before = [turn for turn in turns[:last] if turn[0] != "system"] or turns[:last]
    return _conversation(before), turns[last][1]


def _split_pair(chosen, rejected):
    """A prompt from the opening that a better and a worse answer share."""
    if isinstance(chosen, list) and isinstance(rejected, list):
        a, b = _split_chat(_turns(chosen) or []), _split_chat(_turns(rejected) or [])
        if a and b:
            return a[0], a[1], b[1]
        return None
    if not isinstance(chosen, str) or not isinstance(rejected, str):
        return None
    shared = os.path.commonprefix([chosen, rejected])
    cut = shared.rfind("Assistant:")
    cut = cut + len("Assistant:") if cut >= 0 else len(shared)
    if not cut:
        return None
    return chosen[:cut].strip(), chosen[cut:].strip(), rejected[cut:].strip()


def _final_answer(text):
    """GSM8K writes its working, then '#### 72': the number is what is checked."""
    return text.rsplit("####", 1)[1].strip() if isinstance(text, str) and "####" in text else text


def columns(rows):
    """Text columns and chat columns, from the values the rows actually hold."""
    names = list(dict.fromkeys(name for row in rows for name in row))
    text = [name for name in names if any(isinstance(row.get(name), str) and row[name].strip() for row in rows)]
    chat = [name for name in names if any(_turns(row.get(name)) for row in rows)]
    return text, chat


def _pick(choices, wanted, taken=()):
    lower = {name.lower(): name for name in choices if name not in taken}
    return next((lower[name] for name in NAMES[wanted] if name in lower), None)


def propose(rows, method):
    """How each field the method reads is found in these rows."""
    text, chat = columns(rows)
    pairs = [name for name in ("chosen", "rejected") if name in chat]
    if method == "dpo":
        chosen, rejected = _pick(text + chat, "chosen"), _pick(text + chat, "rejected", (_pick(text + chat, "chosen"),))
        prompt = _pick(text, "prompt", (chosen, rejected))
        return {"prompt": prompt or "shared opening", "chosen": chosen, "rejected": rejected}
    if chat and not pairs:
        found = {"prompt": "conversation", "response": "conversation", "chat": chat[0]}
        return found if method != "grpo" else {**found, "answer": "conversation"}
    prompt = _pick(text, "prompt")
    mapping = {"prompt": prompt}
    if prompt and prompt.lower() == "instruction" and "input" in text:
        mapping["prompt"] = "instruction + input"
    reply = "answer" if method == "grpo" else "response"
    mapping[reply] = _pick(text, reply, (prompt, "input") if prompt else ())
    return mapping


def build(row, method, mapping):
    """One example as the method reads it, or None when this row cannot make one."""
    if method == "dpo":
        prompt_column = mapping.get("prompt")
        chosen, rejected = row.get(mapping.get("chosen")), row.get(mapping.get("rejected"))
        if prompt_column in (None, "shared opening") or isinstance(chosen, list):
            split = _split_pair(chosen, rejected)
            if not split:
                return None
            prompt, chosen, rejected = split
        else:
            prompt = row.get(prompt_column)
        example = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    elif mapping.get("chat"):
        split = _split_chat(_turns(row.get(mapping["chat"])) or [])
        if not split:
            return None
        key = "answer" if method == "grpo" else "response"
        example = {"prompt": split[0], key: split[1]}
    else:
        prompt_column = mapping.get("prompt")
        if prompt_column == "instruction + input":
            extra = str(row.get("input") or "").strip()
            prompt = str(row.get("instruction") or "") + (f"\n\n{extra}" if extra else "")
        else:
            prompt = row.get(prompt_column)
        key = "answer" if method == "grpo" else "response"
        reply = row.get(mapping.get(key))
        example = {"prompt": prompt, key: _final_answer(reply) if key == "answer" else reply}
    if not all(isinstance(value, str) and value.strip() for value in example.values()):
        return None
    return {key: value.strip() if key != "prompt" else value for key, value in example.items()}


def _quoted(dataset):
    dataset = str(dataset).strip().strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset) or ".." in dataset:
        raise ValueError("Use a dataset name like org/name.")
    return dataset


def _location(dataset, config=None, split=None):
    splits = _get(f"{ROWS}/splits?dataset={urllib.parse.quote(dataset, safe='/')}").get("splits") or []
    if not splits:
        raise ValueError("Hugging Face has no preview of this dataset, so Télos cannot read it.")
    configs = list(dict.fromkeys(item["config"] for item in splits))
    config = config if config in configs else ("default" if "default" in configs else "main" if "main" in configs else configs[0])
    names = [item["split"] for item in splits if item["config"] == config]
    split = split if split in names else ("train" if "train" in names else names[0])
    return config, split, configs, names


def _page(dataset, config, split, offset, length=PAGE):
    query = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    page = _get(f"{ROWS}/rows?{query}")
    return [item["row"] for item in page.get("rows", [])], page.get("num_rows_total")


def match(dataset, method, mapping=None, config=None, split=None):
    """The proposed (or given) match, a few examples built with it, and what is missing."""
    if method not in METHOD_FIELDS:
        raise ValueError("Choose how the model learns first.")
    dataset = _quoted(dataset)
    try:
        info = _get(f"{API}/datasets/{urllib.parse.quote(dataset, safe='/')}")
        config, split, configs, splits = _location(dataset, config, split)
        rows, total = _page(dataset, config, split, 0, 20)
    except HubError as error:
        if error.status in (401, 403):
            return {"dataset": dataset, "needs_access": True, "url": f"https://huggingface.co/datasets/{dataset}"}
        if error.status == 404:
            raise ValueError(f"There is no public dataset called {dataset}.") from None
        raise ValueError(str(error) or "Télos could not read this dataset from Hugging Face.") from None
    text, chat = columns(rows)
    proposed = propose(rows, method)
    mapping = {**proposed, **{key: value for key, value in (mapping or {}).items() if value}}
    built = [example for example in (build(row, method, mapping) for row in rows) if example]
    needed = METHOD_FIELDS[method]
    missing = [field for field in needed if not mapping.get(field)]
    return {"dataset": dataset, "config": config, "split": split, "configs": configs, "splits": splits,
            "rows": total, "columns": text, "chat_columns": chat, "mapping": mapping, "missing": missing,
            "examples": built[:3], "usable": len(built), "checked": len(rows),
            "license": (info.get("cardData") or {}).get("license"), "url": f"https://huggingface.co/datasets/{dataset}"}


def save(dataset, method, mapping, config, split, limit=1000, name=None, progress=None):
    """Read up to limit rows, build each example, and write the ones that work to data/."""
    from telos.desktop_tools import _slug, fresh
    dataset = _quoted(dataset)
    limit = max(1, min(int(limit or 1000), LIMIT))
    written, skipped, offset, total = 0, 0, 0, None
    os.makedirs("data", exist_ok=True)
    path = fresh(f"data/{_slug(name or dataset.split('/')[1])}-{method}.jsonl")
    try:
        with open(path, "x", encoding="utf-8") as stream:
            while written < limit and (total is None or offset < total):
                rows, total = _page(dataset, config, split, offset)
                if not rows:
                    break
                offset += len(rows)
                for row in rows:
                    example = build(row, method, mapping)
                    if example is None:
                        skipped += 1
                        continue
                    stream.write(json.dumps(example, ensure_ascii=False) + "\n")
                    written += 1
                    if written >= limit:
                        break
                if progress:
                    progress(written, limit)
    except HubError as error:
        os.remove(path)
        raise ValueError(str(error) or "Hugging Face stopped answering. Try again.") from None
    if not written:
        os.remove(path)
        raise ValueError("None of the rows made an example with this match. Choose other columns.")
    return {"path": os.path.abspath(path), "count": written, "skipped": skipped,
            "source": f"{dataset} · {config} · {split}"}


def suggested(method):
    return {"suggested": [{"id": repo, "blurb": blurb} for repo, blurb in SUGGESTED.get(method, SUGGESTED["sft"])]}
