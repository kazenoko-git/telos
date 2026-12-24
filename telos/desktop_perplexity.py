"""How well a model predicts your own text: bits per byte, perplexity, and where it was surprised.

Perplexity counts per token, and every model cuts text into tokens its own way, so it is
only comparable between models that share a tokenizer. Bits per byte divides the same total
surprise by the text's length in bytes instead, so any two models compare fairly: lower is
better, and it reads as "how many yes-or-no guesses each character cost".

A text test is a file in the workspace's tests/ folder, beside the question tests:

    {"schema": "telos.text.v1", "title": "Our support emails", "source": "data/emails.txt", "text": "…"}
"""

import json
import math
import os
import re
import time

SCHEMA = "telos.text.v1"
MAX_TEXT = 2_000_000          # characters kept in a test
WINDOW = 1024                 # tokens scored together; a model with a shorter context uses its own
PASSAGE = 320                 # characters a passage runs to before it is cut at a sentence end
MAP_CHARACTERS = 3000         # how much of the text the surprise map colours
TEXT_SUFFIXES = (".txt", ".md", ".markdown", ".rst", ".html", ".tex", ".py", ".js", ".ts", ".rs", ".java", ".c", ".cpp", ".go", ".csv", ".json", ".jsonl")


# --- making a text test --------------------------------------------------------------------------

def text_of(path):
    """A file's words: plain text as it is, and a JSONL file's text fields one after another."""
    with open(path, encoding="utf-8-sig", errors="replace") as stream:
        raw = stream.read(MAX_TEXT * 2)
    if path.lower().endswith(".jsonl"):
        pieces = []
        for line in raw.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                pieces.extend(str(value) for key, value in row.items() if isinstance(value, str) and value.strip())
        raw = "\n\n".join(pieces)
    return raw[:MAX_TEXT]


def make(title, text=None, path=None):
    from telos.desktop_tools import _slug, fresh
    title = str(title or "").strip()
    if not title:
        raise ValueError("Give the text a name.")
    if text is None:
        if not path:
            raise ValueError("Choose a file, or paste the text.")
        text, source = text_of(path), os.path.relpath(os.path.abspath(path))
    else:
        text, source = str(text)[:MAX_TEXT], "Pasted in Télos"
    if len(text.strip()) < 20:
        raise ValueError("The text is too short to say anything; use at least a sentence or two.")
    os.makedirs("tests", exist_ok=True)
    target = fresh(f"tests/{_slug(title)}.json")
    with open(target, "x", encoding="utf-8") as stream:
        json.dump({"schema": SCHEMA, "title": title, "source": source, "created_at": time.time(), "text": text},
                  stream, ensure_ascii=False)
    return {"path": os.path.abspath(target), "title": title, "characters": len(text)}


def load(path):
    with open(path, encoding="utf-8") as stream:
        test = json.load(stream)
    if not isinstance(test, dict) or test.get("schema") != SCHEMA or not isinstance(test.get("text"), str):
        raise ValueError(f"{os.path.basename(path)} is not a Télos text.")
    return test


def preview(path):
    text = text_of(path)
    if not text.strip():
        raise ValueError("This file has no text.")
    return {"path": os.path.abspath(path), "characters": len(text), "words": len(text.split()), "start": text[:600]}


# --- passages ------------------------------------------------------------------------------------

def passages(text):
    """The text cut into passages of a sentence or a few, each with where it starts and ends."""
    found, start = [], 0
    for block in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):  # paragraphs, kept whole when short
        begin, end = block.start(), block.end()
        while end - begin > PASSAGE:
            window = text[begin:begin + PASSAGE]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "), window.rfind("\n"))
            cut = begin + (cut + 1 if cut > PASSAGE // 3 else (window.rfind(" ") if window.rfind(" ") > PASSAGE // 3 else PASSAGE))
            found.append((begin, cut))
            begin = cut
            while begin < end and text[begin].isspace():
                begin += 1
        if end > begin:
            found.append((begin, end))
    return found or [(0, len(text))]


# --- scoring -------------------------------------------------------------------------------------

def _token_logprobs(generator, ids):
    """The log-probability the model gave each of ids[1:], having read the ones before it."""
    import numpy as np
    if generator.backend == "mlx":
        import mlx.core as mx
        from telos.models.mlx_lm_causal import MLXLMCausalGeneration
        x = mx.array([ids], dtype=mx.int32)
        model = generator.model
        if isinstance(model, MLXLMCausalGeneration):
            logits = model.model(x)
        elif hasattr(model, "hidden_states") and hasattr(model, "logits_from_hidden"):
            logits = model.logits_from_hidden(model.hidden_states(x, is_causal=True))
        else:
            logits = model(x, is_causal=True)
        logits = logits[0, :-1, :generator.vocab_size].astype(mx.float32)
        picked = mx.take_along_axis(logits, mx.array(ids[1:], dtype=mx.int32)[:, None], axis=-1)[:, 0]
        result = picked - mx.logsumexp(logits, axis=-1)
        mx.eval(result)
        return np.array(result, dtype=np.float64)
    import torch
    from telos.models.hf_causal import HFCausalGeneration
    model = generator.model
    device = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.model(input_ids=x, return_dict=True).logits if isinstance(model, HFCausalGeneration) else model(x)
        logits = (output[0] if isinstance(output, tuple) else output)[0, :-1, :generator.vocab_size].float()
        result = torch.log_softmax(logits, dim=-1).gather(-1, torch.tensor(ids[1:], device=device)[:, None])[:, 0]
    return result.cpu().numpy().astype(np.float64)


def score(generator, text, max_tokens):
    """Total surprise over the text's first max_tokens tokens, and how it falls on each passage."""
    encoding = generator.tokenizer.encode(text, add_special_tokens=False)
    ids, offsets = list(encoding.ids), list(encoding.offsets)
    if len(ids) < 2:
        raise ValueError("The text is too short for this model to read.")
    ids, offsets = ids[:max_tokens], offsets[:max_tokens]
    width = max(2, min(WINDOW, generator.max_seq_len))
    bos = generator.bos_id
    surprise = [None] * len(ids)  # nats each token cost
    step = width - 1 if bos is not None else width
    for start in range(0, len(ids), step):
        piece = ids[start:start + step]
        if bos is not None:
            values = _token_logprobs(generator, [bos, *piece])
            for index, value in enumerate(values):
                surprise[start + index] = -float(value)
        elif len(piece) > 1:
            values = _token_logprobs(generator, piece)
            for index, value in enumerate(values, 1):
                surprise[start + index] = -float(value)
    scored = [(offset, cost) for offset, cost in zip(offsets, surprise) if cost is not None]
    if not scored:
        raise ValueError("The text is too short for this model to read.")
    read_to = offsets[-1][1]
    first = offsets[0][0] if bos is not None else offsets[1][0]
    nats = sum(cost for _, cost in scored)
    size = max(1, len(text[first:read_to].encode("utf-8")))
    # How each passage fared: the surprise of the tokens that start inside it, per byte.
    per_passage = []
    tokens = iter(scored)
    current = next(tokens, None)
    for begin, end in passages(text[:read_to]):
        total = 0.0
        while current and current[0][0] < end:
            if current[0][0] >= begin:
                total += current[1]
            current = next(tokens, None)
        span = len(text[max(begin, first):end].encode("utf-8"))
        if span:
            per_passage.append({"start": begin, "end": end, "bits_per_byte": round(total / math.log(2) / span, 4)})
    pieces = [[start, end, round(cost / math.log(2), 2)] for (start, end), cost in scored if start < MAP_CHARACTERS]
    # A model that knew nothing would give every token in its vocabulary the same chance.
    blind = len(scored) * math.log2(max(2, generator.vocab_size)) / size
    return {"bits_per_byte": round(nats / math.log(2) / size, 4), "perplexity": round(math.exp(nats / len(scored)), 3),
            "blind_bits_per_byte": round(blind, 4),
            "tokens": len(scored), "bytes": size, "characters_read": read_to, "passages": per_passage, "map": pieces}


SEEN_SPAN = 24      # tokens in a row that count as the text having been trained on
SEEN_SAMPLES = 8    # places in the text checked


def seen_in_training(checkpoint, ids):
    """How much of the text the model trained on, from its own tokens file: the share of sampled
    24-token runs of the text found there word for word, or None when that cannot be told.

    A low score on text the model learned from measures recall, not how it does on new text.
    """
    try:
        with open(os.path.join(checkpoint, "config.json"), encoding="utf-8") as stream:
            train = (json.load(stream).get("data") or {}).get("train_path")
        if not train or not str(train).endswith(".bin") or not os.path.isfile(train):
            return None
        import numpy as np
        dtype = "uint16"
        if os.path.isfile(train + ".json"):
            with open(train + ".json", encoding="utf-8") as stream:
                dtype = json.load(stream).get("dtype", dtype)
        if dtype not in ("uint16", "uint32") or len(ids) < SEEN_SPAN:
            return None
        width = np.dtype(dtype).itemsize
        corpus = np.memmap(train, dtype=dtype, mode="r").tobytes()
        last = len(ids) - SEEN_SPAN
        starts = sorted({round(last * index / max(1, SEEN_SAMPLES - 1)) for index in range(SEEN_SAMPLES)})
        found = 0
        for start in starts:
            needle = np.asarray(ids[start:start + SEEN_SPAN], dtype=dtype).tobytes()
            at = corpus.find(needle)
            # A match must start on a token boundary, not halfway through one.
            while at != -1 and at % width:
                at = corpus.find(needle, at + 1)
            found += at != -1
        return round(found / len(starts), 2)
    except (OSError, ValueError, OverflowError):
        return None


# Quick, careful and thorough read more of the text, as they ask more questions elsewhere.
TOKENS_FOR = {8: 2048, 25: 8192, 100: 32768}


def run(contender, path, max_tasks, generator=None):
    """One model on one text: its scores, and each passage as a row the comparison can show."""
    test = load(path)
    kind = contender.get("kind")
    if kind == "endpoint":
        raise ValueError("An address sends back text, not how likely each word was, so Télos cannot measure it. Download the model to measure it here.")
    if kind == "hub":
        raise ValueError("Download this model first (From Hugging Face, then Download), so Télos can read its predictions.")
    if generator is None:
        from telos.inference.generation import TextGenerator
        generator = TextGenerator.from_checkpoint(str(contender["path"]))
    budget = TOKENS_FOR.get(max_tasks, max(256, int(max_tasks or 8) * 256))
    started = time.perf_counter()
    found = score(generator, test["text"], budget)
    found["seconds"] = round(time.perf_counter() - started, 2)
    if contender.get("path"):
        ids = list(generator.tokenizer.encode(test["text"], add_special_tokens=False).ids)
        seen = seen_in_training(str(contender["path"]), ids)
        if seen is not None:
            found["seen_in_training"] = seen
    return found


def main():
    import sys
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        request = json.loads(sys.stdin.read() or "{}")
        if action == "read":
            print(json.dumps(preview(str(request.get("path") or ""))))
        elif action == "make":
            print(json.dumps(make(request.get("title"), text=request.get("text"), path=request.get("path"))))
        else:
            raise ValueError("Unknown action")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
