"""How fast a model answers, measured the same way for every model so the numbers compare.

Each model gets one fixed request: a warm-up first, then three measured runs, and the middle
one is kept. Two numbers come back:

  first_seconds     how long until the first word appears (None where a server sends the whole
                    reply at once and the moment cannot be seen)
  words_per_second  how fast it writes once it has started

Speed is counted in words, not tokens: every model cuts text into tokens its own way, so tokens a
second only compare between models that share a tokenizer. A "word" is six characters, the
usual typing measure (five letters and a space), so a model that writes without spaces is not
counted as writing nothing.
"""

import statistics
import time

PROMPT = "Tell me a short story about a lighthouse keeper who finds a message in a bottle."
TOKENS = 64
RUNS = 3
CHARACTERS_PER_WORD = 6


def _words(text):
    return len(str(text)) / CHARACTERS_PER_WORD


def _once(asker, tokens):
    """One request: (characters written, seconds in all, seconds to the first token or None)."""
    if asker.adapter is not None:
        start = time.perf_counter()
        text = asker.adapter.generate(prompt=PROMPT, max_new_tokens=tokens, temperature=0.0)
        return text, time.perf_counter() - start, None
    prompt = (asker.renderer.render([{"role": "user", "content": PROMPT}], add_generation_prompt=True)
              if asker.chat else PROMPT + "\n")
    result = asker.generator.generate_with_stats(prompt, max_new_tokens=tokens, temperature=0.0, stop=())
    return result.text, result.stats.total_seconds, result.stats.ttft_seconds


def measure(contender, asker=None):
    if asker is None:
        from telos.desktop_owntest import Asker
        asker = Asker(contender)
    _once(asker, 8)  # the first request pays for loading and compiling; it is not counted
    runs = []
    for _ in range(RUNS):
        text, total, first = _once(asker, TOKENS)
        writing = total - first if first is not None else total
        if not str(text).strip() or writing <= 0:
            continue
        runs.append((_words(text) / writing, first, total))
    if not runs:
        raise ValueError("The model wrote nothing to time.")
    speed, first, total = sorted(runs)[len(runs) // 2]
    firsts = [run[1] for run in runs if run[1] is not None]
    return {"words_per_second": round(speed, 1),
            "first_seconds": round(statistics.median(firsts), 3) if firsts else None,
            "seconds": round(total, 3)}
