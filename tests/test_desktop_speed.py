from types import SimpleNamespace

import pytest

from telos import desktop_speed as ds


class Generator:
    """Writes 60 characters after a pause, and each run takes a set time."""
    def __init__(self, totals):
        self.totals, self.seen = list(totals), []

    def generate_with_stats(self, prompt, **options):
        self.seen.append(options)
        total = self.totals.pop(0)
        return SimpleNamespace(text="x" * 60, stats=SimpleNamespace(total_seconds=total, ttft_seconds=0.5))


def local(generator):
    return SimpleNamespace(adapter=None, chat=False, generator=generator, renderer=None)


def test_speed_is_words_after_the_first_one_and_the_middle_run_is_kept():
    generator = Generator([9.0, 1.5, 2.5, 3.5])  # the warm-up is slow and not counted
    found = ds.measure({}, asker=local(generator))
    # 60 characters are ten words; the middle run wrote them in 2.5 - 0.5 = 2 seconds.
    assert found == {"words_per_second": 5.0, "first_seconds": 0.5, "seconds": 2.5}
    assert generator.seen[0]["max_new_tokens"] == 8 and all(seen["stop"] == () for seen in generator.seen)


def test_a_server_that_sends_the_whole_reply_has_no_first_word_time():
    class Server:
        def generate(self, prompt, max_new_tokens, temperature):
            return "y" * 120
    asker = SimpleNamespace(adapter=Server())
    clock = iter([0.0, 1.0, 10.0, 14.0, 20.0, 24.0, 30.0, 34.0])
    ds.time.perf_counter, real = (lambda: next(clock)), ds.time.perf_counter
    try:
        found = ds.measure({}, asker=asker)
    finally:
        ds.time.perf_counter = real
    assert found == {"words_per_second": 5.0, "first_seconds": None, "seconds": 4.0}


def test_a_model_that_writes_nothing_cannot_be_timed():
    class Silent:
        def generate(self, prompt, max_new_tokens, temperature):
            return " "
    with pytest.raises(ValueError, match="nothing"):
        ds.measure({}, asker=SimpleNamespace(adapter=Silent()))
