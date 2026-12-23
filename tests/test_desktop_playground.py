from telos import desktop_playground as pg
from telos.inference.chat import ChatTemplateRenderer


class FakeStream:
    def __init__(self, pieces):
        self.pieces, self.stats = pieces, None

    def __iter__(self):
        yield from self.pieces


class FakeGenerator:
    add_bos = False

    def __init__(self, name):
        self.name, self.prompts = name, []

    def stream_with_stats(self, prompt, **options):
        self.prompts.append(prompt)
        return FakeStream([f"{self.name}-1", f"{self.name}-2"])


def worker():
    events, made = [], {}

    def load(path, device):
        made[path] = FakeGenerator(path[-1])
        return made[path], ChatTemplateRenderer(), path.endswith("c")

    return pg.Worker(pg.Models(load), events.append), events, made


def test_two_models_answer_together_and_load_once():
    w, events, made = worker()
    messages = [{"role": "user", "content": "Hi"}]
    w.handle({"action": "send", "id": "a", "model": "/m/a", "messages": messages})
    w.handle({"action": "send", "id": "c", "model": "/m/c", "messages": messages})
    while w.streams:
        w.step()
    texts = [(e["id"], e["text"]) for e in events if e["event"] == "text"]
    assert texts == [("a", "a-1"), ("c", "c-1"), ("a", "a-2"), ("c", "c-2")]
    assert [e["event"] for e in events if e["id"] == "a"] == ["loading", "ready", "text", "text", "done"]
    # A model that cannot chat continues the latest text; one that can sees the conversation.
    assert made["/m/a"].prompts == ["Hi"] and made["/m/c"].prompts == ["User: Hi\n\nAssistant:"]
    w.handle({"action": "send", "id": "a2", "model": "/m/a", "messages": messages})
    assert [e["event"] for e in events if e["id"] == "a2"] == ["ready"]


def test_stop_and_failures_become_events():
    w, events, _ = worker()
    w.handle({"action": "send", "id": "a", "model": "/m/a", "messages": [{"role": "user", "content": "Hi"}]})
    w.handle({"action": "stop", "id": "a"})
    assert events[-1]["event"] == "done" and events[-1]["finish"] == "stopped" and not w.streams
    w.handle({"action": "send", "id": "b", "model": ""})
    assert events[-1] == {"id": "b", "event": "error", "message": "Choose a model first."}


def test_only_a_few_models_stay_loaded():
    w, _, _ = worker()
    for name in "abcd":
        w.models.get(f"/m/{name}")
    assert not w.models.loaded("/m/a") and w.models.loaded("/m/d")
