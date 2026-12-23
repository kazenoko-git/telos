"""The desktop Playground's model worker: it keeps models loaded and streams their replies.

It reads one JSON request per line on stdin and writes one JSON event per line on stdout:

    {"action": "send", "id": "r1", "model": "checkpoints/ar", "messages": [...], "mode": "chat"}
        -> {"id": "r1", "event": "loading"} (first use only), {"id": "r1", "event": "ready", "chat": true}
        -> {"id": "r1", "event": "text", "text": "..."} ...
        -> {"id": "r1", "event": "done", "tokens": 42, "seconds": 1.3, "per_second": 31.0, "finish": "stop"}
    {"action": "stop", "id": "r1"}        -> {"id": "r1", "event": "done", "finish": "stopped", ...}
    {"action": "describe", "id": "d1", "model": ...} -> {"id": "d1", "event": "ready", "chat": ...}

Every open reply moves forward one piece at a time in turn, so models side by side answer together.
"""

import json
import os
import queue
import sys
import threading
import time
from collections import OrderedDict

KEEP_LOADED = 3
LIMITS = {"max_new_tokens": (1, 4096), "temperature": (0.0, 2.0)}


def _emit(event):
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _number(request, key, default, kind):
    low, high = LIMITS[key]
    try:
        return min(max(kind(request.get(key, default)), low), high)
    except (TypeError, ValueError):
        return default


class Models:
    """Loaded models, the least recently used one let go when a fourth is needed."""

    def __init__(self, load=None):
        self._loaded = OrderedDict()
        self._load = load or self._from_disk

    @staticmethod
    def _from_disk(path, device):
        from telos.inference.chat import ChatTemplateRenderer
        from telos.inference.generation import TextGenerator
        generator = TextGenerator.from_checkpoint(path, device=device)
        renderer = ChatTemplateRenderer.from_checkpoint_dir(generator.checkpoint_dir)
        # Only a chat template says how turns are written. A model fine-tuned on prompt and
        # response pairs without one learned the bare prompt, so it gets the bare prompt.
        return generator, renderer, bool(renderer.template)

    def loaded(self, path):
        return os.path.abspath(path) in self._loaded

    def get(self, path, device="auto"):
        key = os.path.abspath(path)
        if key not in self._loaded:
            while len(self._loaded) >= KEEP_LOADED:
                self._loaded.popitem(last=False)
            self._loaded[key] = self._load(key, device)
        self._loaded.move_to_end(key)
        return self._loaded[key]


def prompt_for(renderer, chat, messages, mode):
    """Chat renders the whole conversation; continue gives the model the latest text to carry on."""
    if mode == "chat" or (mode == "auto" and chat):
        return renderer.render(messages, add_generation_prompt=True), () if renderer.template else ("\nUser:",)
    latest = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    return str((latest or {}).get("content", "")), ()


class Worker:
    def __init__(self, models=None, emit=_emit):
        self.models = models or Models()
        self.emit = emit
        self.streams = OrderedDict()

    def handle(self, request):
        action, rid = request.get("action"), request.get("id")
        if action == "stop":
            stream = self.streams.pop(rid, None)
            if stream:
                self._finish(rid, stream, "stopped")
            return
        if action not in {"send", "describe"}:
            self.emit({"id": rid, "event": "error", "message": "Unknown Playground action"})
            return
        model = str(request.get("model") or "")
        try:
            if not model:
                raise ValueError("Choose a model first.")
            if not self.models.loaded(model):
                self.emit({"id": rid, "event": "loading"})
            generator, renderer, chat = self.models.get(model, request.get("device") or "auto")
            self.emit({"id": rid, "event": "ready", "chat": chat})
            if action == "describe":
                return
            prompt, stops = prompt_for(renderer, chat, request.get("messages") or [], request.get("mode") or "auto")
            options = {"max_new_tokens": _number(request, "max_new_tokens", 256, int),
                       "temperature": _number(request, "temperature", 0.7, float), "stop": stops}
            if options["temperature"] > 0:
                options.update(top_p=0.95, seed=int(time.time() * 1000) % (1 << 32))
            stream = generator.stream_with_stats(prompt, **options)
            self.streams[rid] = {"stream": stream, "pieces": iter(stream), "start": time.perf_counter(), "count": 0}
        except Exception as error:  # every failure reaches the person as a sentence, never a crash
            self.emit({"id": rid, "event": "error", "message": str(error) or type(error).__name__})

    def step(self):
        """Move every open reply forward by one piece."""
        for rid in list(self.streams):
            stream = self.streams.get(rid)
            if stream is None:
                continue
            try:
                text = next(stream["pieces"])
            except StopIteration:
                self.streams.pop(rid, None)
                self._finish(rid, stream)
                continue
            except Exception as error:
                self.streams.pop(rid, None)
                self.emit({"id": rid, "event": "error", "message": str(error) or type(error).__name__})
                continue
            stream["count"] += 1
            if text:
                self.emit({"id": rid, "event": "text", "text": text})

    def _finish(self, rid, stream, finish=None):
        stats = getattr(stream["stream"], "stats", None)
        seconds = round(time.perf_counter() - stream["start"], 2)
        tokens = stats.completion_tokens if stats else stream["count"]
        speed = stats.tokens_per_second if stats else None
        self.emit({"id": rid, "event": "done", "tokens": tokens, "seconds": seconds,
                   "per_second": round(speed, 1) if speed else None,
                   "finish": finish or (stats.finish_reason if stats else "stop")})


def main():
    requests = queue.Queue()

    def read():
        for line in sys.stdin:
            if line.strip():
                try:
                    requests.put(json.loads(line))
                except ValueError:
                    _emit({"event": "error", "message": "The Playground sent a line that is not JSON."})
        requests.put(None)

    threading.Thread(target=read, daemon=True).start()
    worker = Worker()
    _emit({"event": "started"})
    while True:
        try:
            request = requests.get(block=not worker.streams)
        except queue.Empty:
            request = False
        if request is None:
            return
        if request:
            worker.handle(request)
            continue
        worker.step()


if __name__ == "__main__":
    main()
