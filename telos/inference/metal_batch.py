"""Run a continuous Metal decode batch on the server's inference worker."""

import asyncio
import time


class MetalBatch:
    def __init__(self, model, stop_ids, capacity, run_inference, sampler):
        self.model = model
        self.stop_ids = stop_ids
        self.capacity = capacity
        self.run_inference = run_inference
        self.sampler = sampler
        self.engine = None
        self.pending = {}
        self.active = {}
        self.wakeup = asyncio.Event()
        self.driver = None

    @classmethod
    def create(cls, generator, capacity, run_inference):
        from telos.models.mlx_lm_causal import MLXLMCausalGeneration

        if not isinstance(generator.model, MLXLMCausalGeneration):
            return None
        from mlx_lm.models.cache import make_prompt_cache

        model = generator.model.model
        caches = make_prompt_cache(model)
        if not caches or not all(callable(getattr(cache, "merge", None)) for cache in caches):
            return None
        sampler = None
        if generator.vocab_size != generator.model.vocab_size:
            import mlx.core as mx

            def sampler(logits):
                return mx.argmax(logits[..., :generator.vocab_size], axis=-1)

        return cls(model, generator.stop_ids, capacity, run_inference, sampler)

    def _insert(self, inputs):
        from mlx_lm.generate import BatchGenerator

        if self.engine is None:
            self.engine = BatchGenerator(
                self.model, stop_tokens=[[token] for token in sorted(self.stop_ids)],
                completion_batch_size=self.capacity, prefill_batch_size=min(4, self.capacity),
                sampler=self.sampler,
            )
        prompts, limits = zip(*inputs, strict=True)
        return self.engine.insert(list(prompts), max_tokens=list(limits))

    def _close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    async def _drive(self):
        cancelled = []
        try:
            while self.pending or self.active or cancelled:
                if cancelled:
                    await self.run_inference(self.engine.remove, cancelled)
                    cancelled = []
                if self.pending:
                    arrivals = tuple(self.pending.items())
                    self.pending.clear()
                    try:
                        uids = await self.run_inference(self._insert, [stream.metal_input for _, stream in arrivals])
                    except Exception:
                        self.pending.update(arrivals)
                        raise
                    self.active.update(zip(uids, (queue for queue, _ in arrivals), strict=True))
                cancelled = [uid for uid, queue in self.active.items() if queue.closed]
                for uid in cancelled:
                    self.active.pop(uid)
                if cancelled or not self.active:
                    continue
                if any(queue.qsize() >= 32 for queue in self.active.values()):
                    self.wakeup.clear()
                    await self.wakeup.wait()
                    continue
                responses = await self.run_inference(self.engine.next_generated)
                ready = time.perf_counter()
                if not responses:
                    raise RuntimeError("Metal batch stopped with unfinished requests")
                for response in responses:
                    queue = self.active[response.uid]
                    queue.put_nowait((response.token, ready, response.finish_reason is not None))
                    if response.finish_reason is not None:
                        self.active.pop(response.uid)
        except Exception as error:
            for queue in [*self.pending, *self.active.values()]:
                queue.put_nowait(error)
            self.pending.clear()
            self.active.clear()
            await self.run_inference(self._close)

    async def stream(self, generation):
        queue = asyncio.Queue()
        queue.closed = False
        self.pending[queue] = generation
        self.wakeup.set()
        if self.driver is None or self.driver.done():
            self.driver = asyncio.create_task(self._drive())
        try:
            while True:
                event = await queue.get()
                self.wakeup.set()
                if isinstance(event, Exception):
                    raise event
                token, ready, finished = event
                chunk, stopped, matched_text = generation.decode_batch_token(token, ready)
                if chunk:
                    yield chunk
                if stopped or finished:
                    tail = generation.finish_batch(flush=not matched_text)
                    if tail:
                        yield tail
                    return
        finally:
            queue.closed = True
            self.pending.pop(queue, None)
            self.wakeup.set()

    async def close(self):
        if self.driver is not None:
            await self.driver
        await self.run_inference(self._close)
