"""Cached autoregressive generation for native PyTorch and MLX checkpoints."""

from contextlib import nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
import time

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from telos.data.tokenizer import checkpoint_tokenizer_path, load_tokenizer
from telos.models.checkpoint import (
    EXTERNAL_MLX_ARCHITECTURES,
    EXTERNAL_MLX_MOE_ARCHITECTURES,
    load_checkpoint,
    resolve_checkpoint,
)
from telos.models.hf_causal import HFCausalGeneration, is_hf_checkpoint, load_external_adapter, load_hf_causal
from telos.models.mlx_lm_causal import MLXLMCausalGeneration, UnsupportedMetalArchitecture, metal_bridge_available
from telos.models.ssd_profile import SSDGenerationProfile
from .prefix_cache import PrefixKVCache


@dataclass(frozen=True)
class GenerationStats:
    """Token counts, finish reason and wall-clock timing for one generation."""

    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    ttft_seconds: float | None
    total_seconds: float
    cached_tokens: int = 0

    @property
    def tokens_per_second(self) -> float | None:
        if self.completion_tokens <= 1 or self.ttft_seconds is None:
            return None
        decode_seconds = self.total_seconds - self.ttft_seconds
        if decode_seconds <= 0:
            return None
        return (self.completion_tokens - 1) / decode_seconds


@dataclass(frozen=True)
class GenerationResult:
    """Generated continuation paired with its usage and timing statistics."""

    text: str
    stats: GenerationStats


class GenerationStream:
    """Iterable text stream that captures usage and timing stats on completion."""

    def __init__(self, iterator, finalize, *, batch_input=None, batch_tokens=None,
                 metal_input=None, decode_batch_token=None, flush_batch=None):
        self._iterator = iterator
        self._finalize = finalize
        self.batch_input = batch_input
        self._batch_tokens = batch_tokens
        self.metal_input = metal_input
        self.decode_batch_token = decode_batch_token
        self.flush_batch = flush_batch
        self.stats: GenerationStats | None = None

    def set_batch_tokens(self, tokens):
        self._batch_tokens.extend(tokens)

    def __iter__(self):
        try:
            yield from self._iterator
        finally:
            if self.stats is None:
                self.stats = self._finalize()

    def finish_batch(self, *, flush=True):
        tail = self.flush_batch() if flush else ""
        self.stats = self._finalize()
        return tail


def _stop_boundary(text, stops):
    """Return the visible boundary, holding back any partial stop string."""
    matches = [index for stop in stops if (index := text.find(stop)) >= 0]
    if matches:
        return min(matches), True

    for size in range(min(len(text), max(map(len, stops), default=0) - 1), 0, -1):
        if any(stop.startswith(text[-size:]) for stop in stops):
            return len(text) - size, False
    return len(text), False


def _torch_sample(logits, temperature, top_k, top_p, rng):
    import torch

    if temperature == 0:
        return int(logits.argmax().item())

    logits = logits.float()
    indices = None
    if top_k:
        logits, indices = torch.topk(logits, top_k)
    elif top_p < 1:
        logits, indices = logits.sort(descending=True)
    logits = (logits - logits.max()) / max(temperature, torch.finfo(torch.float32).tiny)
    probabilities = logits.softmax(dim=-1)
    if top_p < 1:
        preceding = probabilities.cumsum(dim=-1) - probabilities
        probabilities = probabilities.masked_fill(preceding >= top_p, 0)
    index = torch.multinomial(probabilities, 1, generator=rng)
    return int((indices[index] if indices is not None else index).item())


def _mlx_sample_device(logits, temperature, top_k, top_p, key):
    """Select the next token ID on device without forcing a host sync."""
    import mlx.core as mx

    if temperature == 0:
        return mx.argmax(logits)

    logits = logits.astype(mx.float32)
    indices = None
    if top_k:
        indices = mx.argpartition(-logits, top_k - 1)[:top_k]
        logits = logits[indices]
    if top_p < 1:
        order = mx.argsort(-logits)
        logits = logits[order]
        indices = order if indices is None else indices[order]
    logits = (logits - mx.max(logits)) / max(temperature, 1.17549435e-38)
    if top_p < 1:
        probabilities = mx.softmax(logits)
        preceding = mx.cumsum(probabilities) - probabilities
        logits = mx.where(preceding >= top_p, -mx.inf, logits)
    index = mx.random.categorical(logits, key=key)
    return indices[index] if indices is not None else index


def _mlx_sample(logits, temperature, top_k, top_p, key):
    return int(_mlx_sample_device(logits, temperature, top_k, top_p, key).item())


def _reserve_torch_cache(cache, capacity, length):
    reserved = []
    for keys, values in cache:
        key_storage = keys.new_empty((*keys.shape[:2], capacity, keys.shape[3]))
        value_storage = values.new_empty((*values.shape[:2], capacity, values.shape[3]))
        key_storage[:, :, :length].copy_(keys)
        value_storage[:, :, :length].copy_(values)
        reserved.append((key_storage, value_storage))
    return reserved


class TextGenerator:
    """Load once and generate independent continuations with per-request state."""

    def __init__(self, model, tokenizer, *, backend, max_seq_len, add_bos=False,
                 bos_id=None, stop_ids=None, allow_padded_vocab=False, checkpoint_dir=None,
                 prefix_cache_entries=0, external_base=False):
        if backend not in {"mlx", "pytorch"}:
            raise ValueError(f"Unsupported inference backend: {backend}")
        if not isinstance(max_seq_len, int) or max_seq_len < 2:
            raise ValueError("Checkpoint context length must be at least two tokens.")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.backend = backend
        self.max_seq_len = max_seq_len
        self.add_bos = add_bos
        self.external_base = external_base
        self._batchable = isinstance(model, HFCausalGeneration)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.prefix_cache = PrefixKVCache(prefix_cache_entries if getattr(model, "supports_prefix_cache", True) else 0)
        checkpoint_vocab = model.vocab_size if backend == "mlx" else model.config.vocab_size
        self.vocab_size = tokenizer.get_vocab_size()
        if self.vocab_size != checkpoint_vocab:
            if (not allow_padded_vocab or not 0 < self.vocab_size < checkpoint_vocab
                    or max(tokenizer.get_vocab().values()) != self.vocab_size - 1):
                raise ValueError(f"Tokenizer vocabulary does not match the checkpoint ({checkpoint_vocab} tokens).")
        if not getattr(model, "is_causal", getattr(getattr(model, "config", None), "is_causal", False)):
            raise ValueError("Generation requires a native causal checkpoint.")
        self.bos_id = tokenizer.token_to_id("[BOS]") if bos_id is None else bos_id
        self.stop_ids = (set(stop_ids) if stop_ids is not None else {
            token_id for name in ("[EOS]", "[PAD]") if (token_id := tokenizer.token_to_id(name)) is not None
        })

    @classmethod
    def from_checkpoint(cls, checkpoint, *, tokenizer=None, config=None, device="auto",
                        context_length=None, prefix_cache_entries=0, memory_budget_mib=None,
                        window_size=None, window_adapter=None, model_factory=None):
        """Load native weights, tokenizer and context limit from a file or directory."""
        if memory_budget_mib is not None and (type(memory_budget_mib) is not int or memory_budget_mib < 1):
            raise ValueError("Memory budget must be a positive number of MiB.")
        if window_size is not None and (type(window_size) is not int or window_size < 1):
            raise ValueError("Window size must be a positive integer.")
        if type(prefix_cache_entries) is not int or prefix_cache_entries < 0:
            raise ValueError("Prefix cache entries must be a non-negative integer.")
        checkpoint = resolve_checkpoint(checkpoint)
        metadata = config
        if metadata is None and checkpoint.with_name("config.json").is_file():
            from json import loads

            metadata = loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
        posttrain = metadata.get("posttrain") if isinstance(metadata, dict) else None
        torch_adapter = (
            isinstance(posttrain, dict) and posttrain.get("backend") in {"cpu", "cuda"}
            and checkpoint.name.endswith(".adapter.safetensors")
        )
        external = isinstance(metadata, dict) and is_hf_checkpoint(checkpoint, metadata)
        metal_model = None
        if (
            external and not posttrain and model_factory is None
            and metadata["model_type"] not in EXTERNAL_MLX_ARCHITECTURES
            and checkpoint.name in {"model.safetensors", "model.safetensors.index.json"}
            and checkpoint.stat().st_size
            and (device == "mlx" or (device == "auto" and metal_bridge_available()))
        ):
            if memory_budget_mib is not None:
                raise ValueError("External MLX-LM generation cannot enforce the native MLX memory budget")
            try:
                metal_model = MLXLMCausalGeneration.from_checkpoint(checkpoint, metadata)
            except UnsupportedMetalArchitecture:
                if device == "mlx":
                    raise
        external_torch = (
            external and metal_model is None
            and (device in {"cpu", "cuda"} or device.startswith("cuda:") or
                 (device == "auto" and (
                     torch_adapter or model_factory is not None
                     or (metadata.get("architectures") and metadata["model_type"] not in EXTERNAL_MLX_ARCHITECTURES)
                 )))
        )
        if model_factory is not None and not external_torch:
            raise ValueError("A model factory requires external Torch generation")
        if metal_model is not None:
            model, backend = metal_model, "mlx"
        elif external_torch:
            import torch

            if memory_budget_mib is not None:
                raise ValueError("The MLX memory budget is unavailable for Transformers generation")
            target = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            dtype = "auto" if target.startswith("cuda") else None
            if torch_adapter:
                loaded = load_external_adapter(checkpoint, metadata, target, dtype=dtype, factory=model_factory)
            else:
                loaded = load_hf_causal(checkpoint.parent, metadata, target, dtype=dtype, factory=model_factory)
            model = HFCausalGeneration(loaded)
            backend = "pytorch"
        else:
            model, backend, _, metadata = load_checkpoint(
                checkpoint, config, strict_metadata=True, device=device, context_length=context_length,
                memory_budget_mib=memory_budget_mib, prefix_cache_entries=prefix_cache_entries,
            )
        if getattr(model, "weight_storage", None) == "ssd_experts":
            prefix_cache_entries = 0
        if backend == "mlx":
            if device not in {"auto", "mlx"}:
                raise ValueError("Native MLX checkpoints require --device mlx or auto.")
        else:
            import torch

            if device == "mlx":
                raise ValueError("Native PyTorch checkpoints require a PyTorch device.")
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(device)
            if device.type not in {"cpu", "cuda"}:
                raise ValueError("Native PyTorch generation supports CPU and CUDA.")
            model.to(device)

        m_cfg = metadata.get("model", metadata)
        limit = m_cfg.get("max_seq_len") or m_cfg.get("seq_len") or getattr(model, "max_seq_len", 512)
        if backend == "pytorch":
            limit = model.max_seq_len if external_torch else model.config.max_seq_len
        elif metadata.get("model_type") in EXTERNAL_MLX_MOE_ARCHITECTURES:
            limit = model.max_seq_len
        if context_length is not None:
            if not isinstance(context_length, int) or not 2 <= context_length <= limit:
                raise ValueError(f"Context length must be between 2 and {limit}.")
            limit = context_length
        tokenizer_path = checkpoint_tokenizer_path(checkpoint, metadata, tokenizer)
        if tokenizer_path is None:
            resolved_tokenizer = load_tokenizer()
        else:
            try:
                resolved_tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception as exc:
                raise ValueError(f"Invalid tokenizer JSON: {tokenizer_path}") from exc
        options = {}
        if external_torch or metal_model is not None or metadata.get("model_type") in EXTERNAL_MLX_ARCHITECTURES:
            from json import loads

            generation_path = checkpoint.with_name("generation_config.json")
            generation = loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
            eos = generation.get("eos_token_id", metadata.get("eos_token_id"))
            stop_ids = set(eos if isinstance(eos, list) else [eos])
            stop_ids.add(generation.get("pad_token_id", metadata.get("pad_token_id")))
            options = {"allow_padded_vocab": True, "stop_ids": stop_ids - {None},
                       "external_base": not metadata.get("posttrain"),
                       "bos_id": generation.get("bos_token_id", metadata.get("bos_token_id"))}
        if window_adapter is not None:
            if backend != "mlx" or not hasattr(model, "set_window_size"):
                raise ValueError("--window-adapter is supported for native MLX MoE checkpoints.")
            from telos.models.window_routing import apply_window_adapter

            apply_window_adapter(model, window_adapter, window_size=window_size)
        elif window_size is not None:
            if backend != "mlx" or not hasattr(model, "set_window_size"):
                raise ValueError("--window-size is supported for native MLX MoE checkpoints.")
            model.set_window_size(window_size)

        bos_id = options.get("bos_id", resolved_tokenizer.token_to_id("[BOS]"))
        generator = cls(model, resolved_tokenizer, backend=backend, max_seq_len=limit,
                   add_bos=bool(metadata.get("posttrain")) and bos_id is not None,
                   checkpoint_dir=checkpoint.parent, prefix_cache_entries=prefix_cache_entries, **options)
        if model_factory is not None:
            generator._batchable = False
        return generator

    def _torch_tokens(self, ids, count, temperature, top_k, top_p, seed, cache_mode, *, on_cache_hit=None):
        import torch

        device = next(self.model.parameters()).device
        rng = None
        if temperature:
            rng = torch.Generator(device=device)
            rng.seed() if seed is None else rng.manual_seed(seed)

        prompt_ids = list(ids)
        prompt_len = len(prompt_ids)
        cache = None
        if cache_mode != "off" and self.prefix_cache.max_entries > 0:
            matched_len, cache = self.prefix_cache.lookup(prompt_ids)
            if matched_len > 0:
                if on_cache_hit is not None:
                    on_cache_hit(matched_len)
                ids = prompt_ids[matched_len:]

        for step in range(count):
            with torch.inference_mode():
                if step == 1 and cache_mode == "static":
                    cache = _reserve_torch_cache(cache, prompt_len + count - 1, prompt_len)
                input_ids = torch.tensor([ids], device=device, dtype=torch.long)
                if isinstance(self.model, HFCausalGeneration):
                    logits, cache = self.model.next_logits(input_ids, cache, use_cache=cache_mode != "off")
                    logits = logits[:self.vocab_size]
                elif cache_mode == "off":
                    hidden = self.model.hidden_states(input_ids, mask_override=True)
                    logits = self.model.output_projection(hidden[:, -1])[0]
                else:
                    position = prompt_len + step - 1 if step and cache_mode == "static" else None
                    hidden, cache = self.model.hidden_states_with_cache(
                        input_ids, kv_cache=cache, mask_override=True, cache_position=position,
                    )
                    if step == 0 and self.prefix_cache.max_entries > 0:
                        self.prefix_cache.put(prompt_ids, cache)
                    logits = self.model.output_projection(hidden[:, -1])[0]
                token = _torch_sample(logits, temperature, top_k, top_p, rng)
            yield token
            ids = [*ids, token] if cache_mode == "off" or cache is None else [token]

    def _mlx_prefill(self, inputs, kv_cache=None):
        prefill = getattr(self.model, "prefill_last_hidden", None)
        if prefill is not None:
            return prefill(inputs, kv_cache=kv_cache) if kv_cache is not None else prefill(inputs)
        return self.model.hidden_states_with_cache(inputs, kv_cache=kv_cache, is_causal=True)

    def _mlx_tokens(self, ids, count, temperature, top_k, top_p, seed, cache_mode, *, ssd_profile=None, on_cache_hit=None):
        if isinstance(self.model, MLXLMCausalGeneration):
            yield from self._mlx_lm_tokens(ids, count, temperature, top_k, top_p, seed, cache_mode)
            return
        cache = getattr(self.model, "_expert_cache", None)
        request = getattr(cache, "request", None)
        if ssd_profile is not None:
            context = request(profile=ssd_profile)
        else:
            context = request() if request is not None else nullcontext()
        with context:
            yield from self._mlx_request_tokens(ids, count, temperature, top_k, top_p, seed, cache_mode,
                                                ssd_profile=ssd_profile, on_cache_hit=on_cache_hit)

    def _mlx_lm_tokens(self, ids, count, temperature, top_k, top_p, seed, cache_mode):
        import secrets

        import mlx.core as mx

        key = mx.random.key(secrets.randbits(64) if seed is None else seed) if temperature else None

        def sample(logits):
            nonlocal key
            current_key = None
            if key is not None:
                key, current_key = mx.random.split(key)
            token = _mlx_sample_device(logits.reshape(-1)[:self.vocab_size], temperature, top_k, top_p, current_key)
            return token.reshape(1)

        if cache_mode == "off":
            ids = list(ids)
            for _ in range(count):
                logits = self.model.model(mx.array([ids]))[:, -1]
                token = int(sample(logits).item())
                yield token
                ids.append(token)
        else:
            sampler = None if not temperature and self.vocab_size == self.model.vocab_size else sample
            yield from self.model.tokens(ids, count, sampler=sampler)

    def _mlx_request_tokens(self, ids, count, temperature, top_k, top_p, seed, cache_mode, *, ssd_profile=None, on_cache_hit=None):
        import secrets

        import mlx.core as mx

        prompt_ids = list(ids)
        initial_cache = None
        if cache_mode != "off" and self.prefix_cache.max_entries > 0:
            matched_len, initial_cache = self.prefix_cache.lookup(prompt_ids)
            if matched_len > 0:
                if on_cache_hit is not None:
                    on_cache_hit(matched_len)
                ids = prompt_ids[matched_len:]

        if cache_mode == "dynamic" and count > 1 and getattr(self.model, "weight_storage", None) != "ssd_experts":
            yield from self._mlx_pipelined_cached_tokens(
                ids, count, temperature, top_k, top_p, seed,
                initial_cache=initial_cache, prompt_ids=prompt_ids,
            )
            return

        key = None
        if temperature:
            key = mx.random.key((secrets.randbits(64) if seed is None else seed) & ((1 << 64) - 1))
        cache = initial_cache
        expert_cache = getattr(self.model, "_expert_cache", None)
        controller = getattr(self.model, "_window_controller", None)
        can_pipeline = (
            cache_mode == "dynamic"
            and count > 2
            and getattr(self.model, "pipeline_steady_decode", False)
            and controller is not None
            and (ssd_profile is None or not ssd_profile._split_decode)
        )

        def next_subkey():
            nonlocal key
            if key is None:
                return None
            key, subkey = mx.random.split(key)
            return subkey

        pending_token = None
        step = 0
        while step < count:
            if pending_token is not None:
                if controller.next_step_steady:
                    hidden, cache = self.model.hidden_states_with_cache(
                        pending_token.reshape(1, 1), kv_cache=cache, is_causal=True, defer_eval=True,
                    )
                    logits = self.model.logits_from_hidden(hidden[:, -1])[0, :self.vocab_size]
                    next_device = _mlx_sample_device(logits, temperature, top_k, top_p, next_subkey())
                    mx.async_eval(next_device, cache)
                    if ssd_profile is None:
                        token = int(pending_token.item())
                    else:
                        token = int(ssd_profile.evaluate(pending_token.item, section="sampling"))
                        ssd_profile.end_step(expert_cache)
                    yield token
                    pending_token = next_device
                    step += 1
                    if ssd_profile is not None:
                        ssd_profile.begin_step("decode", expert_cache)
                    continue
                if ssd_profile is None:
                    token = int(pending_token.item())
                else:
                    token = int(ssd_profile.evaluate(pending_token.item, section="sampling"))
                    ssd_profile.end_step(expert_cache)
                pending_token = None
                yield token
                ids = [token]
                continue

            if ssd_profile is not None:
                ssd_profile.begin_step("prefill" if step == 0 else "decode", expert_cache)
            input_ids = mx.array([ids], dtype=mx.int32)
            if cache_mode == "off":
                hidden = self.model.hidden_states(input_ids, is_causal=True)
            elif step == 0:
                hidden, cache = self._mlx_prefill(input_ids, kv_cache=cache)
                if self.prefix_cache.max_entries > 0:
                    self.prefix_cache.put(prompt_ids, cache)
            else:
                if step == 1:
                    begin_decode = getattr(expert_cache, "begin_decode", None)
                    if begin_decode is not None:
                        begin_decode()
                if can_pipeline and controller.next_step_steady and step + 1 < count:
                    hidden, cache = self.model.hidden_states_with_cache(
                        input_ids, kv_cache=cache, is_causal=True, defer_eval=True,
                    )
                    logits = self.model.logits_from_hidden(hidden[:, -1])[0, :self.vocab_size]
                    pending_token = _mlx_sample_device(logits, temperature, top_k, top_p, next_subkey())
                    mx.async_eval(pending_token, cache)
                    step += 1
                    continue
                hidden, cache = self.model.hidden_states_with_cache(input_ids, kv_cache=cache, is_causal=True)
            logits = self.model.logits_from_hidden(hidden[:, -1])[0, :self.vocab_size]
            if ssd_profile is None:
                token = _mlx_sample(logits, temperature, top_k, top_p, next_subkey())
            else:
                token = ssd_profile.evaluate(_mlx_sample, logits, temperature, top_k, top_p, next_subkey(), section="sampling")
                ssd_profile.end_step(expert_cache)
            yield token
            ids = [*ids, token] if cache_mode == "off" else [token]
            step += 1
        if pending_token is not None:
            if ssd_profile is None:
                token = int(pending_token.item())
            else:
                token = int(ssd_profile.evaluate(pending_token.item, section="sampling"))
                ssd_profile.end_step(expert_cache)
            yield token

    def _mlx_pipelined_cached_tokens(self, ids, count, temperature=0.0, top_k=0, top_p=1.0,
                                     seed=None, *, initial_cache=None, prompt_ids=None):
        """Overlap one cached Metal decode step (greedy or sampled) with host delivery."""
        import secrets

        import mlx.core as mx

        key = None
        if temperature:
            key = mx.random.key((secrets.randbits(64) if seed is None else seed) & ((1 << 64) - 1))

        def next_subkey():
            nonlocal key
            if key is None:
                return None
            key, subkey = mx.random.split(key)
            return subkey

        def predict(inputs, cache, *, is_prefill=False):
            if is_prefill:
                hidden, updated = self._mlx_prefill(inputs, kv_cache=cache)
            else:
                hidden, updated = self.model.hidden_states_with_cache(inputs, kv_cache=cache, is_causal=True)
            logits = self.model.logits_from_hidden(hidden[:, -1])[0, :self.vocab_size]
            return _mlx_sample_device(logits, temperature, top_k, top_p, next_subkey()), updated

        token, cache = predict(mx.array([ids], dtype=mx.int32), initial_cache, is_prefill=True)
        if prompt_ids is not None and self.prefix_cache.max_entries > 0:
            self.prefix_cache.put(prompt_ids, cache)
        mx.async_eval(token)
        for _ in range(count - 1):
            # Keep the token ID and RNG state on device so the next graph can be
            # submitted before waiting for the current ID. At most one step is queued.
            next_token, cache = predict(token.reshape(1, 1), cache)
            mx.async_eval(next_token)
            yield int(token.item())
            token = next_token
        yield int(token.item())

    def _mlx_greedy_cached_tokens(self, ids, count):
        """Backwards-compatible alias for greedy pipelined cached MLX decode."""
        yield from self._mlx_pipelined_cached_tokens(ids, count, 0.0, 0, 1.0, None)

    def stream_with_stats(self, prompt, *, max_new_tokens=128, temperature=0.0, top_k=0, top_p=1.0,
                          seed=None, stop=(), add_bos=None, cache="auto",
                          raw_completion=False, ssd_profile: SSDGenerationProfile | None = None):
        """Return a GenerationStream that yields text chunks and records usage/timing."""
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative.")
        if not isinstance(top_k, int) or not 0 <= top_k <= self.vocab_size:
            raise ValueError(f"top_k must be between 0 and {self.vocab_size}.")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")
        if seed is not None and (not isinstance(seed, int) or not 0 <= seed < 1 << 64):
            raise ValueError("seed must be an unsigned 64-bit integer.")
        stops = (stop,) if isinstance(stop, str) else tuple(stop)
        if any(not isinstance(marker, str) or not marker for marker in stops):
            raise ValueError("Stop strings must be nonempty text.")
        if cache not in {"auto", "dynamic", "static", "off"}:
            raise ValueError("cache must be auto, dynamic, static or off.")
        native_torch = self.backend == "pytorch" and not isinstance(self.model, HFCausalGeneration)
        if not native_torch and cache == "static":
            raise ValueError("Static KV storage requires native PyTorch generation.")
        if cache == "auto":
            cache = "static" if native_torch else "dynamic"
        if cache == "off" and getattr(self.model, "weight_storage", None) == "ssd_experts":
            raise ValueError("SSD expert streaming requires the dynamic KV cache.")
        if ssd_profile is not None and (
            not getattr(self.model, "supports_ssd_profiling", False) or self.model.weight_storage != "ssd_experts"
        ):
            raise ValueError("SSD profiling requires native Inkling 2 with SSD expert streaming.")

        use_tokenizer_template = raw_completion and self.external_base and add_bos is None
        ids = self.tokenizer.encode(prompt, add_special_tokens=use_tokenizer_template).ids
        if add_bos is None:
            add_bos = self.add_bos
        if not ids or (add_bos and ids[0] != self.bos_id):
            if self.bos_id is None:
                raise ValueError("An empty prompt or add_bos requires a [BOS] token.")
            ids = [self.bos_id, *ids]

        if len(ids) > self.max_seq_len:
            raise ValueError(f"Prompt has {len(ids)} tokens. Checkpoint limit is {self.max_seq_len}.")
        count = min(max_new_tokens, self.max_seq_len - len(ids))

        started = time.perf_counter()
        state = {
            "completion_tokens": 0,
            "finish_reason": "length",
            "ttft_seconds": None,
            "cached_tokens": 0,
        }

        def finalize():
            return GenerationStats(
                prompt_tokens=len(ids),
                completion_tokens=state["completion_tokens"],
                finish_reason=state["finish_reason"],
                ttft_seconds=state["ttft_seconds"],
                total_seconds=time.perf_counter() - started,
                cached_tokens=state["cached_tokens"],
            )

        batch_input = (ids, count) if self._batchable and not temperature and cache == "dynamic" and count else None
        metal_input = (ids, count) if (
            isinstance(self.model, MLXLMCausalGeneration) and not temperature and cache == "dynamic"
            and count and self.vocab_size == self.model.vocab_size
        ) else None
        batch_tokens = []
        decoder = DecodeStream(skip_special_tokens=True)
        generated = []
        pending = ""
        decoded_length = 0

        def decode_token(token, ready):
            nonlocal pending, decoded_length
            if state["ttft_seconds"] is None:
                state["ttft_seconds"] = ready - started
            if token in self.stop_ids:
                state["finish_reason"] = "stop"
                return "", True, False
            generated.append(token)
            state["completion_tokens"] += 1
            chunk = decoder.step(self.tokenizer, token) or ""
            decoded_length += len(chunk)
            if not chunk:
                return "", False, False
            pending += chunk
            boundary, stopped = _stop_boundary(pending, stops)
            output, pending = pending[:boundary], pending[boundary:]
            if stopped:
                state["finish_reason"] = "stop"
            return output, stopped, stopped

        def flush():
            # Flush any incomplete trailing byte sequence without re-decoding each step.
            tail = pending + self.tokenizer.decode(generated, skip_special_tokens=True)[decoded_length:]
            matches = [index for stop in stops if (index := tail.find(stop)) >= 0]
            if matches:
                state["finish_reason"] = "stop"
                return tail[:min(matches)]
            return tail

        def iterate():
            if count == 0:
                return

            tokens = self._mlx_tokens if self.backend == "mlx" else self._torch_tokens
            def cache_hit(count):
                state["cached_tokens"] = count

            profile_options = {"on_cache_hit": cache_hit} if self.prefix_cache.max_entries else {}
            if ssd_profile is not None:
                profile_options["ssd_profile"] = ssd_profile
            if batch_tokens:
                state["ttft_seconds"] = batch_tokens[0][1] - started
                token_ids = (token for token, _ in batch_tokens)
            else:
                token_ids = tokens(ids, count, temperature, top_k, top_p, seed, cache, **profile_options)
            for token in token_ids:
                chunk, stopped, matched_text = decode_token(token, time.perf_counter())
                if chunk:
                    yield chunk
                if matched_text:
                    return
                if stopped:
                    break
            final = flush()
            if final:
                yield final

        return GenerationStream(
            iterate(), finalize, batch_input=batch_input, batch_tokens=batch_tokens,
            metal_input=metal_input, decode_batch_token=decode_token, flush_batch=flush,
        )

    def collect_greedy_batch(self, streams):
        """Decode equal-length prepared requests as independent rows of one HF batch."""
        import torch

        input_rows, limits = zip(*(stream.batch_input for stream in streams), strict=True)
        device = next(self.model.parameters()).device
        ids = torch.tensor(input_rows, dtype=torch.long, device=device)
        histories = [[] for _ in streams]
        live = [True] * len(streams)
        cache = None
        with torch.inference_mode():
            for step in range(max(limits)):
                logits, cache = self.model.next_logits_batch(ids, cache, use_cache=True)
                tokens = logits[:, :self.vocab_size].argmax(dim=-1)
                ready_tokens = tokens.tolist()
                ready = time.perf_counter()
                for row, token in enumerate(ready_tokens):
                    if live[row]:
                        histories[row].append((token, ready))
                        live[row] = token not in self.stop_ids and step + 1 < limits[row]
                if not any(live):
                    break
                next_ids = tokens[:, None]
                ids = next_ids if cache is not None else torch.cat((ids, next_ids), dim=1)

        for stream, tokens in zip(streams, histories, strict=True):
            stream.set_batch_tokens(tokens)
        return ["".join(stream) for stream in streams]

    def stream(self, prompt, **options):
        """Yield continuation chunks, withholding stop strings across token boundaries."""
        yield from self.stream_with_stats(prompt, **options)

    def generate_with_stats(self, prompt, **options):
        """Return the generated continuation along with token usage and timing."""
        stream = self.stream_with_stats(prompt, **options)
        text = "".join(stream)
        return GenerationResult(text=text, stats=stream.stats)

    def generate(self, prompt, **options):
        """Return only the generated continuation."""
        return "".join(self.stream(prompt, **options))
