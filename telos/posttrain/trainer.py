"""SFT, DPO and GRPO post-training for native Télos checkpoints."""

from __future__ import annotations

import copy
import json
import platform
import os
import random
import hashlib
import math
import re
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from telos.extensions import resolve_callable
from telos.data.tokenizer import checkpoint_tokenizer_path, export_checkpoint_tokenizer, load_tokenizer
from telos.models.checkpoint import (
    EXTERNAL_MLX_ARCHITECTURES, EXTERNAL_MLX_MOE_ARCHITECTURES,
    load_checkpoint, load_model_from_checkpoint, resolve_checkpoint,
)
from telos.models.hf_causal import apply_external_adapter, is_hf_checkpoint, load_hf_causal, weight_signature
from . import grpo
from .resume import PosttrainResume
from telos.training.checkpoint import atomic_write


def _seed_host_rng(seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def _atomic_torch_save(state, path):
    atomic_write(path, lambda temporary: torch.save(state, temporary))


def _checkpoint_file(path: str | Path) -> Path:
    return resolve_checkpoint(path)


def _checkpoint_config(path: Path) -> dict[str, Any]:
    config_path = path.parent / "config.json"
    if config_path.is_file():
        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid checkpoint config JSON: {config_path}") from exc
    if path.suffix in {".pt", ".bin"}:
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state.get("config", {}) if isinstance(state, dict) else {}
    return {}


def _read_records(path: str | Path, method: str, reward="exact") -> list[dict[str, Any]]:
    required = {
        "sft": {"prompt", "response"},
        "distill": {"prompt", "response"},
        "dpo": {"prompt", "chosen", "rejected"},
        "grpo": {"prompt", "answer"} if reward == "exact" else {"prompt"},
    }[method]
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(row, dict) or not required.issubset(row):
                raise ValueError(f"Line {line_number} must be an object with fields: {', '.join(sorted(required))}")
            if not all(isinstance(row[key], str) for key in required):
                raise ValueError(f"Line {line_number} fields {', '.join(sorted(required))} must be strings")
            records.append(row if method == "grpo" else {key: row[key] for key in required})
    if not records:
        raise ValueError(f"No usable records found in {path}")
    return records


def _special_token_ids(tokenizer, checkpoint_path: Path | None = None, source_config: dict | None = None):
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    pad_id = tokenizer.token_to_id("[PAD]")
    if bos_id is not None and eos_id is not None and pad_id is not None:
        return bos_id, eos_id, pad_id
    sources = []
    if checkpoint_path is not None:
        for name in ("generation_config.json", "tokenizer_config.json"):
            candidate = checkpoint_path.parent / name
            if candidate.is_file():
                try:
                    sources.append(json.loads(candidate.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    pass
    if isinstance(source_config, dict):
        sources.append(source_config)
        if isinstance(source_config.get("text_config"), dict):
            sources.append(source_config["text_config"])

    def resolve_id(id_key: str, tok_key: str):
        for cfg in sources:
            raw = cfg.get(id_key)
            if isinstance(raw, list) and raw and isinstance(raw[0], int):
                return raw[0]
            if isinstance(raw, int) and not isinstance(raw, bool):
                return raw
            tok = cfg.get(tok_key)
            if isinstance(tok, dict):
                tok = tok.get("content")
            if isinstance(tok, str):
                mapped = tokenizer.token_to_id(tok)
                if mapped is not None:
                    return mapped
        return None

    bos_id = bos_id if bos_id is not None else resolve_id("bos_token_id", "bos_token")
    eos_id = eos_id if eos_id is not None else resolve_id("eos_token_id", "eos_token")
    pad_id = pad_id if pad_id is not None else resolve_id("pad_token_id", "pad_token")
    if pad_id is None:
        pad_id = eos_id
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must define [EOS] and [PAD] tokens (or checkpoint eos_token_id)")
    return bos_id, eos_id, pad_id


def _encode(tokenizer, prompt: str, answer: str, max_length: int, device: torch.device, *, special_ids=None):
    bos_id, eos_id, pad_id = special_ids if special_ids is not None else _special_token_ids(tokenizer)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    answer_ids = tokenizer.encode(answer, add_special_tokens=False).ids
    prefix = [bos_id] if bos_id is not None else []
    overhead = len(prefix) + 1
    if max_length < overhead + 1:
        raise ValueError(f"max_length must be at least {overhead + 1} tokens")
    answer_ids = answer_ids[: max_length - overhead]
    prompt_budget = max_length - len(answer_ids) - overhead
    prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget else []
    tokens = [*prefix, *prompt_ids, *answer_ids, eos_id]
    answer_start = len(prefix) + len(prompt_ids)
    labels = [-100] * answer_start + tokens[answer_start:]
    return tokens, labels, pad_id


def _prepare_records(records, tokenizer, max_length, method, *, special_ids=None):
    """Encode once, retaining exactly the original sampling order/length."""
    if special_ids is None:
        special_ids = _special_token_ids(tokenizer)
    prepared = []
    for row in records:
        item = dict(row)
        for key in (("response",) if method in {"sft", "distill"} else ("chosen", "rejected")):
            item["_" + key] = _encode(tokenizer, row["prompt"], row[key], max_length, None, special_ids=special_ids)
        prepared.append(item)
    return prepared


def _response_rows(batch, key):
    return [{"_encoded": row["_" + key]} for row in batch]


def _collate(rows, tokenizer, max_length: int, device: torch.device, *, fixed=False):
    encoded = [row["_encoded"] if "_encoded" in row else
               _encode(tokenizer, row["prompt"], row["response"], max_length, None) for row in rows]
    width = max_length if fixed else max(len(tokens) for tokens, _, _ in encoded)
    # CPU staging avoids one device allocation/copy per example (and XLA slice graphs).
    input_ids = torch.full((len(rows), width), encoded[0][2], dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    for index, (tokens, targets, _) in enumerate(encoded):
        input_ids[index, :len(tokens)] = torch.tensor(tokens)
        labels[index, :len(targets)] = torch.tensor(targets)
    if device.type == "cuda":
        input_ids, labels = input_ids.pin_memory(), labels.pin_memory()
    return (input_ids.to(device, non_blocking=device.type == "cuda"),
            labels.to(device, non_blocking=device.type == "cuda"))


def _adapter_options(finetune, rank, alpha, dropout, targets):
    if finetune not in {"full", "lora", "qlora"}:
        raise ValueError("finetune must be full, lora or qlora")
    if rank < 1 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("LoRA requires rank>0, alpha>0 and 0<=dropout<1")
    if isinstance(targets, str):
        targets = [target.strip() for target in targets.split(",") if target.strip()]
    return dict(finetune=finetune, lora_rank=rank, lora_alpha=alpha,
                lora_dropout=dropout, lora_targets=targets)


def _apply_adapters(model, options, backend):
    if getattr(model, "reliability_head", None) is not None:
        if backend == "mlx":
            model.reliability_head.freeze()
        else:
            model.reliability_head.requires_grad_(False)
    if options["finetune"] == "full":
        return
    if backend == "mlx":
        from .mlx_adapters import apply_lora
    else:
        from telos.models.packed import unpack_projections
        unpack_projections(model)
        from .adapters import apply_lora
    apply_lora(model, rank=options["lora_rank"], alpha=options["lora_alpha"],
               dropout=options["lora_dropout"], targets=options["lora_targets"],
               quantized=options["finetune"] == "qlora")


def _export_torch(model):
    from .adapters import merged_state_dict
    return {key: value.detach().cpu() for key, value in merged_state_dict(model).items()}


def _save_torch_adapter(model, path, options):
    if options["finetune"] == "full":
        return
    from .adapters import adapter_state_dict
    _atomic_torch_save({"format": "telos-lora-v1", "options": options,
                        "adapter_state_dict": _to_cpu(adapter_state_dict(model))},
                       path.with_suffix(".adapter.pt"))


def _torch_precision(device, precision):
    if precision not in {"auto", "float32", "bf16", "fp16"}:
        raise ValueError("precision must be auto, float32, bf16 or fp16")
    if device.type == "cpu":
        if precision not in {"auto", "float32"}:
            raise ValueError("CPU post-training supports float32 precision")
        return None
    if precision == "auto":
        from telos.training.hardware import cuda_has_native_bf16
        precision = "bf16" if device.type in {"tpu", "xla"} or cuda_has_native_bf16(device) else "fp16"
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 was requested but this CUDA device does not support it")
    if device.type in {"tpu", "xla"} and precision == "fp16":
        raise ValueError("TPU post-training supports bf16 or float32")
    return {"float32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def _autocast(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype is not None else nullcontext()


def _torch_distill_loss(student_logits, teacher_logits, labels, device, world_size, alpha, temperature):
    valid = labels[:, 1:].ne(-100)
    count = valid.sum().float()
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        count = xm.all_reduce(xm.REDUCE_SUM, count) / world_size
    elif torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        count /= torch.distributed.get_world_size()
    denom = count.clamp_min(1)
    loss = student_logits.sum() * 0.0
    if alpha > 0.0:
        t_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
        s_logp = F.log_softmax(student_logits / temperature, dim=-1)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1) * (temperature * temperature)
        loss = loss + alpha * ((kl * valid).sum() / denom)
    if alpha < 1.0:
        targets = labels[:, 1:].masked_fill(~valid, -100)
        ce = F.cross_entropy(
            student_logits.reshape(-1, student_logits.shape[-1]), targets.reshape(-1),
            ignore_index=-100, reduction="sum",
        )
        loss = loss + (1.0 - alpha) * (ce / denom)
    return loss


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sft_loss(logits, labels, device, world_size=1):
    targets = labels[:, 1:].reshape(-1)
    total = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets, ignore_index=-100, reduction="sum")
    count = (targets != -100).sum().float()
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        count = xm.all_reduce(xm.REDUCE_SUM, count) / world_size
    elif torch.distributed.is_initialized():
        torch.distributed.all_reduce(count)
        count /= torch.distributed.get_world_size()
    return total / count.clamp_min(1)


def _sft_loss_from_model(model, input_ids, labels, device, world_size=1):
    """Project only valid (labels != -100) hidden states when not wrapped for XLA/DDP."""
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    can_sparse_project = (
        input_ids.device.type not in {"xla", "tpu"}
        and model is raw_model
        and hasattr(raw_model, "hidden_states")
        and hasattr(raw_model, "output_projection")
    )
    if can_sparse_project:
        hidden = raw_model.hidden_states(input_ids, mask_override=True)[:, :-1]
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        count = valid.sum().float()
        if valid.any():
            valid_logits = raw_model.output_projection(hidden[valid]).float()
            total = F.cross_entropy(valid_logits, targets[valid], reduction="sum")
        else:
            total = hidden.sum().float() * 0.0
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(count)
            count /= torch.distributed.get_world_size()
        return total / count.clamp_min(1)
    logits = model(input_ids, mask_override=True, next_token_only=True).float()
    return _sft_loss(logits, labels, device, world_size)


def _pair_logps(model, cids, clabels, rids, rlabels):
    scores = _sequence_logps(model, torch.cat((cids, rids)), torch.cat((clabels, rlabels)))
    return scores.chunk(2)


class _CudaParallelModel(torch.nn.DataParallel):
    """Expose native model metadata while scattering forward batches."""
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


def _cuda_device_ids(devices, available):
    count = available if devices == "auto" else int(devices)
    if count < 1 or count > available:
        raise ValueError(f"Requested {count} CUDA devices but only {available} are available")
    return list(range(count))


def _torch_token_logps(model, input_ids, labels):
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model = getattr(raw_model, "module", raw_model)
    can_sparse_project = (
        input_ids.device.type not in {"xla", "tpu"}
        and model is raw_model
        and hasattr(raw_model, "hidden_states")
        and hasattr(raw_model, "output_projection")
    )
    if can_sparse_project:
        hidden = raw_model.hidden_states(input_ids, mask_override=True)[:, :-1]
        out = torch.zeros(targets.shape, dtype=torch.float32, device=input_ids.device)
        if valid.any():
            valid_logits = raw_model.output_projection(hidden[valid]).float()
            valid_logps = -F.cross_entropy(valid_logits, targets[valid], reduction="none")
            out = out.masked_scatter(valid, valid_logps)
        return out
    logits = model(input_ids, mask_override=True, next_token_only=True).float()
    safe_targets = targets.masked_fill(~valid, 0)
    token_logps = -F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), safe_targets.reshape(-1), reduction="none",
    ).reshape(targets.shape)
    return token_logps * valid


def _sequence_logps(model, input_ids, labels):
    return _torch_token_logps(model, input_ids, labels).sum(dim=-1)


def _resolve_backend(name: str) -> str:
    if name != "auto":
        if name not in {"mlx", "cuda", "tpu", "xla", "cpu"}:
            raise ValueError("hardware must be auto, mlx, cuda, tpu, xla, or cpu; PyTorch MPS is not used")
        return name
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        try:
            from telos.training.core import metal_usable
            if metal_usable():
                return "mlx"
        except ImportError:
            pass
        raise RuntimeError(
            "Apple Silicon was detected but MLX/Metal is unavailable; install telos-ml[mlx] "
            "or explicitly select --hardware cpu"
        )
    from telos.tpu import in_tpu_environment
    if in_tpu_environment():
        return "tpu"
    try:
        from telos.training.core import metal_usable
        if metal_usable():
            return "mlx"
    except ImportError:
        pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _map_pytorch_parameter_names(state_dict):
    """Translate PyTorch tensor names to the current Telos MLX module names."""
    weights = {}
    qkv = {}
    gate_up = {}
    for key, value in state_dict.items():
        key = key.removeprefix("module.").removeprefix("_orig_mod.")
        if not isinstance(value, torch.Tensor):
            continue
        array = value.detach().float().cpu()
        if key == "tok_embeddings.weight":
            weights["emb.weight"] = array
        elif key == "output_projection.weight":
            weights["head.weight"] = array
        elif key == "final_norm.weight":
            weights["norm.weight"] = array
        elif key.startswith("layers."):
            parts = key.split(".")
            layer = parts[1]
            if ".attn.q_proj.weight" in key:
                qkv.setdefault(layer, {})["q"] = array
            elif ".attn.k_proj.weight" in key:
                qkv.setdefault(layer, {})["k"] = array
            elif ".attn.v_proj.weight" in key:
                qkv.setdefault(layer, {})["v"] = array
            elif ".attn.out_proj.weight" in key:
                weights[f"layers.{layer}.out.weight"] = array
            elif ".attn_norm.weight" in key:
                weights[f"layers.{layer}.norm1.weight"] = array
            elif ".mlp_norm.weight" in key:
                weights[f"layers.{layer}.norm2.weight"] = array
            elif ".mlp.w1.weight" in key:
                gate_up.setdefault(layer, {})["gate"] = array
            elif ".mlp.v.weight" in key:
                gate_up.setdefault(layer, {})["up"] = array
            elif ".mlp.w2.weight" in key:
                weights[f"layers.{layer}.mlp.w3.weight"] = array
        elif key.startswith("reliability_head."):
            parts = key.split(".")
            if len(parts) == 3:
                weights[f"reliability_head.layers.{parts[1]}.{parts[2]}"] = array

    for layer, projections in qkv.items():
        if set(projections) != {"q", "k", "v"}:
            raise ValueError(f"Incomplete q/k/v projections in PyTorch layer {layer}")
        weights[f"layers.{layer}.qkv_proj.weight"] = torch.cat(
            [projections["q"], projections["k"], projections["v"]], axis=0
        )
    for layer, projections in gate_up.items():
        if set(projections) != {"gate", "up"}:
            raise ValueError(f"Incomplete SwiGLU projections in PyTorch layer {layer}")
        weights[f"layers.{layer}.mlp.gate_up.weight"] = torch.cat(
            [projections["gate"], projections["up"]], axis=0
        )

    if not weights or "emb.weight" not in weights:
        raise ValueError("Could not map PyTorch checkpoint weights into the MLX Telos model")
    return weights


def _mlx_parameters_from_pytorch(state_dict):
    """Translate tensors and convert them to MLX arrays."""
    import mlx.core as mx

    return {key: mx.array(value.numpy()) for key, value in _map_pytorch_parameter_names(state_dict).items()}


def _expert_request(model):
    cache = getattr(model, "_expert_cache", None)
    return cache.request() if cache is not None and hasattr(cache, "request") else nullcontext()


def _mlx_logits(model, ids):
    import mlx.core as mx

    if hasattr(model, "hidden_states") and hasattr(model, "logits_from_hidden"):
        if getattr(model, "max_batch_size", None) == 1 and ids.shape[0] > 1:
            return mx.concatenate(
                [model.logits_from_hidden(model.hidden_states(ids[i : i + 1], is_causal=True)[:, :-1])
                 for i in range(ids.shape[0])],
                axis=0,
            )
        return model.logits_from_hidden(model.hidden_states(ids, is_causal=True)[:, :-1])
    return model(ids, is_causal=True, next_token_only=True)


def _mlx_token_logps(model, input_ids, labels):
    import mlx.core as mx

    from telos.training.mlx_losses import cross_entropy
    logits = _mlx_logits(model, input_ids)
    targets = labels[:, 1:]
    valid = (targets != -100).astype(mx.float32)
    safe_targets = mx.maximum(targets, 0)
    return -cross_entropy(logits, safe_targets, reduction="none") * valid


def _mlx_logps(model, input_ids, labels):
    import mlx.core as mx
    return mx.sum(_mlx_token_logps(model, input_ids, labels), axis=-1)


def _mlx_loss(model, input_ids, labels):
    import mlx.core as mx

    logps = _mlx_logps(model, input_ids, labels)
    mask = (labels[:, 1:] != -100).astype(mx.float32)
    return -mx.sum(logps) / mx.maximum(mx.sum(mask), 1.0)


def _mlx_response_only_loss(model, ids, positions, labels):
    import mlx.core as mx

    from telos.training.mlx_losses import cross_entropy

    if getattr(model, "max_batch_size", None) == 1 and ids.shape[0] > 1:
        hidden = mx.concatenate(
            [model.hidden_states(ids[i:i + 1], is_causal=True) for i in range(ids.shape[0])],
            axis=0,
        )
    else:
        hidden = model.hidden_states(ids, is_causal=True)
    hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    logits = model.logits_from_hidden(hidden[positions])
    valid = (labels != -100).astype(mx.float32)
    losses = cross_entropy(logits, mx.maximum(labels, 0), reduction="none")
    return mx.sum(losses * valid) / mx.maximum(mx.sum(valid), 1.0)


def _mlx_preference_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    import mlx.core as mx

    margin = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    # The abs/maximum expansion has the wrong autodiff derivative at zero,
    # exactly where an initially identical policy/reference pair starts.
    return mx.mean(mx.logaddexp(0.0, -margin))


def _mlx_distill_from_logits(student_logits, labels, teacher_logits, alpha, temperature):
    import mlx.core as mx

    from telos.training.mlx_losses import cross_entropy
    targets = labels[:, 1:]
    valid = (targets != -100).astype(mx.float32)
    denom = mx.maximum(mx.sum(valid), 1.0)
    loss = mx.array(0.0, dtype=mx.float32)
    if alpha > 0.0:
        t_scaled = teacher_logits / temperature
        s_scaled = student_logits / temperature
        t_logp = t_scaled - mx.logsumexp(t_scaled, axis=-1, keepdims=True)
        s_logp = s_scaled - mx.logsumexp(s_scaled, axis=-1, keepdims=True)
        kl = mx.sum(mx.exp(t_logp) * (t_logp - s_logp), axis=-1) * (temperature * temperature)
        loss = loss + alpha * (mx.sum(kl * valid) / denom)
    if alpha < 1.0:
        safe_targets = mx.maximum(targets, 0)
        ce = cross_entropy(student_logits, safe_targets, reduction="none") * valid
        loss = loss + (1.0 - alpha) * (mx.sum(ce) / denom)
    return loss


def _mlx_distill_loss(model, ids, labels, teacher_logits, alpha, temperature):
    import mlx.core as mx

    student_logits = _mlx_logits(model, ids).astype(mx.float32)
    return _mlx_distill_from_logits(student_logits, labels, teacher_logits, alpha, temperature)


def _batch_prompt_lengths(labels) -> list[int]:
    lengths = []
    for row in labels.tolist():
        idx = next((i for i, val in enumerate(row) if val != -100), len(row))
        lengths.append(idx)
    return lengths


def _run_window_teacher(model, ids, prompt_lengths: list[int]):
    import mlx.core as mx

    ctrl = model._window_controller
    try:
        if getattr(model, "max_batch_size", None) == 1 and ids.shape[0] > 1:
            logits_rows = []
            merged_routes = {}
            for i in range(ids.shape[0]):
                ctrl.reset_sequence_teacher([prompt_lengths[i]])
                row_logits = model.logits_from_hidden(
                    model.hidden_states(ids[i : i + 1], is_causal=True)[:, :-1]
                ).astype(mx.float32)
                logits_rows.append(row_logits)
                for layer, passes in ctrl.teacher_routes.items():
                    joined = [c[0] if len(c) == 1 else mx.concatenate(c, axis=1) for c in passes]
                    per_pass = merged_routes.setdefault(layer, [[] for _ in joined])
                    for p_idx, arr in enumerate(joined):
                        per_pass[p_idx].append(arr)
            routes = {
                layer: [mx.concatenate(chunks, axis=0) for chunks in passes]
                for layer, passes in merged_routes.items()
            }
            return mx.concatenate(logits_rows, axis=0), routes
        ctrl.reset_sequence_teacher(prompt_lengths)
        logits = _mlx_logits(model, ids).astype(mx.float32)
        routes = {
            layer: [c[0] if len(c) == 1 else mx.concatenate(c, axis=1) for c in passes]
            for layer, passes in ctrl.teacher_routes.items()
        }
        return logits, routes
    finally:
        ctrl.clear_sequence()


def _mlx_window_distill_loss(model, ids, labels, teacher_logits, teacher_routes,
                             prompt_lengths: list[int], alpha: float,
                             temperature: float, cov_weight: float, window_size: int):
    import mlx.core as mx
    from telos.models.window_routing import compute_window_coverage_loss

    ctrl = model._window_controller
    try:
        if getattr(model, "max_batch_size", None) == 1 and ids.shape[0] > 1:
            logits_rows = []
            cov_losses = []
            for i in range(ids.shape[0]):
                ctrl.reset_sequence_student(window_size, [prompt_lengths[i]])
                logits_rows.append(
                    model.logits_from_hidden(model.hidden_states(ids[i : i + 1], is_causal=True)[:, :-1]).astype(mx.float32)
                )
                row_routes = {
                    layer: [arr[i : i + 1] for arr in passes]
                    for layer, passes in teacher_routes.items()
                }
                cov_losses.append(
                    compute_window_coverage_loss(ctrl, row_routes, [prompt_lengths[i]], labels[i : i + 1] != -100)
                )
            student_logits = mx.concatenate(logits_rows, axis=0)
            cov_loss = sum(cov_losses) / max(1, len(cov_losses))
        else:
            ctrl.reset_sequence_student(window_size, prompt_lengths)
            student_logits = _mlx_logits(model, ids).astype(mx.float32)
            cov_loss = compute_window_coverage_loss(ctrl, teacher_routes, prompt_lengths, labels != -100)
        return _mlx_distill_from_logits(student_logits, labels, teacher_logits, alpha, temperature) + cov_weight * cov_loss
    finally:
        ctrl.clear_sequence()


def _has_quantized_weights(model) -> bool:
    import mlx.nn as nn

    return any(isinstance(layer, nn.QuantizedLinear) or hasattr(layer, "packed")
               for _, layer in model.named_modules())


def _load_mlx_compatible(checkpoint_path: Path, *, max_length: int | None = None,
                         memory_budget_mib: int | None = None, memory_guard=None):
    if memory_guard is not None and checkpoint_path.suffix in {".pt", ".bin"}:
        raise ValueError("Budgeted MLX post-training requires Safetensors weights for preflight")
    cfg = _checkpoint_config(checkpoint_path)
    is_moe = cfg.get("model_type") in EXTERNAL_MLX_MOE_ARCHITECTURES
    if memory_guard is not None:
        memory_guard.check(force=True)
    model, backend, vocab_size, _ = load_checkpoint(
        checkpoint_path,
        device="mlx",
        context_length=(max_length if is_moe and max_length is not None else None),
        memory_budget_mib=memory_budget_mib,
        _memory_guard=memory_guard,
    )
    if memory_guard is not None:
        memory_guard.check(force=True)
    return model, backend, vocab_size


def _to_mlx_causal_model(source_model, source_backend, checkpoint_path, precision):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from telos.models import MLXTelosTransformer

    if source_backend == "mlx":
        model = source_model
    else:
        config = source_model.config
        model = MLXTelosTransformer(
            vocab_size=config.vocab_size, d_model=config.d_model,
            n_layers=config.n_layers, n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads, tied_embeddings=config.tied_embeddings,
            is_causal=True, use_reliability_head=config.use_reliability_head,
            precision="float32",
        )
        state = source_model.state_dict()
        if checkpoint_path.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(checkpoint_path), device="cpu")
            if "model_state_dict" in state:
                state = state["model_state_dict"]
        weights = _mlx_parameters_from_pytorch(state)
        expected = {name for name, _ in tree_flatten(model.parameters())}
        missing = expected - weights.keys()
        if missing:
            raise ValueError(f"PyTorch checkpoint is missing MLX model parameters: {sorted(missing)[:8]}")
        model.load_weights(list(weights.items()), strict=False)
    model.is_causal = True
    if precision == "fp16":
        raise ValueError("MLX post-training supports auto, float32 or bf16 precision")
    if precision != "auto" and not _has_quantized_weights(model):
        model.set_dtype(mx.bfloat16 if precision == "bf16" else mx.float32)
    mx.eval(model.parameters())
    return model


def _posttrain_mlx(source_model, source_backend, checkpoint_path, source_config, records, tokenizer,
                   out_dir, *, method, max_steps, batch_size, learning_rate, beta,
                   max_length, save_every, seed, resume=None, options=None,
                   memory_budget_mib=None, memory_guard=None):
    import mlx.core as mx
    import mlx.optimizers as optim
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    is_external = source_config.get("model_type") in EXTERNAL_MLX_ARCHITECTURES
    if is_external and options["finetune"] == "full":
        raise ValueError("External MLX checkpoints require --finetune lora or qlora")
    model = _to_mlx_causal_model(source_model, source_backend, checkpoint_path, options["precision"])
    prev_cache_limit = None
    if memory_guard is None and getattr(model, "weight_storage", None) == "ssd_experts":
        prev_cache_limit = mx.set_cache_limit(128 * 2**20)

    _seed_host_rng(seed)
    mx.random.seed(seed)
    _apply_adapters(model, options, "mlx")
    window_cfg = options.get("window")
    if window_cfg:
        from telos.models.window_routing import init_window_adapters

        init_window_adapters(
            model,
            selector_rank=window_cfg["selector_rank"],
            selector_alpha=window_cfg["selector_alpha"],
            token_router_rank=window_cfg["token_router_rank"],
            token_scale=window_cfg["token_router_scale"],
            router_training=window_cfg.get("router_training", "adapter"),
        )
    # Rollouts and policy scoring share the same dropout-free distribution.
    model.train(method != "grpo")
    distill = options.get("distill")
    need_ref = method in {"dpo", "distill"} or (method == "grpo" and beta)
    explicit_teacher = bool(distill and distill["teacher"])
    use_lora_base_ref = need_ref and not explicit_teacher and options["finetune"] in {"lora", "qlora"}
    if explicit_teacher:
        teacher_path = Path(distill["teacher"])
        t_model, t_backend, _ = _load_mlx_compatible(
            teacher_path, max_length=max_length, memory_budget_mib=memory_budget_mib, memory_guard=memory_guard,
        )
        reference = _to_mlx_causal_model(t_model, t_backend, teacher_path, options["precision"])
        if reference.vocab_size != model.vocab_size:
            raise ValueError(f"Teacher vocab size {reference.vocab_size} does not match student {model.vocab_size}")
        reference.freeze()
    else:
        reference = copy.deepcopy(model) if (need_ref and not use_lora_base_ref) else None
    if reference is not None:
        reference.eval()
    optimizer = optim.AdamW(learning_rate=learning_rate)
    mx.random.seed(seed)
    master_params = None
    if any(value.dtype == mx.bfloat16 for _, value in tree_flatten(model.trainable_parameters())):
        master_params = tree_map(lambda value: value.astype(mx.float32), model.trainable_parameters())
        optimizer.master_params = master_params
    randomizer = random.Random(seed)
    session = PosttrainResume(resume, 'mlx', records, tokenizer,
        dict(method=method, max_steps=max_steps, batch_size=batch_size, learning_rate=learning_rate,
             beta=beta, max_length=max_length, seed=seed, options=options),
        trainable_only=is_external)
    session.restore(model, optimizer, reference, randomizer)
    master_params = getattr(optimizer, 'master_params', master_params)
    final_path = out_dir / ("model.adapter.safetensors" if is_external else "model.safetensors")
    if final_path.resolve() == checkpoint_path.resolve():
        raise ValueError("Output checkpoint must not overwrite the starting checkpoint")
    if resume is None and (final_path.exists() or any(out_dir.glob("checkpoint_step_*.safetensors"))):
        raise FileExistsError(f"Output directory already contains MLX checkpoints: {out_dir}")

    def save(step, final=False):
        if memory_guard is not None:
            memory_guard.check(force=True)
        step_name = f"checkpoint_step_{step}.adapter.safetensors" if is_external else f"checkpoint_step_{step}.safetensors"
        path = final_path if final else out_dir / step_name
        tokenizer_file = export_checkpoint_tokenizer(out_dir, tokenizer)
        mx.eval(model.parameters(), optimizer.state)
        from telos.training.checkpoint import atomic_write
        from .mlx_adapters import merged_weights, adapter_weights
        if not is_external:
            atomic_write(path, lambda tmp: mx.save_safetensors(tmp, dict(merged_weights(model))))
        if options["finetune"] != "full":
            adapter_path = path if is_external else path.with_suffix(".adapter.safetensors")
            atomic_write(adapter_path, lambda tmp: mx.save_safetensors(tmp, dict(adapter_weights(model))))
            adapter_path.with_suffix(".json").write_text(json.dumps(options, indent=2))
        session.save(path.with_suffix('.resume.npz'), model, optimizer, step, reference, randomizer)
        cfg = copy.deepcopy(source_config)
        if not is_external:
            cfg.setdefault("model", {}).update({
                "vocab_size": model.vocab_size, "d_model": model.d_model,
                "n_layers": len(model.layers), "n_heads": model.layers[0].n_heads,
                "n_kv_heads": model.layers[0].n_kv_heads,
                "max_seq_len": int(source_config.get("model", {}).get("max_seq_len", max_length)),
                "tied_embeddings": model.tied_embeddings,
                "is_causal": True, "use_reliability_head": model.use_reliability_head,
            })
            cfg["paradigm"] = "ar"
        else:
            for extra in ("generation_config.json", "tokenizer_config.json"):
                src_extra = checkpoint_path.parent / extra
                dst_extra = out_dir / extra
                if src_extra.is_file() and not dst_extra.exists():
                    atomic_write(dst_extra, lambda tmp, data=src_extra.read_bytes(): Path(tmp).write_bytes(data))
        cfg["data"] = {**(cfg.get("data") or {}), "tokenizer": tokenizer_file}
        posttrain_info = {
            "method": method, "source_checkpoint": str(checkpoint_path),
            "step": step, "backend": "mlx", "options": options,
        }
        if is_external:
            posttrain_info["adapter"] = path.name
        if window_cfg:
            posttrain_info["window_size"] = window_cfg["window_size"]
        cfg["posttrain"] = posttrain_info
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        return path

    rl = options.get("grpo")
    if rl:
        special_ids = _special_token_ids(tokenizer, checkpoint_path, source_config) if is_external else None
        prepared, eos, pad = grpo.prepare_prompts(
            records, tokenizer, max_length, rl["max_new_tokens"], special_ids=special_ids,
        )
        # As below: the longest prompt and its answer, not a downloaded model's whole context.
        longest = max((len(prefix) for _, prefix in prepared), default=0) + rl["max_new_tokens"]
        max_length = min(max_length, -(-longest // 64) * 64)
        reward = grpo.reward_function(rl["reward"])
    else:
        special_ids = _special_token_ids(tokenizer, checkpoint_path, source_config)
        prepared = _prepare_records(records, tokenizer, max_length, method, special_ids=special_ids)
        # Fixed-width batches pad to max_length. For a downloaded model that is its whole
        # context (40K tokens and more), far past any example, so pad to the longest
        # example instead, rounded up so the compiled step still sees one shape.
        longest = max((len(row["_" + key][0]) for row in prepared for key in ("response", "chosen", "rejected")
                       if "_" + key in row), default=0)
        if longest:
            max_length = min(max_length, -(-longest // 64) * 64)
    fixed = options["padding"] != "batch"
    from .mlx_batches import collate_mlx, ReferenceScores
    if method == "dpo":
        for index, row in enumerate(prepared):
            for response in ("chosen", "rejected"):
                # Encoding is immutable within this invocation; a row identity
                # avoids duplicating long token/label tuples for the cache.
                row["_" + response + "_key"] = (index, response)

    def dpo_loss(active_model, ids, labels, ref_chosen, ref_rejected):
        c_logps, r_logps = mx.split(_mlx_logps(active_model, ids, labels), 2)
        return _mlx_preference_loss(c_logps, r_logps, ref_chosen, ref_rejected, beta)

    def sample_prefill(prompt_ids, group_size):
        hidden, cache = model.hidden_states_with_cache(mx.array(prompt_ids), is_causal=True)
        logits = model.logits_from_hidden(hidden[:, -1, :]).astype(mx.float32)
        logsumexp = mx.logsumexp(logits, axis=-1)
        if group_size > 1:
            logits = mx.repeat(logits, group_size, axis=0)
            logsumexp = mx.repeat(logsumexp, group_size, axis=0)
            cache = [(mx.repeat(k, group_size, axis=0), mx.repeat(v, group_size, axis=0)) for k, v in cache]
        tokens = mx.random.categorical(logits)
        chosen = mx.take_along_axis(logits, tokens[:, None], axis=-1).squeeze(-1)
        logps = chosen - logsumexp
        mx.eval(tokens, logps, cache)
        return tokens.tolist(), logps.tolist(), cache

    def sample_decode(step_ids, cache):
        hidden, cache = model.hidden_states_with_cache(mx.array(step_ids), kv_cache=cache, is_causal=True)
        logits = model.logits_from_hidden(hidden[:, -1, :]).astype(mx.float32)
        tokens = mx.random.categorical(logits)
        chosen = mx.take_along_axis(logits, tokens[:, None], axis=-1).squeeze(-1)
        logps = chosen - mx.logsumexp(logits, axis=-1)
        mx.eval(tokens, logps, cache)
        return tokens.tolist(), logps.tolist(), cache

    def slice_cache(cache, keep_rows):
        idx = mx.array(keep_rows, dtype=mx.int32)
        return [(k[idx], v[idx]) for k, v in cache]

    def sample_external(ids, positions):
        hidden = model.hidden_states(mx.array(ids), is_causal=True)
        selected = hidden[mx.arange(len(positions)), mx.array(positions)]
        logits = model.logits_from_hidden(selected).astype(mx.float32)
        tokens = mx.random.categorical(logits)
        chosen = mx.take_along_axis(logits, tokens[:, None], axis=-1).squeeze(-1)
        logps = chosen - mx.logsumexp(logits, axis=-1)
        mx.eval(tokens, logps)
        return tokens.tolist(), logps.tolist()

    def distill_loss(active_model, ids, labels, teacher_logits, teacher_routes=None, prompt_lengths=None):
        if window_cfg is not None:
            return _mlx_window_distill_loss(
                active_model, ids, labels, teacher_logits, teacher_routes, prompt_lengths,
                distill["alpha"], distill["temperature"],
                window_cfg["cov_weight"], window_cfg["window_size"],
            )
        return _mlx_distill_loss(active_model, ids, labels, teacher_logits,
                                 distill["alpha"], distill["temperature"])

    def grpo_loss(active_model, ids, labels, old, ref, advantages):
        policy = _mlx_token_logps(active_model, ids, labels)
        return grpo.mlx_loss(policy, old, ref, labels, advantages, beta, rl["clip_epsilon"])

    objective = resolve_callable(options["objective"], "objective") if "objective" in options else None

    def sft_loss(active_model, ids, labels):
        if objective is not None:
            return objective(_mlx_logits(active_model, ids).astype(mx.float32), labels[:, 1:])
        return _mlx_loss(active_model, ids, labels)

    response_only = options.get("response_only_sft", False)
    if response_only and not all(hasattr(model, name) for name in ("hidden_states", "logits_from_hidden")):
        raise ValueError("Response-only projection requires a model exposing hidden states and a logits head")
    loss_fn = {"sft": sft_loss, "dpo": dpo_loss, "distill": distill_loss, "grpo": grpo_loss}[method]
    value_and_grad = nn.value_and_grad(model, _mlx_response_only_loss if response_only else loss_fn)
    optimizer.init(master_params if master_params is not None else model.trainable_parameters())
    state = [model.state, optimizer.state, mx.random.state]
    if master_params is not None:
        state.append(master_params)

    use_ssd_segmented = (
        getattr(model, "weight_storage", None) == "ssd_experts"
        and hasattr(model, "ssd_loss_and_grad")
        and method in {"sft", "distill"}
    )

    if response_only and use_ssd_segmented:
        raise ValueError("Response-only projection is unavailable for SSD-segmented post-training")

    def _ssd_step_loss_and_grad(*args):
        from telos.models.window_routing import add_grad_trees, zero_grad_tree
        from telos.training.mlx_losses import cross_entropy

        if method == "sft":
            ids, labels = args
            t_logits = t_routes = prompt_lens = None
        else:
            ids, labels = args[0], args[1]
            t_logits = args[2]
            t_routes = args[3] if len(args) > 3 else None
            prompt_lens = args[4] if len(args) > 4 else None

        def _row_fn(row_labels, row_tlog):
            def _fn(logits):
                targets = row_labels[:, 1:]
                valid = (targets != -100).astype(mx.float32)
                if method == "sft":
                    if objective is not None:
                        return objective(logits.astype(mx.float32), targets)
                    denom = mx.maximum(mx.sum(valid), 1.0)
                    ce = cross_entropy(logits, mx.maximum(targets, 0), reduction="none") * valid
                    return mx.sum(ce) / denom
                return _mlx_distill_from_logits(
                    logits.astype(mx.float32), row_labels, row_tlog, distill["alpha"], distill["temperature"],
                )
            return _fn

        if getattr(model, "max_batch_size", None) == 1 and ids.shape[0] > 1:
            total_valid = float(mx.maximum(mx.sum((labels[:, 1:] != -100).astype(mx.float32)), 1.0).item())
            total_loss = mx.array(0.0, dtype=mx.float32)
            accum = zero_grad_tree(model.trainable_parameters())
            for i in range(ids.shape[0]):
                row_lbl = labels[i : i + 1]
                row_valid = float(mx.sum((row_lbl[:, 1:] != -100).astype(mx.float32)).item())
                if row_valid <= 0.0:
                    continue
                weight = row_valid / total_valid
                row_tlog = None if t_logits is None else t_logits[i : i + 1]
                row_routes = (None if t_routes is None else
                              {layer: [arr[i : i + 1] for arr in passes] for layer, passes in t_routes.items()})
                row_pl = None if prompt_lens is None else [prompt_lens[i]]
                r_loss, r_grad = model.ssd_loss_and_grad(
                    ids[i : i + 1],
                    _row_fn(row_lbl, row_tlog),
                    teacher_routes=row_routes,
                    prompt_lengths=row_pl,
                    response_mask=row_lbl != -100,
                    window_size=window_cfg["window_size"] if window_cfg else None,
                    cov_weight=window_cfg["cov_weight"] if window_cfg else 0.0,
                )
                total_loss = total_loss + weight * r_loss
                accum = add_grad_trees(accum, tree_map(lambda v: v * weight, r_grad))
            return total_loss, accum

        return model.ssd_loss_and_grad(
            ids,
            _row_fn(labels, t_logits),
            teacher_routes=t_routes,
            prompt_lengths=prompt_lens,
            response_mask=labels != -100,
            window_size=window_cfg["window_size"] if window_cfg else None,
            cov_weight=window_cfg["cov_weight"] if window_cfg else 0.0,
        )

    grad_accum = int(options.get("grad_accum", 1))
    should_clip = bool(rl or grad_accum > 1 or window_cfg is not None)

    def _apply_grads(grads):
        if should_clip:
            grads, _ = optim.clip_grad_norm(grads, 1.0)
        if master_params is not None:
            master_params.update(optimizer.apply_gradients(grads, master_params))
            model.update(tree_map(lambda value: value.astype(mx.bfloat16), master_params))
        else:
            optimizer.update(model, grads)

    def update(*args):
        loss, grads = _ssd_step_loss_and_grad(*args) if use_ssd_segmented else value_and_grad(model, *args)
        _apply_grads(grads)
        return loss

    can_compile = options["compile_step"] and getattr(model, "weight_storage", None) is None and grad_accum == 1
    step_fn = mx.compile(update, inputs=state, outputs=state) if can_compile else update
    ref_cache = ReferenceScores(
        options["reference_cache_size"] if options["cache_reference"] else 0, batch_size)

    def _microbatch_inputs(micro_batch):
        rows = _response_rows(micro_batch, "response") if method in {"sft", "distill"} else (
            _response_rows(micro_batch, "chosen") + _response_rows(micro_batch, "rejected"))
        ids, labels = collate_mlx(rows, max_length, fixed=fixed)
        if method == "sft":
            if response_only:
                from .mlx_batches import response_projection_rows

                return (ids, *response_projection_rows(rows, ids.shape[1]))
            return (ids, labels)
        if method == "distill":
            if window_cfg is not None:
                prompt_lengths = _batch_prompt_lengths(labels)
                if reference is not None:
                    if not hasattr(reference, "_window_controller"):
                        raise ValueError("Window-pinned distillation requires a MoE teacher when --teacher is provided")
                    with _expert_request(reference):
                        teacher_logits, teacher_routes = _run_window_teacher(reference, ids, prompt_lengths)
                        teacher_logits = mx.stop_gradient(teacher_logits)
                        mx.eval(teacher_logits, teacher_routes)
                else:
                    from .mlx_adapters import disable_lora_adapters
                    with _expert_request(model), disable_lora_adapters(model):
                        teacher_logits, teacher_routes = _run_window_teacher(model, ids, prompt_lengths)
                        teacher_logits = mx.stop_gradient(teacher_logits)
                        mx.eval(teacher_logits, teacher_routes)
                return (ids, labels, teacher_logits, teacher_routes, prompt_lengths)
            if reference is not None:
                with _expert_request(reference):
                    teacher_logits = mx.stop_gradient(_mlx_logits(reference, ids).astype(mx.float32))
                    mx.eval(teacher_logits)
            else:
                from .mlx_adapters import disable_lora_adapters
                with _expert_request(model), disable_lora_adapters(model):
                    teacher_logits = mx.stop_gradient(_mlx_logits(model, ids).astype(mx.float32))
                    mx.eval(teacher_logits)
            return (ids, labels, teacher_logits)
        for item, key in zip(rows, [row["_chosen_key"] for row in micro_batch] +
                                  [row["_rejected_key"] for row in micro_batch]):
            item["_reference_key"] = key
        def _compute_mlx_ref():
            if reference is not None:
                with _expert_request(reference):
                    ref_scores = _mlx_logps(reference, ids, labels)
                    mx.eval(ref_scores)
                    return ref_scores
            from .mlx_adapters import disable_lora_adapters
            with _expert_request(model), disable_lora_adapters(model):
                ref_scores = mx.stop_gradient(_mlx_logps(model, ids, labels))
                mx.eval(ref_scores)
                return ref_scores
        ref = ref_cache.get(rows, ids.shape[1], _compute_mlx_ref)
        ref_c, ref_r = mx.split(ref, 2)
        return (ids, labels, ref_c, ref_r)

    try:
        for step in range(session.step + 1, max_steps + 1):
            if memory_guard is not None:
                memory_guard.check(force=True)
            metrics = ""
            if rl:
                batch = randomizer.choices(prepared, k=batch_size)
                rollout_args = (batch, tokenizer, eos, pad, rl["group_size"], rl["max_new_tokens"])
                if is_external:
                    rollout = grpo.collect_rollouts(*rollout_args, sample_external, reward)
                else:
                    rollout = grpo.collect_rollouts_cached(
                        *rollout_args, sample_prefill, sample_decode, slice_cache, reward,
                    )
                rows, action_logps, advantages, mean_reward, uniform = rollout
                ids, labels = collate_mlx(rows, max_length, fixed=fixed)
                old = mx.array(grpo.collate_old_logps(rows, action_logps, ids.shape[1]))
                if reference is not None:
                    ref = _mlx_token_logps(reference, ids, labels)
                elif use_lora_base_ref:
                    from .mlx_adapters import disable_lora_adapters
                    with disable_lora_adapters(model):
                        ref = mx.stop_gradient(_mlx_token_logps(model, ids, labels))
                else:
                    ref = old
                advantages = mx.array(advantages)
                mx.eval(old, ref, advantages)
                if beta == 0 and uniform >= 1.0:
                    loss = mx.array(0.0, dtype=mx.float32)
                else:
                    for _ in range(rl["policy_updates"]):
                        loss = step_fn(ids, labels, old, ref, advantages)
                        mx.eval(model.trainable_parameters(), optimizer.state, loss,
                                master_params if master_params is not None else [])
                metrics = f" reward={mean_reward:.4g} uniform_groups={uniform:.1%}"
            elif grad_accum == 1:
                batch = randomizer.choices(prepared, k=batch_size)
                call_args = _microbatch_inputs(batch)
                with _expert_request(model):
                    loss = step_fn(*call_args)
                    mx.eval(model.trainable_parameters(), optimizer.state, loss,
                            master_params if master_params is not None else [])
            else:
                from telos.models.window_routing import add_grad_trees

                accum_grads = None
                loss_sum = mx.array(0.0, dtype=mx.float32)
                for _ in range(grad_accum):
                    batch = randomizer.choices(prepared, k=batch_size)
                    call_args = _microbatch_inputs(batch)
                    with _expert_request(model):
                        m_loss, m_grads = (_ssd_step_loss_and_grad(*call_args)
                                           if use_ssd_segmented else value_and_grad(model, *call_args))
                    accum_grads = m_grads if accum_grads is None else add_grad_trees(accum_grads, m_grads)
                    loss_sum = loss_sum + m_loss
                    mx.eval(loss_sum, accum_grads)
                inv_accum = 1.0 / grad_accum
                loss = loss_sum * inv_accum
                scaled_grads = tree_map(lambda value: value * inv_accum, accum_grads)
                _apply_grads(scaled_grads)
                mx.eval(model.trainable_parameters(), optimizer.state, loss,
                        master_params if master_params is not None else [])
            if memory_guard is not None:
                memory_guard.check(force=True)
            if step == 1 or step % 10 == 0 or step == max_steps:
                print(f"[{method.upper()}/MLX] step {step}/{max_steps} loss={loss.item():.4f}{metrics}", flush=True)
            if save_every and step % save_every == 0 and step != max_steps:
                save(step)
        result = save(max_steps, final=True)
        print(f"Saved MLX post-trained checkpoint: {result}", flush=True)
        return result
    finally:
        if prev_cache_limit is not None:
            mx.set_cache_limit(prev_cache_limit)


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _xla_topology(runtime, expected_devices="auto"):
    """Resolve XLA rank identity without defaulting errors to process zero."""
    rank = int(runtime.global_ordinal())
    device_count = int(runtime.global_runtime_device_count())
    process_count = int(runtime.world_size())
    if device_count < 1 or process_count < 1 or not 0 <= rank < device_count:
        raise RuntimeError(
            f"Invalid PyTorch/XLA topology: rank={rank}, devices={device_count}, processes={process_count}"
        )
    if expected_devices != "auto" and int(expected_devices) != device_count:
        raise RuntimeError(
            f"Requested {expected_devices} XLA devices but runtime exposes {device_count}; refusing partial-rank training"
        )
    return rank, device_count, process_count


def _xla_posttrain_worker(index, arguments):
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr

    rank, world_size, process_world = _xla_topology(xr, arguments["devices"])
    _seed_host_rng(arguments["seed"] + rank)
    torch.manual_seed(arguments["seed"] + rank)
    xm.set_rng_state(arguments["seed"] + rank)
    device = xm.xla_device()
    checkpoint_path = Path(arguments["checkpoint"])
    source_config = _checkpoint_config(checkpoint_path)
    model, backend, _ = load_model_from_checkpoint(checkpoint_path)
    if backend != "pytorch":
        raise ValueError("XLA post-training requires a native PyTorch checkpoint")
    model_config = source_config.get("model", source_config)
    model.config.max_seq_len = int(model_config.get("max_seq_len", model_config.get("seq_len", model.config.max_seq_len)))
    model.config.is_causal = True
    options = arguments["options"]
    # Every rank must start with identical LoRA factors before reducing gradients.
    torch.manual_seed(arguments["seed"])
    _apply_adapters(model, options, "xla")
    torch.manual_seed(arguments["seed"] + rank)
    model.to(device)
    amp_dtype = _torch_precision(device, options["precision"])
    model.train()
    distill = options.get("distill")
    reference = None
    if arguments["method"] in {"dpo", "distill"}:
        if distill and distill["teacher"]:
            t_path = Path(distill["teacher"])
            reference, t_backend, _ = load_model_from_checkpoint(t_path)
            if t_backend != "pytorch":
                raise ValueError("XLA distillation teacher must be a native PyTorch checkpoint")
            reference.config.max_seq_len = model.config.max_seq_len
            reference.config.is_causal = True
            reference.to(device).eval()
        else:
            reference = copy.deepcopy(model).eval()
    if reference is not None:
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=arguments["learning_rate"])
    tokenizer = load_tokenizer(arguments["tokenizer"])
    records = _read_records(arguments["data"], arguments["method"])
    randomizer = random.Random(arguments["seed"])
    max_length = min(arguments["max_length"], model.config.max_seq_len)
    batch_size = arguments["batch_size"]
    out_dir = Path(arguments["output"])
    session = PosttrainResume(arguments.get('resume'), 'xla', records, tokenizer,
        {k: arguments[k] for k in ('method', 'max_steps', 'batch_size', 'learning_rate', 'beta', 'max_length', 'seed', 'options')},
        rank=rank, world_size=world_size)
    session.restore(model, optimizer, reference, randomizer)
    output_collision = False
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        output_collision = not arguments.get("resume") and ((out_dir / "checkpoint_final.pt").exists() or any(out_dir.glob("checkpoint_step_*.pt")))
    collision = xm.mesh_reduce("telos_posttrain_output_collision", output_collision, any)
    if collision:
        raise FileExistsError(f"Output directory already contains checkpoints: {out_dir}")
    xm.rendezvous("telos_posttrain_output_ready")

    def save(step, final=False):
        xm.mark_step()
        xm.rendezvous(f"telos_posttrain_save_{step}_start")
        if rank == 0:
            config = copy.deepcopy(source_config)
            config["data"] = {**(config.get("data") or {}),
                              "tokenizer": export_checkpoint_tokenizer(out_dir, tokenizer)}
            config.setdefault("model", {}).update({
                "vocab_size": model.config.vocab_size, "d_model": model.config.d_model,
                "n_layers": model.config.n_layers, "n_heads": model.config.n_heads,
                "n_kv_heads": model.config.n_kv_heads,
                "max_seq_len": model.config.max_seq_len, "is_causal": True,
                "packed_projections": model.config.packed_projections,
                "use_reliability_head": model.reliability_head is not None,
            })
            config["paradigm"] = "ar"
            config["posttrain"] = {
                "method": arguments["method"], "backend": "xla", "world_size": world_size,
                "process_world_size": process_world, "step": step,
            }
            path = out_dir / ("checkpoint_final.pt" if final else f"checkpoint_step_{step}.pt")
            _atomic_torch_save({
                "global_step": step,
                "model_state_dict": _export_torch(model),
                "optimizer_state_dict": _to_cpu(optimizer.state_dict()),
                "config": config,
            }, path)
            _save_torch_adapter(model, path, options)
            (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
            print(f"Saved XLA post-trained checkpoint: {path}", flush=True)
        resume_path = out_dir / ("checkpoint_final.resume.pt" if final else f"checkpoint_step_{step}.resume.pt")
        session.save(resume_path, model, optimizer, step, reference, randomizer)
        xm.rendezvous(f"telos_posttrain_save_{step}_done")

    prepared = _prepare_records(records, tokenizer, max_length, arguments["method"])
    ref_cache = {}
    grad_accum = int(options.get("grad_accum", 1))
    for step in range(session.step + 1, arguments["max_steps"] + 1):
        xm.set_rng_state(arguments["seed"] + step * world_size + rank)
        optimizer.zero_grad(set_to_none=True)
        method = arguments["method"]
        total_loss = None
        for _ in range(grad_accum):
            global_batch = randomizer.choices(prepared, k=batch_size * world_size)
            local_batch = global_batch[rank * batch_size:(rank + 1) * batch_size]
            rows = _response_rows(local_batch, "response") if method in {"sft", "distill"} else (
                _response_rows(local_batch, "chosen") + _response_rows(local_batch, "rejected"))
            ids, labels = _collate(rows, tokenizer, max_length, device, fixed=True)
            with _autocast(device, amp_dtype):
                if method == "sft":
                    logits = model(ids, mask_override=True, next_token_only=True).float()
                    loss = _sft_loss(logits, labels, device, world_size)
                elif method == "distill":
                    with torch.no_grad():
                        teacher_logits = reference(ids, mask_override=True, next_token_only=True).float()
                    student_logits = model(ids, mask_override=True, next_token_only=True).float()
                    loss = _torch_distill_loss(
                        student_logits, teacher_logits, labels, device, world_size,
                        distill["alpha"], distill["temperature"],
                    )
                else:
                    key = tuple(tuple(row["_encoded"][0]) + tuple(row["_encoded"][1]) for row in rows)
                    if not options["cache_reference"] or key not in ref_cache:
                        with torch.no_grad():
                            ref = _sequence_logps(reference, ids, labels)
                        # Materialize outside the policy graph, avoiding its recomputation.
                        xm.mark_step()
                        if options["cache_reference"] and len(ref_cache) < options["reference_cache_size"]:
                            ref_cache[key] = ref.detach()
                    else:
                        ref = ref_cache[key]
                    policy = _sequence_logps(model, ids, labels)
                    ref_c, ref_r = ref.chunk(2)
                    pi_c, pi_r = policy.chunk(2)
                    loss = -F.logsigmoid(arguments["beta"] * ((pi_c - pi_r) - (ref_c - ref_r))).mean()
            scaled = loss / grad_accum
            scaled.backward()
            total_loss = scaled.detach() if total_loss is None else total_loss + scaled.detach()
        loss = total_loss
        xm.reduce_gradients(optimizer)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        log_step = step == 1 or step % 10 == 0 or step == arguments["max_steps"]
        if log_step:
            # Identical collective order on every rank; no host loss read on other updates.
            mean_loss = xm.all_reduce(xm.REDUCE_SUM, loss.detach()) / world_size
        xm.mark_step()
        if log_step:
            mean_loss_value = mean_loss.item()
            if rank == 0:
                print(f"[{method.upper()}/XLA] step {step}/{arguments['max_steps']} loss={mean_loss_value:.4f} ranks={world_size}", flush=True)
        if arguments["save_every"] and step % arguments["save_every"] == 0 and step != arguments["max_steps"]:
            save(step)
    save(arguments["max_steps"], final=True)


def _posttrain_xla(arguments):
    # Always launch the complete XLA runtime. Each worker validates its ordinal;
    # there is no rank-zero fallback if runtime identity cannot be read.
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    from telos.training.xla_utils import clean_tpu_environment
    clean_tpu_environment()
    import torch_xla
    if hasattr(torch_xla, "launch"):
        torch_xla.launch(_xla_posttrain_worker, args=(arguments,))
    else:
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(_xla_posttrain_worker, args=(arguments,), nprocs=None)
    return Path(arguments["output"]) / "checkpoint_final.pt"


_EXTERNAL_TORCH_EXTRA = frozenset({
    "qwen3_5",
    "qwen3_5_text",
})
EXTERNAL_TORCH_ARCHITECTURES = EXTERNAL_MLX_ARCHITECTURES | _EXTERNAL_TORCH_EXTRA


def _load_external_hf_torch(checkpoint_dir: Path, source_config: dict, precision: str,
                            device: torch.device, *, factory=None, quantize_on_cpu=False):
    return load_hf_causal(
        checkpoint_dir, source_config, torch.device("cpu") if quantize_on_cpu else device,
        dtype=_torch_precision(device, precision) or torch.float32,
        allow_vision_text=source_config.get("model_type") in EXTERNAL_TORCH_ARCHITECTURES, factory=factory,
    )


def _hf_token_logps(model, input_ids, labels, attention_mask):
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1].float()
    targets = labels[:, 1:]
    logps = -F.cross_entropy(
        logits.transpose(1, 2), targets, ignore_index=-100, reduction="none",
    )
    return logps


def _hf_sequence_logps(model, input_ids, labels, attention_mask):
    return _hf_token_logps(model, input_ids, labels, attention_mask).sum(dim=-1)


def _external_grpo_update(model, optimizer, trainable, batch, tokenizer, special_ids,
                          reward, settings, max_length, device, beta, *, select_policy_loss=None):
    from .adapters import disable_lora_adapters

    _, eos, pad = special_ids

    @torch.no_grad()
    def sample(ids, positions):
        input_ids = torch.as_tensor(ids, device=device)
        indices = torch.as_tensor(positions, device=device)
        mask = torch.arange(input_ids.shape[1], device=device)[None, :] <= indices[:, None]
        logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
        logps = logits[torch.arange(input_ids.shape[0], device=device), indices].float().log_softmax(-1)
        tokens = torch.multinomial(logps.exp(), 1)
        return tokens.squeeze(-1).tolist(), logps.gather(-1, tokens).squeeze(-1).tolist()

    rollout = None
    if settings["external_cache"]:
        rollout = _hf_cached_rollout(model, batch, tokenizer, eos, pad, settings, reward, device)
    if rollout is None:
        rollout = grpo.collect_rollouts(
            batch, tokenizer, eos, pad, settings["group_size"], settings["max_new_tokens"], sample, reward,
        )
    rows, action_logps, advantages, mean_reward, uniform = rollout
    ids, labels, mask = _external_batch(rows, tokenizer, max_length, device, fixed=settings["fixed"])
    old = torch.as_tensor(grpo.collate_old_logps(rows, action_logps, ids.shape[1]), device=device)
    advantages = torch.as_tensor(advantages, device=device)
    with torch.no_grad(), disable_lora_adapters(model):
        reference = _hf_token_logps(model, ids, labels, mask) if beta else old
    loss = old.new_zeros(())
    if beta or uniform < 1:
        def policy_loss(ids, labels, mask, old, reference, advantages):
            policy = _hf_token_logps(model, ids, labels, mask)
            return grpo.torch_loss(policy, old, reference, labels, advantages, beta, settings["clip_epsilon"])

        loss_args = (ids, labels, mask, old, reference, advantages)
        if select_policy_loss is not None:
            policy_loss = select_policy_loss(policy_loss, loss_args)
        for _ in range(settings["policy_updates"]):
            optimizer.zero_grad(set_to_none=True)
            loss = policy_loss(*loss_args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
    return float(loss.detach()), mean_reward, uniform


class _UnsupportedRolloutCache(Exception):
    pass


@torch.no_grad()
def _hf_cached_rollout(model, batch, tokenizer, eos, pad, settings, reward, device):
    """Share prompt prefill for caches that support repeat and batch selection."""
    rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()

    def cache_rows(cache, rows=None, *, repeats=1):
        if isinstance(cache, (tuple, list)) and cache and all(
            isinstance(layer, (tuple, list)) and all(torch.is_tensor(tensor) for tensor in layer)
            for layer in cache
        ):
            return tuple(tuple(
                value.repeat_interleave(repeats, dim=0) if rows is None else value.index_select(0, rows)
                for value in layer
            ) for layer in cache)
        if cache is None or not all(callable(getattr(cache, method, None)) for method in (
            "batch_repeat_interleave", "batch_select_indices",
        )):
            raise _UnsupportedRolloutCache
        if rows is None:
            cache.batch_repeat_interleave(repeats)
        else:
            cache.batch_select_indices(rows)
        return cache

    def pick(logits):
        logps = logits.float().log_softmax(-1)
        tokens = torch.multinomial(logps.exp(), 1)
        return tokens.squeeze(-1).tolist(), logps.gather(-1, tokens).squeeze(-1).tolist()

    def prefill(ids, group_size):
        output = model(input_ids=torch.as_tensor(ids, device=device), use_cache=True)
        cache = cache_rows(getattr(output, "past_key_values", None), repeats=group_size)
        return (*pick(output.logits[:, -1].repeat_interleave(group_size, dim=0)), cache)

    def decode(ids, cache):
        output = model(input_ids=torch.as_tensor(ids, device=device), past_key_values=cache, use_cache=True)
        next_cache = getattr(output, "past_key_values", None)
        if next_cache is None:
            raise _UnsupportedRolloutCache
        return (*pick(output.logits[:, -1]), next_cache)

    def select(cache, rows):
        return cache_rows(cache, torch.as_tensor(rows, device=device))

    try:
        return grpo.collect_rollouts_cached(
            batch, tokenizer, eos, pad, settings["group_size"], settings["max_new_tokens"],
            prefill, decode, select, reward,
        )
    except _UnsupportedRolloutCache:
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng, device)
        else:
            torch.set_rng_state(rng)
        return None


def _external_batch(rows, tokenizer, max_length, device, *, fixed=False):
    ids, labels = _collate(rows, tokenizer, max_length, device, fixed=fixed)
    lengths = torch.tensor([len(row["_encoded"][0]) for row in rows], device=device)
    mask = torch.arange(ids.shape[1], device=device)[None, :] < lengths[:, None]
    return ids, labels, mask


def _posttrain_external_torch(
    checkpoint_path: Path, source_config: dict, data: str | Path, output: str | Path, *,
    tokenizer_ref, method: str, backend_name: str, max_steps: int, batch_size: int,
    learning_rate: float, max_length: int, save_every: int, seed: int, precision: str,
    options: dict, resume: str | Path | None, beta: float,
):
    from telos.training.inkling2_window_distill import distill_step, export_adapter

    if method not in {"sft", "dpo", "distill", "grpo"}:
        raise ValueError("External PyTorch checkpoints support sft, dpo, distill or grpo")
    if options["finetune"] not in {"lora", "qlora"}:
        raise ValueError("External PyTorch/CUDA checkpoints require --finetune lora or qlora")
    if options.get("window") and options["finetune"] == "qlora":
        raise ValueError("Window-pinned Torch distillation requires --finetune lora")
    if options.get("distill", {}).get("teacher"):
        raise ValueError("External PyTorch/CUDA window distillation uses the base weights as the teacher")
    if backend_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if backend_name == "cuda" else "cpu")
    _seed_host_rng(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tokenizer = load_tokenizer(tokenizer_ref)
    rl = options.get("grpo")
    records = _read_records(data, method, rl["reward"] if rl else "exact")
    special_ids = _special_token_ids(tokenizer, checkpoint_path, source_config)
    if rl:
        prepared, _, _ = grpo.prepare_prompts(records, tokenizer, max_length, rl["max_new_tokens"], special_ids=special_ids)
        reward_fn = grpo.reward_function(rl["reward"])
        rl = {**rl, "fixed": options["padding"] == "fixed" or options.get("autotune_external", False)}
    else:
        prepared = _prepare_records(records, tokenizer, max_length, method, special_ids=special_ids)

    quantize_on_cpu = device.type == "cuda" and options["finetune"] == "qlora"
    model = _load_external_hf_torch(
        checkpoint_path.parent, source_config, precision, device, factory=options.get("model_factory"),
        quantize_on_cpu=quantize_on_cpu,
    )
    if not rl and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    window_cfg = options.get("window")
    if not options.get("window") and (
        method in {"dpo", "grpo"} or options["finetune"] == "qlora"
        or source_config.get("model_type") not in EXTERNAL_TORCH_ARCHITECTURES
    ):
        options = {**options, "adapter_layout": "projection"}
    ctx = apply_external_adapter(model, options)
    if quantize_on_cpu:
        model.to(device)
    model.train(not rl)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "model.adapter.safetensors"
    resume_path = out_dir / "training.resume.pt"
    if resume is None and (final_path.exists() or resume_path.exists() or any(out_dir.glob("checkpoint_step_*.adapter.safetensors"))):
        raise FileExistsError(f"Output directory already contains adapters: {out_dir}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No external model projections match the LoRA targets")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    randomizer = random.Random(seed)
    session = PosttrainResume(
        resume, backend_name, records, tokenizer,
        dict(method=method, max_steps=max_steps, batch_size=batch_size,
             learning_rate=learning_rate, max_length=max_length, seed=seed, beta=beta,
             model_config=source_config, options=options),
        trainable_only=True,
    )
    session.restore(model, optimizer, randomizer=randomizer)
    grad_accum = int(options.get("grad_accum", 1))
    objective = resolve_callable(options["objective"], "objective") if "objective" in options else None
    distill = options.get("distill") or {"alpha": 0.5, "temperature": 1.0}
    kl_weight = distill["alpha"] if method == "distill" else 0.0
    ce_weight = 1.0 if method == "sft" else max(0.0, 1.0 - distill["alpha"])
    cov_weight = window_cfg["cov_weight"] if window_cfg else 0.0

    def save(step: int, final: bool = False):
        path = final_path if final else out_dir / f"checkpoint_step_{step}.adapter.safetensors"
        tokenizer_file = export_checkpoint_tokenizer(out_dir, tokenizer)
        cfg = copy.deepcopy(source_config)
        cfg["data"] = {**(cfg.get("data") or {}), "tokenizer": tokenizer_file}
        cfg["posttrain"] = {
            "method": method, "source_checkpoint": str(checkpoint_path.resolve()),
            "step": step, "backend": backend_name, "options": options,
            "adapter": path.name,
            **({"window_size": window_cfg["window_size"]} if window_cfg else {}),
        }
        adapter_meta = {k: v for k, v in options.items() if k not in {"base_sha256", "base_checkpoint"}}
        adapter_meta["model_type"] = source_config.get("model_type")
        export_adapter(model, str(path), metadata=adapter_meta)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        return path

    tune = options.get("autotune_external", False)
    selected = None

    def select_loss(function, inputs, expected_runs):
        nonlocal selected
        if selected is None:
            from dataclasses import asdict
            from telos.models.torch_autotune import tune_torch

            selected, trial = tune_torch(
                function, inputs, parameters=tuple(trainable),
                buffers=tuple(model.buffers()), expected_runs=expected_runs,
            )
            atomic_write(out_dir / "execution-plan.json", lambda path: Path(path).write_text(
                json.dumps(asdict(trial), indent=2) + "\n",
            ))
        return selected

    def sft_loss(input_ids, labels, mask):
        logits = model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
        if objective is not None:
            return objective(logits, labels[:, 1:])
        return _sft_loss(logits, labels, device)

    for step in range(session.step + 1, max_steps + 1):
        metrics = ""
        if rl:
            batch = randomizer.choices(prepared, k=batch_size)
            total_loss, mean_reward, uniform = _external_grpo_update(
                model, optimizer, trainable, batch, tokenizer, special_ids,
                reward_fn, rl, max_length, device, beta,
                select_policy_loss=(
                    lambda fn, inputs: select_loss(fn, inputs, (max_steps - step + 1) * rl["policy_updates"])
                ) if tune else None,
            )
            metrics = f" reward={mean_reward:.4g} uniform_groups={uniform:.1%}"
        else:
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(grad_accum):
                batch = randomizer.choices(prepared, k=batch_size)
                rows = (_response_rows(batch, "chosen") + _response_rows(batch, "rejected")) if method == "dpo" else (
                    _response_rows(batch, "response")
                )
                input_ids, labels, pad_mask = _external_batch(rows, tokenizer, max_length, device, fixed=tune or options["padding"] == "fixed")
                prompt_lens = torch.tensor(_batch_prompt_lengths(labels), dtype=torch.long, device=device)
                if method == "dpo":
                    from .adapters import disable_lora_adapters

                    with torch.no_grad(), disable_lora_adapters(model):
                        model.eval()
                        try:
                            reference = _hf_sequence_logps(model, input_ids, labels, pad_mask)
                        finally:
                            model.train()
                    policy = _hf_sequence_logps(model, input_ids, labels, pad_mask)
                    ref_chosen, ref_rejected = reference.chunk(2)
                    chosen, rejected = policy.chunk(2)
                    loss = -F.logsigmoid(beta * ((chosen - rejected) - (ref_chosen - ref_rejected))).mean()
                elif tune:
                    inputs = (input_ids, labels, pad_mask)
                    loss = select_loss(sft_loss, inputs, (max_steps - step + 1) * grad_accum)(*inputs)
                elif objective is not None:
                    loss = sft_loss(input_ids, labels, pad_mask)
                else:
                    loss, _ = distill_step(
                        model, ctx, input_ids, prompt_lens, pad_mask,
                        kl_weight=kl_weight, ce_weight=ce_weight, cov_weight=cov_weight,
                        temperature=distill["temperature"],
                    )
                (loss / grad_accum).backward()
                total_loss += float(loss.item()) / grad_accum
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        if step == 1 or step % 10 == 0 or step == max_steps:
            print(f"[{method.upper()}/{backend_name.upper()}] step {step}/{max_steps} loss={total_loss:.4f}{metrics}", flush=True)
        if save_every and step % save_every == 0 and step != max_steps:
            session.save(resume_path, model, optimizer, step, randomizer=randomizer)
            save(step)

    session.save(resume_path, model, optimizer, max_steps, randomizer=randomizer)
    result = save(max_steps, final=True)
    print(f"Saved post-trained adapter: {result}", flush=True)
    return result


def _posttrain(
    checkpoint: str | Path,
    data: str | Path,
    output: str | Path,
    *,
    method: str = "sft",
    tokenizer_path: str | Path | None = None,
    hardware: str = "auto",
    devices: str | int = "auto",
    max_steps: int = 1000,
    batch_size: int = 4,
    grad_accum: int = 1,
    learning_rate: float = 2e-5,
    beta: float = 0.1,
    max_length: int | None = None,
    save_every: int = 250,
    seed: int = 42,
    resume: str | Path | None = None,
    finetune: str = "full",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    lora_targets: list[str] | str | None = None,
    precision: str = "auto",
    compile_step: bool = True,
    padding: str = "auto",
    cache_reference: bool = True,
    reference_cache_size: int = 128,
    group_size: int = 4,
    max_new_tokens: int = 32,
    policy_updates: int = 2,
    clip_epsilon: float = 0.2,
    reward: str = "exact",
    objective: str | None = None,
    response_only_sft: bool = False,
    model_factory: str | None = None,
    autotune_external: bool = False,
    external_rollout_cache: bool = True,
    teacher: str | Path | None = None,
    distill_alpha: float = 0.5,
    distill_temperature: float = 1.0,
    window_size: int | None = None,
    selector_rank: int = 32,
    window_cov_weight: float = 0.25,
    router_training: str = "adapter",
    memory_budget_mib: int | None = None,
    _resources: ExitStack,
) -> Path:
    """Run SFT, DPO, distillation or online GRPO and export a native checkpoint."""
    method = method.lower()
    if method not in {"sft", "dpo", "grpo", "distill"}:
        raise ValueError("method must be 'sft', 'dpo', 'grpo' or 'distill'")
    if (max_steps < 1 or batch_size < 1 or type(grad_accum) is not int or grad_accum < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(beta) or beta < 0 or (beta == 0 and method not in {"grpo", "distill"}) or save_every < 0):
        raise ValueError("Invalid steps, batch size, grad accum, learning rate, beta, or save cadence")
    if grad_accum > 1 and method == "grpo":
        raise ValueError("GRPO does not support --grad-accum > 1")

    options = _adapter_options(finetune, lora_rank, lora_alpha, lora_dropout, lora_targets)
    if padding not in {"auto", "batch", "fixed"}:
        raise ValueError("padding must be auto, batch or fixed")
    if precision not in {"auto", "float32", "bf16", "fp16"} or reference_cache_size < 0:
        raise ValueError("Invalid precision or reference cache size")
    options.update(precision=precision, compile_step=compile_step, padding=padding,
                   cache_reference=cache_reference, reference_cache_size=reference_cache_size)
    if grad_accum > 1:
        options["grad_accum"] = grad_accum
    if method == "distill":
        if (not math.isfinite(distill_alpha) or not 0.0 <= distill_alpha <= 1.0
                or not math.isfinite(distill_temperature) or distill_temperature <= 0.0):
            raise ValueError("Distillation requires alpha in [0, 1] and temperature > 0")
        if teacher is not None:
            teacher_path = _checkpoint_file(teacher)
            options["distill"] = {
                "teacher": str(teacher_path.resolve()),
                "teacher_sha256": _sha256_file(teacher_path),
                "alpha": distill_alpha,
                "temperature": distill_temperature,
            }
        else:
            options["distill"] = {
                "teacher": None,
                "teacher_sha256": None,
                "alpha": distill_alpha,
                "temperature": distill_temperature,
            }
    backend_name = _resolve_backend(hardware)
    if backend_name == "tpu":
        from telos.tpu import tpu_device
        existing_group = torch.distributed.is_initialized()
        device = tpu_device()
        if not existing_group and torch.distributed.is_initialized():
            _resources.callback(torch.distributed.destroy_process_group)
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if devices != "auto" and int(devices) != world:
            raise ValueError("TPU devices must match the torchrun world size")
    if response_only_sft:
        if backend_name != "mlx" or method != "sft" or objective is not None:
            raise ValueError("Response-only projection requires MLX SFT with the default objective")
        options["response_only_sft"] = True
    custom_loss = None
    if objective is not None:
        if method != "sft" or backend_name == "xla":
            raise ValueError("Custom objectives require SFT on CPU, CUDA, TPU or MLX")
        custom_loss = resolve_callable(objective, "objective")
        options["objective"] = objective
    if router_training not in {"adapter", "full"}:
        raise ValueError("router_training must be adapter or full")
    if router_training == "full" and window_size is None:
        raise ValueError("Full-router training requires window_size")
    if window_size is not None:
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if selector_rank < 1 or not math.isfinite(window_cov_weight) or window_cov_weight < 0:
            raise ValueError("selector_rank must be positive and window_cov_weight must be finite and non-negative")
        if method != "distill" or backend_name not in {"mlx", "cuda", "cpu"} or finetune == "full":
            raise ValueError("Window-pinned distillation requires --method distill, MLX/CUDA/CPU backend, and --finetune lora or qlora")
        options["window"] = {
            "window_size": window_size,
            "selector_rank": selector_rank,
            "selector_alpha": 32.0,
            "token_router_rank": 16,
            "token_router_scale": 2.0,
            "cov_weight": window_cov_weight,
            "router_training": router_training,
        }
    if method == "grpo":
        distributed_training = (
            backend_name in {"cuda", "tpu"} and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
        if backend_name == "xla" or distributed_training or (devices != "auto" and int(devices) != 1):
            raise ValueError("GRPO supports single-device MLX, CUDA, TPU and CPU")
        if finetune != "full" and lora_dropout:
            raise ValueError("GRPO requires zero LoRA dropout")
        if (group_size < 2 or max_new_tokens < 1 or policy_updates < 1
                or not 0 < clip_epsilon < 1 or (max_length is not None and max_length <= max_new_tokens)):
            raise ValueError("Invalid GRPO group size, completion budget, policy updates or clip epsilon")
        options["grpo"] = dict(group_size=group_size, max_new_tokens=max_new_tokens,
                               policy_updates=policy_updates, clip_epsilon=clip_epsilon, reward=reward)
    checkpoint_path = _checkpoint_file(checkpoint)
    options["base_checkpoint"] = str(checkpoint_path.resolve())
    source_config = _checkpoint_config(checkpoint_path)
    model_type = source_config.get("model_type")
    is_external_mlx = backend_name == "mlx" and model_type in EXTERNAL_MLX_ARCHITECTURES
    is_external_torch = backend_name in {"cuda", "cpu"} and is_hf_checkpoint(checkpoint_path, source_config)
    if is_external_torch and backend_name == "cuda":
        launched_distributed = torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
        if launched_distributed or (devices != "auto" and int(devices) != 1):
            raise ValueError("External CUDA post-training requires a single device")
    options["base_sha256"] = (weight_signature if is_external_torch else _sha256_file)(checkpoint_path)
    is_mlx_moe = is_external_mlx and model_type in EXTERNAL_MLX_MOE_ARCHITECTURES
    if autotune_external:
        if not is_external_torch or method not in {"sft", "grpo"}:
            raise ValueError("External autotuning requires external Torch SFT or GRPO")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("External autotuning requires single-device training")
        options["autotune_external"] = True
    if is_external_torch and method == "grpo":
        options["grpo"]["external_cache"] = external_rollout_cache
    if model_factory is not None:
        if not is_external_torch:
            raise ValueError("A model factory requires an external Torch checkpoint on CPU or CUDA")
        options["model_factory"] = model_factory
    if memory_budget_mib is not None and not is_mlx_moe:
        raise ValueError("--memory-budget-mib is supported for native MLX MoE checkpoints.")
    tokenizer_ref = checkpoint_tokenizer_path(checkpoint_path, source_config, tokenizer_path)
    options["quantization"] = "affine_int4_group64" if backend_name == "mlx" and finetune == "qlora" else ("nf4_block64" if finetune == "qlora" else None)
    print(f"[POSTTRAIN] method={method.upper()} backend={backend_name}", flush=True)
    if devices != "auto" and int(devices) < 1:
        raise ValueError("devices must be 'auto' or a positive integer")
    if backend_name not in {"xla", "cuda", "tpu"} and devices != "auto" and int(devices) != 1:
        raise ValueError(f"{backend_name} post-training is single-device; use devices=1")
    if is_external_torch:
        text_cfg = source_config.get("text_config", source_config)
        max_ctx = int(text_cfg.get("max_position_embeddings", text_cfg.get("model_max_length", 512)))
        return _posttrain_external_torch(
            checkpoint_path,
            source_config,
            data,
            output,
            tokenizer_ref=tokenizer_ref,
            method=method,
            backend_name=backend_name,
            max_steps=max_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            max_length=min(max_length or max_ctx, max_ctx),
            save_every=save_every,
            seed=seed,
            precision=precision,
            options=options,
            resume=resume,
            beta=beta,
        )
    if backend_name == "xla":
        if checkpoint_path.suffix == ".safetensors":
            raise ValueError("XLA post-training currently requires a native PyTorch .pt checkpoint")
        model_config = source_config.get("model", source_config)
        paradigm = str(source_config.get("paradigm", model_config.get("paradigm", ""))).lower()
        if paradigm and paradigm not in {"ar", "corosred"}:
            raise ValueError(f"Post-training requires a causal AR checkpoint; checkpoint paradigm is {paradigm!r}")
        _read_records(data, method)
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        if resume is None and ((output_path / "checkpoint_final.pt").exists() or any(output_path.glob("checkpoint_step_*.pt"))):
            raise FileExistsError(f"Output directory already contains checkpoints: {output_path}")
        arguments = {
            "checkpoint": str(checkpoint_path), "data": str(data), "output": str(output_path),
            "tokenizer": str(tokenizer_ref) if tokenizer_ref else None,
            "method": method, "devices": str(devices), "max_steps": max_steps,
            "batch_size": batch_size, "learning_rate": learning_rate, "beta": beta,
            "max_length": max_length or int(model_config.get("max_seq_len", model_config.get("seq_len", 512))),
            "save_every": save_every, "seed": seed, "resume": str(resume) if resume else None,
            "options": options,
        }
        return _posttrain_xla(arguments)

    memory_guard = None
    model_budget_mib = None
    if is_external_mlx:
        if method == "grpo" and is_mlx_moe:
            raise ValueError("External MLX GRPO currently requires a dense checkpoint")
        if finetune == "full":
            raise ValueError("External MLX checkpoints require --finetune lora or qlora")
        separate_teacher = bool(options.get("distill", {}).get("teacher"))
        if is_mlx_moe and (memory_budget_mib is not None or separate_teacher):
            from .memory import MLXPosttrainMemory

            memory_guard = _resources.enter_context(MLXPosttrainMemory(memory_budget_mib))
            model_budget_mib = memory_guard.model_budget_mib(separate_teacher=separate_teacher)
        model, backend, _ = _load_mlx_compatible(
            checkpoint_path, max_length=max_length, memory_budget_mib=model_budget_mib, memory_guard=memory_guard,
        )
    else:
        model, backend, _ = load_model_from_checkpoint(checkpoint_path)
    model_config = source_config.get("model", source_config)
    paradigm = str(source_config.get("paradigm", model_config.get("paradigm", ""))).lower()
    if paradigm and paradigm not in {"ar", "corosred"}:
        raise ValueError(f"Post-training requires a causal AR checkpoint; checkpoint paradigm is {paradigm!r}")
    configured_length = int(model_config.get("max_seq_len", model_config.get("seq_len", getattr(model, "max_seq_len", getattr(getattr(model, "config", None), "max_seq_len", 512)))))
    if not is_external_mlx:
        model_config.setdefault("max_seq_len", configured_length)
    if backend_name == "mlx":
        if options.get("window") and not hasattr(model, "set_window_size"):
            raise ValueError("Window-pinned distillation requires an MLX MoE checkpoint")
        if backend == "mlx":
            if not is_external_mlx:
                model_config.setdefault("vocab_size", model.vocab_size)
                model_config.setdefault("d_model", model.d_model)
                model_config.setdefault("n_layers", len(model.layers))
                model_config.setdefault("n_heads", model.layers[0].n_heads)
                model_config.setdefault("n_kv_heads", model.layers[0].n_kv_heads)
                model_config.setdefault("max_seq_len", configured_length)
                model_config.setdefault("is_causal", True)
        else:
            model.config.max_seq_len = configured_length
        tokenizer = load_tokenizer(tokenizer_ref)
        vocab_size = model.vocab_size if backend == "mlx" else model.config.vocab_size
        if is_external_mlx:
            if len(tokenizer.get_vocab()) > vocab_size:
                raise ValueError(f"Tokenizer has {len(tokenizer.get_vocab())} entries but checkpoint supports at most {vocab_size}")
        elif len(tokenizer.get_vocab()) != vocab_size:
            raise ValueError(f"Tokenizer has {len(tokenizer.get_vocab())} entries but checkpoint expects {vocab_size}")
        max_length = min(max_length or configured_length, configured_length)
        records = _read_records(data, method, reward)
        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        final_name = "model.adapter.safetensors" if is_external_mlx else "model.safetensors"
        if resume is None and ((out_dir / final_name).exists() or any(out_dir.glob("checkpoint_step_*.safetensors"))):
            raise FileExistsError(f"Output directory already contains MLX checkpoints: {out_dir}")
        if backend != "mlx" and backend != "pytorch":
            raise ValueError(f"MLX post-training cannot load checkpoint backend {backend!r}")
        return _posttrain_mlx(
            model, backend, checkpoint_path, source_config, records, tokenizer, out_dir,
            method=method, max_steps=max_steps, batch_size=batch_size,
            learning_rate=learning_rate, beta=beta, max_length=max_length,
            save_every=save_every, seed=seed, resume=resume, options=options,
            memory_budget_mib=model_budget_mib, memory_guard=memory_guard,
        )

    if backend != "pytorch":
        raise ValueError("CUDA/TPU/CPU post-training requires a native PyTorch checkpoint")
    if backend_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model.config.max_seq_len = configured_length
    model.config.is_causal = True
    ddp = backend_name in {"cuda", "tpu"} and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if ddp else 0
    world_size = torch.distributed.get_world_size() if ddp else 1
    if backend_name != "tpu":
        device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if backend_name == "cuda" else "cpu")
    if ddp and devices != "auto" and int(devices) != world_size:
        raise ValueError("Requested devices must match the torchrun world size")
    # Adapt on CPU so NF4 quantization never synchronizes the training accelerator.

    tokenizer = load_tokenizer(tokenizer_ref)
    if len(tokenizer.get_vocab()) != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer has {len(tokenizer.get_vocab())} entries but checkpoint expects {model.config.vocab_size}; "
            "use the tokenizer from pretraining"
        )
    max_length = min(max_length or model.config.max_seq_len, model.config.max_seq_len)
    records = _read_records(data, method, reward)
    _seed_host_rng(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    _apply_adapters(model, options, backend_name)
    model.to(device)
    amp_dtype = _torch_precision(device, precision)
    distill = options.get("distill")
    need_ref = method in {"dpo", "distill"} or (method == "grpo" and beta)
    explicit_teacher = bool(distill and distill["teacher"])
    use_lora_base_ref = need_ref and not explicit_teacher and options["finetune"] in {"lora", "qlora"} and not ddp
    reference = None
    if explicit_teacher:
        teacher_path = Path(distill["teacher"])
        reference, t_backend, _ = load_model_from_checkpoint(teacher_path)
        if t_backend != "pytorch":
            raise ValueError("CUDA/CPU distillation teacher must be a native PyTorch checkpoint")
        if reference.config.vocab_size != model.config.vocab_size:
            raise ValueError(
                f"Teacher vocab size {reference.config.vocab_size} does not match student {model.config.vocab_size}"
            )
        reference.config.max_seq_len = max_length
        reference.config.is_causal = True
        reference.to(device).eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
    elif need_ref and not use_lora_base_ref:
        reference = copy.deepcopy(model).eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=None if backend_name == "tpu" else [device.index])
        # Frozen reference has no gradient synchronization and stays rank-local.
        device_ids = [device.index]
    elif backend_name == "cuda":
        device_ids = _cuda_device_ids(1 if method == "grpo" else devices, torch.cuda.device_count())
        if len(device_ids) > 1:
            model = _CudaParallelModel(model, device_ids=device_ids)
            if reference is not None:
                reference = _CudaParallelModel(reference, device_ids=device_ids)
            batch_size *= len(device_ids)
    model.train(method != "grpo")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate,
                                  **({"fused": True} if device.type == "cuda" else {}))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "checkpoint_final.pt"
    if final_path.resolve() == checkpoint_path.resolve():
        raise ValueError("Output checkpoint must not overwrite the starting checkpoint")
    collision = resume is None and (final_path.exists() or any(out_dir.glob("checkpoint_step_*.pt")))
    if ddp:
        flag = torch.tensor(int(collision), device=device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        collision = bool(flag.item())
    if collision:
        raise FileExistsError(f"Output directory already contains checkpoints: {out_dir}")

    randomizer = random.Random(seed)
    session = PosttrainResume(resume, backend_name, records, tokenizer,
        dict(method=method, max_steps=max_steps, batch_size=batch_size, learning_rate=learning_rate,
             beta=beta, max_length=max_length, seed=seed, options=options),
        rank=rank, world_size=world_size if ddp else (len(device_ids) if backend_name == "cuda" else 1))
    if ddp:
        torch.manual_seed(seed + rank)
        if backend_name == "cuda":
            torch.cuda.manual_seed_all(seed + rank)
    session.restore(model, optimizer, reference, randomizer, scaler=scaler)

    def save(step: int, final: bool = False):
        if backend_name == "tpu":
            from telos.tpu import synchronize
            synchronize()
        output_path = out_dir / ("checkpoint_final.pt" if final else f"checkpoint_step_{step}.pt")
        backbone = getattr(model, "module", model)
        saved_config = copy.deepcopy(source_config)
        saved_config.setdefault("model", {}).update({
            "vocab_size": backbone.config.vocab_size,
            "d_model": backbone.config.d_model,
            "n_layers": backbone.config.n_layers,
            "n_heads": backbone.config.n_heads,
            "n_kv_heads": backbone.config.n_kv_heads,
            "max_seq_len": backbone.config.max_seq_len,
            "packed_projections": backbone.config.packed_projections,
            "is_causal": True,
            "use_reliability_head": backbone.reliability_head is not None,
        })
        saved_config["paradigm"] = "ar"
        if ddp:
            torch.distributed.barrier()
        if rank == 0:
            saved_config["data"] = {**(saved_config.get("data") or {}),
                                    "tokenizer": export_checkpoint_tokenizer(out_dir, tokenizer)}
            _atomic_torch_save({
                "global_step": step,
                "model_state_dict": _export_torch(model),
                "optimizer_state_dict": _to_cpu(optimizer.state_dict()) if backend_name == "tpu" else optimizer.state_dict(),
                "config": saved_config,
                "posttrain": {"method": method, "source_checkpoint": str(checkpoint_path), "step": step, "options": options},
            }, output_path)
            _save_torch_adapter(model, output_path, options)
        session.save(output_path.with_suffix('.resume.pt'), model, optimizer, step, reference, randomizer, scaler=scaler)
        if ddp:
            torch.distributed.barrier()
        return output_path

    rl = options.get("grpo")
    if rl:
        prepared, eos, pad = grpo.prepare_prompts(records, tokenizer, max_length, rl["max_new_tokens"])
        reward_fn = grpo.reward_function(rl["reward"])
    else:
        prepared = _prepare_records(records, tokenizer, max_length, method)
    fixed = padding == "fixed" or (padding == "auto" and compile_step and device.type == "cuda")
    active_model = torch.compile(model) if compile_step and device.type == "cuda" else model
    ref_cache = {}

    def update(loss):
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        scaler.step(optimizer)
        scaler.update()

    @torch.no_grad()
    def sample_prefill(prompt_ids, group_size):
        with _autocast(device, amp_dtype):
            hidden, cache = model.hidden_states_with_cache(
                torch.as_tensor(prompt_ids, device=device, dtype=torch.long), mask_override=True,
            )
            logits = model.output_projection(hidden[:, -1, :])
        logps = logits.float().log_softmax(dim=-1)
        if group_size > 1:
            logps = logps.repeat_interleave(group_size, dim=0)
            cache = [(k.repeat_interleave(group_size, dim=0), v.repeat_interleave(group_size, dim=0)) for k, v in cache]
        tokens = torch.multinomial(logps.exp(), 1)
        return tokens.squeeze(-1).tolist(), logps.gather(-1, tokens).squeeze(-1).tolist(), cache

    @torch.no_grad()
    def sample_decode(step_ids, cache):
        with _autocast(device, amp_dtype):
            hidden, cache = model.hidden_states_with_cache(
                torch.as_tensor(step_ids, device=device, dtype=torch.long),
                kv_cache=cache,
                mask_override=True,
            )
            logits = model.output_projection(hidden[:, -1, :])
        logps = logits.float().log_softmax(dim=-1)
        tokens = torch.multinomial(logps.exp(), 1)
        return tokens.squeeze(-1).tolist(), logps.gather(-1, tokens).squeeze(-1).tolist(), cache

    def slice_cache(cache, keep_rows):
        idx = torch.as_tensor(keep_rows, device=device, dtype=torch.long)
        return [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache]

    grad_accum = int(options.get("grad_accum", 1))
    for step in range(session.step + 1, max_steps + 1):
        metrics = ""
        if rl:
            global_batch = randomizer.choices(prepared, k=batch_size * world_size)
            batch = global_batch[rank * batch_size:(rank + 1) * batch_size]
            rows, action_logps, advantages, mean_reward, uniform = grpo.collect_rollouts_cached(
                batch, tokenizer, eos, pad, rl["group_size"], rl["max_new_tokens"],
                sample_prefill, sample_decode, slice_cache, reward_fn,
            )
            input_ids, labels = _collate(rows, tokenizer, max_length, device, fixed=fixed)
            advantages = torch.as_tensor(advantages, device=device)
            old = torch.as_tensor(grpo.collate_old_logps(rows, action_logps, input_ids.shape[1]), device=device)
            with torch.no_grad(), _autocast(device, amp_dtype):
                if reference is not None:
                    ref = _torch_token_logps(reference, input_ids, labels)
                elif use_lora_base_ref:
                    from .adapters import disable_lora_adapters
                    was_training = model.training
                    model.eval()
                    with disable_lora_adapters(model):
                        ref = _torch_token_logps(model, input_ids, labels)
                    model.train(was_training)
                else:
                    ref = old
            if beta == 0 and uniform >= 1.0:
                loss = torch.zeros((), device=device)
            else:
                for _ in range(rl["policy_updates"]):
                    optimizer.zero_grad(set_to_none=True)
                    with _autocast(device, amp_dtype):
                        policy = _torch_token_logps(active_model, input_ids, labels)
                        loss = grpo.torch_loss(policy, old, ref, labels, advantages, beta, rl["clip_epsilon"])
                    update(loss)
            metrics = f" reward={mean_reward:.4g} uniform_groups={uniform:.1%}"
        else:
            optimizer.zero_grad(set_to_none=True)
            total_loss = None
            for micro in range(grad_accum):
                global_batch = randomizer.choices(prepared, k=batch_size * world_size)
                batch = global_batch[rank * batch_size:(rank + 1) * batch_size]
                rows = _response_rows(batch, "response") if method in {"sft", "distill"} else (
                    _response_rows(batch, "chosen") + _response_rows(batch, "rejected"))
                input_ids, labels = _collate(rows, tokenizer, max_length, device, fixed=fixed)
                sync_ctx = active_model.no_sync() if (ddp and micro + 1 < grad_accum and hasattr(active_model, "no_sync")) else nullcontext()
                with sync_ctx:
                    with _autocast(device, amp_dtype):
                        if method == "sft":
                            if custom_loss is None:
                                loss = _sft_loss_from_model(active_model, input_ids, labels, device, world_size)
                            else:
                                logits = active_model(input_ids, mask_override=True, next_token_only=True)
                                loss = custom_loss(logits.float(), labels[:, 1:])
                        elif method == "distill":
                            with torch.no_grad():
                                if reference is not None:
                                    teacher_logits = reference(input_ids, mask_override=True, next_token_only=True).float()
                                else:
                                    from .adapters import disable_lora_adapters
                                    was_training = model.training
                                    model.eval()
                                    with disable_lora_adapters(model):
                                        teacher_logits = model(input_ids, mask_override=True, next_token_only=True).float()
                                    model.train(was_training)
                            student_logits = active_model(input_ids, mask_override=True, next_token_only=True).float()
                            loss = _torch_distill_loss(
                                student_logits, teacher_logits, labels, device, world_size,
                                distill["alpha"], distill["temperature"],
                            )
                        else:
                            key = tuple(tuple(row["_encoded"][0]) + tuple(row["_encoded"][1]) for row in rows)
                            if not cache_reference or key not in ref_cache:
                                with torch.no_grad():
                                    if reference is not None:
                                        ref = _sequence_logps(reference, input_ids, labels)
                                    else:
                                        from .adapters import disable_lora_adapters
                                        was_training = model.training
                                        model.eval()
                                        with disable_lora_adapters(model):
                                            ref = _sequence_logps(model, input_ids, labels)
                                        model.train(was_training)
                                if cache_reference and len(ref_cache) < reference_cache_size:
                                    ref_cache[key] = ref.detach()
                            else:
                                ref = ref_cache[key]
                            policy = _sequence_logps(active_model, input_ids, labels)
                            ref_chosen, ref_rejected = ref.chunk(2)
                            policy_chosen, policy_rejected = policy.chunk(2)
                            logits = beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected))
                            loss = -F.logsigmoid(logits).mean()
                    scaled = loss / grad_accum
                    scaler.scale(scaled).backward()
                    total_loss = scaled.detach() if total_loss is None else total_loss + scaled.detach()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss = total_loss
        if rank == 0 and (step == 1 or step % 10 == 0 or step == max_steps):
            print(f"[{method.upper()}] step {step}/{max_steps} loss={loss.item():.4f}{metrics}", flush=True)
        if save_every and step % save_every == 0 and step != max_steps:
            save(step)

    result = save(max_steps, final=True)
    if rank == 0:
        print(f"Saved post-trained checkpoint: {result}", flush=True)
    return result


def posttrain(*args, **kwargs):
    """Post-training entry point; SFT/DPO can use one CUDA or TPU device per torchrun process."""
    owned_group = False
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1 and "LOCAL_RANK" in os.environ
    if distributed:
        if kwargs.get("method", "sft").lower() == "grpo":
            raise ValueError("GRPO supports single-device MLX, CUDA, TPU and CPU")
        backend = _resolve_backend(kwargs.get("hardware", "auto"))
        if backend == "tpu":
            with ExitStack() as resources:
                return _posttrain(*args, _resources=resources, **kwargs)
        if backend != "cuda":
            raise ValueError("torchrun post-training requires CUDA or TPU; XLA uses its native launcher")
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if not dist.is_initialized():
            dist.init_process_group("nccl")
            owned_group = True
    try:
        with ExitStack() as resources:
            return _posttrain(*args, _resources=resources, **kwargs)
    finally:
        if owned_group:
            torch.distributed.destroy_process_group()
