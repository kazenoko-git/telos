"""Load local Transformers causal definitions without checkpoint-supplied code."""

import hashlib
import json
from pathlib import Path

from telos.extensions import resolve_callable


def is_hf_checkpoint(path, config):
    return (
        config.get("model") is None
        and bool(config.get("model_type"))
        and config["model_type"] != "telos"
        and (path.suffix == ".safetensors" or path.name == "model.safetensors.index.json")
    )


def weight_signature(path):
    """Fingerprint the index and every referenced shard, or one unsharded file."""
    path = Path(path).resolve()
    digest = hashlib.sha256()
    files = [path]
    if path.name == "model.safetensors.index.json":
        weight_map = json.loads(path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or not all(
            isinstance(value, str) and value for value in weight_map.values()
        ):
            raise ValueError("Invalid Safetensors weight index")
        shards = [(path.parent / name).resolve() for name in sorted(set(weight_map.values()))]
        if any(not shard.is_relative_to(path.parent) or shard.suffix != ".safetensors" for shard in shards):
            raise ValueError("Invalid Safetensors shard path")
        files.extend(shards)
    for file in files:
        if len(files) > 1:
            digest.update(str(file.stat().st_size).encode() + b":")
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def apply_external_adapter(model, options):
    from telos.training.inkling2_window_distill import DEFAULT_LORA_TARGETS, patch_moe_for_window_distill

    window = options.get("window") or {}
    targets = options.get("lora_targets") or DEFAULT_LORA_TARGETS
    if options.get("adapter_layout") == "projection":
        from torch.nn import Linear
        from telos.posttrain.adapters import LoRALinear, NF4Linear
        from telos.training.inkling2_window_distill import DistillContext

        if window:
            raise ValueError("Projection adapters do not support window-pinned router training")
        targets = options.get("lora_targets") or (*DEFAULT_LORA_TARGETS, "query_key_value", "c_attn")
        projections = [
            (name, layer) for name, layer in model.named_modules()
            if name and isinstance(layer, Linear)
            and any(name == target or name.endswith("." + target) for target in targets)
        ]
        model.requires_grad_(False)
        for name, layer in projections:
            parent, _, leaf = name.rpartition(".")
            base = NF4Linear(layer) if options["finetune"] == "qlora" else layer
            setattr(model.get_submodule(parent), leaf, LoRALinear(
                base, rank=options["lora_rank"], alpha=options["lora_alpha"], dropout=options["lora_dropout"],
            ).to(layer.weight.device))
        return DistillContext(window_size=16)
    return patch_moe_for_window_distill(
        model, window_size=window.get("window_size"), lora_rank=options["lora_rank"],
        lora_alpha=options["lora_alpha"], selector_rank=window.get("selector_rank", 32),
        token_router_rank=window.get("token_router_rank", 16), lora_targets=tuple(targets),
        require_moe=bool(window), router_training=window.get("router_training", "adapter"),
    )


def load_external_adapter(checkpoint, metadata, device, *, dtype=None, factory=None):
    from safetensors.torch import load_file

    info = metadata["posttrain"]
    base = Path(info["source_checkpoint"])
    options = info["options"]
    if options.get("model_factory") != factory:
        raise ValueError("Adapter requires the same explicitly selected model factory used for training")
    if info.get("window_size"):
        raise ValueError("Window-pinned external Torch adapters require the distillation runtime")
    if weight_signature(base) != options["base_sha256"]:
        raise ValueError("Adapter base checkpoint hash mismatch")
    source_config = json.loads(base.with_name("config.json").read_text())
    quantize_on_cpu = options["finetune"] == "qlora" and str(device).split(":", 1)[0] == "cuda"
    load_device = "cpu" if quantize_on_cpu else device
    model = load_hf_causal(
        base.parent, source_config, load_device, dtype=dtype, allow_vision_text=True, factory=factory,
    )
    apply_external_adapter(model, options)
    state = load_file(str(checkpoint))
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if state.keys() != expected:
        raise ValueError("Adapter tensors do not match the external model")
    model.load_state_dict(state, strict=False)
    return model.to(device) if quantize_on_cpu else model


def load_hf_causal(directory, config, device, *, dtype=None, allow_vision_text=False, factory=None):
    if factory is not None:
        construct = resolve_callable(factory, "model factory")
        return construct(Path(directory), config, dtype=dtype).to(device)

    import transformers

    if config.get("quantization") or (config.get("quantization_config") or {}).get("mode") == "affine":
        raise ValueError("Transformers execution requires an unpacked HuggingFace checkpoint, not MLX affine Safetensors")
    options = {"local_files_only": True, "trust_remote_code": False}
    if dtype is not None:
        options["torch_dtype"] = dtype
    path = str(Path(directory))
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(path, **options)
    except (KeyError, ValueError):
        if not allow_vision_text:
            raise
        auto_vision = getattr(transformers, "AutoModelForImageTextToText", None)
        if auto_vision is None:
            raise
        model = auto_vision.from_pretrained(path, **options)
    return model.to(device)


class HFCausalGeneration:
    """Retain Transformers' cache representation while using Télos sampling."""

    is_causal = True
    supports_prefix_cache = False

    def __init__(self, model):
        self.model = model
        config = model.config
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        self.vocab_size = text_config.vocab_size
        self.max_seq_len = getattr(text_config, "max_position_embeddings", None) or getattr(
            text_config, "n_positions", 512,
        )
        self.config = text_config

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.model.to(device)
        return self

    def parameters(self):
        return self.model.parameters()

    def next_logits(self, ids, cache, *, use_cache):
        logits, cache = self.next_logits_batch(ids, cache, use_cache=use_cache)
        return logits[0], cache

    def next_logits_batch(self, ids, cache, *, use_cache):
        options = {"past_key_values": cache} if cache is not None else {}
        output = self.model(input_ids=ids, use_cache=use_cache, return_dict=True, **options)
        return output.logits[:, -1], getattr(output, "past_key_values", None)
