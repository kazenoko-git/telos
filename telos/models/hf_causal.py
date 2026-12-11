"""Load local Transformers causal definitions without checkpoint-supplied code."""

from pathlib import Path


def is_hf_checkpoint(path, config):
    return (
        config.get("model") is None
        and bool(config.get("model_type"))
        and config["model_type"] != "telos"
        and (path.suffix == ".safetensors" or path.name == "model.safetensors.index.json")
    )


def load_hf_causal(directory, config, device, *, dtype=None, allow_vision_text=False):
    import transformers

    if config.get("quantization") or (config.get("quantization_config") or {}).get("mode") == "affine":
        raise ValueError("Transformers execution requires weights in a supported format, not MLX affine Safetensors")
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
        options = {"past_key_values": cache} if cache is not None else {}
        output = self.model(input_ids=ids, use_cache=use_cache, return_dict=True, **options)
        return output.logits[0, -1], getattr(output, "past_key_values", None)
