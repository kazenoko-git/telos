"""Local, architecture-independent MLX-LM inference for external checkpoints."""

from importlib.util import find_spec
import platform


def metal_bridge_available():
    if platform.system() != "Darwin" or platform.machine() != "arm64" or find_spec("mlx_lm") is None:
        return False
    import mlx.core as mx

    return mx.metal.is_available()


class UnsupportedMetalArchitecture(ValueError):
    """The installed MLX-LM architecture registry cannot load this model."""


class MLXLMCausalGeneration:
    is_causal = True
    supports_prefix_cache = False
    execution_engine = "mlx-lm"

    def __init__(self, model, config):
        self.model = model
        text = config.get("text_config") or config
        self.vocab_size = text["vocab_size"]
        self.max_seq_len = text.get("max_position_embeddings") or text.get("max_seq_len") or 2048

    @classmethod
    def from_checkpoint(cls, checkpoint, config):
        import mlx.core as mx
        from mlx_lm.utils import _get_classes, load_model

        if not metal_bridge_available():
            raise ValueError("External Metal generation requires telos-ml[eval-mlx] on Apple Silicon")
        quantization = config.get("quantization") or config.get("quantization_config")
        if quantization and "global_scale" not in (mx.gather_qmm.__doc__ or ""):
            raise ValueError("Quantized external Metal generation requires MLX 0.32.5 or newer")
        if config.get("model_file"):
            raise ValueError("External Metal generation does not execute checkpoint-supplied Python")
        try:
            classes = _get_classes(config)
        except ValueError as exc:
            raise UnsupportedMetalArchitecture(str(exc)) from exc
        model, loaded_config = load_model(
            checkpoint.parent, model_config=config, strict=True, trust_remote_code=False,
            get_model_classes=lambda **_: classes,
        )
        return cls(model, loaded_config)

    def eval(self):
        self.model.eval()
        return self

    def parameters(self):
        return self.model.parameters()

    def tokens(self, ids, count, *, sampler=None):
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        for token, _ in generate_step(mx.array(ids), self.model, max_tokens=count, sampler=sampler):
            yield token
