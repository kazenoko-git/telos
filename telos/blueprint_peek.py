"""Peek inside a Blueprint: run one real example up to a block and show what that block made.

The Desktop canvas calls this when a block is clicked. It uses the same example data the trainer
uses (built-in shapes, colours, text or the chosen dataset) and the trained weights when a
checkpoint for this exact source exists, so what a block shows is what it would see in training.
"""

import base64
import io
from itertools import islice
from pathlib import Path

import torch
from PIL import Image

from telos.blueprints import Architecture, describe, sample_inputs
from telos.desktop_schema import data_kind

MAX_VALUES = 64


def _example(adapter, request, inputs, graph):
    """One small batch of the data this Blueprint trains on, and words saying what it is."""
    from telos import blueprint_runner as runner

    names = list(inputs)
    first = names[0] if names else None
    try:
        if adapter == "image_classifier":
            shape = inputs[first]["shape"]
            xs, ys = runner.load_labeled_images(shape[2] if len(shape) == 4 else 16)
            pick = torch.tensor([0, 1])
            return {first: xs[pick]}, "Two of the built-in shapes"
        if adapter == "image":
            size = inputs["images"]["shape"][2]
            loaded = islice(runner.load_images(request.get("dataset") or None, size), 2)
            images = torch.stack([runner.image_tensor(img) for img in loaded])
            return {"images": images}, "Two training images"
        if adapter == "colors":
            return {first: torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.3, 0.8]])}, "A red and a blue colour"
        if adapter == "tabular":
            xs, _ = runner._load_tabular(request.get("dataset"), int(inputs[first]["shape"][-1]))
            return {first: xs[:2]}, "Two rows of the dataset"
        if adapter == "text":
            seq_len = int(inputs[first]["shape"][1])
            corpus = runner._load_text_tokens(request.get("dataset"), vocab_size=len(runner.TEXT_ALPHABET))
            window = torch.as_tensor(corpus[: seq_len * 2], dtype=torch.long).reshape(2, seq_len)
            return {first: window}, "The start of the text"
        if adapter in {"points", "volume", "audio", "video", "paired"}:
            xs, _, _ = runner._paired_data(adapter, request, inputs, graph)
            return {key: value[:2] for key, value in xs.items()}, "Two training examples"
    except (OSError, ValueError, KeyError, IndexError, RuntimeError):
        pass
    return sample_inputs(inputs), "Random example numbers"


def _png(pixels):
    """pixels: [H, W] in 0..1 (grey) or [3, H, W] in 0..1 (colour); returns a data URL."""
    if pixels.ndim == 2:
        pixels = pixels.unsqueeze(0).repeat(3, 1, 1)
    rgb = pixels.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous()
    image = Image.frombytes("RGB", (rgb.shape[1], rgb.shape[0]), bytes(rgb.flatten().tolist()))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _normalise(tensor):
    low, high = float(tensor.min()), float(tensor.max())
    return (tensor - low) / (high - low) if high > low else torch.zeros_like(tensor) + 0.5


def _heat(tensor):
    """Values as a blue-white-red map, centred on zero."""
    scale = float(tensor.abs().max()) or 1.0
    t = (tensor / scale).clamp(-1, 1)
    pos, neg = t.clamp(min=0), (-t).clamp(min=0)
    return torch.stack([1 - neg * 0.75, 1 - (pos + neg) * 0.7, 1 - pos * 0.75])


def _tiles(channels, limit=8):
    """Up to `limit` feature maps side by side, each scaled on its own, with a gap between them."""
    shown = channels[:limit]
    height, width = shown.shape[-2:]
    sheet = torch.ones(height, len(shown) * (width + 1) - 1)
    for index, channel in enumerate(shown):
        sheet[:, index * (width + 1): index * (width + 1) + width] = _normalise(channel)
    return sheet


def _view(value, adapter):
    """How one example of `value` is best looked at."""
    if not isinstance(value, torch.Tensor):
        return {"show": "summary", "value": describe(value)}
    item = value[0].detach().float().cpu() if value.ndim else value.detach().float().cpu()
    kind = data_kind(list(value.shape), str(value.dtype).removeprefix("torch."))
    view = {"kind": kind, "shape": list(value.shape)}
    if item.numel():
        view["stats"] = {key: round(float(fn(item)), 4) for key, fn in
                         (("min", torch.min), ("max", torch.max), ("mean", torch.mean), ("std", torch.std))
                         if key != "std" or item.numel() > 1}
    if kind == "tokens":
        from telos.blueprint_runner import _decode_text
        tokens = value[0].reshape(-1)[:MAX_VALUES].tolist()
        view.update(show="tokens", tokens=tokens)
        if adapter == "text":
            view["text"] = _decode_text(tokens)
    elif kind == "image":
        if item.shape[0] == 3:
            pixels = item.add(1).mul(0.5) if float(item.min()) < -0.05 else item
            view.update(show="image", image=_png(pixels), channels=3, caption="Colour image")
        else:
            view.update(show="image", image=_png(_tiles(item)), channels=int(item.shape[0]),
                        caption=f"{min(8, item.shape[0])} of {item.shape[0]} feature maps")
    elif kind == "volume":
        middle = item[:, item.shape[1] // 2]
        view.update(show="image", image=_png(_tiles(middle)), channels=int(item.shape[0]),
                    caption="Middle slice of each channel")
    elif kind == "sequence":
        rows = item[:MAX_VALUES, :128]
        view.update(show="heatmap", image=_png(_heat(rows)), steps=int(item.shape[0]), features=int(item.shape[1]),
                    caption=f"{item.shape[0]} steps × {item.shape[1]} numbers")
    else:
        flat = item.reshape(-1)
        view.update(show="values", values=[round(float(v), 4) for v in flat[:MAX_VALUES]], total=int(flat.numel()))
    return view


def peek(request, model, inputs, graph, fingerprint):
    from telos.blueprint_runner import _detect_adapter

    if not isinstance(model, Architecture):
        raise ValueError("Peek works on block Blueprints, not Python ones.")
    node = request.get("node")
    if node not in model.order and node not in inputs:
        raise ValueError(f"There is no block called {node!r}.")
    trained = False
    checkpoint = (request.get("checkpoint") or "").strip()
    if checkpoint and Path(checkpoint).is_file():
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if saved.get("source_hash") == fingerprint:
            model.load_state_dict(saved["weights"])
            trained = True
    model.eval()
    adapter = _detect_adapter(request, inputs, graph)
    batch, source = _example(adapter, request, inputs, graph)
    with torch.inference_mode():
        _, values = model.execute(batch)
    value = batch.get(node) if node in inputs else values[node]
    first = next(iter(batch))
    result = {"node": node, "trained": trained, "source": source, "view": _view(value, adapter)}
    if node != first:
        result["input"] = _view(batch[first], adapter)
    return result
