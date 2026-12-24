"""Desktop execution of Blueprint models across image, text, tabular, sequence, graph, multimodal, and adversarial workflows."""

import contextlib
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageOps

from telos.blueprints import Architecture, describe, sample_inputs

TEXT_ALPHABET = " abcdefghijklmnopqrstuvwxyz.,!?\n"
TEXT_CORPUS = (
    "telos designs neural graphs visually. "
    "build layers, subgraphs, loops, and experts. "
    "train from scratch and inspect every tensor. "
    "compose models without writing code.\n"
) * 8


def load_model(source, *, trusted_python=False):
    try:
        graph = json.loads(source)
    except json.JSONDecodeError:
        if not trusted_python:
            raise ValueError("Python execution requires approval.")
        scope = {"__name__": "__telos_blueprint__"}
        exec(compile(source, "<blueprint>", "exec"), scope)
        return scope["build_model"](), scope["INPUTS"], {}
    from telos.blueprints import apply_sizes
    graph = apply_sizes(graph)  # shared sizes become numbers, so data loaders read plain shapes
    return Architecture(graph, trusted_python=trusted_python), graph["inputs"], graph


def _image_paths(folder):
    files = sorted(
        p for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not files:
        raise ValueError("Choose a folder with PNG, JPEG or WebP images.")
    return files


def _read_image(path, size):
    with Image.open(path) as image:
        return ImageOps.fit(image.convert("RGB"), (size, size))


def load_images(folder, size):
    if folder:
        for path in _image_paths(folder):
            yield _read_image(path, size)
        return

    # Built-in Shapes dataset for verifying generative image pipelines.
    for index in range(64):
        image = Image.new("RGB", (size, size), "#151a30")
        draw = ImageDraw.Draw(image)
        radius = max(2, size // 4)
        x = size // 2 + (index % 5 - 2)
        y = size // 2 + (index // 5 % 5 - 2)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#ffb63a")
        yield image


def load_labeled_images(size, num_classes=4):
    palette = [("#151a30", "#ffb63a"), ("#1d2b1f", "#5fd38d"), ("#2b161c", "#f26b6b"), ("#172433", "#6bb6ff")]
    images, labels = [], []
    for index in range(48):
        cls = index % min(num_classes, len(palette))
        bg, fg = palette[cls]
        image = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(image)
        pad = max(2, size // 4)
        if cls == 0:
            draw.ellipse((pad, pad, size - pad, size - pad), fill=fg)
        elif cls == 1:
            draw.rectangle((pad, pad, size - pad, size - pad), fill=fg)
        elif cls == 2:
            draw.polygon([(size // 2, pad), (size - pad, size - pad), (pad, size - pad)], fill=fg)
        else:
            draw.line((pad, pad, size - pad, size - pad), fill=fg, width=max(2, size // 8))
            draw.line((size - pad, pad, pad, size - pad), fill=fg, width=max(2, size // 8))
        images.append(image_tensor(image))
        labels.append(cls)
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def image_tensor(image):
    return (
        torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        .reshape(image.height, image.width, 3)
        .permute(2, 0, 1)
        .float()
        .div(127.5)
        .sub(1)
    )


def _encode_text(text, vocab_size=len(TEXT_ALPHABET)):
    table = {ch: idx for idx, ch in enumerate(TEXT_ALPHABET[:vocab_size])}
    return [table.get(ch.lower(), 0) for ch in text]


def _decode_text(tokens):
    return "".join(TEXT_ALPHABET[int(t) % len(TEXT_ALPHABET)] for t in tokens)


def _build_optimizer(params, name="adamw", lr=0.001):
    name = (name or "adamw").lower()
    lr = float(lr)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    return torch.optim.AdamW(params, lr=lr)


def _detect_adapter(request, inputs, graph):
    explicit = (request.get("adapter") or "").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    configured = (graph.get("training") or {}).get("adapter")
    if configured:
        return configured
    if "images" in inputs and "tokens" in inputs:
        return "multimodal"
    if "images" in inputs:
        return "image"
    if "image" in inputs:
        return "image_classifier"
    if "tokens" in inputs:
        return "text"
    if "sequence" in inputs:
        return "sequence"
    if "nodes" in inputs and "edges" in inputs:
        return "graph"
    if "noise" in inputs and "real" in inputs:
        return "adversarial"
    return "tabular"


def _downsample(values, limit=40):
    if len(values) <= limit:
        return [round(v, 5) for v in values]
    step = (len(values) - 1) / (limit - 1)
    return [round(values[min(len(values) - 1, round(i * step))], 5) for i in range(limit)]


def _tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t))


class _MemoryMeter:
    """Measure training tensor memory on any device during a real run.

    Activations are the tensors autograd saves for backward. Their bytes are
    summed per micro-step, counting each storage once, and the largest step is
    kept. Weights, gradients and optimizer state are read from the tensors.
    """

    def __init__(self, model):
        self._model = model
        self._params = None
        self._seen = set()
        self._step = 0
        self.activations = 0
        self.optimizers = []

    def _pack(self, tensor):
        if self._params is None:
            # Read after the model moves to its device. Weights saved for backward count as weights.
            self._params = {(p.device, p.untyped_storage().data_ptr()) for p in self._model.parameters()}
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        if key not in self._seen and key not in self._params:
            self._seen.add(key)
            self._step += storage.nbytes()
            self.activations = max(self.activations, self._step)
        return tensor

    def step_done(self):
        self._seen.clear()
        self._step = 0

    @contextlib.contextmanager
    def watch(self):
        from torch.optim.optimizer import register_optimizer_step_post_hook

        def seen(optimizer, *_):
            if all(optimizer is not known for known in self.optimizers):
                self.optimizers.append(optimizer)
            self.step_done()

        hook = register_optimizer_step_post_hook(seen)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            with torch.autograd.graph.saved_tensors_hooks(self._pack, lambda tensor: tensor):
                yield self
        finally:
            hook.remove()

    def report(self, model, device):
        params = list(model.parameters())
        state = [value for optimizer in self.optimizers for entry in optimizer.state.values()
                 for value in entry.values()]
        result = {
            "device": device,
            "weights": _tensor_bytes(params),
            "gradients": _tensor_bytes(p.grad for p in params),
            "optimizer": _tensor_bytes(state),
            "activations": self.activations,
        }
        result["total"] = sum(result[key] for key in ("weights", "gradients", "optimizer", "activations"))
        if device == "cuda":
            result["allocator_peak"] = torch.cuda.max_memory_allocated()
        return result


HELD_OUT = "one-in-five"  # how a classifier's own file is split; recorded in its checkpoint


HELD_OUT_SERIES = "last-fifth"  # how a forecaster's own series is split: its final stretch is never trained on


def series_cutoff(rows, length):
    """The first row of a series that training never sees: the final fifth, as long as at least one
    window is left to train on. None when the series is too short to spare any."""
    cutoff = rows - rows // 5
    return cutoff if rows // 5 and cutoff > length else None


def series_scale(rows):
    """Each column's middle and spread, so a model sees every column around 0 whatever its units.
    Worked out from the rows it trains on only; saved with it, and undone in what it predicts."""
    mean, spread = rows.mean(dim=0), rows.std(dim=0, unbiased=False).clamp_min(1e-6)
    return {"mean": [float(v) for v in mean], "std": [float(v) for v in spread]}


def scale_series(values, scale):
    return values if not scale else (values - torch.tensor(scale["mean"])) / torch.tensor(scale["std"])


def unscale_series(values, scale):
    return values if not scale else values * torch.tensor(scale["std"]) + torch.tensor(scale["mean"])


def held_out_split(count):
    """The rows a model trains on and the ones kept back to test it: one in five, shuffled the same
    way every time, so a file sorted by class still tests every class."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(1234)).tolist()
    kept = set(order[:count // 5]) if count >= 5 else set()
    return [i for i in range(count) if i not in kept], sorted(kept)


def _load_tabular(folder, feat_dim, num_classes=4, fresh_seed=None):
    if folder:
        if not Path(folder).is_file():
            raise ValueError("Select a CSV file for tabular training.")
        rows, labels = [], []
        with Path(folder).open("r", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                try:
                    nums = [float(v) for v in row]
                except ValueError:
                    continue
                if len(nums) >= 2:
                    vec = nums[:-1]
                    vec = (vec + [0.0] * feat_dim)[:feat_dim]
                    rows.append(vec)
                    labels.append(int(nums[-1]) % num_classes)
        if not rows:
            raise ValueError("No numeric rows found in the selected CSV.")
        return torch.tensor(rows, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
    gen = torch.Generator().manual_seed(7)
    centers = torch.randn((num_classes, feat_dim), generator=gen) * 1.8
    if fresh_seed is not None:  # the same classes, new examples of them
        gen = torch.Generator().manual_seed(fresh_seed)
    xs, ys = [], []
    for i in range(96):
        cls = i % num_classes
        xs.append(centers[cls] + 0.35 * torch.randn((feat_dim,), generator=gen))
        ys.append(cls)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def _load_text_tokens(path, vocab_size):
    text = Path(path).read_text(encoding="utf-8") if path else TEXT_CORPUS
    tokens = _encode_text(text, vocab_size=vocab_size)
    if len(tokens) < 20:
        raise ValueError("Choose a longer text file with at least 20 tokens.")
    return torch.tensor(tokens, dtype=torch.long)


def _make_sequences(count, seq_len, feat_dim, seed=11):
    gen = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 4 * math.pi, seq_len + 1)
    xs, ys, labels = [], [], []
    for i in range(count):
        cls = i % 4
        freq = 0.6 + 0.45 * cls
        phase = float(torch.rand(1, generator=gen).item()) * math.pi
        wave = torch.sin(t * freq + phase)
        feats = torch.stack([wave * (1.0 + 0.1 * d) + 0.05 * torch.randn(seq_len + 1, generator=gen) for d in range(feat_dim)], dim=-1)
        xs.append(feats[:-1])
        ys.append(feats[1:])
        labels.append(cls)
    return torch.stack(xs), torch.stack(ys), torch.tensor(labels, dtype=torch.long)


def _make_graphs(feat_dim, num_classes=3, seed=13):
    gen = torch.Generator().manual_seed(seed)
    graphs = []
    node_counts = [5, 6, 8, 10]
    for i in range(36):
        cls = i % num_classes
        n = node_counts[i % len(node_counts)]
        base = torch.zeros((n, feat_dim))
        base[:, cls::num_classes] = 1.5
        nodes = base + 0.25 * torch.randn((n, feat_dim), generator=gen)
        # Ring + chord edges for variable node count N
        src = list(range(n)) + list(range(n))
        dst = [(k + 1) % n for k in range(n)] + [(k + 2) % n for k in range(n)]
        edges = torch.tensor([src, dst], dtype=torch.long)
        graphs.append((nodes, edges, cls))
    return graphs


def _make_multimodal(size=16, seq_len=8, vocab_size=128):
    captions = ["yellow circle", "green square", "red triangle", "blue cross"]
    imgs, lbls = load_labeled_images(size, num_classes=4)
    toks = []
    for lbl in lbls.tolist():
        encoded = _encode_text(captions[lbl], vocab_size=min(vocab_size, len(TEXT_ALPHABET)))
        encoded = (encoded + [0] * seq_len)[:seq_len]
        toks.append(encoded)
    return imgs, torch.tensor(toks, dtype=torch.long), lbls


def _save_png(pixels, directory):
    if pixels.ndim == 3:
        pixels = pixels.unsqueeze(0)
    if pixels.ndim != 4 or pixels.shape[1] != 3 or not torch.isfinite(pixels).all():
        raise ValueError("Image output must be a finite RGB tensor shaped [batch, 3, height, width].")
    if float(pixels.min()) < -0.05:
        pixels = pixels.clamp(-1, 1).add(1).mul(0.5)
    rgb = pixels[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous()
    image = Image.frombytes("RGB", (rgb.shape[1], rgb.shape[0]), bytes(rgb.flatten().tolist()))
    output = tempfile.NamedTemporaryFile(prefix="sample-", suffix=".png", dir=directory, delete=False)
    with output:
        image.save(output, format="PNG")
    return {
        "kind": "image",
        "image": output.name,
        "width": image.width,
        "height": image.height,
        "rgb": rgb.flatten().tolist(),
    }


def _paired_data(adapter, request, inputs, graph):
    from telos.blueprint_media import geometry, windows, paired
    if adapter == "paired":
        x, y = paired(request.get("dataset"), inputs, graph["outputs"])
        return x, y, None
    name = next(iter(inputs))
    loader = geometry if adapter in {"points", "volume"} else windows
    x, y, rate = loader(adapter, inputs[name]["shape"], request.get("dataset"))
    key = (graph.get("inference") or {}).get("output") or next(iter(graph["outputs"]))
    return {name: x}, {key: y}, rate


def _train(request, model, inputs, graph, fingerprint, *, managed=False, meter=None):
    adapter = _detect_adapter(request, inputs, graph)
    if request.get("dataset") and adapter not in {"image", "text", "tabular", "points", "volume", "audio", "video", "sequence", "paired"}:
        raise ValueError(f"{adapter} currently supports only the built-in dataset.")
    train_cfg = graph.get("training") or {}
    steps = int(request.get("steps", train_cfg.get("steps") or 60)) if managed else int(request.get("steps") or train_cfg.get("steps") or 60)
    if steps < 1 or (not managed and steps > 5000):
        raise ValueError("Choose a positive update count. For more than 5000 updates use Training → Projects.")
    lr = float(request.get("lr") or train_cfg.get("lr") or 0.001)
    opt_name = request.get("optimizer") or train_cfg.get("optimizer") or "adamw"
    batch_size = max(1, int(request.get("batch_size") or train_cfg.get("batch_size") or 8))

    device = request.get("device", "auto") if managed else "cpu"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("Choose CPU, CUDA or Apple GPU.")
    accum = int(request.get("accumulation", 1)) if managed else 1
    if accum < 1 or (adapter == "adversarial" and accum != 1):
        raise ValueError("Use positive accumulation, or 1 for adversarial training.")
    model.to(device)
    if managed:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{count:,} trainable parameters · {device} · {steps:,} updates · accumulation {accum}", flush=True)

    losses = []
    pending = []

    def record(value):
        losses.append(value)
        step = len(losses)
        if managed and (step in (1, steps) or step % min(100, max(1, steps // 100)) == 0):
            print(f"Step {step}/{steps} | Loss: {value:.8f}", flush=True)

    def update(loss):
        if not torch.isfinite(loss):
            raise ValueError("Loss diverged. Try a lower learning rate.")
        if not pending:
            optimizer.zero_grad(set_to_none=True)
        (loss / accum).backward()
        if meter:
            meter.step_done()
        pending.append(float(loss.detach()))
        if len(pending) == accum:
            optimizer.step()
            record(sum(pending) / accum)
            pending.clear()

    metrics = {}
    held_out = None
    scale = None
    param_ownership = {}
    routing_utilization = None
    sample_count = 0
    model.train()
    started = time.perf_counter()

    if adapter in {"points", "volume", "audio", "video", "paired"}:
        xs, targets, _ = _paired_data(adapter, request, inputs, graph)
        if request.get("dataset") and adapter != "paired":
            # Your own file: one clip or cloud in five is kept back, so Evaluation can test on ones it never saw.
            trained, kept = held_out_split(len(next(iter(xs.values()))))
            if kept:
                xs = {k: x[trained] for k, x in xs.items()}
                targets = {k: y[trained] for k, y in targets.items()}
                held_out = HELD_OUT
        sample_count = len(next(iter(xs.values())))
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            idx = torch.randint(sample_count, (min(batch_size, sample_count),))
            out = model(**{k: x[idx].to(device) for k, x in xs.items()})
            if any(out[k].shape != y[idx].shape for k, y in targets.items()):
                raise ValueError("Each prediction must match its target shape.")
            loss = sum(F.mse_loss(out[k], y[idx].to(device)) for k, y in targets.items())
            if not torch.isfinite(loss):
                raise ValueError("Loss diverged. Try a lower learning rate.")
            update(loss)
    elif adapter == "image":
        shape = inputs.get("images", {}).get("shape", [])
        if len(shape) != 4 or shape[1] != 3 or shape[2] != shape[3] or not 8 <= shape[2] <= 256:
            raise ValueError("The image trainer expects an images input shaped [batch, 3, size, size].")
        folder = request.get("dataset")
        paths = _image_paths(folder) if folder else None
        if paths:
            # Your own pictures: one in five is kept back, so Evaluation can compare with ones it never saw.
            trained, kept = held_out_split(len(paths))
            if kept:
                paths = [paths[i] for i in trained]
                held_out = HELD_OUT
        images = None if paths else torch.stack([image_tensor(img) for img in load_images(None, shape[2])])
        sample_count = len(paths) if paths else len(images)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            indices = torch.randint(sample_count, (min(batch_size, sample_count),))
            batch = (torch.stack([image_tensor(_read_image(paths[i], shape[2])) for i in indices.tolist()])
                     if paths else images[indices])
            output = model(images=batch.to(device))
            loss = output["loss"]
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("The model must return a finite scalar loss.")
            update(loss)

    elif adapter == "image_classifier":
        in_name = "image" if "image" in inputs else next(iter(inputs))
        shape = inputs[in_name]["shape"]
        size = shape[2] if len(shape) == 4 else 16
        out_key = (graph.get("inference") or {}).get("output") or next(iter(graph.get("outputs", {"logits": ""})), "logits")
        # Shapes vary in place, size and colour, so the model has to learn the shape itself.
        from telos.blueprint_starters import varied_shapes
        shapes, labels = varied_shapes(size, 480, seed=0)
        xs, ys = torch.stack([image_tensor(img) for img in shapes]), torch.tensor(labels)
        sample_count = len(xs)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            idx = torch.randint(len(xs), (min(batch_size, len(xs)),))
            out = model(**{in_name: xs[idx].to(device)})
            logits = out[out_key] if isinstance(out, dict) else out
            loss = F.cross_entropy(logits, ys[idx].to(device))
            update(loss)
        with torch.inference_mode():
            pred = torch.cat([model(**{in_name: chunk.to(device)})[out_key].argmax(dim=-1).cpu() for chunk in xs.split(batch_size)])
            metrics["accuracy"] = round(float((pred == ys).float().mean()), 4)

    elif adapter in {"tabular", "colors", "color_names"}:
        in_name = next(iter(inputs))
        feat_dim = int(inputs[in_name]["shape"][-1])
        out_key = (graph.get("inference") or {}).get("output") or next(iter(graph.get("outputs", {"logits": ""})), "logits")
        if adapter == "colors":
            xs = torch.rand(768, 3, generator=torch.Generator().manual_seed(37))
            ys = xs.argmax(dim=1)
        elif adapter == "color_names":
            from telos.blueprint_starters import named_colors
            xs, ys = named_colors(2000, seed=0)
        else:
            xs, ys = _load_tabular(request.get("dataset"), feat_dim, num_classes=4)
            if request.get("dataset"):
                # Your own file: one row in five is kept back, so Evaluation can test on rows it never saw.
                trained, kept = held_out_split(len(xs))
                if kept:
                    xs, ys = xs[trained], ys[trained]
                    held_out = HELD_OUT
        sample_count = len(xs)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            idx = torch.randint(len(xs), (min(batch_size, len(xs)),))
            out = model(**{in_name: xs[idx].to(device)})
            logits = out[out_key] if isinstance(out, dict) else out
            if adapter == "colors" and logits.shape != (len(idx), 3):
                raise ValueError("End with a Linear block with 3 outputs, one for red, green and blue.")
            loss = F.cross_entropy(logits, ys[idx].to(device))
            update(loss)
        with torch.inference_mode():
            pred = torch.cat([model(**{in_name: chunk.to(device)})[out_key].argmax(dim=-1).cpu() for chunk in xs.split(batch_size)])
            metrics["accuracy"] = round(float((pred == ys).float().mean()), 4)

    elif adapter == "text":
        in_name = "tokens" if "tokens" in inputs else next(iter(inputs))
        seq_len = int(inputs[in_name]["shape"][1])
        out_key = (graph.get("inference") or {}).get("output") or "scores"
        corpus = _load_text_tokens(request.get("dataset"), vocab_size=len(TEXT_ALPHABET))
        sample_count = len(corpus)
        if sample_count <= seq_len:
            raise ValueError(f"Choose a text dataset with at least {seq_len + 1} tokens.")
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            starts = torch.randint(0, len(corpus) - seq_len, (batch_size,))
            x = torch.stack([corpus[s:s + seq_len] for s in starts])
            y = torch.stack([corpus[s + 1:s + seq_len + 1] for s in starts])
            out = model(**{in_name: x.to(device)})
            logits = out[out_key]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.to(device).reshape(-1))
            if "aux_loss" in out:
                loss = loss + 0.01 * out["aux_loss"]
            if "utilization" in out:
                routing_utilization = [round(float(v), 4) for v in out["utilization"].detach().tolist()]
            update(loss)

    elif adapter in {"sequence", "sequence_classifier"}:
        in_name = "sequence" if "sequence" in inputs else next(iter(inputs))
        seq_len = int(inputs[in_name]["shape"][1])
        feat_dim = int(inputs[in_name]["shape"][2])
        out_key = (graph.get("inference") or {}).get("output") or next(iter(graph.get("outputs", {})), "prediction")
        if request.get("dataset"):
            from telos.blueprint_media import series
            xs, ys = series(request["dataset"], seq_len, feat_dim)
            # Your own series: its final fifth is kept back, so Evaluation can test on steps it never saw.
            # Window i predicts rows i+1 … i+seq_len, so it trains only if all of them come before the cutoff.
            cutoff = series_cutoff(len(xs) + seq_len, seq_len)
            if cutoff:
                xs, ys = xs[:cutoff - seq_len], ys[:cutoff - seq_len]
                held_out = HELD_OUT_SERIES
            scale = series_scale(torch.cat([xs[:, 0], ys[-1]]))  # every row it trains on, once
            xs, ys = scale_series(xs, scale), scale_series(ys, scale)
        else:
            xs, ys, labels = _make_sequences(48, seq_len, feat_dim)
        sample_count = len(xs)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            idx = torch.randint(len(xs), (min(batch_size, len(xs)),))
            out = model(**{in_name: xs[idx].to(device)})
            pred = out[out_key]
            loss = F.cross_entropy(pred, labels[idx].to(device)) if adapter == "sequence_classifier" else F.mse_loss(pred, ys[idx].to(device))
            if "utilization" in out:
                routing_utilization = [round(float(v), 4) for v in out["utilization"].detach().tolist()]
            update(loss)
        if adapter == "sequence_classifier":
            with torch.inference_mode():
                pred = torch.cat([model(**{in_name: chunk.to(device)})[out_key].argmax(dim=-1).cpu() for chunk in xs.split(batch_size)])
                metrics["accuracy"] = round(float((pred == labels).float().mean()), 4)

    elif adapter == "graph":
        feat_dim = int(inputs["nodes"]["shape"][-1])
        out_key = (graph.get("inference") or {}).get("output") or "logits"
        dataset = _make_graphs(feat_dim, num_classes=3)
        sample_count = len(dataset)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for step in range(steps * accum):
            nodes, edges, label = dataset[step % len(dataset)]
            out = model(nodes=nodes.to(device), edges=edges.to(device))
            loss = F.cross_entropy(out[out_key], torch.tensor([label], dtype=torch.long).to(device))
            update(loss)
        with torch.inference_mode():
            correct = sum(int(model(nodes=n.to(device), edges=e.to(device))[out_key].argmax(dim=-1).item() == y) for n, e, y in dataset)
            metrics["accuracy"] = round(correct / len(dataset), 4)
            metrics["tested_node_counts"] = sorted({n.shape[0] for n, _, _ in dataset})

    elif adapter == "multimodal":
        img_size = int(inputs["images"]["shape"][2])
        seq_len = int(inputs["tokens"]["shape"][1])
        imgs, toks, _ = _make_multimodal(size=img_size, seq_len=seq_len)
        sample_count = len(imgs)
        optimizer = _build_optimizer(model.parameters(), opt_name, lr)
        for _ in range(steps * accum):
            idx = torch.randint(len(imgs), (min(batch_size, len(imgs)),))
            out = model(images=imgs[idx].to(device), tokens=toks[idx].to(device))
            loss = out["loss"]
            update(loss)

    elif adapter == "adversarial":
        if not isinstance(model, Architecture):
            raise ValueError("Adversarial multi-model training requires a Graph Blueprint with parameter groups.")
        groups = model.parameter_groups()
        g_params = [p for _, p in groups.get("generator", [])]
        d_params = [p for _, p in groups.get("discriminator", [])]
        if not g_params or not d_params:
            raise ValueError("Assign nodes to 'generator' and 'discriminator' parameter groups for adversarial training.")
        param_ownership = {
            "generator": [name for name, _ in groups["generator"]],
            "discriminator": [name for name, _ in groups["discriminator"]],
        }
        opt_g = _build_optimizer(g_params, opt_name, lr)
        opt_d = _build_optimizer(d_params, opt_name, lr)
        dim = int(inputs["real"]["shape"][-1])
        real_pool = torch.randn(64, dim) * 0.4 + 0.5
        sample_count = len(real_pool)
        d_losses, g_losses = [], []
        for _ in range(steps * accum):
            real_batch = real_pool[torch.randint(len(real_pool), (batch_size,))].to(device)
            z = torch.randn(batch_size, int(inputs["noise"]["shape"][-1])).to(device)
            # Discriminator update
            opt_d.zero_grad()
            out_d = model(noise=z, real=real_batch)
            fake_detached = out_d["fake"].detach()
            fake_score_d = model.execute_subgraph("discriminator", {"x": fake_detached})["score"]
            loss_d = (
                F.binary_cross_entropy_with_logits(out_d["real_score"], torch.ones_like(out_d["real_score"]))
                + F.binary_cross_entropy_with_logits(fake_score_d, torch.zeros_like(fake_score_d))
            )
            loss_d.backward()
            opt_d.step()
            d_losses.append(float(loss_d.detach()))

            # Generator update
            opt_g.zero_grad()
            z2 = torch.randn(batch_size, int(inputs["noise"]["shape"][-1])).to(device)
            out_g = model(noise=z2, real=real_batch)
            loss_g = F.binary_cross_entropy_with_logits(out_g["fake_score"], torch.ones_like(out_g["fake_score"]))
            loss_g.backward()
            opt_g.step()
            g_losses.append(float(loss_g.detach()))
            record(float(loss_d.detach() + loss_g.detach()))
        metrics["discriminator_loss"] = round(sum(d_losses[-10:]) / len(d_losses[-10:]), 4)
        metrics["generator_loss"] = round(sum(g_losses[-10:]) / len(g_losses[-10:]), 4)

    else:
        raise ValueError(f"Unsupported training adapter {adapter!r}.")

    elapsed = time.perf_counter() - started
    root = Path.cwd() / "checkpoints" if managed else Path.cwd()
    root.mkdir(exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix="blueprint-", dir=root))
    if managed:
        (output_dir / "blueprint.json").write_text(request["source"], encoding="utf-8")
    checkpoint = output_dir / "weights.pt"
    torch.save(
        {
            "source_hash": fingerprint,
            "blueprint_name": graph.get("name", "Blueprint"),
            "adapter": adapter,
            "steps": steps,
            "dataset": request.get("dataset") or None,
            "held_out": held_out,
            "scale": scale,
            "weights": model.state_dict(),
        },
        checkpoint,
    )
    result = {
        "checkpoint": str(checkpoint),
        "adapter": adapter,
        "images": sample_count,
        "samples": sample_count,
        "steps": steps,
        "initial_loss": sum(losses[:10]) / len(losses[:10]),
        "final_loss": sum(losses[-10:]) / len(losses[-10:]),
        "loss_history": _downsample(losses),
        "elapsed_seconds": elapsed,
        "updates_per_second": steps / elapsed,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "best_loss": min(losses),
        "best_step": losses.index(min(losses)) + 1,
        "last_loss": losses[-1],
        "metrics": metrics,
    }
    if meter:
        result["memory"] = meter.report(model, device)
    if param_ownership:
        result["param_ownership"] = param_ownership
    if routing_utilization is not None:
        result["routing_utilization"] = routing_utilization
    from telos.blueprint_starters import predictions
    shown = predictions(adapter, model, inputs, graph, request, device)
    if shown:
        result["predictions"] = shown
    return result


def _sample(request, model, inputs, graph, fingerprint):
    checkpoint = Path(request["checkpoint"]).resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["source_hash"] != fingerprint:
        raise ValueError("This checkpoint belongs to different Blueprint source.")
    model.load_state_dict(saved["weights"])
    model.eval()
    adapter = saved.get("adapter") or _detect_adapter(request, inputs, graph)
    inf_cfg = graph.get("inference") or {}
    entry = inf_cfg.get("entry") or "root"
    mode = inf_cfg.get("mode") or ("image" if adapter == "image" else "tensor")

    # 1. Explicit graph subgraph entry (e.g. DDPM "subgraph:sampler" or GAN "subgraph:generator")
    if isinstance(model, Architecture) and entry.startswith("subgraph:"):
        sub_name = entry.split(":", 1)[1]
        sub_spec = model._subgraphs_spec[sub_name]
        sub_inputs = sample_inputs(sub_spec["inputs"])
        with torch.inference_mode():
            out = model.execute_subgraph(sub_name, sub_inputs)
        out_key = inf_cfg.get("output") or next(iter(out))
        tensor = out[out_key]
        if mode == "image":
            res = _save_png(tensor, checkpoint.parent)
            res["tensors"] = describe(out)
            return res
        return {
            "kind": "numeric",
            "values": [round(float(v), 4) for v in tensor.reshape(-1)[:24].tolist()],
            "tensors": describe(out),
        }

    # 2. Legacy custom Python / custom Graph node implementing .sample()
    sampler = model
    if isinstance(model, Architecture):
        node = request.get("sampler_node")
        if node and node in model.order and callable(getattr(model.layers[model.order.index(node)], "sample", None)):
            sampler = model.layers[model.order.index(node)]
        elif not callable(getattr(model, "sample", None)):
            sampler = None
    if sampler is not None and callable(getattr(sampler, "sample", None)):
        with torch.inference_mode():
            pixels = sampler.sample()
        return _save_png(pixels, checkpoint.parent)

    # 3. Direct graphical inference across modalities
    with torch.inference_mode():
        if adapter == "text" or mode == "text":
            in_name = "tokens" if "tokens" in inputs else next(iter(inputs))
            seq_len = int(inputs[in_name]["shape"][1])
            out_key = inf_cfg.get("output") or "scores"
            prompt = (request.get("prompt") or "telos ").strip() or "telos "
            tokens = _encode_text(prompt, vocab_size=len(TEXT_ALPHABET))
            routing = None
            for _ in range(24):
                window = tokens[-seq_len:]
                inp = torch.tensor([window], dtype=torch.long)
                out = model(**{in_name: inp})
                next_token = int(out[out_key][0, -1].argmax(dim=-1).item())
                tokens.append(next_token)
                if "utilization" in out:
                    routing = [round(float(v), 4) for v in out["utilization"].tolist()]
            result = {"kind": "text", "text": _decode_text(tokens), "tensors": describe(out)}
            if routing is not None:
                result["routing_utilization"] = routing
            return result

        if mode == "image":
            in_name = "images" if "images" in inputs else next(iter(inputs))
            size = int(inputs[in_name]["shape"][2])
            sample_img = next(load_images(request.get("dataset"), size))
            out = model(**{in_name: image_tensor(sample_img).unsqueeze(0)})
            out_key = inf_cfg.get("output") or "reconstruction"
            res = _save_png(out[out_key], checkpoint.parent)
            res["tensors"] = describe(out)
            return res

        if adapter == "graph":
            test_n = int(request.get("test_nodes") or 9)
            feat_dim = int(inputs["nodes"]["shape"][-1])
            nodes = torch.randn(test_n, feat_dim)
            src = list(range(test_n)) + list(range(test_n))
            dst = [(k + 1) % test_n for k in range(test_n)] + [(k + 2) % test_n for k in range(test_n)]
            edges = torch.tensor([src, dst], dtype=torch.long)
            out = model(nodes=nodes, edges=edges)
            out_key = inf_cfg.get("output") or "logits"
            probs = F.softmax(out[out_key][0], dim=-1).tolist()
            return {
                "kind": "probabilities",
                "probabilities": [round(float(p), 4) for p in probs],
                "predicted_class": int(torch.tensor(probs).argmax().item()),
                "tested_nodes": test_n,
                "tensors": describe(out),
            }

        if adapter in {"points", "volume", "audio", "video", "paired"}:
            xs, targets, rate = _paired_data(adapter, request, inputs, graph)
            out = model(**{k: x[:1] for k, x in xs.items()})
            pred = out[next(iter(targets))][0]
            if adapter == "points":
                return {"kind": "points", "points": pred[:2048].tolist()}
            if adapter == "volume":
                if pred.numel() > 262144:
                    raise ValueError("Preview supports up to 262144 voxels.")
                return {"kind": "volume", "slices": pred[0].clamp(0, 1).mul(255).byte().tolist()}
            if adapter == "video":
                return _save_png(torch.cat(pred.unbind(1), dim=-1), checkpoint.parent)
            if adapter == "audio":
                noisy = next(iter(xs.values()))[0]
                clean = next(iter(targets.values()))[0]
                return {
                    "kind": "audio", "rate": rate,
                    "samples": pred.flatten().clamp(-1, 1).tolist(),
                    "noisy": noisy.flatten().clamp(-1, 1).tolist(),
                    "input_mse": float(F.mse_loss(noisy, clean)),
                    "output_mse": float(F.mse_loss(pred, clean)),
                }
            return {"kind": "numeric", "values": pred.flatten()[:64].tolist(), "tensors": describe(out)}
        if adapter == "sequence":
            in_name = "sequence" if "sequence" in inputs else next(iter(inputs))
            test_len = int(request.get("test_length") or (int(inputs[in_name]["shape"][1]) + 6))
            feat_dim = int(inputs[in_name]["shape"][2])
            if request.get("dataset"):
                from telos.blueprint_media import series
                test_len = inputs[in_name]["shape"][1]
                xs = scale_series(series(request["dataset"], test_len, feat_dim)[1][-1:], saved.get("scale"))
            else:
                xs, _, _ = _make_sequences(1, test_len, feat_dim, seed=99)
            out = model(**{in_name: xs})
            out_key = inf_cfg.get("output") or "prediction"
            following = unscale_series(out[out_key][0, -1], saved.get("scale") if request.get("dataset") else None)
            return {
                "kind": "numeric",
                "tested_length": test_len,
                "values": [round(float(v), 4) for v in following.tolist()],
                "tensors": describe(out),
            }

        # Default: probabilities or inspectable tensor summary
        if adapter == "image_classifier":
            in_name = "image" if "image" in inputs else next(iter(inputs))
            xs, _ = load_labeled_images(int(inputs[in_name]["shape"][2]), num_classes=4)
            out = model(**{in_name: xs[:1]})
        elif adapter in {"colors", "color_names"}:
            color = request.get("color", "#da6242")
            if not isinstance(color, str) or len(color) != 7 or not color.startswith("#"):
                raise ValueError("Pick an RGB color.")
            rgb = [int(color[i:i+2], 16) for i in (1, 3, 5)]
            out = model(**{next(iter(inputs)): torch.tensor([rgb], dtype=torch.float32) / 255})
        elif adapter == "tabular":
            in_name = next(iter(inputs))
            xs, _ = _load_tabular(request.get("dataset"), int(inputs[in_name]["shape"][-1]), num_classes=4)
            out = model(**{in_name: xs[:1]})
        else:
            out = model(**sample_inputs(inputs))

        out_key = inf_cfg.get("output") or next(iter(out))
        if mode == "probabilities" or adapter in {"colors", "color_names"}:
            probs = F.softmax(out[out_key][0], dim=-1).tolist()
            result = {
                "kind": "probabilities",
                "probabilities": [round(float(p), 4) for p in probs],
                "predicted_class": int(torch.tensor(probs).argmax().item()),
                "tensors": describe(out),
            }
            if adapter in {"colors", "color_names"}:
                result["channels"] = rgb
                result["kind"] = "color"
            if labels := (graph.get("training") or {}).get("labels"):
                result["labels"] = labels
            if "utilization" in out:
                result["routing_utilization"] = [round(float(v), 4) for v in out["utilization"].tolist()]
            return result
        return {"kind": "tensor", "tensors": describe(out)}


def run(request, *, managed=False):
    torch.set_num_threads(2)
    torch.manual_seed(int(request.get("seed", 42)))
    source = request["source"]
    fingerprint = hashlib.sha256(source.encode()).hexdigest()
    model, inputs, graph = load_model(source, trusted_python=not managed and request.get("trusted_python") is True)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("build_model() must return a torch.nn.Module.")
    action = request["action"]
    if action == "train":
        meter = _MemoryMeter(model)
        with meter.watch():
            return _train(request, model, inputs, graph, fingerprint, managed=managed, meter=meter)
    if action == "sample":
        return _sample(request, model, inputs, graph, fingerprint)
    if action == "peek":
        from telos.blueprint_peek import peek
        return peek(request, model, inputs, graph, fingerprint)
    raise ValueError("Unknown Blueprint action.")


def main():
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = run(request)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
