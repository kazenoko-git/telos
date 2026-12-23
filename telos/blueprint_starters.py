"""Starter Blueprints that train in about a second, and what they predict on examples they never saw.

Each starter is a complete model on built-in data, so a beginner sees something work before
changing anything. After training, `predictions` shows the model fresh examples: new shapes in
new places and colours, new colours, or new text prompts.
"""

import colorsys
import random

import torch
from PIL import Image, ImageDraw

SHAPE_NAMES = ["circle", "square", "triangle", "cross"]
COLOR_NAMES = ["red", "orange", "yellow", "green", "blue", "purple", "pink"]
# Upper hue bound (degrees) of each colour name; red wraps around past pink.
_HUE_EDGES = [(15, "red"), (40, "orange"), (68, "yellow"), (165, "green"), (255, "blue"), (290, "purple"), (340, "pink"), (360, "red")]


def varied_shapes(size, count, seed):
    """`count` images of the four shapes, each at its own place, size and colours."""
    rng = random.Random(seed)
    images, labels = [], []
    for index in range(count):
        cls = index % len(SHAPE_NAMES)
        hue = rng.random()
        background = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.2, 0.7), rng.uniform(0.05, 0.3)))
        foreground = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, rng.uniform(0.5, 1), rng.uniform(0.75, 1)))
        image = Image.new("RGB", (size, size), background)
        draw = ImageDraw.Draw(image)
        side = rng.randint(size // 2, size - 2)
        x, y = rng.randint(0, size - side), rng.randint(0, size - side)
        box = (x, y, x + side - 1, y + side - 1)
        if cls == 0:
            draw.ellipse(box, fill=foreground)
        elif cls == 1:
            inset = side // 6
            draw.rectangle((x + inset, y + inset, x + side - 1 - inset, y + side - 1 - inset), fill=foreground)
        elif cls == 2:
            draw.polygon([(x + side // 2, y), (x + side - 1, y + side - 1), (x, y + side - 1)], fill=foreground)
        else:
            width = max(2, side // 5)
            draw.line((x, y, x + side - 1, y + side - 1), fill=foreground, width=width)
            draw.line((x + side - 1, y, x, y + side - 1), fill=foreground, width=width)
        images.append(image)
        labels.append(cls)
    return images, labels


def color_name(rgb):
    hue = colorsys.rgb_to_hsv(*rgb)[0] * 360
    return COLOR_NAMES.index(next(name for edge, name in _HUE_EDGES if hue < edge))


def named_colors(count, seed, spread=False):
    """Bright colours (clear enough to name) and the name of each, from its hue.

    spread=True takes each colour from the next name's stretch of the wheel in turn, so even
    eight examples show every name.
    """
    rng = random.Random(seed)
    stretches = [(low, high) for low, (high, _) in zip([0] + [edge for edge, _ in _HUE_EDGES], _HUE_EDGES)]
    hues = [rng.uniform(*stretches[i % len(stretches)]) / 360 if spread else rng.random() for i in range(count)]
    colors = [colorsys.hsv_to_rgb(hue, rng.uniform(0.55, 1), rng.uniform(0.6, 1)) for hue in hues]
    return torch.tensor(colors, dtype=torch.float32), torch.tensor([color_name(c) for c in colors], dtype=torch.long)


def _node(id, op, inputs, **params):
    return {"id": id, "op": op, "inputs": inputs, "params": params}


def starters():
    """Complete Blueprints that train in about a second and are worth looking at afterwards."""
    return {
        "shapes": {
            "version": 1, "name": "Shape spotter",
            "description": "Looks at a small picture and says which shape is in it.",
            "inputs": {"image": {"shape": [2, 3, 16, 16], "dtype": "float32"}},
            "nodes": [
                _node("look", "conv2d", ["image"], in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
                _node("keep", "relu", ["look"]),
                _node("shrink", "max_pool2d", ["keep"], kernel_size=2),
                _node("look_closer", "conv2d", ["shrink"], in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
                _node("keep_more", "relu", ["look_closer"]),
                _node("shrink_more", "max_pool2d", ["keep_more"], kernel_size=2),
                _node("flat", "flatten", ["shrink_more"], start_dim=1),
                _node("guess", "linear", ["flat"], in_features=512, out_features=4),
            ],
            "outputs": {"logits": "guess"},
            "training": {"adapter": "image_classifier", "optimizer": "adamw", "lr": 0.003, "steps": 300, "batch_size": 32,
                         "labels": SHAPE_NAMES},
            "inference": {"entry": "root", "output": "logits", "mode": "probabilities"},
        },
        "writer": {
            "version": 1, "name": "Tiny writer",
            "description": "Reads a short text and learns to continue it, one letter at a time.",
            # Change d_model or n_heads once and every block that uses it follows.
            "sizes": {"d_model": 64, "n_heads": 4},
            "inputs": {"tokens": {"shape": [2, 16], "dtype": "int64"}},
            "nodes": [
                _node("letters", "embedding", ["tokens"], num_embeddings=32, embedding_dim="$d_model"),
                _node("where", "positional_embedding", ["letters"], max_length=128, embedding_dim="$d_model"),
                _node("look_back", "attention", ["where"], embed_dim="$d_model", num_heads="$n_heads", causal=True),
                _node("remember", "add", ["look_back", "where"]),
                _node("steady", "layer_norm", ["remember"], normalized_shape="$d_model"),
                _node("think", "linear", ["steady"], in_features="$d_model", out_features=128),
                _node("bend", "gelu", ["think"]),
                _node("next_letter", "linear", ["bend"], in_features=128, out_features=32),
            ],
            "outputs": {"scores": "next_letter"},
            "training": {"adapter": "text", "optimizer": "adamw", "lr": 0.005, "steps": 400, "batch_size": 16},
            "inference": {"entry": "root", "output": "scores", "mode": "text"},
        },
        "colors": {
            "version": 1, "name": "Color namer",
            "description": "Gets the red, green and blue of a colour and names it.",
            "inputs": {"color": {"shape": [2, 3], "dtype": "float32"}},
            "nodes": [
                _node("mix", "linear", ["color"], in_features=3, out_features=32),
                _node("keep", "relu", ["mix"]),
                _node("mix_again", "linear", ["keep"], in_features=32, out_features=32),
                _node("keep_again", "relu", ["mix_again"]),
                _node("name", "linear", ["keep_again"], in_features=32, out_features=len(COLOR_NAMES)),
            ],
            "outputs": {"prediction": "name"},
            "training": {"adapter": "color_names", "optimizer": "adamw", "lr": 0.01, "steps": 400, "batch_size": 64,
                         "labels": COLOR_NAMES},
            "inference": {"output": "prediction", "mode": "probabilities"},
        },
    }


def _pixels(image_tensor):
    rgb = image_tensor.add(1).mul(127.5).clamp(0, 255).round().byte().permute(1, 2, 0).contiguous()
    return {"width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "rgb": rgb.flatten().tolist()}


def _prompts(text, count=3):
    """The first word of a few different sentences in the training text."""
    seen = []
    for sentence in text.replace("\n", ". ").split(". "):
        words = sentence.strip().split()
        if words and words[0] not in seen:
            seen.append(words[0])
        if len(seen) == count:
            break
    return [word + " " for word in seen] or ["the "]


def predictions(adapter, model, inputs, graph, request, device="cpu"):
    """What the trained model says about examples it never trained on, or None for other adapters."""
    from telos import blueprint_runner as runner

    labels = (graph.get("training") or {}).get("labels")
    out_key = (graph.get("inference") or {}).get("output")
    first = next(iter(inputs), None)
    model.eval()
    with torch.inference_mode():
        if adapter == "image_classifier":
            shape = inputs[first]["shape"]
            images, truth = varied_shapes(shape[2] if len(shape) == 4 else 16, 8, seed=2026)
            x = torch.stack([runner.image_tensor(img) for img in images])
            probs = torch.softmax(model(**{first: x.to(device)})[out_key or "logits"].float().cpu(), dim=-1)
            names = labels or SHAPE_NAMES
            items = [{"picture": _pixels(x[i]), "guess": _name(names, int(p.argmax())), "truth": names[truth[i]],
                      "confidence": round(float(p.max()), 3)} for i, p in enumerate(probs)]
            return {"kind": "pictures", "title": "New shapes it never saw", "items": items}
        if adapter in {"colors", "color_names"}:
            if adapter == "colors":
                x = torch.rand(8, 3, generator=torch.Generator().manual_seed(2026))
                truth, names = x.argmax(dim=1), labels or ["red", "green", "blue"]
            else:
                x, truth = named_colors(8, seed=2026, spread=True)
                names = labels or COLOR_NAMES
            probs = torch.softmax(model(**{first: x.to(device)})[out_key or "prediction"].float().cpu(), dim=-1)
            items = [{"color": "#" + "".join(f"{round(float(c) * 255):02x}" for c in x[i]),
                      "guess": _name(names, int(p.argmax())), "truth": names[int(truth[i])],
                      "confidence": round(float(p.max()), 3)} for i, p in enumerate(probs)]
            return {"kind": "colors", "title": "New colours it never saw", "items": items}
        if adapter == "text":
            seq_len = int(inputs[first]["shape"][1])
            dataset = request.get("dataset")
            text = open(dataset, encoding="utf-8").read() if dataset else runner.TEXT_CORPUS
            items = []
            for prompt in _prompts(text.lower()):
                tokens = runner._encode_text(prompt)
                for _ in range(24):
                    window = torch.tensor([tokens[-seq_len:]], dtype=torch.long, device=device)
                    tokens.append(int(model(**{first: window})[out_key or "scores"][0, -1].argmax()))
                items.append({"prompt": prompt, "text": runner._decode_text(tokens)[len(prompt):]})
            return {"kind": "text", "title": "What it writes after each start", "items": items}
    return None


def _name(names, index):
    return names[index] if index < len(names) else f"class {index}"
