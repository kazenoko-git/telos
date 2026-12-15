"""Desktop execution of trusted Blueprint models, with an RGB image adapter."""

import contextlib
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps

from telos.blueprints import Architecture


def load_model(source):
    try:
        graph = json.loads(source)
    except json.JSONDecodeError:
        scope = {"__name__": "__telos_blueprint__"}
        exec(compile(source, "<blueprint>", "exec"), scope)
        return scope["build_model"](), scope["INPUTS"]
    return Architecture(graph, trusted_python=True), graph["inputs"]


def load_images(folder, size):
    if folder:
        files = sorted(p for p in Path(folder).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if not files:
            raise ValueError("Choose a folder with PNG, JPEG or WebP images.")
        for path in files[:512]:
            with Image.open(path) as image:
                yield ImageOps.fit(image.convert("RGB"), (size, size))
        return

    # A deterministic and deliberately narrow dataset for verifying the pipeline.
    for index in range(64):
        image = Image.new("RGB", (size, size), "#151a30")
        draw = ImageDraw.Draw(image)
        radius = size // 4
        x = size // 2 + (index % 5 - 2)
        y = size // 2 + (index // 5 % 5 - 2)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill="#ffb63a")
        yield image


def image_tensor(image):
    return torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(
        image.height, image.width, 3
    ).permute(2, 0, 1).float().div(127.5).sub(1)


def run(request):
    torch.set_num_threads(2)
    torch.manual_seed(int(request.get("seed", 42)))
    source = request["source"]
    fingerprint = hashlib.sha256(source.encode()).hexdigest()
    model, inputs = load_model(source)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("build_model() must return a torch.nn.Module.")
    action = request["action"]
    if action == "train":
        shape = inputs.get("images", {}).get("shape", [])
        if len(shape) != 4 or shape[1] != 3 or shape[2] != shape[3] or not 8 <= shape[2] <= 256:
            raise ValueError("The image trainer expects an images input shaped [batch, 3, size, size].")
        steps = int(request["steps"])
        if not 1 <= steps <= 5000:
            raise ValueError("Choose 1 to 5000 updates.")
        images = torch.stack([image_tensor(image) for image in load_images(request.get("dataset"), shape[2])])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        losses = []
        model.train()
        for _ in range(steps):
            batch = images[torch.randint(len(images), (min(8, len(images)),))]
            output = model(images=batch)
            loss = output["loss"]
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("The model must return a finite scalar loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        output_dir = Path(tempfile.mkdtemp(prefix="blueprint-", dir=Path.cwd()))
        checkpoint = output_dir / "weights.pt"
        torch.save({"source_hash": fingerprint, "weights": model.state_dict()}, checkpoint)
        return {"checkpoint": str(checkpoint), "images": len(images), "steps": steps,
                "initial_loss": sum(losses[:10]) / len(losses[:10]),
                "final_loss": sum(losses[-10:]) / len(losses[-10:])}
    if action != "sample":
        raise ValueError("Unknown Blueprint action.")
    checkpoint = Path(request["checkpoint"]).resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["source_hash"] != fingerprint:
        raise ValueError("This checkpoint belongs to different Blueprint source.")
    model.load_state_dict(saved["weights"])
    model.eval()
    sampler = model
    if isinstance(model, Architecture):
        node = request.get("sampler_node")
        if node not in model.order:
            raise ValueError("Enter the ID of a Graph node implementing sample().")
        sampler = model.layers[model.order.index(node)]
    if not callable(getattr(sampler, "sample", None)):
        raise ValueError("The model or selected Graph node must implement sample().")
    with torch.inference_mode():
        pixels = sampler.sample()
    if pixels.ndim != 4 or pixels.shape[1] != 3 or not torch.isfinite(pixels).all():
        raise ValueError("sample() must return finite RGB tensors shaped [batch, 3, height, width].")
    rgb = pixels[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous()
    image = Image.frombytes("RGB", (rgb.shape[1], rgb.shape[0]), bytes(rgb.flatten().tolist()))
    output = tempfile.NamedTemporaryFile(prefix="sample-", suffix=".png", dir=checkpoint.parent, delete=False)
    with output:
        image.save(output, format="PNG")
    return {"image": output.name, "width": image.width, "height": image.height, "rgb": rgb.flatten().tolist()}


def main():
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = run(request)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
