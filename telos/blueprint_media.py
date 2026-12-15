"""Channel-first media windows and aligned, named tensor datasets for visual graphs."""
import csv
import wave

import numpy as np
import torch
from PIL import Image, ImageSequence


def windows(adapter, shape, path):
    channels, length, *spatial = shape[1:]
    if adapter == "audio":
        if spatial or channels != 1:
            raise ValueError("Audio needs [batch, 1, samples].")
        if path:
            with wave.open(str(path), "rb") as source:
                if source.getsampwidth() != 2:
                    raise ValueError("Choose a 16-bit PCM WAV.")
                rate = source.getframerate()
                raw = np.frombuffer(source.readframes(length * 128), dtype="<i2")
                signal = torch.from_numpy(raw.astype("float32")).view(-1, source.getnchannels()).mean(1) / 32768
        else:
            rate = 16000
            signal = torch.sin(torch.arange(length * 32) * 0.12) * 0.7
        if len(signal) < length:
            raise ValueError(f"Audio needs at least {length} samples.")
        clean = signal.unfold(0, length, length).unsqueeze(1)
    else:
        if channels != 3 or len(spatial) != 2:
            raise ValueError("Video needs [batch, 3, frames, height, width].")
        height, width = spatial
        rate = 8
        if path:
            from itertools import islice
            with Image.open(path) as source:
                rate = 1000 / max(1, source.info.get("duration", 125))
                frames = [np.array(frame.convert("RGB").resize((width, height)))
                          for frame in islice(ImageSequence.Iterator(source), length * 32)]
            if len(frames) < length:
                raise ValueError(f"Choose an animation with at least {length} frames.")
            clean = torch.tensor(np.stack(frames)).permute(3, 1, 2, 0).unfold(3, length, length)
            clean = clean.permute(3, 0, 4, 1, 2).float() / 255
        else:
            clean = torch.zeros(16, 3, length, height, width)
            for i, clip in enumerate(clean):
                for t in range(length):
                    x = (i + t) % width
                    clip[i % 3, t, height//3:2*height//3+1, x:x+4] = 1
    return clean + torch.randn_like(clean) * 0.1, clean, rate


def series(path, length, features):
    with open(path, encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        data = []
        for i, row in enumerate(rows):
            if len(row) != features:
                raise ValueError(f"Expected {features} numeric columns on row {i+1}.")
            try:
                data.append(list(map(float, row)))
            except ValueError:
                if i:
                    raise ValueError(f"Non-numeric time series on row {i+1}.") from None
    values = torch.tensor(data)
    if len(data) <= length or not torch.isfinite(values).all():
        raise ValueError(f"Provide at least {length+1} finite time steps.")
    clips = values.unfold(0, length+1, 1).transpose(1, 2)
    return clips[:, :-1], clips[:, 1:]


def paired(path, inputs, outputs):
    if not path:
        raise ValueError("Import an NPZ with one array per input and target_<output> arrays.")
    with np.load(path, allow_pickle=False) as arrays:
        xs = {k: torch.from_numpy(arrays[k]).to(getattr(torch, v.get("dtype", "float32"))) for k, v in inputs.items()}
        ys = {k: torch.from_numpy(arrays[f"target_{k}"]).float() for k in outputs if f"target_{k}" in arrays}
    if not ys or len({len(x) for x in (*xs.values(), *ys.values())}) != 1 or not len(next(iter(xs.values()))):
        raise ValueError("Supply matching nonempty input and target_<output> arrays.")
    return xs, ys


def geometry(kind, shape, path):
    if kind == "points":
        if len(shape) != 3 or shape[2] != 3:
            raise ValueError("Use point clouds shaped [batch, points, 3].")
        if path:
            data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2, max_rows=128*shape[1])
            if data.shape[1] != 3 or len(data) % shape[1]:
                raise ValueError(f"Provide XYZ rows in groups of {shape[1]} without a header.")
            clean = torch.from_numpy(data).reshape(-1, shape[1], 3)
        else:
            clean = torch.nn.functional.normalize(torch.randn(24, shape[1], 3), dim=-1)
        clean = clean - clean.mean(1, keepdim=True)
        clean = clean / clean.abs().amax((1, 2), keepdim=True).clamp_min(1e-6)
    else:
        if len(shape) != 5 or shape[1] != 1:
            raise ValueError("Use volumes shaped [batch, 1, depth, height, width].")
        if path:
            data = np.load(path, allow_pickle=False, mmap_mode="r")
            if data.ndim not in (3, 4) or list(data.shape[-3:]) != shape[2:]:
                raise ValueError(f"Use NPY volumes with spatial dimensions {shape[2:]}.")
            if data.ndim == 3:
                data = data[None]
            clean = torch.tensor(data[:64], dtype=torch.float32).unsqueeze(1)
            clean = clean - clean.amin((2, 3, 4), keepdim=True)
            clean = clean / clean.amax((2, 3, 4), keepdim=True).clamp_min(1e-6)
        else:
            axes = [torch.linspace(-1, 1, n) for n in shape[2:]]
            grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
            centers = torch.rand(16, 1, 1, 1, 3) * 0.6 - 0.3
            clean = ((grid - centers).norm(dim=-1) < 0.5).float().unsqueeze(1)
    if not clean.numel() or not torch.isfinite(clean).all():
        raise ValueError("Choose nonempty, finite 3D data.")
    return clean + torch.randn_like(clean) * 0.08, clean, None
