"""Tests for Blueprint models that make things: cleaners and makers.

Cleaners (the point, volume, audio and video denoisers, and image models that rebuild what they are given)
have a right answer, the clean original. They are scored on examples they never saw by how far their output
is from it, beside doing nothing (handing back the noisy input) or, for rebuilders, the average picture.

Makers (an image sampler, a GAN) have no right answer. Their output is compared with real examples:
how much of it falls among real ones (looks real), how much of the real ones it comes near (variety), and,
when there are training examples to check against, how much of it is a near-copy of them.
"""
import math

import torch

FRESH_SEED = 2027
CLEANERS = {"points", "volume", "audio", "video"}
KINDS = {"points": "Point cloud cleaner", "volume": "3D cleaner", "audio": "Sound cleaner", "video": "Video cleaner",
         "rebuilder": "Picture rebuilder", "image": "Picture maker", "adversarial": "Number maker"}
SHOWN = 6  # cleaned examples shown: the best and the worst
MADE_SHOWN, REAL_SHOWN = 16, 8
WAVE_SHOWN = 160  # samples of a sound drawn
NEIGHBOURS = 3  # how far around each example counts as near it
MAKES_FOR = {8: 48, 25: 128, 100: 256}  # Quick, Careful and Thorough
SPOT_POOL = 24  # pictures of each kind kept for Spot the real one


def family(adapter, graph):
    """What a Blueprint makes: 'cleaner', 'maker' or None, and how it is named."""
    entry = (graph.get("inference") or {}).get("entry") or "root"
    if adapter in CLEANERS:
        return "cleaner", KINDS[adapter]
    if adapter == "image":
        return ("maker", KINDS["image"]) if entry.startswith("subgraph:") else ("cleaner", KINDS["rebuilder"])
    if adapter == "adversarial" and entry.startswith("subgraph:"):
        return "maker", KINDS["adversarial"]
    return None, None


def _picture(tensor):
    """A [3, h, w] tensor in -1…1 as the app's picture."""
    from telos.blueprint_starters import _pixels
    return {"picture": _pixels(tensor.detach().float().cpu())}


def _look(adapter, tensor):
    """How one example looks, for the app: a picture, a line or points."""
    tensor = tensor.detach().float().cpu()
    if adapter == "audio":
        # A short stretch at full detail: skipping samples to fit a longer one draws noise that is not there.
        return {"values": [round(float(v), 4) for v in tensor.reshape(-1)[:WAVE_SHOWN]]}
    if adapter == "video":  # the middle frame, from 0…1
        return _picture(tensor[:, tensor.shape[1] // 2].clamp(0, 1) * 2 - 1)
    if adapter == "volume":  # the middle slice, from 0…1
        middle = tensor[0, tensor.shape[1] // 2].clamp(0, 1) * 2 - 1
        return _picture(middle.unsqueeze(0).repeat(3, 1, 1))
    if adapter == "points":  # seen from the front
        return {"points": [[round(float(x), 3), round(float(y), 3)] for x, y, _ in tensor[:256]]}
    return _picture(tensor.clamp(-1, 1))


def spot(request, root=None):
    """Save one pick of Spot the real one into a comparison's results file, and give back the tally."""
    import json
    import os
    from pathlib import Path
    root = Path(root or os.getcwd()).resolve() / "results"
    path = (root / Path(str(request.get("path", ""))).name).resolve()
    if path.parent != root or path.suffix != ".json" or not path.is_file():
        raise ValueError("Picks are saved only with a comparison's results.")
    found = json.loads(path.read_text(encoding="utf-8"))
    suite, model = str(request.get("suite")), str(request.get("model"))
    if found.get("schema") != "telos.desktop.comparison.v1" or model not in (found.get("made") or {}).get(suite, {}):
        raise ValueError("That model made no pictures in this comparison.")
    tally = found.setdefault("spotted", {}).setdefault(suite, {}).setdefault(model, {"right": 0, "total": 0})
    tally["total"] += 1
    tally["right"] += 1 if request.get("right") is True else 0
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(found), encoding="utf-8")
    os.replace(temporary, path)
    return tally


def main():
    import json
    import sys
    try:
        if sys.argv[1:] == ["spot"]:
            print(json.dumps(spot(json.loads(sys.stdin.read() or "{}"))))
        else:
            raise ValueError("Unknown action")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


def _held_out_paths(saved, dataset, how_new):
    """Image files to test on, the ones it trained on, and how they were chosen."""
    import os
    from telos.blueprint_runner import HELD_OUT, _image_paths, held_out_split
    path = dataset or saved.get("dataset")
    if not os.path.isdir(path):
        raise ValueError(f"The pictures it trained on, {os.path.basename(path)}, are not there any more. Choose a folder to test it on.")
    paths = _image_paths(path)
    if dataset and dataset != saved.get("dataset"):
        return paths, [], how_new
    if saved.get("held_out") == HELD_OUT:
        trained, kept = held_out_split(len(paths))
        return [paths[i] for i in kept], [paths[i] for i in trained], "held out"
    return paths, [], "trained on"


def _images(paths, size):
    from telos.blueprint_runner import _read_image, image_tensor
    return torch.stack([image_tensor(_read_image(path, size)) for path in paths])


def _builtin_images(size):
    from telos.blueprint_runner import image_tensor, load_images
    return torch.unique(torch.stack([image_tensor(img) for img in load_images(None, size)]), dim=0)


def _needs_record(saved, dataset):
    if not dataset and "dataset" not in saved:
        raise ValueError("This model trained before Télos noted what it trained on, so it cannot tell which examples are new. "
                         "Test it on files of yours, or train it again.")


def clean(adapter, model, inputs, graph, saved, count, dataset=None):
    """A cleaner on examples it never saw, beside doing nothing."""
    from telos.blueprint_runner import HELD_OUT, _paired_data, held_out_split
    _needs_record(saved, dataset)
    name = next(iter(inputs))
    key = (graph.get("inference") or {}).get("output") or next(iter(graph.get("outputs", {})))
    path = dataset or saved.get("dataset")
    torch.manual_seed(FRESH_SEED)  # the same noise every time, so models are compared on the same examples
    rebuilder = adapter == "image"
    if rebuilder:
        size = int(inputs[name]["shape"][2])
        if path:
            paths, trained, how = _held_out_paths(saved, dataset, "new file")
            originals = _images(paths[:count], size)
            seen_before = _images(trained[:256], size) if trained else originals
        else:
            originals, how = _builtin_images(size), "built in"
            seen_before = originals
        given, nothing_name = originals, "the average picture"
        nothing = seen_before.mean(dim=0, keepdim=True).expand_as(originals)
    else:
        if path:
            import os
            if not os.path.isfile(path):
                raise ValueError(f"The file it trained on, {os.path.basename(path)}, is not there any more. Choose a file to test it on.")
        xs, targets, _ = _paired_data(adapter, {"dataset": path}, inputs, graph)
        given, originals = next(iter(xs.values())), next(iter(targets.values()))
        if not path:
            how = "fresh"
        elif dataset and dataset != saved.get("dataset"):
            how = "new file"
        elif saved.get("held_out") == HELD_OUT:
            _, kept = held_out_split(len(given))
            given, originals, how = given[kept], originals[kept], "held out"
        else:
            how = "trained on"
        given, originals = given[:count], originals[:count]
        nothing, nothing_name = given, "doing nothing"
    if not len(originals):
        raise ValueError("There are no examples to test it on. A file needs at least five examples to keep some back.")
    with torch.inference_mode():
        made = torch.cat([model(**{name: chunk})[key] for chunk in given.split(8)])
    if made.shape != originals.shape:
        raise ValueError("What it makes is not the same shape as the original, so it cannot be compared.")
    dims = tuple(range(1, originals.ndim))
    error = (made - originals).pow(2).mean(dim=dims)
    plain = (nothing - originals).pow(2).mean(dim=dims)
    mean, base = float(error.mean()), float(plain.mean())
    order = error.argsort().tolist()
    picks = order[:SHOWN // 2] + [i for i in order[::-1][:SHOWN // 2] if i not in order[:SHOWN // 2]]
    examples = [{"rank": "best" if k < SHOWN // 2 else "worst", "error": round(float(error[i]), 5),
                 "given": _look(adapter, given[i]), "made": _look(adapter, made[i]), "original": _look(adapter, originals[i])}
                for k, i in enumerate(picks)]
    return {"kind": "cleaner", "adapter": adapter, "seen": how, "total": len(originals),
            "mean_error": round(mean, 6), "naive_error": round(base, 6), "baseline": nothing_name,
            "skill": round(1 - mean / base, 4) if base > 0 else None, "better": int((error < plain).sum()),
            "given_is_original": rebuilder, "examples": examples}


def _radii(points, k):
    """How far each example's k-th nearest other example is: the neighbourhood that counts as near it."""
    distances = torch.cdist(points, points)
    distances.fill_diagonal_(math.inf)
    k = min(k, len(points) - 1)
    return distances.topk(k, dim=1, largest=False).values[:, -1]


def _share_near(these, those, k=NEIGHBOURS):
    """The share of `these` that fall within the neighbourhood of at least one of `those`."""
    if len(those) < 2 or not len(these):
        return None
    radii = _radii(those, k)
    return round(float((torch.cdist(these, those) <= radii.unsqueeze(0)).any(dim=1).float().mean()), 4)


def make(adapter, model, inputs, graph, saved, count, dataset=None):
    """A maker beside real examples: how real its output looks, how varied it is, and how much it copies."""
    inference = graph.get("inference") or {}
    sub = inference["entry"].split(":", 1)[1]
    spec = model._subgraphs_spec[sub]["inputs"]
    key = inference.get("output")
    from telos.blueprints import sample_inputs
    torch.manual_seed(FRESH_SEED)
    made = []
    with torch.inference_mode():
        while sum(len(batch) for batch in made) < count:
            out = model.execute_subgraph(sub, sample_inputs(spec))
            made.append(out[key or next(iter(out))].float())
    made = torch.cat(made)[:count]
    trained = None
    if adapter == "image":
        size = made.shape[-1]
        if dataset or saved.get("dataset"):
            paths, trained_paths, how = _held_out_paths(saved, dataset, "new folder")
            real = _images(paths[:count], size)
            trained = _images(trained_paths[:count], size) if trained_paths else None
        else:
            _needs_record(saved, dataset)
            real, how = _builtin_images(size), "built in"
        made = made.clamp(-1, 1)
    else:  # numbers like the ones it learned: the same spread, new draws
        dim = made.shape[-1]
        real = torch.randn(count, dim, generator=torch.Generator().manual_seed(FRESH_SEED)) * 0.4 + 0.5
        how = "fresh"
    flat_made, flat_real = made.reshape(len(made), -1), real.reshape(len(real), -1)
    result = {"kind": "maker", "adapter": adapter, "seen": how, "total": len(made), "real": len(real),
              "looks_real": _share_near(flat_made, flat_real), "variety": _share_near(flat_real, flat_made),
              "copies": None, "reference": None}
    if len(real) >= 8:  # what real examples score against each other: as good as it gets here
        half_a, half_b = flat_real[::2], flat_real[1::2]
        result["reference"] = {"looks_real": _share_near(half_b, half_a), "variety": _share_near(half_a, half_b)}
    if trained is not None and len(trained):
        # A near-copy: closer to a training picture than nine in ten real pictures it never saw are.
        flat_trained = trained.reshape(len(trained), -1)
        usual = torch.cdist(flat_real, flat_trained).min(dim=1).values.quantile(0.1)
        result["copies"] = int((torch.cdist(flat_made, flat_trained).min(dim=1).values < usual).sum())
    if adapter == "image":
        result["made_samples"] = [_picture(image) for image in made[:MADE_SHOWN]]
        result["real_samples"] = [_picture(image) for image in real[:REAL_SHOWN]]
        # For Spot the real one: more of each, drawn the same way as the rest.
        result["spot"] = {"made": [_picture(image) for image in made[:SPOT_POOL]], "real": [_picture(image) for image in real[:SPOT_POOL]]}
    else:
        low = float(min(flat_made.min(), flat_real.min()))
        high = float(max(flat_made.max(), flat_real.max()))
        edges = torch.linspace(low, high, 21)
        count_in = lambda values: torch.histogram(values.reshape(-1).cpu(), bins=edges).hist
        made_counts, real_counts = count_in(flat_made), count_in(flat_real)
        result["histogram"] = {"edges": [round(float(e), 3) for e in edges],
                               "made": [round(float(c / made_counts.sum()), 4) for c in made_counts],
                               "real": [round(float(c / real_counts.sum()), 4) for c in real_counts]}
    return result


if __name__ == "__main__":
    main()
