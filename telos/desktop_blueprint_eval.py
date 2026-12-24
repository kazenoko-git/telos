"""Evaluation for Blueprint classifiers: how often they name the right class on examples they never saw.

A Blueprint classifier trains either on data Télos makes (shapes, colours, waves, graphs, clusters)
or on your own table. Testing it on what it trained on would reward memorising, so:

  data Télos makes     fresh examples of the same classes, from a seed training never uses
  your own table       the rows training kept back (one in five), if it kept them; a model trained
                       before that was kept is tested on its whole file and said to be so

Every result says which, beside how often always guessing the most common class would be right.
"""

import json
import os
from pathlib import Path

import torch

from telos import desktop_generator_eval as generators
from telos.desktop_generator_eval import family as generator_family

FRESH_SEED = 2027  # training uses seeds 0, 7, 11 and 13; the Blueprint preview uses 2026
CLASSIFIERS = {"image_classifier", "tabular", "colors", "color_names", "sequence_classifier", "graph"}
KINDS = {"image_classifier": "Image classifier", "tabular": "Table classifier", "colors": "Colour classifier",
         "color_names": "Colour namer", "sequence_classifier": "Sequence classifier", "graph": "Graph classifier"}
FORECASTERS = {"sequence"}  # number predictors: each step of a series from the steps before it
KINDS["sequence"] = "Forecaster"
EXAMPLES_FOR = {8: 100, 25: 400, 100: 1000}  # Quick, Careful and Thorough
LINE_POINTS = 400  # the most steps drawn on one line
LINES_SHOWN = 4
WORST_SHOWN = 8
WRONG_SHOWN = 24


def _checkpoint(folder):
    folder = Path(folder)
    weights, source = folder / "weights.pt", folder / "blueprint.json"
    if not weights.is_file() or not source.is_file():
        raise ValueError(f"{folder.name} is not a trained Blueprint.")
    return weights, source


def listing():
    """The Blueprint models in the workspace, newest first, with the kind each one is."""
    found = []
    root = Path("checkpoints")
    for folder in sorted(root.glob("blueprint-*")) if root.is_dir() else []:
        try:
            weights, source = _checkpoint(folder)
            saved = torch.load(weights, map_location="cpu", weights_only=False)
        except (OSError, ValueError, RuntimeError, EOFError):
            continue
        adapter = saved.get("adapter")
        try:
            makes, made_kind = generator_family(adapter, json.loads(source.read_text(encoding="utf-8")))
        except ValueError:
            makes, made_kind = None, None
        found.append({"path": str(folder), "name": saved.get("blueprint_name") or folder.name, "adapter": adapter,
                      "kind": KINDS.get(adapter) or made_kind or "Other model", "classifier": adapter in CLASSIFIERS,
                      "family": "classifier" if adapter in CLASSIFIERS else "forecaster" if adapter in FORECASTERS else makes,
                      "steps": saved.get("steps"), "dataset": saved.get("dataset"),
                      "modified": weights.stat().st_mtime})
    return sorted(found, key=lambda item: -item["modified"])


def load(folder):
    from telos.blueprint_runner import load_model
    weights, source = _checkpoint(folder)
    saved = torch.load(weights, map_location="cpu", weights_only=False)
    model, inputs, graph = load_model(source.read_text(encoding="utf-8"))
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, inputs, graph, saved


def _labels(adapter, graph, count):
    from telos.blueprint_starters import COLOR_NAMES, SHAPE_NAMES
    given = (graph.get("training") or {}).get("labels")
    if given:
        names = list(given)
    else:
        names = {"image_classifier": SHAPE_NAMES, "color_names": COLOR_NAMES, "colors": ["red", "green", "blue"]}.get(adapter, [])
    return [names[i] if i < len(names) else f"Class {i + 1}" for i in range(count)]


def unseen(adapter, inputs, saved, count, dataset=None):
    """Examples the model never trained on: (named inputs per example, true classes, how they were chosen,
    and what each example looks like)."""
    from telos import blueprint_runner as runner
    from telos.blueprint_starters import named_colors, varied_shapes, _pixels
    first = next(iter(inputs))
    shape = inputs[first]["shape"]
    if adapter == "image_classifier":
        images, truth = varied_shapes(shape[2] if len(shape) == 4 else 16, count, seed=FRESH_SEED)
        x = torch.stack([runner.image_tensor(img) for img in images])
        return {first: x}, torch.tensor(truth), "fresh", [{"picture": _pixels(x[i])} for i in range(len(x))]
    if adapter == "colors":
        x = torch.rand(count, 3, generator=torch.Generator().manual_seed(FRESH_SEED))
        return {first: x}, x.argmax(dim=1), "fresh", [{"color": _hex(c)} for c in x]
    if adapter == "color_names":
        x, truth = named_colors(count, seed=FRESH_SEED)
        return {first: x}, truth, "fresh", [{"color": _hex(c)} for c in x]
    if adapter == "sequence_classifier":
        x, _, truth = runner._make_sequences(count, int(shape[1]), int(shape[2]), seed=FRESH_SEED)
        return {first: x}, truth, "fresh", [{"values": [round(float(v), 3) for v in sample[:, 0]]} for sample in x]
    if adapter == "graph":
        graphs = runner._make_graphs(int(inputs["nodes"]["shape"][-1]), num_classes=3, seed=FRESH_SEED)
        truth = torch.tensor([label for _, _, label in graphs])
        return graphs, truth, "fresh", [{"text": f"{nodes.shape[0]} nodes"} for nodes, _, _ in graphs]
    if adapter == "tabular":
        if not dataset and "dataset" not in saved:
            raise ValueError("This model trained before Télos noted what it trained on, so it cannot tell which rows are new. "
                             "Test it on a table of yours, or train it again.")
        path = dataset or saved.get("dataset")
        feat_dim = int(shape[-1])
        if not path:
            x, truth = runner._load_tabular(None, feat_dim, num_classes=4, fresh_seed=FRESH_SEED)
            how = "fresh"
        else:
            if not os.path.isfile(path):
                raise ValueError(f"The table it trained on, {os.path.basename(path)}, is not there any more. Choose a table to test it on.")
            x, truth = runner._load_tabular(path, feat_dim, num_classes=4)
            if dataset and dataset != saved.get("dataset"):
                how = "new file"
            elif saved.get("held_out") == runner.HELD_OUT:
                _, kept = runner.held_out_split(len(x))
                x, truth = x[kept], truth[kept]
                how = "held out"
            else:
                how = "trained on"
        x, truth = x[:count], truth[:count]
        return {first: x}, truth, how, [{"values": [round(float(v), 3) for v in row[:8]]} for row in x]
    raise ValueError(f"{KINDS.get(adapter, adapter)} models cannot be tested here yet.")


def _hex(rgb):
    return "#" + "".join(f"{round(float(min(1, max(0, c))) * 255):02x}" for c in rgb)


def _guesses(adapter, model, inputs, graph, examples):
    """Each example's probabilities over the classes."""
    out_key = (graph.get("inference") or {}).get("output")
    with torch.inference_mode():
        if adapter == "graph":
            key = out_key or "logits"
            return torch.cat([torch.softmax(model(nodes=nodes, edges=edges)[key].float(), dim=-1).reshape(1, -1)
                              for nodes, edges, _ in examples])
        name, x = next(iter(examples.items()))
        key = out_key or next(iter(graph.get("outputs", {"logits": ""})), "logits")
        outs = [model(**{name: chunk})[key].float() for chunk in x.split(64)]
        return torch.softmax(torch.cat(outs), dim=-1)


def evaluate(folder, max_tasks=8, dataset=None):
    model, inputs, graph, saved = load(folder)
    adapter = saved.get("adapter")
    if adapter in FORECASTERS:
        return forecast(model, inputs, graph, saved, EXAMPLES_FOR.get(max_tasks, max(50, max_tasks * 10)), dataset)
    makes, _ = generator_family(adapter, graph)
    if makes == "cleaner":
        return generators.clean(adapter, model, inputs, graph, saved, EXAMPLES_FOR.get(max_tasks, 100), dataset)
    if makes == "maker":
        return generators.make(adapter, model, inputs, graph, saved, generators.MAKES_FOR.get(max_tasks, 48), dataset)
    if adapter not in CLASSIFIERS:
        raise ValueError(f"This is a {KINDS.get(adapter, 'model of another kind').lower()}; only classifiers, forecasters, cleaners and makers can be tested here so far.")
    examples, truth, how, looks = unseen(adapter, inputs, saved, EXAMPLES_FOR.get(max_tasks, max(50, max_tasks * 10)), dataset)
    if not len(truth):
        raise ValueError("There are no examples to test it on. A table needs at least five rows to keep some back.")
    probs = _guesses(adapter, model, inputs, graph, examples)
    guess = probs.argmax(dim=-1)
    # A model may have more outputs than its data has classes; the ones never wanted nor guessed are left out.
    count = max(int(truth.max()), int(guess.max())) + 1
    names = _labels(adapter, graph, count)
    confusion = [[0] * count for _ in range(count)]  # rows: the right class; columns: the model's guess
    for t, g in zip(truth.tolist(), guess.tolist()):
        confusion[t][g] += 1
    right = int((guess == truth).sum())
    common = max(range(count), key=lambda c: int((truth == c).sum()))
    wrong = [{**looks[i], "truth": names[int(truth[i])], "guess": names[int(guess[i])], "confidence": round(float(probs[i].max()), 3)}
             for i in range(len(truth)) if guess[i] != truth[i]]
    wrong.sort(key=lambda item: -item["confidence"])  # the surest mistakes first: they say the most
    return {"kind": "classifier", "adapter": adapter, "seen": how, "correct": right, "total": len(truth),
            "accuracy": round(right / len(truth), 4), "classes": names, "confusion": confusion,
            "per_class": [{"name": names[c], "correct": confusion[c][c], "total": sum(confusion[c])} for c in range(count)],
            "common": {"name": names[common], "accuracy": round(int((truth == common).sum()) / len(truth), 4)},
            "wrong": wrong[:WRONG_SHOWN], "wrong_count": len(wrong)}


def _column_names(path, count):
    import csv
    with open(path, encoding="utf-8-sig") as stream:
        first = next(csv.reader(stream), [])
    try:
        [float(cell) for cell in first]
    except ValueError:
        if len(first) == count:
            return [cell.strip() or f"Column {i + 1}" for i, cell in enumerate(first)]
    return [f"Column {i + 1}" for i in range(count)]


def _series(inputs, saved, count, dataset):
    """Whole series to test on, and where in each the steps it never trained on begin:
    ([(title, values [rows, columns], first unseen row)], how they were chosen, column names)."""
    from telos import blueprint_runner as runner
    shape = inputs[next(iter(inputs))]["shape"]
    length, columns = int(shape[1]), int(shape[2])
    if not dataset and "dataset" not in saved:
        raise ValueError("This model trained before Télos noted what it trained on, so it cannot tell which steps are new. "
                         "Test it on a series of yours, or train it again.")
    path = dataset or saved.get("dataset")
    if not path:  # new waves of the four speeds it learned
        steps = max(1, count // 4)
        xs, ys, _ = runner._make_sequences(4, length + steps - 1, columns, seed=FRESH_SEED)
        waves = torch.cat([xs, ys[:, -1:]], dim=1)
        names = [f"Column {i + 1}" for i in range(columns)]
        return [(f"Wave {i + 1}", wave, length) for i, wave in enumerate(waves)], "fresh", names
    if not os.path.isfile(path):
        raise ValueError(f"The series it trained on, {os.path.basename(path)}, is not there any more. Choose a series to test it on.")
    from telos.blueprint_media import series
    xs, ys = series(path, length, columns)
    values = torch.cat([xs[:, 0], ys[-1]])  # every row once: each window's first, then the last window's targets
    names = _column_names(path, columns)
    if dataset and dataset != saved.get("dataset"):
        return [(os.path.basename(path), values, length)], "new file", names
    cutoff = runner.series_cutoff(len(values), length) if saved.get("held_out") == runner.HELD_OUT_SERIES else None
    if cutoff is None:
        return [(os.path.basename(path), values, length)], "trained on", names
    return [(os.path.basename(path), values, cutoff)], "held out", names


def forecast(model, inputs, graph, saved, count, dataset=None):
    """A forecaster on steps it never trained on: each one predicted from the real steps just before it,
    beside the plain guess that the next step is the same as the last one."""
    name = next(iter(inputs))
    length = int(inputs[name]["shape"][1])
    key = (graph.get("inference") or {}).get("output") or next(iter(graph.get("outputs", {})), "prediction")
    from telos.blueprint_runner import scale_series, unscale_series
    found, how, columns = _series(inputs, saved, count, dataset)
    scale = saved.get("scale") if how != "fresh" else None  # the units it learned in, undone in what it says
    lines, errors, naive, worst = [], [], [], []
    per_line = max(1, count // len(found))
    for index, (title, values, start) in enumerate(found):
        start = max(start, len(values) - per_line)  # the latest steps, when there are more than asked for
        rows = list(range(start, len(values)))
        if not rows:
            continue
        windows = torch.stack([values[row - length:row] for row in rows])
        with torch.inference_mode():
            guess = torch.cat([model(**{name: scale_series(chunk, scale)})[key][:, -1] for chunk in windows.split(64)])
        guess = unscale_series(guess, scale)
        real, last = values[rows], windows[:, -1]
        error, plain = (guess - real).abs(), (last - real).abs()
        errors.append(error.mean(dim=1))
        naive.append(plain.mean(dim=1))
        for k, row in enumerate(rows):
            column = int(error[k].argmax())
            worst.append({"line": index, "row": row, "column": columns[column], "real": round(float(real[k, column]), 4),
                          "guess": round(float(guess[k, column]), 4), "error": round(float(error[k].mean()), 4)})
        if len(lines) < LINES_SHOWN:
            shown = max(start - length, len(values) - LINE_POINTS)  # some steps before, for what came first
            lines.append({"title": title, "first": shown, "start": start,
                          "real": [[round(float(v), 4) for v in values[shown:, c]] for c in range(values.shape[1])][:LINES_SHOWN],
                          "guess": [[round(float(v), 4) for v in guess[max(0, shown - start):, c]] for c in range(values.shape[1])][:LINES_SHOWN]})
    if not errors:
        raise ValueError("There are no steps to test it on. A series needs more rows than the model reads at once.")
    errors, naive = torch.cat(errors), torch.cat(naive)
    mean, plain = float(errors.mean()), float(naive.mean())
    worst.sort(key=lambda item: -item["error"])
    return {"kind": "forecaster", "adapter": saved.get("adapter"), "seen": how, "total": len(errors),
            "mean_error": round(mean, 4), "naive_error": round(plain, 4),
            "skill": round(1 - mean / plain, 4) if plain > 0 else None,
            "better": int((errors < naive).sum()), "columns": columns[:LINES_SHOWN],
            "lines": lines, "worst": worst[:WORST_SHOWN]}


def main():
    import sys
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if action == "list":
            print(json.dumps(listing()))
        else:
            raise ValueError("Unknown action")
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
