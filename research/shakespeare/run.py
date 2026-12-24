"""Run with python -m research.shakespeare.run from the Telos checkout."""
import hashlib
import json
import urllib.request
from pathlib import Path

import torch
from telos.blueprint_runner import TEXT_ALPHABET, _encode_text, load_model, run

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def prepare():
    path = Path("datasets/tiny-shakespeare")
    path.mkdir(exist_ok=True, parents=True)
    raw = path / "input.txt"
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    text = "".join(TEXT_ALPHABET[i] for i in _encode_text(raw.read_text()))
    cut = text.index("\n", int(len(text)*0.9)) + 1
    train = path / "train.txt"
    train.write_text(text[:cut])
    (path / "heldout.txt").write_text(text[cut:])
    return train, torch.tensor(_encode_text(text[cut:]))


def graphs():
    for name, file in [("fixed", "fixed_graph.json"), ("transformer", "relational_pilot/baseline_transformer.json")]:
        g = json.loads((ROOT.parent / file).read_text())
        g["name"] = "Shakespeare " + name
        g["inputs"]["tokens"]["shape"][1] = 64
        g["training"].update(steps=1200, lr=0.002)
        g["layout"] = {}
        for node in g["nodes"]:
            p = node["params"]
            for k, v in p.items():
                if name == "fixed":
                    p[k] = {48: 128, 16: 32}.get(v, v)
                else:
                    p[k] = {48: 80, 128: 192}.get(v, v)
            if node["id"] == "readout":
                p["in_features"] = 64
            if "max_length" in p:
                p["max_length"] = 64
        yield name, json.dumps(g, indent=2)
        if name == "fixed":
            g["name"] = "Shakespeare GRU"
            g["nodes"] = g["nodes"][:2] + g["nodes"][-1:]
            g["nodes"][-1]["inputs"] = ["context:0"]
            del g["outputs"]["writes"]
            yield "gru", json.dumps(g, indent=2)


@torch.no_grad()
def evaluate(model, data):
    windows = data.unfold(0, 65, 64)
    losses, writes = [], []
    for batch in windows.split(32):
        out = model(tokens=batch[:, :-1])
        losses.append(torch.nn.functional.cross_entropy(out["scores"].flatten(0, 1), batch[:, 1:].flatten(), reduction="none"))
        if "writes" in out:
            writes.append(out["writes"][:, 1:].flatten())
    return torch.cat(losses).mean().item(), torch.cat(writes).mean().item() if writes else None


if __name__ == "__main__":
    train, heldout = prepare()
    print(train.stat().st_size, len(heldout), flush=True)
    for name, source in graphs():
        (ROOT / f"{name}.json").write_text(source)
        request = dict(source=source, seed=42)
        result = run(dict(request, action="train", dataset=str(train)))
        checkpoint = result["checkpoint"]
        model = load_model(source)[0].eval()
        model.load_state_dict(torch.load(checkpoint, weights_only=True)["weights"])
        print(name, checkpoint, result["trainable"], result["elapsed_seconds"], evaluate(model, heldout), flush=True)
        print(run(dict(request, action="sample", checkpoint=checkpoint, prompt="the king"))["text"], flush=True)
