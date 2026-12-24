from pathlib import Path

import torch

from telos.blueprint_runner import load_model, run

SOURCE = (Path(__file__).parents[1] / "research/relational_state.json").read_text()


def test_prefix_and_gradient_flow():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model, _, _ = load_model(SOURCE)
        tokens = torch.randint(32, (2, 32))
        out = model(tokens=tokens)
        assert out["scores"].shape == (2, 32, 32)
        assert ((out["depth"] >= 1) & (out["depth"] <= 3)).all()
        for size in (1, 3, 17):
            prefix = model(tokens=tokens[:, :size])
            for key in ("scores", "depth"):
                torch.testing.assert_close(prefix[key], out[key][:, :size])
        out["scores"].square().mean().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_desktop_text_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = dict(source=SOURCE)
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            train = run(dict(request, action="train", steps=30))
            assert train["final_loss"] < train["initial_loss"]
            sample = run(dict(request, action="sample", checkpoint=train["checkpoint"], prompt="ice"))
            assert sample["text"].startswith("ice") and len(sample["text"]) == 27
    finally:
        torch.set_num_threads(threads)


def test_native_blocks_match_prototype():
    from telos.relational_blueprint import Concepts, Relations

    def layer(graph, name):
        return graph.layers[graph.order.index(name)]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model, _, graph = load_model(SOURCE)
        for body in [graph, *graph["subgraphs"].values()]:
            assert all(n["op"] not in {"custom", "function"} for n in body["nodes"])
        compose = layer(model, "concepts").subgraph
        first = layer(model, "first")
        assert first is layer(model, "second") is layer(model, "third")
        concepts, relations = Concepts(), Relations()
        for name in ("means", "scales", "router", "context"):
            getattr(concepts, name).load_state_dict(layer(compose, name).state_dict())
        for name in ("qkv", "update", "verify", "norm"):
            getattr(relations, name).load_state_dict(layer(first.subgraph, name).state_dict())
        relations.shortcut.load_state_dict(layer(model, "shortcut").state_dict())
        for length in (1, 3, 32):
            tokens = torch.randint(32, (2, length))
            out, values = model.execute({"tokens": tokens})
            context = values["context"][0]
            point = concepts(context)
            torch.testing.assert_close(values["concepts"]["point"], point)
            result, aux, depth = relations(point)
            torch.testing.assert_close(out["scores"], layer(model, "decoder")(context + result))
            torch.testing.assert_close(out["aux_loss"], aux)
            torch.testing.assert_close(out["depth"], depth)


def test_cpu_norm_layout_preserves_gradients():
    from telos.blueprints import Reduce

    for dim in (-2, 0, 1, -1):
        for keep in (False, True):
            x = torch.randn(2, 3, 4, 48)
            x[0].zero_()
            x.requires_grad_()
            expected = torch.linalg.vector_norm(x, dim=dim, keepdim=keep)
            actual = Reduce("norm", dim, keep)(x)
            torch.testing.assert_close(actual, expected)
            grad = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                                       torch.autograd.grad(expected, x, grad)[0])


def test_fixed_graph_writes_and_reads():
    from telos.blueprints import FixedGraph

    graph = FixedGraph(slots=3, hops=2)
    p = torch.nn.functional.one_hot(torch.tensor([[0, 1, 0, 1, 0, 2, 0], [2]*7]), 3).float()
    p[0, 3] = torch.tensor([0.1, 0.9, 0.])
    p.requires_grad_()
    reads, writes = graph(p)
    assert writes.squeeze(-1).tolist() == [[0, 1, 1, 0, 0, 1, 1], [0, 1, 0, 0, 0, 0, 0]]
    assert not reads[:, 0].any()
    torch.testing.assert_close(reads[0, 4], torch.cat([p[0, 1], p[0, 2]]))
    torch.testing.assert_close(reads[0, 6], torch.cat([p[0, 5], p[0, 6]]))
    reads[0, 4].sum().backward()
    assert p.grad[0, 1].sum() == 3 and not p.grad[0, 3:].any()


def test_fixed_graph_prefix():
    model, _, _ = load_model((Path(__file__).parents[1] / "research/fixed_graph.json").read_text())
    tokens = torch.randint(32, (3, 32))
    full = model(tokens=tokens)
    for key, value in model(tokens=tokens[:, :12]).items():
        torch.testing.assert_close(value, full[key][:, :12])
    full["scores"].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
