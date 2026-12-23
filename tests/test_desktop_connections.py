import subprocess
from types import SimpleNamespace

import pytest

from telos import desktop_connections as cloud


def request(**fields):
    return {
        "tool": "pretrain",
        "fields": {"config": "/work/train.yaml", **fields},
        "volume": "runs",
        "image": "example/telos:gpu",
    }


def test_remote_plans_do_not_submit(tmp_path):
    args, source = cloud.plan("Modal", request())
    assert args == ["run", "train.py"]
    assert "timeout=1800" in source and "volume.commit()" in source
    compile(source, "train.py", "exec")
    args, _ = cloud.plan("Hugging Face", dict(request(), volume="team/runs"))
    assert "hf://buckets/team/runs:/work:rw" in args and "30m" in args
    args, _ = cloud.plan("Lightning AI", request())
    assert "--hardware=cuda" in args[-1] and "/work:runs" in args
    assert "timeout 1800" in args[-1]


@pytest.mark.parametrize(
    "path",
    ["/Users/person/model", "/work/../secret", "/work/a;touch", "path", "/work/$(cmd)"],
)
def test_refuse_local_or_unsafe_inputs(path):
    with pytest.raises(ValueError):
        cloud.plan("Modal", request(config=path))


def test_remote_posttrain():
    options = dict(
        request(),
        tool="posttrain",
        fields={
            "checkpoint": "/work/model",
            "data": "/work/train.jsonl",
            "output": "/work/adapter",
            "method": "dpo",
        },
    )
    _, source = cloud.plan("Modal", options)
    assert "--method=dpo" in source and "--hardware=cuda" in source


def test_login_check_never_forwards_output(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout="Logged in using ChatGPT", stderr="secret"
        ),
    )
    assert cloud.check("ChatGPT", "codex") == ("connected", "Signed in")


def test_paid_shell_requires_typed_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud.sys, "platform", "darwin")
    monkeypatch.setattr(cloud.tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    cloud.terminal("/example/modal", ["run", "train.py"], "pass", True)
    text = (tmp_path / "connect.command").read_text()
    assert text.index("= RUN ] || exit") < text.index("exec /example/modal")


@pytest.mark.parametrize("folder", ["/tmp/model", "/work", "/work/.", "/work/../temp"])
def test_remote_output_requires_a_persistent_folder(folder):
    with pytest.raises(ValueError):
        cloud.plan("Modal", request(**{"checkpoint-dir": folder}))


def test_remote_posttrain_blank_output_uses_mounted_storage():
    options = dict(request(), tool="posttrain", fields={
        "checkpoint": "/work/model", "data": "/work/train.jsonl", "output": "",
    })
    _, source = cloud.plan("Modal", options)
    assert "--output=/work/adapter" in source
