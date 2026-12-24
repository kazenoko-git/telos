import os
import sys
from pathlib import Path

import pytest

from telos import desktop


@pytest.mark.parametrize("explicit", [False, True])
def test_installed_mac_workspace(tmp_path, monkeypatch, explicit):
    support = tmp_path / "Library/Application Support/Telos Desktop"
    app = tmp_path / "Applications/Télos Desktop.app/Contents/MacOS/telos-desktop"
    for file in (app, support / "runtime/bin/python"):
        file.parent.mkdir(parents=True)
        file.touch()
    folder = tmp_path / "Desktop"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TELOS_DESKTOP_BIN", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "argv", ["desktop"] + (["--workspace", "."] if explicit else []))

    def launch(binary, argv, env):
        assert binary == app
        assert "PYTHONPATH" not in env
        assert Path(env["TELOS_WORKSPACE"]) == Path.cwd() == (folder if explicit else support / "Workspace")
        raise SystemExit(0)

    monkeypatch.setattr(os, "execve", launch)
    with pytest.raises(SystemExit) as exit_info:
        desktop.main()
    assert exit_info.value.code == 0
