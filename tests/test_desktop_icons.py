"""Every Desktop block, workspace and action draws its own icon from the one shared set."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from telos.desktop_schema import OPERATORS

PUBLIC = Path(__file__).resolve().parents[1] / "desktop" / "public"


@pytest.fixture(scope="module")
def icons():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to read the icon set")
    script = "globalThis.document = {addEventListener() {}};\n" + (PUBLIC / "icons.js").read_text(encoding="utf-8") + "\nprocess.stdout.write(JSON.stringify(ICONS));"
    return json.loads(subprocess.run([node, "-e", script], check=True, capture_output=True, text=True).stdout)


def second_arguments(source, calls):
    """The string literal passed second to each call, skipping over the first argument's brackets."""
    for call in calls:
        for start in (m.end() for m in re.finditer(re.escape(call), source)):
            depth, quote, i = 0, None, start
            while i < len(source):
                c = source[i]
                if quote:
                    quote = None if c == quote and source[i - 1] != "\\" else quote
                elif c in "\"'`":
                    quote = c
                elif c in "([{":
                    depth += 1
                elif c in ")]}":
                    depth -= 1
                elif c == "," and depth == 0:
                    break
                i += 1
            name = re.match(r'\s*"([\w-]+)"', source[i + 1:])
            if name:
                yield name.group(1)


def test_every_block_has_its_own_icon(icons):
    blocks = {key[3:]: path for key, path in icons.items() if key.startswith("op-")}
    assert sorted(set(OPERATORS) - set(blocks)) == []
    assert sorted(set(blocks) - set(OPERATORS)) == []
    shared = {}
    for key, path in blocks.items():
        shared.setdefault(path, []).append(key)
    assert [keys for keys in shared.values() if len(keys) > 1] == []


def test_every_icon_the_app_asks_for_exists(icons):
    source = "\n".join(path.read_text(encoding="utf-8") for path in PUBLIC.glob("*.js"))
    asked = set(re.findall(r'uiIcon\("([\w-]+)"[,)]', source))
    asked |= set(second_arguments(source, ("withIcon(", "iconOnly(")))
    asked |= set(re.findall(r'data-icon="([\w-]+)"', (PUBLIC / "index.html").read_text(encoding="utf-8")))
    assert {"external", "x", "play", "minus", "rename", "appearance"} <= asked
    assert sorted(asked - set(icons)) == []
    views = re.search(r"const taskViews = \[(.*?)\];", (PUBLIC / "workspace-tabs.js").read_text(encoding="utf-8"), re.S)
    assert sorted(f"view-{view}" for view in re.findall(r'"([^"]+)"', views.group(1)) if f"view-{view}" not in icons) == []
    assert "view-New" in icons


def test_no_text_glyph_tables_remain():
    source = "\n".join(path.read_text(encoding="utf-8") for path in PUBLIC.glob("*.js"))
    assert "opGlyphs" not in source
    assert "const outlines" not in source
    page = (PUBLIC / "index.html").read_text(encoding="utf-8")
    assert "<svg" not in page
    for symbol in "▶★↗◇":
        assert symbol not in source + page
