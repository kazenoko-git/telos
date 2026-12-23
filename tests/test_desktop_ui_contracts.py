"""Regression tests for Télos Desktop UI layout, accessibility, and disclosure contracts."""

from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "desktop" / "public"


def read(name: str) -> str:
    return (PUBLIC / name).read_text(encoding="utf-8")


def test_custom_accessible_picker_replaces_native_select_popups():
    js = read("interface.js")
    css = read("interface.css")
    assert "function enhanceSelect(" in js
    assert 'role", "combobox"' in js
    assert 'role", "listbox"' in js
    assert 'role", "option"' in js
    assert 'aria-activedescendant' in js
    assert 'event.key === "Escape"' in js
    assert 'closest("dialog")' in js
    assert ".picker-menu" in css
    assert ".native-select-hidden" in css


def test_blueprints_uses_compact_rail_on_demand_inspector_and_preserves_zoom():
    html = read("index.html")
    js = read("studio.js")
    css = read("studio.css")
    assert 'class="operator-rail"' in html
    assert 'id="operators-toggle"' in html
    assert 'id="inspector-toggle"' in html
    assert 'id="blueprint-menu-toggle"' in html
    assert "ResizeObserver" in js
    assert 'window.addEventListener("resize", () => renderGraph(true))' not in js
    assert "grid-template-columns: 50px minmax(0, 1fr);" in css
    assert ".inspector.is-overlay" in css
    assert ".library.is-popover" in css


def test_research_assistant_uses_single_model_bar_without_duplication():
    js = read("assistant.js")
    research = read("research.js")
    assert "assistant-model-bar" in js
    assert "provider-pill" in js
    assert "enhanceSelect(choices" in js
    assert "enhanceSelect(provider" in js
    assert "billed separately from job limits" in js
    assert "syncBlueprintPanels" in research


def test_tabs_disambiguate_duplicates_and_avoid_icon_only_collapse():
    tabs_js = read("workspace-tabs.js")
    studio_css = read("studio.css")
    iface_css = read("interface.css")
    assert "labelCounts" in tabs_js
    assert "${base} (${seen})" in tabs_js
    assert ".browser-select span { display:none; }" not in studio_css
    assert ".browser-select span { display:none; }" not in iface_css


def test_workflows_separate_optional_fields_and_dataset_sources():
    tools_js = read("tools.js")
    hosting_js = read("hosting.js")
    assert "renderDataprepFields" in tools_js
    assert "dataprep-source-error" in tools_js
    assert "Hosting & tunnel options" in tools_js
    assert "Optional training overrides" in tools_js
    assert "Model evaluation" in tools_js
    assert "Offline replay" in tools_js
    assert 'key.type = "password"' in hosting_js
    assert 'button("Reveal"' in hosting_js


def test_no_two_scripts_define_the_same_function():
    """The page loads every script into one scope, so a second definition silently replaces the first."""
    import re

    seen = {}
    for script in sorted(PUBLIC.glob("*.js")):
        for name in re.findall(r"^(?:async )?function (\w+)", script.read_text(encoding="utf-8"), re.M):
            seen.setdefault(name, []).append(script.name)
    assert {name: files for name, files in seen.items() if len(files) > 1} == {}
