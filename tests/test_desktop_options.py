import pytest

from telos import desktop_options as do
from telos.desktop_tools import TOOLS, tool_args

# Form fields that are choices in the app, not flags of the engine command.
APP_ONLY = {"pretrain": {"source"}, "dataprep": {"tokenizer-choice"}}


@pytest.mark.parametrize("tool", sorted(do.COMMANDS))
def test_every_form_field_is_a_flag_of_its_engine_command(tool):
    flags = {action.option_strings[0][2:] for action in do.parser_for(tool)._actions if action.option_strings}
    form = {field["key"] for field in TOOLS[tool]["fields"]}
    assert form - flags - APP_ONLY.get(tool, set()) == set()


@pytest.mark.parametrize("tool", sorted(do.COMMANDS))
def test_more_options_come_from_the_parser_and_skip_the_form(tool):
    form = {field["key"] for field in TOOLS[tool]["fields"]}
    found = do.options(tool, form)
    assert found and not {item["key"] for item in found} & (form | do.HANDLED)
    assert all(item["group"] != "Other" for item in found)
    assert all(item["kind"] in {"switch", "toggle", "choice", "int", "float", "text"} for item in found)


def test_chosen_options_become_checked_flags():
    args = tool_args("posttrain", {"checkpoint": "c", "data": "d.jsonl",
                                   "more": '{"lora-rank": "8", "compile": "false", "response-only-sft": "true", "precision": "bf16"}'})
    assert {"--lora-rank=8", "--no-compile", "--response-only-sft", "--precision=bf16"} <= set(args)
    for bad, words in [('{"lora-rank": "eight"}', "whole number"), ('{"precision": "fp8"}', "one of"),
                       ('{"nope": "1"}', "Unknown option"), ('{"max-steps": "3"}', "Unknown option")]:
        with pytest.raises(ValueError, match=words):
            tool_args("posttrain", {"checkpoint": "c", "data": "d.jsonl", "more": bad})


def test_labels_read_as_words():
    assert do.label_of("lora-rank") == "LoRA rank" and do.label_of("max-lr") == "Max learning rate"
    assert do.label_of("memory-budget-mib") == "Memory budget (MiB)"
