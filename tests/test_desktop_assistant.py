import asyncio
import json
from types import SimpleNamespace

import pytest

from telos import assistant_agents, assistant_providers, desktop_assistant

LOG = """private-key-or-path
[MDLM] Step 100/5000 | Loss: 20.7173 | CE: 6.469 | LR: 4.00e-04
[MDLM] Step 150/5000 | Loss: 32.8564 | CE: 6.970 | LR: 3.99e-04
[MDLM] Step 200/5000 | Loss: 16.1808 | CE: 5.898 | LR: 3.99e-04"""


def test_grounding_and_approval_payload(monkeypatch):
    def agent(provider, model, messages):
        assert provider == "Codex ACP"
        prompt = messages[0]["content"]
        assert "+58.6%" in prompt and "+7.7%" in prompt and "16.1808" in prompt
        assert "private-key-or-path" not in prompt
        return "Check noise weighting.\nEDIT mlx-log-every 5"

    monkeypatch.setattr(assistant_agents, "query", agent)
    result = desktop_assistant.respond(
        {
            "provider": "Codex ACP",
            "model": "test",
            "question": "Loss spike at step 150?",
            "log": LOG,
            "context": {"tool": "pretrain", "fields": {"hardware": "mlx"}},
        }
    )
    assert result["answer"] == "Check noise weighting."
    assert result["proposal"] == {"key": "mlx-log-every", "value": "5"}


@pytest.mark.parametrize(
    "edit",
    [
        "config 1",
        "max-steps 0",
        "mlx-log-every 8",
        "max-steps -5",
        "max-steps 1000001",
        "max-steps 3; run",
    ],
)
def test_block_invalid_edits(edit):
    assert (
        desktop_assistant.parse_edit("Answer\nEDIT " + edit, "posttrain", {})[1] is None
    )


@pytest.mark.parametrize("name", assistant_providers.ROUTES)
def test_provider_format_without_external_requests(name, monkeypatch):
    class Connection:
        def __init__(self, host, timeout):
            assert host == assistant_providers.ROUTES[name][0]

        def request(self, method, path, body, headers):
            assert method == "POST" and path == assistant_providers.ROUTES[name][1]
            assert "private-token" not in body
            if name == "Anthropic":
                assert (
                    headers["x-api-key"] == "private-token"
                    and json.loads(body)["system"] == "instructions"
                )
            else:
                assert headers["Authorization"] == "Bearer private-token"

        def getresponse(self):
            return SimpleNamespace(
                status=200,
                read=lambda limit: json.dumps(
                    {
                        "content": [{"type": "text", "text": "answer"}],
                        "choices": [{"message": {"content": "answer"}}],
                    }
                ),
            )

        def close(self):
            pass

    monkeypatch.setattr(assistant_providers.http.client, "HTTPSConnection", Connection)
    assert (
        assistant_providers.complete(
            name,
            "model",
            "private-token",
            [{"role": "system", "content": "instructions"}],
        )
        == "answer"
    )


def test_no_local_or_missing_key_fallback():
    with pytest.raises(KeyError):
        assistant_providers.complete("Ollama", "model", "key", [])
    with pytest.raises(ValueError):
        assistant_providers.complete("OpenAI", "model", None, [])


def test_acp_denies_requests_and_only_returns_final_text():
    class Pipe:
        def __init__(self):
            self.sent = []
            self.replies = iter(
                [
                    {"id": 1, "result": {"protocolVersion": 1}},
                    {
                        "id": 2,
                        "result": {
                            "sessionId": "s",
                            "modes": {"availableModes": [{"id": "plan"}]},
                            "configOptions": [
                                {
                                    "id": "model",
                                    "currentValue": "m",
                                    "options": [{"value": "m"}],
                                }
                            ],
                        },
                    },
                    {"id": 3, "result": {}},
                    {"id": 11, "method": "session/request_permission"},
                    {"id": 12, "method": "fs/write_text_file"},
                    *[
                        {
                            "method": "session/update",
                            "params": {
                                "sessionId": "s",
                                "update": {
                                    "sessionUpdate": kind,
                                    "content": {"type": "text", "text": kind},
                                },
                            },
                        }
                        for kind in ("agent_thought_chunk", "agent_message_chunk")
                    ],
                    {"id": 4, "result": {"stopReason": "end_turn"}},
                ]
            )

        def write(self, line):
            self.sent.append(json.loads(line))

        async def drain(self):
            pass

        async def readline(self):
            return json.dumps(next(self.replies)).encode()

    pipe = Pipe()
    text = asyncio.run(
        assistant_agents.acp(
            SimpleNamespace(stdin=pipe, stdout=pipe), "/tmp", "agy ACP", "m", "test"
        )
    )
    assert text == "agent_message_chunk"
    assert pipe.sent[2]["params"]["modeId"] == "plan"
    assert pipe.sent[-2]["result"]["outcome"]["outcome"] == "cancelled"
    assert pipe.sent[-1]["error"]["code"] == -32601
