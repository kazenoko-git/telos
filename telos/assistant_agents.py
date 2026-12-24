"""One isolated agent turn per question. Only assistant text enters the review UI."""

import asyncio
import json
import os
import shutil
import signal
import tempfile
from pathlib import Path

AGENTS = {"Codex ACP", "agy ACP", "Codex CLI", "Claude CLI", "Gemini CLI"}


def agent_env():
    extra = [
        Path.home() / ".local/share/telos/google-cli/node_modules/.bin",
        Path.home() / ".local/share/telos/agents/node_modules/.bin",
        Path.home() / ".local/bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path(
            "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS"
        ),
    ]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([*map(str, extra), env.get("PATH", "")])
    return env


class Client:
    def __init__(self, process):
        self.process = process
        self.serial = 0
        self.text = []

    async def send(self, packet):
        self.process.stdin.write(
            (json.dumps(dict(jsonrpc="2.0", **packet)) + "\n").encode()
        )
        await self.process.stdin.drain()

    async def rpc(self, method, **params):
        self.serial += 1
        await self.send({"id": self.serial, "method": method, "params": params})
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise ValueError("Agent disconnected. Check installation and sign-in.")
            message = json.loads(line)
            if "method" in message:
                if "id" in message:
                    # Never serve files, spawn terminals, or grant agent permissions.
                    reply = (
                        {"result": {"outcome": {"outcome": "cancelled"}}}
                        if message["method"] == "session/request_permission"
                        else {
                            "error": {
                                "code": -32601,
                                "message": "Unsupported client method",
                            }
                        }
                    )
                    await self.send(dict(id=message["id"], **reply))
                elif (
                    message["method"] == "session/update" and method == "session/prompt"
                ):
                    event = message.get("params", {})
                    update = event.get("update", {})
                    content = update.get("content", {})
                    if (
                        event.get("sessionId") == params["sessionId"]
                        and update.get("sessionUpdate") == "agent_message_chunk"
                        and content.get("type") == "text"
                    ):
                        self.text.append(content["text"])
                continue
            if message.get("id") == self.serial:
                if "error" in message:
                    raise ValueError(
                        f"Agent rejected {method}. Check authentication, mode and model."
                    )
                return message["result"]


async def acp(process, cwd, provider, model, prompt):
    client = Client(process)
    hello = await client.rpc("initialize", protocolVersion=1, clientCapabilities={})
    if hello.get("protocolVersion") != 1:
        raise ValueError("Unsupported ACP version")
    session = await client.rpc("session/new", cwd=cwd, mcpServers=[])
    sid = session["sessionId"]
    mode = "plan" if provider == "agy ACP" else "read-only"
    if mode not in {m["id"] for m in session["modes"]["availableModes"]}:
        raise ValueError("Agent lacks the required restricted mode.")
    await client.rpc("session/set_mode", sessionId=sid, modeId=mode)
    options = next(
        (o for o in session.get("configOptions", []) if o["id"] == "model"), {}
    )
    models = [o["value"] for o in options.get("options", []) if "value" in o]
    if prompt is None:
        return {"models": models, "current": options.get("currentValue"), "mode": mode}
    if not model or model not in models:
        raise ValueError("Refresh models and select an available agent model.")
    if model != options.get("currentValue"):
        await client.rpc(
            "session/set_config_option", sessionId=sid, configId="model", value=model
        )
    result = await client.rpc(
        "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": prompt}]
    )
    if result.get("stopReason") != "end_turn":
        raise ValueError("Agent did not complete the turn. No edits proposed.")
    return "".join(client.text).strip()


async def run(provider, model="", messages=None):
    env = agent_env()
    name = {
        "Codex ACP": "codex-acp",
        "agy ACP": "agy",
        "Codex CLI": "codex",
        "Claude CLI": "claude",
        "Gemini CLI": "gemini",
    }[provider]
    binary = shutil.which(name, path=env["PATH"])
    if not binary:
        raise ValueError(f"Install {name} and sign in before using this provider.")
    prompt = None
    if messages is not None:
        prompt = (
            "Answer as a research adviser. Use only the supplied data. Do not use tools, "
            "read files, run commands or edit anything. Conversation follows.\n"
            + json.dumps(messages)
        )
    args = []
    if provider == "agy ACP":
        args = ["acp", "--sandbox", "--disable-telemetry"]
    elif provider in ("Claude CLI", "Gemini CLI"):
        if not prompt or not model or model.startswith("-"):
            raise ValueError("Enter a hosted model ID.")
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_GEMINI_BASE_URL",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_VERTEX",
        ):
            env.pop(key, None)
        if provider == "Claude CLI":
            args = [
                "-p",
                "--model",
                model,
                "--tools",
                "",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--setting-sources",
                "",
            ]
        else:
            args = [
                "--model",
                model,
                "--approval-mode",
                "plan",
                "--extensions",
                "none",
                "--output-format",
                "text",
                "--prompt",
                "Answer the supplied research question.",
            ]
    elif provider == "Codex CLI":
        if not model or not prompt:
            raise ValueError("Enter the hosted Codex model ID.")
        args = [
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "-c",
            'model_provider="openai"',
            "--model",
            model,
            "-",
        ]
    with tempfile.TemporaryDirectory(prefix="telos-research-") as cwd:
        if provider == "Gemini CLI":
            policy = Path(cwd) / "deny.toml"
            policy.write_text(
                '[[rule]]\ntoolName = "*"\ndecision = "deny"\npriority = 999\n'
            )
            args += ["--admin-policy", str(policy)]
        p = await asyncio.create_subprocess_exec(
            binary,
            *args,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            limit=2**20,
        )
        try:
            if provider.endswith(" CLI"):
                output, _ = await asyncio.wait_for(p.communicate(prompt.encode()), 120)
                if p.returncode:
                    raise ValueError(
                        f"{provider} failed. Check sign-in and the selected model."
                    )
                return output.decode().strip()
            return await asyncio.wait_for(
                acp(p, cwd, provider, model, prompt), 120 if prompt else 25
            )
        finally:
            if p.returncode is None:
                if os.name == "posix":
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    p.terminate()
                try:
                    await asyncio.wait_for(p.wait(), 2)
                except asyncio.TimeoutError:
                    p.kill()
                    await p.wait()


def query(provider, model="", messages=None):
    try:
        result = asyncio.run(run(provider, model, messages))
    except (OSError, KeyError, TypeError, json.JSONDecodeError, asyncio.TimeoutError):
        raise ValueError(
            "Could not complete the agent request. Check the agent version and sign-in."
        ) from None
    if not result:
        raise ValueError("The agent returned no final answer.")
    return result
