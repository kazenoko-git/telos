"""One explicit model request, with fixed destinations and no redirects or fallback."""

import http.client
import json
import re

ROUTES = {
    "OpenAI": ("api.openai.com", "/v1/chat/completions"),
    "Anthropic": ("api.anthropic.com", "/v1/messages"),
    "Gemini": ("generativelanguage.googleapis.com", "/v1beta/openai/chat/completions"),
    "OpenRouter": ("openrouter.ai", "/api/v1/chat/completions"),
    "Groq": ("api.groq.com", "/openai/v1/chat/completions"),
    "DeepSeek": ("api.deepseek.com", "/chat/completions"),
    "LM Studio": ("127.0.0.1:1234", "/v1/chat/completions"),
    "Ollama": ("127.0.0.1:11434", "/v1/chat/completions"),
}


def complete(provider, model, key, messages):
    host, path = ROUTES[provider]
    local = host.startswith("127.0.0.1:")
    if not model or len(model) > 256:
        raise ValueError("Enter a model ID.")
    headers = {"Content-Type": "application/json"}
    body = {"model": model, "messages": messages}
    if local:
        connection = http.client.HTTPConnection(host, timeout=120)
        body["max_tokens"] = 2048
    else:
        if not key or not re.fullmatch(r"[!-~]+", key):
            raise ValueError("Set a session key for this provider.")
        connection = http.client.HTTPSConnection(host, timeout=90)
        if provider == "Anthropic":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
            body.update(
                system=messages[0]["content"], messages=messages[1:], max_tokens=2048
            )
        else:
            headers["Authorization"] = "Bearer " + key
            body["max_completion_tokens" if provider == "OpenAI" else "max_tokens"] = (
                2048
            )
    try:
        connection.request("POST", path, json.dumps(body), headers)
        response = connection.getresponse()
        if response.status != 200:
            detail = {
                401: "Check the key.",
                403: "Check access.",
                404: "Check the model ID.",
                429: "Check quota and rate limits.",
            }
            raise ValueError(
                f"{provider} returned HTTP {response.status}. "
                + detail.get(response.status, "Check model compatibility.")
            )
        data = json.loads(response.read(2_000_000))
        if provider == "Anthropic":
            answer = "\n".join(
                x["text"] for x in data["content"] if x.get("type") == "text"
            )
        else:
            answer = data["choices"][0]["message"]["content"]
        if not isinstance(answer, str):
            answer = ""
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
        if not answer or "<think>" in answer:
            raise ValueError(
                "No final text returned. Try a different model or reasoning setting."
            )
        return answer
    except (
        OSError,
        http.client.HTTPException,
        KeyError,
        IndexError,
        TypeError,
        json.JSONDecodeError,
    ):
        raise ValueError(
            f"{provider} did not return a usable response. Check the service and model ID."
        ) from None
    finally:
        connection.close()
