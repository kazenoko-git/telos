"""Hugging Face Hub lookups for the Datasets tab: search, a preview read before anything
downloads, and a few starter datasets. Public datasets need no account; a token saved by
`hf auth login` is used when present, so gated datasets the user has accepted preview too."""

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://huggingface.co/api"
ROWS = "https://datasets-server.huggingface.co"

# One click away in the Datasets tab. `tokens` caps the big ones so a first try stays small.
STARTERS = [
    {"id": "Trelis/tiny-shakespeare", "title": "Shakespeare", "icon": "starter-writer",
     "blurb": "Plays by Shakespeare. Small and quick: a classic first model.", "tokens": ""},
    {"id": "roneneldan/TinyStories", "title": "Simple stories", "icon": "file",
     "blurb": "Short stories in simple words, written for small models.", "tokens": "10000000"},
    {"id": "codeparrot/codeparrot-clean-valid", "title": "Python code", "icon": "op-linear",
     "blurb": "Python files from public GitHub projects.", "tokens": "10000000"},
]

# Column names that usually hold the text, best first.
TEXT_NAMES = ("text", "content", "story", "code", "document", "body", "sentence")


class HubError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _token():
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _get(url):
    headers = {"User-Agent": "telos-desktop"}
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read() or b"{}").get("error", "")
        except ValueError:
            message = ""
        raise HubError(error.code, message) from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise HubError(0, "Télos could not reach Hugging Face. Check the connection and try again.") from error


def _tags(tags, prefix):
    return [tag.split(":", 1)[1] for tag in tags or [] if tag.startswith(prefix + ":")]


def _card(item):
    tags = item.get("tags") or []
    card = item.get("cardData") or {}
    license_ = card.get("license") or (_tags(tags, "license") or [None])[0]
    return {
        "id": item["id"],
        "downloads": item.get("downloads") or 0,
        "likes": item.get("likes") or 0,
        "gated": bool(item.get("gated")),
        "license": license_[0] if isinstance(license_, list) else license_,
        "languages": _tags(tags, "language")[:4],
        "size": (_tags(tags, "size_categories") or [None])[0],
    }


def search(query, limit=12):
    query = str(query).strip()
    if not query:
        return {"results": []}
    params = urllib.parse.urlencode({"search": query, "limit": int(limit), "sort": "downloads",
                                     "direction": -1, "full": "true"})
    return {"results": [_card(item) for item in _get(f"{API}/datasets?{params}")]}


def text_column(features, rows):
    """The column to read text from, and the other choices when it is not clear."""
    strings = [f["name"] for f in features if (f.get("type") or {}).get("dtype") in ("string", "large_string")]
    if not strings:
        return None, []
    for name in TEXT_NAMES:
        for column in strings:
            if column.lower() == name:
                return column, []
    length = {column: sum(len(str(row.get(column) or "")) for row in rows) / max(len(rows), 1) for column in strings}
    ranked = sorted(strings, key=length.get, reverse=True)
    long = [column for column in ranked if length[column] >= 200]
    # Several long columns (say a question and an answer) mean the user should say which.
    return ranked[0], ranked if len(long) > 1 else []


def data_format(columns):
    names = {name.lower() for name in columns}
    if names & {"messages", "conversations", "conversation"}:
        return "chat"
    if {"chosen", "rejected"} <= names:
        return "preference pairs"
    if names & {"instruction", "prompt", "question", "input"} and names & {"output", "response", "answer", "completion"}:
        return "prompt and response"
    return "plain text"


def problems(texts):
    """Empty, repeated and very long rows among the ones read for the preview."""
    found = {"empty": sum(not text.strip() for text in texts), "repeated": len(texts) - len(set(texts)),
             "too long": sum(len(text) > 100_000 for text in texts)}
    return {kind: count for kind, count in found.items() if count}


def preview(dataset):
    dataset = str(dataset).strip().strip("/")
    if dataset.count("/") != 1 or not all(dataset.split("/")):
        raise ValueError("Use a dataset name like org/name.")
    quoted = urllib.parse.quote(dataset, safe="/")
    try:
        info = _get(f"{API}/datasets/{quoted}")
    except HubError as error:
        if error.status in (401, 404):
            raise ValueError(f"There is no public dataset called {dataset}.") from None
        raise ValueError(str(error)) from None
    result = {**_card(info), "title": (info.get("cardData") or {}).get("pretty_name") or dataset.split("/")[1],
              "url": f"https://huggingface.co/datasets/{dataset}"}
    try:
        splits = _get(f"{ROWS}/splits?dataset={quoted}").get("splits") or []
        if not splits:
            raise HubError(0, "")
        chosen = next((s for s in splits if s["split"] == "train" and s["config"] == "default"),
                      next((s for s in splits if s["split"] == "train"), splits[0]))
        config, split = chosen["config"], chosen["split"]
        first = _get(f"{ROWS}/first-rows?" + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split}))
    except HubError as error:
        if error.status == 401 or result["gated"]:
            return {**result, "needs_access": True}
        return {**result, "unreadable": "Hugging Face has no preview of this dataset. It may use an old loading script, which Télos cannot read."}
    rows = [item["row"] for item in first.get("rows", [])]
    features = first.get("features", [])
    column, choices = text_column(features, rows)
    texts = [str(row.get(column) or "") for row in rows] if column else []
    try:
        size = _get(f"{ROWS}/size?dataset={quoted}").get("size", {}).get("dataset", {})
    except HubError:
        size = {}
    return {**result, "config": config, "split": split, "splits": sorted({s["split"] for s in splits}),
            "columns": [f["name"] for f in features], "text_column": column, "column_choices": choices,
            "format": data_format(f["name"] for f in features), "rows": size.get("num_rows"),
            "bytes": size.get("num_bytes_parquet_files") or size.get("num_bytes_original_files"),
            "samples": [text[:400] for text in texts if text.strip()][:3],
            "problems": problems(texts), "checked": len(texts)}


def main():
    try:
        request = json.load(sys.stdin)
        action = request.get("action")
        if action == "search":
            result = search(request.get("query", ""))
        elif action == "preview":
            result = preview(request.get("dataset", ""))
        elif action == "starters":
            result = {"starters": STARTERS}
        else:
            raise ValueError("Unknown Hub action")
    except (ValueError, HubError, KeyError, TypeError) as error:
        sys.exit(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
