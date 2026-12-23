"""Models from the Hugging Face Hub for the desktop app: search only what Télos can run and
fine-tune on this computer, say whether each fits in memory, and download one into the
workspace with progress the app can show.

  python -m telos.desktop_models search            # JSON request on stdin
  python -m telos.desktop_models download owner/name   # JSON progress lines on stdout
"""

import json
import os
import re
import sys
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from telos.desktop_hub import API, HubError, _get

# Shown before anything is typed: small, open, and known to fine-tune here.
SUGGESTED = (
    "Qwen/Qwen3-0.6B",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-1.7B",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
)
EXPAND = ("config", "safetensors", "gated", "downloads", "likes", "cardData", "pipeline_tag")
# Bytes per stored number, for a size from the Hub's parameter counts.
DTYPE_BYTES = {"F64": 8, "F32": 4, "U32": 4, "I32": 4, "BF16": 2, "F16": 2, "I16": 2,
               "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1}
GiB = 2**30
# Pipelines whose models write text; anything else (embeddings, speech, images) cannot chat.
WRITES_TEXT = {None, "text-generation", "image-text-to-text", "any-to-any", "text2text-generation"}


def architectures():
    """The model types Télos fine-tunes on this computer."""
    from telos.models.checkpoint import EXTERNAL_MLX_ARCHITECTURES
    from telos.training.core import metal_usable
    if metal_usable():
        return set(EXTERNAL_MLX_ARCHITECTURES)
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        return set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    except ImportError:
        return set()


def memory_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def fit(parameters, size, memory):
    """Whether LoRA fine-tuning fits: the weights, room to train, and the OS's share."""
    if not memory or not parameters:
        return {"fits": "unknown", "words": "Memory needed is unknown"}
    usable = memory * 0.7
    room = 1.5 * GiB
    memory_words = f"{memory / GiB:.0f} GB"
    if size * 1.2 + room <= usable:
        return {"fits": "yes", "words": f"Fits this computer's {memory_words}"}
    if parameters * 0.56 + room <= usable:
        return {"fits": "qlora", "words": f"Fits in {memory_words} with 4-bit weights", "finetune": "qlora"}
    return {"fits": "no", "words": f"Too big for this computer's {memory_words}"}


def card(item, supported, memory):
    config = item.get("config") or {}
    tensors = (item.get("safetensors") or {}).get("parameters") or {}
    parameters = (item.get("safetensors") or {}).get("total") or 0
    size = sum(count * DTYPE_BYTES.get(dtype, 2) for dtype, count in tensors.items())
    # Already stored in fewer bits (MLX's own format): the Hub counts the unpacked numbers.
    quantized = config.get("quantization_config") or config.get("quantization") or {}
    if isinstance(quantized.get("bits"), int) and not quantized.get("quant_method"):
        size = int(parameters * quantized["bits"] / 8 * 1.15)
    licence = (item.get("cardData") or {}).get("license")
    family = config.get("model_type")
    found = {
        "id": item["id"],
        "family": family,
        "parameters": parameters,
        "bytes": size,
        "license": licence[0] if isinstance(licence, list) else licence,
        "gated": bool(item.get("gated")),
        "downloads": item.get("downloads") or 0,
        "url": f"https://huggingface.co/{item['id']}",
    }
    pipeline = item.get("pipeline_tag")
    if pipeline not in WRITES_TEXT:
        found["refusal"] = f"Made for {pipeline.replace('-', ' ')}, not for writing text"
    elif not tensors:
        found["refusal"] = "Has no Safetensors weights Télos can read"
    elif quantized.get("quant_method"):
        found["refusal"] = f"Stored as {quantized['quant_method']}, which Télos cannot read yet"
    elif family not in supported:
        found["refusal"] = f"Télos cannot fine-tune {family or 'this kind of model'} here yet"
    else:
        found.update(fit(parameters, size, memory))
    return found


def _expand():
    return "&".join("expand[]=" + key for key in EXPAND)


def search(query, limit=12):
    query = str(query).strip()
    supported, memory = architectures(), memory_bytes()
    if not query:
        def one(repo):
            try:
                return _get(f"{API}/models/{repo}?{_expand()}")
            except HubError:
                return None
        with ThreadPoolExecutor(len(SUGGESTED)) as pool:
            items = [item for item in pool.map(one, SUGGESTED) if item]
        return {"query": "", "models": [card(item, supported, memory) for item in items]}
    url = (f"{API}/models?search={urllib.parse.quote(query)}&filter=safetensors"
           f"&sort=downloads&limit=40&{_expand()}")
    cards = [card(item, supported, memory) for item in _get(url)]
    # Usable models first, in the Hub's order; a few that cannot be used, to say why.
    usable = [item for item in cards if "refusal" not in item]
    refused = [item for item in cards if "refusal" in item]
    return {"query": query, "models": (usable + refused[:3])[:limit]}


def folder_name(repo):
    return repo.replace("/", "--")


def _size(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def _count_bytes(counted):
    """Count the bytes the Hub library reports through its per-file progress bars. Its Xet
    transfer writes each file only once it is whole, so the folder's size alone sits at zero."""
    module = sys.modules.get("huggingface_hub.utils.tqdm")
    if module is None or not hasattr(module, "tqdm"):
        return lambda: None
    base, lock = module.tqdm, threading.Lock()

    class Counted(base):
        def __init__(self, *args, **kwargs):
            self._bytes = kwargs.get("unit", "it") == "B"
            if self._bytes:
                with lock:
                    counted[0] += kwargs.get("initial") or 0
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if self._bytes and n:
                with lock:
                    counted[0] += n
            return super().update(n)

    module.tqdm = Counted
    return lambda: setattr(module, "tqdm", base)


def _say(**fields):
    print(json.dumps(fields), flush=True)


def download(repo, workspace):
    """Download one repository into workspace/models/, printing progress as JSON lines."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    from telos.models.download import fetch, plan

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo or "") or ".." in repo:
        raise ValueError("Give a model as owner/name")
    destination = Path(workspace).resolve() / "models" / folder_name(repo)
    try:
        repo, revision, selected = plan(repo)
    except GatedRepoError:
        raise ValueError("This model asks you to accept its terms first. Accept them on Hugging Face, "
                         "sign in under Accounts, then try again.") from None
    except RepositoryNotFoundError:
        raise ValueError("Hugging Face has no model by that name, or it is private.") from None
    except HfHubHTTPError as error:
        raise ValueError(f"Hugging Face refused the download: {error}") from None
    total = sum(size or 0 for size in selected.values())
    _say(state="starting", repo=repo, total=total, path=str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    finished = threading.Event()
    counted = [0]
    import huggingface_hub.utils  # noqa: F401  (loads the progress bar module to count through)
    restore = _count_bytes(counted)

    def report():
        while not finished.wait(0.5):
            _say(state="downloading", done=min(max(counted[0], _size(destination)), total), total=total)

    watcher = threading.Thread(target=report, daemon=True)
    watcher.start()
    try:
        fetch(repo, revision, selected, destination)
    finally:
        finished.set()
        watcher.join()
        restore()
    # What the Library shows: where it came from, pinned to the commit downloaded.
    (destination / "telos-download.json").write_text(json.dumps(
        {"repo": repo, "revision": revision, "url": f"https://huggingface.co/{repo}"}, indent=2), encoding="utf-8")
    _say(state="done", done=total, total=total, path=str(destination))


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if action == "search":
            print(json.dumps(search(json.load(sys.stdin).get("query", ""))))
        elif action == "download" and len(sys.argv) == 3:
            download(sys.argv[2], os.getcwd())
        else:
            raise ValueError("Use: search, or download owner/name")
    except (ValueError, HubError, OSError, KeyError, TypeError) as error:
        _say(state="failed", error=str(error))
        sys.exit(str(error))


if __name__ == "__main__":
    main()
