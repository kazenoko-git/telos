"""Private Desktop bridge to the existing Télos account and hosting API."""

import argparse
import json
import os
import re
import sys
from urllib.parse import quote
import webbrowser

from telos.inference.hosting import DEFAULT_ACCOUNT_URL, HostingClient, HostingError, _credentials_path


def _value(data, field, limit=512):
    value = data.get(field)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Enter a valid {field}.")
    return value


def hosting_action(action, data, url=DEFAULT_ACCOUNT_URL):
    if not isinstance(data, dict):
        raise ValueError("Expected a hosting form.")
    if action == "login":
        return HostingClient(url).login(_value(data, "email", 254), _value(data, "password"))
    if action == "web":
        return {"opened": webbrowser.open(HostingClient(url).url + "/account")}
    if action in {"account", "session"}:
        if not _credentials_path().exists():
            return {"account": None}
        try:
            client = HostingClient.saved(url)
            account = client.request("GET", "/api/me")
            result = {"account": account}
            if action == "account":
                result["keys"] = client.request("GET", "/api/keys")
            return result
        except HostingError as exc:
            if exc.status == 401:
                return {"account": None}
            raise

    client = HostingClient.saved(url)
    if action == "logout":
        result = client.request("POST", "/api/logout", {})
        _credentials_path().unlink(missing_ok=True)
        return result
    if action == "key_create":
        return client.request("POST", "/api/keys", {"name": _value(data, "name", 80)})
    if action in {"key_rotate", "key_revoke"}:
        key = quote(_value(data, "id", 100), safe="")
        if action == "key_rotate":
            return client.request("POST", f"/api/keys/{key}/rotate", {})
        return client.request("DELETE", f"/api/keys/{key}")
    if action == "endpoints":
        return client.request("GET", "/api/hosts")
    if action == "reserve":
        return client.request("POST", "/api/hosts", {"slug": _value(data, "slug", 40), "model": _value(data, "model", 200)})
    if action in {"visibility", "connection", "prompt"}:
        slug = _value(data, "slug", 40)
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?", slug):
            raise ValueError("Invalid endpoint name.")
        path = f"/api/hosts/{slug}"
        if action == "visibility":
            if type(data.get("shared")) is not bool:
                raise ValueError("Select a visibility setting.")
            return client.request("PATCH", path, {"shared": data["shared"]})
        if action == "connection":
            return client.request("GET", path + "/connection")
        return client.request("POST", path + "/try", {"prompt": _value(data, "prompt", 2000)}, timeout=35)
    raise ValueError("Unknown hosting action.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action")
    args = parser.parse_args()
    try:
        result = hosting_action(args.action, json.load(sys.stdin), os.environ.get("TELOS_ACCOUNT_URL", DEFAULT_ACCOUNT_URL))
        print(json.dumps(result))
    except (ValueError, HostingError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
