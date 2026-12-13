"""Private Desktop bridge to the existing Télos account and hosting API."""

import argparse
from hashlib import sha256
import json
import os
import re
from secrets import token_hex
import sys
import time
from urllib.parse import urlsplit
import webbrowser

from telos.inference.hosting import DEFAULT_ACCOUNT_URL, HostingClient, HostingError, _credentials_path

_GOOGLE_PATH = "/api/desktop/google/"
_GOOGLE_MAX_AGE = 900


def _value(data, field, limit=512):
    value = data.get(field)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Enter a valid {field}.")
    return value


def _saved_client(url):
    try:
        client = HostingClient.saved(url)
        if not isinstance(client.token, str) or not client.token:
            raise ValueError("Missing session credential.")
        return client
    except (HostingError, AttributeError, FileNotFoundError, KeyError, ValueError) as error:
        raise HostingError("Sign in to your Télos account in Desktop.", status=401) from error


def _session_id(client):
    # The workspace can check that a request still belongs to the session that rendered its controls.
    return sha256(f"telos-desktop:{client.url}:{client.token}".encode()).hexdigest()


def _credential_version():
    try:
        return sha256(_credentials_path().read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _google_attempts():
    credentials = _credentials_path()
    return credentials.with_name(f".{credentials.name}.desktop-google")


def _start_google(client):
    device_code = token_hex(32)
    credential_version = _credential_version()
    start = client.request("POST", _GOOGLE_PATH + "start", {
        "device_hash": sha256(device_code.encode()).hexdigest(),
    }, timeout=10)
    verification_uri = start.get("verification_uri", "")
    uri = urlsplit(verification_uri)
    origin = urlsplit(client.url)
    user_code = start.get("user_code", "")
    expires = start.get("expires_in")
    interval = start.get("interval")
    if ((uri.scheme, uri.netloc) != (origin.scheme, origin.netloc) or uri.path != _GOOGLE_PATH + "verify" or uri.query or uri.fragment
            or not re.fullmatch(r"[A-Z0-9-]{4,16}", user_code)
            or type(expires) is not int or not 0 < expires <= _GOOGLE_MAX_AGE
            or type(interval) is not int or not 1 <= interval <= 60):
        raise HostingError("The account service returned an invalid Google sign-in request.")

    directory = _google_attempts()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = time.time()
    for path in directory.glob("*.json"):
        try:
            if path.stat().st_mtime + _GOOGLE_MAX_AGE <= started:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    attempt_id = token_hex(16)
    path = directory / (attempt_id + ".json")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as output:
            json.dump({
                "device_code": device_code, "verification_uri": verification_uri,
                "origin": client.url, "expires": started + expires, "credential_version": credential_version,
            }, output)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return {"id": attempt_id, "user_code": user_code, "expires_in": expires, "interval": max(5, interval)}


def _remove_google_attempt(path):
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _google_action(client, action, data):
    if action == "google_start":
        return _start_google(client)
    attempt_id = _value(data, "id", 32)
    if not re.fullmatch(r"[a-f0-9]{32}", attempt_id):
        raise ValueError("Invalid Google sign-in request.")
    path = _google_attempts() / (attempt_id + ".json")
    try:
        attempt = json.loads(path.read_text())
    except FileNotFoundError:
        return {"status": "closed"}
    if attempt["origin"] != client.url:
        return {"status": "closed"}
    if attempt["expires"] <= time.time():
        path.unlink(missing_ok=True)
        return {"status": "expired"}
    if action == "google_open":
        return {"opened": webbrowser.open(attempt["verification_uri"])}

    device = {"device_code": attempt["device_code"]}
    if action == "google_cancel":
        if not _remove_google_attempt(path):
            return {"status": "closed"}
        try:
            client.request("POST", _GOOGLE_PATH + "cancel", device, timeout=5)
        except HostingError:
            pass
        return {"status": "cancelled"}

    result = client.request("POST", _GOOGLE_PATH + "poll", device, timeout=10)
    status = result.get("status")
    if status == "pending":
        return {"status": status}
    if not _remove_google_attempt(path):
        return {"status": "closed"}
    if status == "approved":
        if attempt["expires"] <= time.time():
            return {"status": "expired"}
        if _credential_version() != attempt["credential_version"]:
            raise HostingError("Your Télos session changed during Google sign-in. Start again.")
        token = result.get("token", "")
        if not re.fullmatch(r"tls_session_[a-f0-9]{64}", token):
            raise HostingError("The account service returned an invalid Télos session.")
        client.token = token
        client.save()
    elif status not in {"denied", "expired"}:
        raise HostingError("The account service returned an invalid Google sign-in status.")
    return {"status": status}


def hosting_action(action, data, url=DEFAULT_ACCOUNT_URL):
    if not isinstance(data, dict):
        raise ValueError("Expected a hosting form.")
    if action == "login":
        return HostingClient(url).login(_value(data, "email", 254), _value(data, "password"))
    if action == "web":
        return {"opened": webbrowser.open(HostingClient(url).url + "/account")}
    if action in {"google_start", "google_open", "google_poll", "google_cancel"}:
        return _google_action(HostingClient(url), action, data)
    if action in {"account", "session"}:
        try:
            client = _saved_client(url)
            account = client.request("GET", "/api/me")
            result = {"account": account, "session": _session_id(client)}
            if action == "account":
                result["keys"] = client.request("GET", "/api/keys")
            return result
        except HostingError as exc:
            if exc.status == 401:
                return {"account": None}
            raise

    client = _saved_client(url)
    if "session" in data and data["session"] != _session_id(client):
        raise HostingError("Your Télos session changed. Refresh this tab to continue.", status=401)
    if action == "logout":
        try:
            result = client.request("POST", "/api/logout", {})
        except HostingError as error:
            if error.status != 401:
                raise
            result = {"ok": True}
        # A login elsewhere may have replaced the saved session while this request was in flight.
        try:
            saved = _saved_client(url)
        except HostingError:
            return result
        if saved.token == client.token:
            _credentials_path().unlink(missing_ok=True)
        return result
    if action == "key_create":
        return client.request("POST", "/api/keys", {"name": _value(data, "name", 80)})
    if action in {"key_rotate", "key_revoke"}:
        key = _value(data, "id", 100)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid API key ID.")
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
