from unittest.mock import Mock

import pytest

from telos.desktop_hosting import hosting_action
from telos.inference.hosting import DEFAULT_ACCOUNT_URL, HostingClient, HostingError


def test_desktop_account_keeps_session_out_of_frontend_results(tmp_path, monkeypatch):
    monkeypatch.setenv("TELOS_HOSTING_CREDENTIALS", str(tmp_path / "hosting.json"))
    assert hosting_action("account", {}) == {"account": None}
    calls = []

    def request(client, method, path, data=None):
        calls.append((method, path, data))
        return {
            "/api/login": {"token": "fixture-session", "id": "owner", "email": "owner@example.org"},
            "/api/me": {"id": "owner", "email": "owner@example.org", "email_verified_at": 1},
            "/api/keys": [],
            "/api/logout": {"ok": True},
        }[path]

    monkeypatch.setattr(HostingClient, "request", request)
    result = hosting_action("login", {"email": "owner@example.org", "password": "fixture-password"})
    assert result == {"id": "owner", "email": "owner@example.org"}
    assert (tmp_path / "hosting.json").stat().st_mode & 0o077 == 0
    account = hosting_action("account", {})
    session = account["session"]
    assert "fixture-session" not in str(account)
    assert hosting_action("session", {}) == {
        "account": {"id": "owner", "email": "owner@example.org", "email_verified_at": 1},
        "session": session,
    }
    assert hosting_action("logout", {"session": session}) == {"ok": True}
    assert not (tmp_path / "hosting.json").exists()
    assert ("POST", "/api/login", {"email": "owner@example.org", "password": "fixture-password"}) in calls


def test_desktop_endpoint_actions_stay_on_owned_host_routes(monkeypatch):
    client = Mock(token="owner-session", url=DEFAULT_ACCOUNT_URL)
    monkeypatch.setattr(HostingClient, "saved", lambda _url: client)
    hosting_action("endpoints", {})
    hosting_action("reserve", {"slug": "abc", "model": "model"})
    hosting_action("visibility", {"slug": "abc", "shared": True})
    hosting_action("connection", {"slug": "abc"})
    hosting_action("prompt", {"slug": "abc", "prompt": "Test"})
    assert [call.args for call in client.request.call_args_list] == [
        ("GET", "/api/hosts"),
        ("POST", "/api/hosts", {"slug": "abc", "model": "model"}),
        ("PATCH", "/api/hosts/abc", {"shared": True}),
        ("GET", "/api/hosts/abc/connection"),
        ("POST", "/api/hosts/abc/try", {"prompt": "Test"}),
    ]
    assert client.request.call_args.kwargs == {"timeout": 35}
    with pytest.raises(ValueError, match="Invalid endpoint"):
        hosting_action("connection", {"slug": "../keys"})
    with pytest.raises(ValueError, match="valid prompt"):
        hosting_action("prompt", {"slug": "abc", "prompt": "x" * 2001})
    with pytest.raises(ValueError, match="Invalid API key ID"):
        hosting_action("key_revoke", {"id": ".."})


def test_desktop_rejects_actions_from_a_replaced_session(tmp_path, monkeypatch):
    monkeypatch.setenv("TELOS_HOSTING_CREDENTIALS", str(tmp_path / "hosting.json"))
    request = Mock(return_value={"id": "owner"})
    monkeypatch.setattr(HostingClient, "request", request)
    HostingClient(token="old-session").save()
    session = hosting_action("session", {})["session"]
    HostingClient(token="new-session").save()
    request.reset_mock()
    for action, fields in [
        ("logout", {}),
        ("prompt", {"slug": "abc", "prompt": "Draft"}),
        ("key_create", {"name": "New key"}),
    ]:
        with pytest.raises(HostingError, match="session changed"):
            hosting_action(action, {"session": session, **fields})
    request.assert_not_called()
    assert HostingClient.saved().token == "new-session"


def test_desktop_logout_handles_revocation_and_preserves_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("TELOS_HOSTING_CREDENTIALS", str(tmp_path / "hosting.json"))
    HostingClient(token="original").save()

    def revoke(client, method, path, data):
        if client.token == "original":
            HostingClient(token="replacement").save()
        raise HostingError("Session expired or revoked.", status=401)

    monkeypatch.setattr(HostingClient, "request", revoke)
    assert hosting_action("logout", {}) == {"ok": True}
    assert HostingClient.saved().token == "replacement"
    assert hosting_action("logout", {}) == {"ok": True}
    assert hosting_action("session", {}) == {"account": None}


def test_desktop_can_sign_in_when_the_saved_service_or_credential_changes(tmp_path, monkeypatch):
    path = tmp_path / "hosting.json"
    monkeypatch.setenv("TELOS_HOSTING_CREDENTIALS", str(path))
    HostingClient("https://other.example", token="other-service").save()
    assert hosting_action("account", {}) == {"account": None}
    assert HostingClient.saved("https://other.example").token == "other-service"
    for invalid in ("{", "null", '{"url":"https://telos.wingit.tech"}'):
        path.write_text(invalid)
        assert hosting_action("session", {}) == {"account": None}


def test_google_sign_in_hides_device_and_session_tokens(tmp_path, monkeypatch):
    from hashlib import sha256

    credentials = tmp_path / "hosting.json"
    monkeypatch.setenv("TELOS_HOSTING_CREDENTIALS", str(credentials))
    origin = "https://account.example"
    token = "tls_session_" + "c" * 64
    requests = {}
    states = iter(("pending", "approved"))
    opened = []

    def request(client, method, path, data, *, timeout):
        requests[path] = data
        if path.endswith("/start"):
            return {"verification_uri": origin + "/api/desktop/google/verify",
                    "user_code": "ABCD-1234", "expires_in": 600, "interval": 5}
        return {"status": next(states), "token": token}

    monkeypatch.setattr(HostingClient, "request", request)
    monkeypatch.setattr("telos.desktop_hosting.webbrowser.open", lambda url: not opened.append(url))
    start = hosting_action("google_start", {}, origin)
    assert set(start) == {"id", "user_code", "expires_in", "interval"}
    assert start["user_code"] == "ABCD-1234"
    fields = {"id": start["id"]}
    assert hosting_action("google_open", fields, origin) == {"opened": True}
    assert opened == [origin + "/api/desktop/google/verify"]
    assert hosting_action("google_poll", fields, origin) == {"status": "pending"}
    assert not credentials.exists()
    assert hosting_action("google_poll", fields, origin) == {"status": "approved"}
    assert HostingClient.saved(origin).token == token
    assert credentials.stat().st_mode & 0o077 == 0
    device_code = requests["/api/desktop/google/poll"]["device_code"]
    assert requests["/api/desktop/google/start"]["device_hash"] == sha256(device_code.encode()).hexdigest()
    assert hosting_action("google_poll", fields, origin) == {"status": "closed"}
