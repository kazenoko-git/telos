from unittest.mock import Mock

import pytest

from telos.desktop_hosting import hosting_action
from telos.inference.hosting import HostingClient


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
    assert hosting_action("account", {})["account"]["email"] == "owner@example.org"
    assert hosting_action("session", {}) == {"account": {"id": "owner", "email": "owner@example.org", "email_verified_at": 1}}
    assert hosting_action("logout", {}) == {"ok": True}
    assert not (tmp_path / "hosting.json").exists()
    assert ("POST", "/api/login", {"email": "owner@example.org", "password": "fixture-password"}) in calls


def test_desktop_endpoint_actions_stay_on_owned_host_routes(monkeypatch):
    client = Mock()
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
