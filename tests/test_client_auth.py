"""Authentication compatibility tests. No live credentials or network calls."""

from __future__ import annotations

import httpx

from bibliocommons_mcp.client import Client


class _DuplicateCookieClient:
    """Reproduce the cookie lookup in bibliocommons 2026.0 after SSO."""

    def __init__(self) -> None:
        self.httpx_client = httpx.Client()

    def authenticate(self, username: str, password: str) -> None:
        assert username == "library-card"
        assert password == "library-pin"
        cookies = self.httpx_client.cookies
        for domain in ("chipublib.bibliocommons.com", ".bibliocommons.com"):
            cookies.set("bc_access_token", "test-access-token", domain=domain)
            cookies.set(
                "session_id",
                "00000000-0000-0000-0000-000000000000-41",
                domain=domain,
            )

        # This name-only access is the upstream failure: httpx cannot choose
        # between cookies with the same name on different domains.
        cookies["bc_access_token"]


def test_authenticate_recovers_duplicate_domain_cookies() -> None:
    client = Client("chipublib")
    upstream = _DuplicateCookieClient()
    client._bc = upstream

    client.authenticate("library-card", "library-pin")

    assert client.http.headers["X-Access-Token"] == "test-access-token"
    assert client.http.headers["X-Session-Id"].endswith("-41")
    assert client.account_id == 42


class _ExpiringSessionClient:
    """Login succeeds; the gateway 401s once the session has 'expired'."""

    def __init__(self) -> None:
        self.logins = 0
        self.expired = False

        def handler(request: httpx.Request) -> httpx.Response:
            if self.expired:
                return httpx.Response(
                    401,
                    json={
                        "error": {
                            "message": "An Authentication object was not found "
                            "in the SecurityContext"
                        }
                    },
                )
            return httpx.Response(200, json={"entities": {"holds": {}}})

        self.httpx_client = httpx.Client(transport=httpx.MockTransport(handler))

    def authenticate(self, username: str, password: str) -> None:
        self.logins += 1
        self.expired = False
        self.httpx_client.cookies.set("bc_access_token", f"tok-{self.logins}")
        self.httpx_client.cookies.set(
            "session_id", f"00000000-0000-0000-0000-000000000000-{40 + self.logins}"
        )
        self.httpx_client.headers.update(
            {"X-Access-Token": f"tok-{self.logins}", "X-Session-Id": "s"}
        )
        self.account_id = 41 + self.logins


def test_expired_gateway_session_reauthenticates_and_retries() -> None:
    client = Client("sunnyvale")
    upstream = _ExpiringSessionClient()
    client._bc = upstream
    client.authenticate("card", "pin")
    assert upstream.logins == 1

    client.list_holds()
    assert upstream.logins == 1

    upstream.expired = True
    client.list_holds()  # must not raise BCError(401)
    assert upstream.logins == 2
    assert client.http.headers["X-Access-Token"] == "tok-2"


def test_persistent_401_after_reauth_still_raises() -> None:
    from bibliocommons_mcp.client import BCError

    client = Client("sunnyvale")
    upstream = _ExpiringSessionClient()
    client._bc = upstream
    client.authenticate("card", "pin")

    # Re-login "succeeds" but the gateway keeps rejecting → surface the error.
    real_auth = upstream.authenticate

    def sticky(username: str, password: str) -> None:
        real_auth(username, password)
        upstream.expired = True

    upstream.authenticate = sticky
    upstream.expired = True
    try:
        client.list_holds()
    except BCError as e:
        assert e.status == 401
        assert upstream.logins == 2  # exactly one retry
    else:
        raise AssertionError("expected BCError")


def test_unauthenticated_catalog_mode_does_not_retry() -> None:
    from bibliocommons_mcp.client import BCError

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "nope"}})

    client = Client("sunnyvale")
    client._bc.httpx_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        client.availability("S173C1")
    except BCError:
        pass
    assert calls == 1
