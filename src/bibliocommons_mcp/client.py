"""BiblioCommons gateway client.

Wraps python-bibliocommons for the modern login flow, then layers
endpoints discovered during the spike:
  - search bibs with format facet
  - bib availability
  - place / cancel hold
  - borrow available digital item
  - list holds / loans
  - hold quota readout
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from threading import RLock
from typing import Any

import httpx
from bibliocommons import BiblioCommonsClient

from .branches import Branches

GATEWAY = "https://gateway.bibliocommons.com"


class BCError(RuntimeError):
    """Wraps a gateway error with status code + parsed message."""

    def __init__(self, status: int, message: str, classification: str | None = None):
        super().__init__(f"[{status}] {message}")
        self.status = status
        self.message = message
        self.classification = classification


class NotAuthenticatedError(RuntimeError):
    """Raised when an account-side operation is attempted without credentials.

    Lets read-only "catalog mode" (no card/PIN configured) surface a clean,
    user-facing message from account tools instead of a bare AttributeError —
    see ``server.py``'s ``_safe`` wrapper, which maps this to a ToolError.
    """


@dataclass
class HoldQuotas:
    ils_used: int
    ils_total: int
    overdrive_used: int
    overdrive_total: int

    @property
    def ils_remaining(self) -> int:
        return max(0, self.ils_total - self.ils_used)

    @property
    def overdrive_remaining(self) -> int:
        return max(0, self.overdrive_total - self.overdrive_used)


class Client:
    """Authenticated gateway client for a single BiblioCommons library."""

    def __init__(self, library: str):
        self.library = library
        self._bc = BiblioCommonsClient(library_subdomain=library)
        self._authed = False
        # Kept in memory so an expired gateway session can be re-established
        # transparently (see _request). Never persisted.
        self._card: str | None = None
        self._pin: str | None = None
        # MCP SDK v2 executes synchronous tools concurrently in worker threads.
        # Serialize this client's cookie jar and BiblioCommons session traffic;
        # separate users still run concurrently because each gets a Client.
        self._lock = RLock()
        self._catalog_origin = f"https://{library}.bibliocommons.com"
        self.branches = Branches(library, self._http_lazy())

    # --- internals ---

    def _http_lazy(self):
        """Httpx client proxy that calls self.http after auth (deferred)."""
        outer = self

        class _Proxy:
            def get(self, *a, **kw):
                with outer._lock:
                    return outer.http.get(*a, **kw)

            def post(self, *a, **kw):
                with outer._lock:
                    return outer.http.post(*a, **kw)

        return _Proxy()

    @property
    def http(self) -> httpx.Client:
        return self._bc.httpx_client

    @property
    def catalog_origin(self) -> str:
        """Public catalog origin, e.g. 'https://seattle.bibliocommons.com'."""
        return self._catalog_origin

    def authenticate(self, card: str, pin: str) -> None:
        with self._lock:
            if self._authed:
                return
            self._card, self._pin = card, pin
            self._login()
            self._authed = True

    def _login(self) -> None:
        assert self._card is not None and self._pin is not None
        try:
            self._bc.authenticate(username=self._card, password=self._pin)
        except httpx.CookieConflict:
            self._finish_auth_from_cookie_jar()

    def reauthenticate(self) -> None:
        """Drop the current gateway session and log in again.

        BiblioCommons sessions (``bc_access_token`` / ``session_id``) expire
        server-side well before our client cache does. Once that happens the
        gateway answers every account call with ``401 An Authentication object
        was not found in the SecurityContext`` until a fresh login. Clear the
        stale cookies + headers first so the new login can't trip on
        duplicate-domain cookies from the old session.
        """
        with self._lock:
            if not self._authed or self._card is None or self._pin is None:
                raise NotAuthenticatedError("no stored credentials to re-authenticate")
            self.http.cookies.clear()
            for h in ("X-Access-Token", "X-Session-Id"):
                self.http.headers.pop(h, None)
            self._login()

    def _finish_auth_from_cookie_jar(self) -> None:
        """Finish auth when SSO sets duplicate cookies across domains."""
        values: dict[str, str] = {}
        expected = {"bc_access_token", "session_id"}
        for cookie in self.http.cookies.jar:
            if cookie.name in expected and cookie.value:
                values.setdefault(cookie.name, cookie.value)

        access_token = values.get("bc_access_token")
        session_id = values.get("session_id")
        if not access_token:
            raise RuntimeError("Authentication failed: no access-token cookie")
        if not session_id:
            raise RuntimeError("Authentication failed: no session cookie")

        self.http.headers.update(
            {"X-Access-Token": access_token, "X-Session-Id": session_id}
        )
        self._bc.account_id = int(session_id.rsplit("-", 1)[-1]) + 1

    @property
    def account_id(self) -> int:
        if not self._authed:
            raise NotAuthenticatedError(
                "This server is running in read-only catalog mode (no library "
                "card/PIN configured), so account operations like holds and "
                "loans are unavailable. Configure credentials to enable them."
            )
        return self._bc.account_id

    def _base(self) -> str:
        return f"{GATEWAY}/v2/libraries/{self.library}"

    def _request(self, method: str, url: str, **kw) -> dict:
        """Send a gateway request; on 401 with a live login, re-auth and retry once."""
        with self._lock:
            r = self._send(method, url, **kw)
            if r.status_code == 401 and self._authed and self._card is not None:
                self.reauthenticate()
                r = self._send(method, url, **kw)
            return self._unwrap(r)

    def _send(self, method: str, url: str, **kw) -> httpx.Response:
        # Dispatch via the verb-specific httpx methods so the cookie jar /
        # header handling (and test doubles that patch `http.get`/`http.post`)
        # behave exactly as before.
        if method == "GET":
            return self.http.get(url, **kw)
        if method == "POST":
            return self.http.post(url, **kw)
        return self.http.request(method, url, **kw)

    def _post(self, path: str, body: dict, locale: str = "en-US") -> dict:
        url = f"{self._base()}{path}?locale={locale}"
        return self._request("POST", url, json=body, headers=self._post_headers())

    def _delete(self, path: str, body: dict, locale: str = "en-US") -> dict:
        url = f"{self._base()}{path}?locale={locale}"
        return self._request("DELETE", url, json=body, headers=self._post_headers())

    def _patch(self, path: str, body: dict, locale: str = "en-US") -> dict:
        # PATCH on the checkouts collection does NOT need `errorMessageLocale`
        # in the body (unlike _post/_delete). Web UI doesn't send it; the
        # gateway accepts without it. Don't add it back "defensively" — BC
        # has rejected unknown fields in the past.
        url = f"{self._base()}{path}?locale={locale}"
        return self._request("PATCH", url, json=body, headers=self._post_headers())

    def _get(self, path: str, params: dict | None = None) -> dict:
        url = f"{self._base()}{path}"
        return self._request("GET", url, params=params or {})

    def _post_headers(self) -> dict:
        return {
            "Origin": self._catalog_origin,
            "Referer": f"{self._catalog_origin}/",
            "Accept": "application/json",
        }

    @staticmethod
    def _unwrap(r: httpx.Response) -> dict:
        try:
            data = r.json()
        except Exception:
            data = {}
        if r.status_code >= 400:
            err = data.get("error", {}) if isinstance(data, dict) else {}
            raise BCError(
                status=r.status_code,
                message=err.get("message") or r.text[:200] or "unknown error",
                classification=err.get("classification"),
            )
        return data

    # --- public API ---

    def search(
        self,
        query: str,
        *,
        format: str | None = None,
        page: int = 1,
        sort_by: str | None = None,
        available_only: bool = False,
    ) -> dict:
        params: dict[str, Any] = {
            "query": query,
            "searchType": "keyword",
            "page": page,
        }
        if format:
            params["f_FORMAT"] = format
        if sort_by:
            params["sortBy"] = sort_by
        if available_only:
            # facet for available-now items
            params["f_NEWLY_ACQUIRED"] = (
                "AVAILABLE"  # best-guess; harmless if unsupported
            )
        return self._get("/bibs/search", params)

    def availability(self, bib_id: str) -> dict:
        return self._get(f"/bibs/{bib_id}/availability")

    def list_holds(self) -> dict:
        return self._get("/holds", {"accountId": self.account_id, "size": 100})

    def list_loans(self) -> dict:
        return self._get("/checkouts", {"accountId": self.account_id, "size": 100})

    def hold_quotas(self) -> HoldQuotas:
        data = self.list_holds()
        quotas = (
            data.get("borrowing", {})
            .get("summaries", {})
            .get("holds", {})
            .get("quotas", [])
        )
        ils_used = ils_total = od_used = od_total = 0
        for q in quotas:
            if q.get("type") == "ILS":
                ils_used = q.get("total") or 0
                ils_total = (q.get("total") or 0) + (q.get("remaining") or 0)
            elif q.get("type") == "OverDriveAPI":
                od_total = q.get("total") or 0
                od_used = od_total - (q.get("remaining") or 0)
        return HoldQuotas(
            ils_used=ils_used,
            ils_total=ils_total,
            overdrive_used=od_used,
            overdrive_total=od_total,
        )

    def place_physical_hold(self, bib_id: str, branch_code: str) -> dict:
        body = {
            "metadataId": bib_id,
            "materialType": "PHYSICAL",
            "accountId": self.account_id,
            "enableSingleClickHolds": False,
            "materialParams": {
                "branchId": branch_code,
                "expiryDate": None,
                "errorMessageLocale": "en-US",
            },
        }
        return self._post("/holds", body)

    def borrow_digital(self, bib_id: str) -> dict:
        """Check out an available digital item (immediate borrow, not a hold)."""
        body = {
            "metadataId": bib_id,
            "materialType": "DIGITAL",
            "accountId": self.account_id,
        }
        return self._post("/checkouts", body)

    def place_digital_hold(self, bib_id: str, email: str) -> dict:
        """Place a hold on an unavailable digital item (Libby waitlist).

        Body shape captured 2026-05-27 from the seattle.bibliocommons.com
        web UI. Same `/holds` endpoint as `place_physical_hold`, just
        with `materialType: DIGITAL` and `materialParams` carrying the
        digital notification email instead of a branch id. The gateway
        emails the user at that address when the hold becomes ready.

        Observed: NO `format` enum field is required for bibs where
        `policy.materialPolicy.requiresFormatDuringHold` is false (the
        common case). Bibs with multiple consumption modes may require
        it; not handled here yet.

        Same `errorMessageLocale` requirement as physical holds — the
        `/holds` family enforces it, the `/checkouts` family doesn't.
        `_post` adds it automatically via the materialParams pathway.
        """
        body = {
            "metadataId": bib_id,
            "materialType": "DIGITAL",
            "accountId": self.account_id,
            "enableSingleClickHolds": False,
            "materialParams": {
                "email": email,
                "errorMessageLocale": "en-US",
            },
        }
        return self._post("/holds", body)

    def cancel_holds(self, holds: list[tuple[str, str]]) -> dict:
        """Cancel one or more holds. Each `holds` entry is (hold_id, metadata_id)."""
        if not holds:
            raise ValueError("no holds to cancel")
        body = {
            "accountId": self.account_id,
            "metadataIds": [m for _, m in holds],
            "holdIds": [h for h, _ in holds],
            "errorMessageLocale": "en-US",
        }
        return self._delete("/holds", body)

    def check_in_loan(self, checkout_id: str, metadata_id: str) -> dict:
        """Return a digital checkout early (the "check in" / "return now" button).

        Endpoint shape captured 2026-05-27: a per-resource DELETE — not the
        bulk PATCH that renew uses. Body is required even though `checkout_id`
        is in the URL; BC's ILS adapter wants the bib reference for
        auditing (same pattern as cancel_holds requiring both holdIds and
        metadataIds).

        Unlike `/holds` endpoints, this one does NOT need `errorMessageLocale`
        in the body — `_post`/`_delete` enforce that invariant for holds,
        but check-in's body shape is just `{metadataId, accountId}`. Match
        the wire exactly.

        Response is minimal: `{"id": <metadataId>}`. No new state in the
        response — caller refetches list_loans if it needs the current
        view.

        Only digital items have a `checkIn` action; physical items return
        through the ILS at the branch.
        """
        path = f"/checkouts/{checkout_id}"
        body = {
            "metadataId": metadata_id,
            "accountId": self.account_id,
        }
        # Reuse the existing `_delete` — its URL builder appends
        # ?locale=en-US, which is what we want. The body invariant
        # (errorMessageLocale being required) is enforced at the
        # _post/_delete layer for holds; for /checkouts here we
        # deliberately omit it because the captured wire didn't carry it.
        url = f"{self._base()}{path}?locale=en-US"
        return self._request("DELETE", url, json=body, headers=self._post_headers())

    def renew_checkouts(self, checkout_ids: list[str]) -> dict:
        """Renew one or more checkouts in a single PATCH.

        Body shape lifted verbatim from the web UI's renew call (captured
        2026-05-27). The `renew: true` discriminator is what tells the
        gateway this PATCH is a renewal rather than e.g. a digital check-in
        (which uses `checkIn: true` on the same endpoint family).

        The response envelope mirrors `list_loans`: a `failures` array
        plus `entities.checkouts[id]` for every successfully renewed item
        with the new `dueDate` and incremented `timesRenewed`.
        """
        if not checkout_ids:
            raise ValueError("no checkouts to renew")
        body = {
            "accountId": self.account_id,
            "checkoutIds": list(checkout_ids),
            "renew": True,
        }
        return self._patch("/checkouts", body)

    def find_user_account_id(self) -> int | None:
        """Backup: scrape currentUserId from /v2/holds catalog page (user_id, not
        accountId). Kept for diagnostic purposes — python-bibliocommons's
        account_id (+1 offset) is the borrowing-side accountId we use for POSTs.
        """
        with self._lock:
            r = self.http.get(f"{self._catalog_origin}/v2/holds")
            m = re.search(r'"currentUserId":\s*(\d+)', r.text)
            return int(m.group(1)) if m else None
