"""A hold-off shared by every reader of one data source.

When the source refuses a request outright (HTTP 403 or 429), asking again a
minute later only keeps the refusal alive. The gate remembers the refusal and
turns every reader away, without touching the network, for a pause that doubles
with each refusal in a row (five minutes up to an hour). The first request after
the pause is the probe: an answer opens the gate, another refusal closes it for
longer. The scanner's three ESPN readers (live scores, the pre-game lines, the
game log) share one gate, so a block found by one stops all of them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import httpx

REFUSALS = (403, 429)  # the source saying no to us, as opposed to being unwell
FIRST_HOLD_SECONDS = 300.0
MAX_HOLD_SECONDS = 3600.0


class FeedRefused(httpx.HTTPError):
    """The gate is closed: the request was not sent.

    An ``httpx.HTTPError``, so every reader's own handling of a failed request
    already covers it.
    """


class FeedGate:
    def __init__(
        self,
        name: str,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        first_hold: float = FIRST_HOLD_SECONDS,
        max_hold: float = MAX_HOLD_SECONDS,
    ) -> None:
        self.name = name
        self._now = now
        self._first_hold = first_hold
        self._max_hold = max_hold
        self._lock = threading.Lock()
        self._relay: tuple[str, str] | None = None
        self.reset()

    def use_relay(self, url: str | None, key: str | None) -> None:
        """Send this source's requests through a relay (``relay/main.py``) on another
        host, for when the source refuses this one. None switches it off."""
        self._relay = (url.rstrip("/"), key or "") if url else None

    def reset(self) -> None:
        with self._lock:
            self._since: datetime | None = None  # the first refusal of this run of them
            self._retry_at: datetime | None = None
            self._refusals = 0
            self._status: int | None = None
            self._recovered_at: datetime | None = None
            self._last_block: tuple[datetime, datetime] | None = None  # (since, until)

    # -- for the readers ------------------------------------------------------------

    def before(self) -> None:
        """Raise ``FeedRefused`` while the gate is closed; otherwise let the request go."""
        with self._lock:
            if self._retry_at is None or self._now() >= self._retry_at:
                return
            raise FeedRefused(
                f"{self.name} is refusing requests (HTTP {self._status} since "
                f"{self._since:%Y-%m-%d %H:%M} UTC); not asking again before "
                f"{self._retry_at:%H:%M} UTC"
            )

    def record(self, status_code: int) -> None:
        """Note a response's status: a refusal closes the gate, an answer opens it."""
        with self._lock:
            now = self._now()
            if status_code in REFUSALS:
                if self._since is None:
                    self._since = now
                hold = min(self._max_hold, self._first_hold * (2**self._refusals))
                self._refusals += 1
                self._status = status_code
                self._retry_at = now + timedelta(seconds=hold)
            elif status_code < 400 and self._since is not None:
                self._last_block = (self._since, now)
                self._recovered_at = now
                self._since = self._retry_at = self._status = None
                self._refusals = 0

    def get(self, client: httpx.Client, url: str, **kwargs) -> httpx.Response:
        """``client.get`` behind the gate. Raises ``httpx.HTTPError`` like the client."""
        self.before()
        if self._relay is not None:
            parts = urlsplit(url)
            url = self._relay[0] + parts.path + (f"?{parts.query}" if parts.query else "")
            kwargs["headers"] = {**(kwargs.get("headers") or {}), "X-Relay-Key": self._relay[1]}
        response = client.get(url, **kwargs)
        self.record(response.status_code)
        return response

    # -- for the pages and the warning ----------------------------------------------

    @property
    def blocked_since(self) -> datetime | None:
        with self._lock:
            return self._since

    @property
    def last_block(self) -> tuple[datetime, datetime] | None:
        """(since, until) of the last block that ended, if any."""
        with self._lock:
            return self._last_block

    def snapshot(self) -> dict | None:
        """The block as the status page shows it, or None when the source is answering."""
        with self._lock:
            if self._since is None:
                return None
            return {
                "source": self.name,
                "status": self._status,
                "since": self._since.isoformat(),
                "refusals": self._refusals,
                "retry_at": self._retry_at.isoformat() if self._retry_at else None,
            }


ESPN = FeedGate("ESPN")


def is_espn(url: str) -> bool:
    return "://site.api.espn.com/" in url
