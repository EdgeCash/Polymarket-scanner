"""Read-only use of the owner's Polymarket US API key.

Two things are read, and nothing is ever written to the exchange from here:

- the owner's own activity (``GET /v1/portfolio/activities``): trades, position
  resolutions and fee rebates, so the diary holds what was actually bought;
- the exchange-wide combo prints (``GET /v1/rfqs/trades``, anonymous, the same for
  every participant) and each combo's legs (``GET /v1/combos``), so a combo's price
  can be set against its legs' prices.

The key the developer portal issues can also place orders. This module calls
``client.get`` on the three paths above and nothing else; ``READ_PATHS`` is checked
before every request so a later edit cannot quietly add a write.

Everything is stored as it arrived (raw JSON beside a few indexed columns): the
shapes are young and the analysis is still being worked out.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from scanner import ledger
from scanner.config import Settings
from scanner.diary import Diary
from scanner.polymarket import short_error

log = logging.getLogger(__name__)

READ_PATHS = ("/v1/portfolio/activities", "/v1/rfqs/trades", "/v1/combos")
REQUEST_GAP_SECONDS = 1.0  # 0.3 drew a Cloudflare rate-limit ban after ten pages
ACTIVITY_PAGES_PER_PASS = 20
TRADE_PAGES_PER_PASS = 5
COMBOS_PER_PASS = 60
LEG_PRICES_PER_PASS = 400
PRICE_HISTORY_URL = "https://gateway.polymarket.us/v1/price-history"
PRICE_LOOKBACK_SECONDS = 3600  # how far before the purchase a shown price still counts


class AccountError(Exception):
    """A read from the authenticated API failed."""


class AccountRateLimited(AccountError):
    """The exchange said to slow down: the rest of this pass is left for the next."""


class AccountReader:
    """The three reads, one request per call, spaced by a short pause."""

    def __init__(
        self,
        key_id: str,
        secret_key: str,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        gap_seconds: float = REQUEST_GAP_SECONDS,
    ) -> None:
        if client is None:
            from polymarket_us import PolymarketUS

            client = PolymarketUS(key_id=key_id, secret_key=secret_key)
        self._client = client
        self._sleep = sleep
        self._gap = gap_seconds
        self.request_count = 0

    def _get(self, path: str, query: dict[str, Any]) -> dict:
        if path not in READ_PATHS:
            raise AccountError(f"{path} is not one of the read-only paths")
        if self.request_count and self._gap > 0:
            self._sleep(self._gap)
        self.request_count += 1
        try:
            answer = self._client.get(path, query=query or None, authenticated=True)
        except Exception as exc:  # the SDK's errors, httpx's, a bad key: all one failed read
            limited = "RateLimit" in type(exc).__name__ or "rate-limit" in str(exc).lower()
            kind = AccountRateLimited if limited else AccountError
            raise kind(f"{path}: {type(exc).__name__}: {short_error(str(exc))}") from exc
        return answer if isinstance(answer, dict) else {}

    def activities(self, cursor: str | None = None) -> tuple[list[dict], str | None]:
        """One page of the owner's activity; the cursor for the next, None at the end."""
        query: dict[str, Any] = {"limit": 100}
        if cursor:
            query["cursor"] = cursor
        raw = self._get("/v1/portfolio/activities", query)
        rows = [a for a in raw.get("activities") or [] if isinstance(a, dict)]
        following = raw.get("nextCursor") or None
        return rows, (None if raw.get("eof") or not rows else following)

    def rfq_trades(
        self, cursor: str | None = None, start_time: str | None = None
    ) -> tuple[list[dict], str | None]:
        """One page of anonymous RFQ prints, newest first; the cursor for the next."""
        query: dict[str, Any] = {"limit": 100}
        if start_time:
            query["startTime"] = start_time
        if cursor:
            query["cursor"] = cursor
        raw = self._get("/v1/rfqs/trades", query)
        rows = [t for t in raw.get("trades") or [] if isinstance(t, dict)]
        return rows, (raw.get("cursor") or None)

    def combo(self, symbol: str) -> dict | None:
        """The combo instrument with this exact symbol (its legs), or None if it is not one."""
        raw = self._get("/v1/combos", {"symbol": symbol})
        combos = raw.get("combos") or []
        return combos[0] if combos and isinstance(combos[0], dict) else None


class LegPriceReader:
    """What a market showed at a past moment, from the public (keyless) price history."""

    def __init__(self, client: httpx.Client | None = None, gap_seconds: float = 0.25) -> None:
        self._client = client or httpx.Client(timeout=20.0)
        self._gap = gap_seconds

    def price_at(self, slug: str, at: int) -> tuple[float, float] | None:
        """(yes, no) display prices last shown at or before ``at`` (Unix seconds).

        None when the market showed nothing in the hour before. Raises ``AccountError``
        when the history could not be read, so the leg is asked for again later.
        """
        if self._gap > 0:
            time.sleep(self._gap)
        try:
            response = self._client.get(
                PRICE_HISTORY_URL,
                params={
                    "symbol": slug,
                    "timestamp.startTimestamp": at - PRICE_LOOKBACK_SECONDS,
                    "timestamp.endTimestamp": at + 300,
                    "fidelity": 1,
                },
            )
            response.raise_for_status()
            history = response.json().get("history") or []
        except (httpx.HTTPError, ValueError) as exc:
            kind = AccountRateLimited if "429" in str(exc) else AccountError
            raise kind(f"price history: {type(exc).__name__}: {short_error(str(exc))}") from exc
        shown = [p for p in history if isinstance(p, dict) and p.get("timestamp", 0) <= at + 60]
        if not shown:
            return None
        last = max(shown, key=lambda p: p["timestamp"])
        try:
            return float(last["longPrice"]), float(last["shortPrice"])
        except (KeyError, TypeError, ValueError):
            return None


def activity_key(activity: dict) -> str:
    """A stable id for an activity: its own where it has one, else a hash of the row."""
    for part in ("trade", "positionResolution", "accountBalanceChange"):
        inner = activity.get(part)
        if isinstance(inner, dict) and inner.get("id"):
            return f"{part}:{inner['id']}"
    resolution = activity.get("positionResolution")
    if isinstance(resolution, dict) and resolution.get("marketSlug"):
        # No id of its own, and the market details inside it change between reads (a
        # team's record, say), so a hash of the row would store the same settlement twice.
        return f"resolution:{resolution['marketSlug']}:{resolution.get('updateTime')}"
    canonical = json.dumps(activity, sort_keys=True, separators=(",", ":"))
    return "hash:" + hashlib.sha256(canonical.encode()).hexdigest()[:32]


def activity_time(activity: dict) -> str | None:
    for part in ("trade", "positionResolution", "accountBalanceChange"):
        inner = activity.get(part)
        if isinstance(inner, dict):
            for name in ("createTime", "updateTime", "transactionTime", "time"):
                if inner.get(name):
                    return str(inner[name])
    return None


class AccountSync:
    """Brings the diary's copy of the activity and the combo prints up to date."""

    def __init__(
        self,
        settings: Settings,
        diary: Diary,
        reader: AccountReader,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        prices: LegPriceReader | None = None,
    ) -> None:
        self.prices = prices
        self.settings = settings
        self.diary = diary
        self.reader = reader
        self._now = now
        self.stop_event = threading.Event()
        self.last: dict = {}

    # -- the owner's activity -------------------------------------------------------

    def _sync_activities(self, summary: dict) -> None:
        """Newest pages until one holds nothing new; then the unread history, a few pages
        a pass, from where the last pass stopped."""
        cursor = None
        for _ in range(ACTIVITY_PAGES_PER_PASS):
            rows, cursor = self.reader.activities(cursor)
            fresh = self._store_activities(rows)
            summary["activities_new"] += fresh
            if not fresh or cursor is None:
                break
        state = self.diary.sync_state("activities_backfill") or {}
        if state.get("done"):
            return
        cursor = state.get("cursor")
        for _ in range(ACTIVITY_PAGES_PER_PASS):
            rows, cursor = self.reader.activities(cursor)
            summary["activities_new"] += self._store_activities(rows)
            if cursor is None:
                self.diary.set_sync_state("activities_backfill", {"done": True})
                return
            self.diary.set_sync_state("activities_backfill", {"cursor": cursor})

    def _store_activities(self, rows: list[dict]) -> int:
        fresh = 0
        for row in rows:
            fresh += self.diary.store_account_activity(
                activity_key(row), str(row.get("type") or ""), activity_time(row), row
            )
        return fresh

    # -- everyone's combo prints ----------------------------------------------------

    def _sync_trades(self, now: datetime, summary: dict) -> None:
        """A sample, not a mirror: the newest few pages each pass. The exchange prints
        some thousands of combo fills an hour, far more than one polite reader can copy,
        and a steady sample is all the pricing work needs."""
        cursor = None
        for _ in range(TRADE_PAGES_PER_PASS):
            rows, cursor = self.reader.rfq_trades(cursor)
            for row in rows:
                summary["trades_new"] += self.diary.store_rfq_trade(row)
            if cursor is None:
                return

    def _sync_combos(self, now: datetime, summary: dict) -> None:
        for symbol in self.diary.rfq_symbols_without_combo(COMBOS_PER_PASS):
            combo = self.reader.combo(symbol)
            self.diary.store_combo(symbol, combo, now)
            summary["combos_new"] += 1 if combo else 0

    def _sync_leg_prices(self, summary: dict) -> None:
        """Look up what each leg of the owner's combos showed when the combo was bought."""
        if self.prices is None:
            return
        held = self.diary.leg_prices()
        rows = ledger.positions(self.diary.all_account_activities())
        wanted = [key for key in dict.fromkeys(ledger.legs_wanted(rows)) if key not in held]
        for slug, at in wanted[:LEG_PRICES_PER_PASS]:
            shown = self.prices.price_at(slug, at)
            self.diary.store_leg_price(slug, at, *(shown or (None, None)))
            summary["leg_prices_new"] += 1

    # -- the pass and the thread ----------------------------------------------------

    def sync_once(self) -> dict:
        now = self._now()
        summary = {
            "last_sync": now.isoformat(),
            "activities_new": 0,
            "trades_new": 0,
            "combos_new": 0,
            "leg_prices_new": 0,
            "error": None,
        }
        errors = []
        for step in (
            lambda: self._sync_activities(summary),
            lambda: self._sync_trades(now, summary),
            lambda: self._sync_combos(now, summary),
            lambda: self._sync_leg_prices(summary),
        ):
            try:
                step()
            except AccountRateLimited as exc:
                errors.append(str(exc))
                break
            except AccountError as exc:
                errors.append(str(exc))
        summary["error"] = "; ".join(short_error(e) for e in errors) or None
        summary["held"] = self.diary.account_counts()
        self.last = summary
        log.log(
            logging.WARNING if errors else logging.INFO,
            "account sync: %d activities, %d combo prints, %d combos, %d leg prices new; "
            "holding %s%s",
            summary["activities_new"],
            summary["trades_new"],
            summary["combos_new"],
            summary["leg_prices_new"],
            summary["held"],
            f"; error: {summary['error']}" if errors else "",
        )
        return summary

    def run_forever(self, status=None) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                summary = self.sync_once()
            except Exception as exc:  # the thread must survive anything
                log.exception("account sync failed")
                summary = {**self.last, "error": short_error(f"{type(exc).__name__}: {exc}")}
            if status is not None:
                status.account = summary
            elapsed = time.monotonic() - started
            self.stop_event.wait(max(30.0, self.settings.ACCOUNT_SYNC_MINUTES * 60 - elapsed))

    def start_thread(self, status=None) -> threading.Thread:
        thread = threading.Thread(
            target=self.run_forever, args=(status,), name="account", daemon=True
        )
        thread.start()
        return thread


def build_sync(settings: Settings, diary: Diary) -> AccountSync | None:
    """The sync when both halves of the key are set; None (and nothing read) otherwise."""
    key_id = settings.POLYMARKET_KEY_ID.get_secret_value() if settings.POLYMARKET_KEY_ID else ""
    secret = (
        settings.POLYMARKET_SECRET_KEY.get_secret_value() if settings.POLYMARKET_SECRET_KEY else ""
    )
    if not key_id or not secret:
        return None
    return AccountSync(
        settings, diary, AccountReader(key_id.strip(), secret.strip()), prices=LegPriceReader()
    )
