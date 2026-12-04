"""The owner's real results, worked out from the activity the API key reads.

``positions`` folds the raw activity (trades and position resolutions, as stored by
``scanner/account.py``) into one row per market the owner ever held: what went in,
what the fees were, what came back. ``summarise`` and the ``by_*`` helpers cut those
rows the ways the ledger page shows them, and ``leg_rows`` sets each combo leg's
result beside the price it showed when the combo was bought, which is the test of
whether the legs chosen were worth more than they cost.

Pure functions over plain dicts: nothing here reads the network or the diary.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

COMBO_PREFIXES = ("crossd", "caoc")
LEG_TYPES = {
    "aec": "moneyline",
    "asc": "spread",
    "tsc": "total",
    "astatc": "player prop",
    "atc": "soccer result",
}
SIZE_BANDS = (("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-9", 6, 9), ("10+", 10, 10_000))
PRICE_BANDS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01))


def _money(value) -> float:
    if isinstance(value, dict):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def parse_time(text: str | None) -> datetime | None:
    """An API timestamp (nanoseconds and all) as an aware UTC datetime."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(text[:19]).replace(tzinfo=UTC)
    except ValueError:
        return None


def is_combo(slug: str) -> bool:
    return slug.split("-", 1)[0] in COMBO_PREFIXES


def leg_type(slug: str) -> str:
    prefix = slug.split("-", 1)[0]
    return LEG_TYPES.get(prefix, prefix)


def _leg(detail: dict) -> dict:
    return {
        "slug": detail.get("slug") or "",
        "title": detail.get("title") or "",
        "outcome": detail.get("outcome") or "",
        "league": detail.get("eventGroupTitle") or "",
        "event": detail.get("eventSlug") or "",
        "type": leg_type(detail.get("slug") or ""),
        "yes": detail.get("outcomeSide") != "OUTCOME_SIDE_NO",
        "start": detail.get("eventStartTime"),
        "state": (detail.get("state") or "").replace("COMBO_LEG_STATE_", ""),
    }


def positions(activities: Iterable[dict]) -> list[dict]:
    """One row per market held, newest first.

    ``stake`` is everything paid in (price and fees), ``net`` what came back less the
    stake. A position counts as ``settled`` once it resolved or was sold out of.
    """
    held: dict[str, dict] = {}

    def row(slug: str) -> dict:
        return held.setdefault(
            slug,
            {
                "slug": slug,
                "combo": is_combo(slug),
                "title": "",
                "outcome": "",
                "first": None,
                "spent": 0.0,
                "received": 0.0,
                "fees": 0.0,
                "payout": 0.0,
                "price": None,
                "resolved": False,
                "legs": [],
            },
        )

    # Trades first, whatever order the rows come in: a resolution only stands in for
    # the purchase when no trade for its market is held.
    activities = list(activities)
    for activity in activities:
        trade = activity.get("trade")
        if activity.get("type") == "ACTIVITY_TYPE_TRADE" and isinstance(trade, dict):
            mine = trade.get(
                "aggressorExecution" if trade.get("isAggressor") else "passiveExecution"
            )
            if not isinstance(mine, dict):
                continue
            order = mine.get("order") or {}
            intent = order.get("intent") or ""
            shares, price = _money(mine.get("lastShares")), _money(mine.get("lastPx"))
            entry = row(trade.get("marketSlug") or order.get("marketSlug") or "")
            entry["fees"] += _money(mine.get("commissionNotionalCollected"))
            if intent == "ORDER_INTENT_BUY_LONG":
                entry["spent"] += price * shares
                entry["price"] = entry["price"] or price
            elif intent == "ORDER_INTENT_BUY_SHORT":
                entry["spent"] += (1 - price) * shares
                entry["price"] = entry["price"] or 1 - price
            elif intent == "ORDER_INTENT_SELL_LONG":
                entry["received"] += price * shares
            elif intent == "ORDER_INTENT_SELL_SHORT":
                entry["received"] += (1 - price) * shares
            when = trade.get("createTime")
            if when and (entry["first"] is None or when < entry["first"]):
                entry["first"] = when
            meta = order.get("marketMetadata") or {}
            entry["title"] = entry["title"] or meta.get("title") or ""
            entry["outcome"] = entry["outcome"] or meta.get("outcome") or ""
            if trade.get("comboLegDetails") and not entry["legs"]:
                entry["legs"] = [_leg(d) for d in trade["comboLegDetails"]]
    counted: set[tuple] = set()
    for activity in activities:
        resolution = activity.get("positionResolution")
        if activity.get("type") == "ACTIVITY_TYPE_POSITION_RESOLUTION" and isinstance(
            resolution, dict
        ):
            before = resolution.get("beforePosition") or {}
            after = resolution.get("afterPosition") or {}
            # The same settlement can be held twice (re-sent with changed market details).
            once = (resolution.get("marketSlug"), resolution.get("updateTime"))
            if once in counted:
                continue
            counted.add(once)
            entry = row(resolution.get("marketSlug") or "")
            entry["payout"] += (
                _money(after.get("realized"))
                - _money(before.get("realized"))
                + _money(before.get("baseCost"))
            )
            entry["resolved"] = True
            if entry["first"] is None:  # bought before the activity we hold begins
                entry["first"] = before.get("updateTime")
                entry["fees"] = _money(before.get("fees"))
                entry["spent"] = _money(before.get("cost")) - entry["fees"]
            meta = before.get("marketMetadata") or {}
            entry["title"] = entry["title"] or meta.get("title") or ""
            entry["outcome"] = entry["outcome"] or meta.get("outcome") or ""
            if resolution.get("comboLegDetails"):  # the settled states of the legs
                entry["legs"] = [_leg(d) for d in resolution["comboLegDetails"]]

    rows = []
    for entry in held.values():
        if not entry["slug"] or entry["first"] is None:
            continue
        entry["stake"] = entry["spent"] + entry["fees"]
        entry["net"] = entry["received"] + entry["payout"] - entry["stake"]
        entry["settled"] = entry["resolved"] or entry["received"] > 0
        entry["won"] = entry["settled"] and entry["net"] > 0
        rows.append(entry)
    rows.sort(key=lambda e: e["first"], reverse=True)
    return rows


def summarise(rows: Iterable[dict]) -> dict:
    """Count, wins, stake, fees and net of the settled rows."""
    rows = [r for r in rows if r["settled"]]
    stake = sum(r["stake"] for r in rows)
    net = sum(r["net"] for r in rows)
    return {
        "n": len(rows),
        "won": sum(1 for r in rows if r["won"]),
        "stake": stake,
        "fees": sum(r["fees"] for r in rows),
        "net": net,
        "roi": net / stake if stake else None,
    }


def local_day(row: dict, tz: str) -> date:
    moment = parse_time(row["first"]) or datetime.now(UTC)
    return moment.astimezone(ZoneInfo(tz)).date()


def by_week(rows: list[dict], tz: str) -> list[tuple[date, dict]]:
    """(Monday, summary) for every week with a settled position, newest first."""
    weeks: dict[date, list[dict]] = {}
    for r in rows:
        day = local_day(r, tz)
        weeks.setdefault(day - timedelta(days=day.weekday()), []).append(r)
    return [(monday, summarise(weeks[monday])) for monday in sorted(weeks, reverse=True)]


def by_day(rows: list[dict], tz: str, days: int = 14) -> list[tuple[date, dict]]:
    grouped: dict[date, list[dict]] = {}
    for r in rows:
        grouped.setdefault(local_day(r, tz), []).append(r)
    return [(d, summarise(grouped[d])) for d in sorted(grouped, reverse=True)[:days]]


def size_band(legs: int) -> str:
    for name, low, high in SIZE_BANDS:
        if low <= legs <= high:
            return name
    return "1"


def by_size(rows: list[dict]) -> list[tuple[str, dict]]:
    combos = [r for r in rows if r["combo"] and r["legs"]]
    out = []
    for name, _, _ in SIZE_BANDS:
        part = [r for r in combos if size_band(len(r["legs"])) == name]
        if part:
            out.append((name, summarise(part)))
    return out


def by_tag(rows: list[dict], tags: dict[str, str]) -> list[tuple[str, dict]]:
    out = []
    for tag in ("system", "gut", ""):
        part = [r for r in rows if tags.get(r["slug"], "") == tag]
        if part:
            out.append((tag or "untagged", summarise(part)))
    return out


def one_leg_short(rows: list[dict]) -> int:
    """Losing combos that lost exactly one leg."""
    return sum(
        1
        for r in rows
        if r["combo"]
        and r["settled"]
        and not r["won"]
        and sum(1 for leg in r["legs"] if leg["state"] == "LOST") == 1
    )


# -- each leg's result against the price it showed when the combo was bought ------


def bought_at(row: dict) -> int | None:
    """The purchase time as Unix seconds: the key of the leg-price lookups."""
    moment = parse_time(row["first"])
    return int(moment.timestamp()) if moment else None


def legs_wanted(rows: list[dict]) -> list[tuple[str, int]]:
    """Every (leg slug, purchase time) whose price is worth looking up, newest first."""
    wanted = []
    for r in rows:
        at = bought_at(r)
        if r["combo"] and at is not None:
            wanted.extend((leg["slug"], at) for leg in r["legs"] if leg["slug"])
    return wanted


def leg_rows(
    rows: list[dict], price: Callable[[str, int], tuple[float, float] | None]
) -> list[dict]:
    """One row per settled combo leg whose price at purchase is known.

    ``price(slug, at)`` answers (yes price, no price) as shown then, or None. ``paid``
    is the side the leg took; ``mid`` the middle of that side's bid and ask.
    """
    out = []
    for r in rows:
        at = bought_at(r)
        if not r["combo"] or at is None:
            continue
        events = [leg["event"] for leg in r["legs"]]
        for leg in r["legs"]:
            if leg["state"] not in ("WON", "LOST"):
                continue
            shown = price(leg["slug"], at)
            if shown is None:
                continue
            paid, other = (shown[0], shown[1]) if leg["yes"] else (shown[1], shown[0])
            if not 0 < paid <= 1:
                continue
            out.append(
                {
                    **leg,
                    "paid": paid,
                    "mid": (paid + 1 - other) / 2,
                    "won": leg["state"] == "WON",
                    "bought": r["first"],
                    "combo_legs": len(r["legs"]),
                    "same_game": bool(leg["event"]) and events.count(leg["event"]) > 1,
                    "combo": r["slug"],
                }
            )
    return out


def leg_summary(legs: list[dict]) -> dict | None:
    """Average price paid against how often the legs won."""
    if not legs:
        return None
    n = len(legs)
    paid = sum(leg["paid"] for leg in legs) / n
    hit = sum(1 for leg in legs if leg["won"]) / n
    spread = math.sqrt(sum(leg["paid"] * (1 - leg["paid"]) for leg in legs)) / n
    return {"n": n, "paid": paid, "hit": hit, "edge": hit - paid, "noise": spread}


def leg_groups(
    legs: list[dict], key: Callable[[dict], str], least: int = 20
) -> list[tuple[str, dict]]:
    """Summaries of the legs grouped by ``key``, biggest group first."""
    groups: dict[str, list[dict]] = {}
    for leg in legs:
        groups.setdefault(key(leg), []).append(leg)
    out = [(name, leg_summary(part)) for name, part in groups.items() if len(part) >= least]
    return sorted(out, key=lambda item: -item[1]["n"])


def price_band(leg: dict) -> str:
    for low, high in PRICE_BANDS:
        if low <= leg["paid"] < high:
            return f"{low:.0%} to {min(high, 1.0):.0%}"
    return "other"
