"""Paper trading: one written rule, followed by the scanner with no money behind it.

The rule under trial (from the ledger's leg-price test, December 2026):

- legs: NBA player props (points, rebounds, assists, threes) and college basketball
  full-game totals, on either side;
- a leg qualifies when Polymarket sells it between 70c and 80c and the model gives it
  at least ``MIN_GAP`` more than that price;
- a ticket is three to six such legs, each from a different game, priced as the
  product of its legs' prices (which is what the exchange charged for combos of
  different games when this was measured).

Every pass reads each upcoming game's markets from the public gateway (one keyless
request a game), notes the first time each player-and-stat or game total qualifies
(the strongest line on it), forms a ticket when enough games have a leg, and grades
what has settled. Nothing is bought: this only ever reads. ``/paper`` shows the score.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from scanner.card import side_chance
from scanner.config import Settings
from scanner.diary import Diary
from scanner.players import chance_over
from scanner.polymarket import short_error
from scanner.projection import tuning_for
from scanner.scratches import normalise_name

log = logging.getLogger(__name__)

GATEWAY = "https://gateway.polymarket.us"
PRICE_LOW, PRICE_HIGH = 0.70, 0.80
MIN_GAP = 0.04  # the model's chance less the price, at least
MIN_LEGS, MAX_LEGS = 3, 6
LOOK_AHEAD_HOURS = 8.0  # legs are noted for games starting this soon
TICKET_HOURS = 3.0  # a ticket takes games starting this soon
TICKETS_PER_DAY = 3
GRADE_AFTER_HOURS = 2.0  # a game is asked for its result this long after its start
GIVE_UP_DAYS = 5
PASS_MINUTES = 20.0
STAKE = 10.0  # dollars a paper ticket is scored at
APP_THETA = 0.11  # the app's fee coefficient on these markets
API_THETA = 0.0695 * 0.30  # the API rate after its 70% taker rebate (unconfirmed on a fill)
COMBO_EXTRA = 0.06

PROP_STATS = {
    "basketball_player_points": "points",
    "basketball_player_rebounds": "rebounds",
    "basketball_player_assists": "assists",
    "basketball_player_threes": "three_made",
}
TOTAL_TYPE = "basketball_team_full_game_total"
SPORTS = ("nba", "cbb")


def combo_fee(price: float, theta: float) -> float:
    """The combo taker fee on one contract bought at ``price``."""
    return price * (theta * (1 - price) + COMBO_EXTRA * (1 - price) ** 4)


def ticket_net(price: float, won: bool, theta: float, stake: float = STAKE) -> float:
    """What a ticket bought for ``stake`` dollars (fee included) made or lost."""
    if not won:
        return -stake
    return stake / (price + combo_fee(price, theta)) - stake


class MarketReader:
    """The two keyless gateway reads the paper trader makes."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(timeout=40.0)

    def _get(self, path: str) -> dict:
        response = self._client.get(GATEWAY + path)
        response.raise_for_status()
        answer = response.json()
        return answer if isinstance(answer, dict) else {}

    def event(self, slug: str) -> dict:
        """A game with every one of its markets (hundreds for an NBA game)."""
        raw = self._get(f"/v1/events/slug/{slug}")
        return raw.get("event") or raw

    def market(self, slug: str) -> dict:
        raw = self._get(f"/v1/market/slug/{slug}")
        return raw.get("market") or raw


def _number(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sides(market: dict, yes_chance: float, yes_label: str, no_label: str) -> list[dict]:
    """Both sides of a market as (side, label, price to buy, model's chance)."""
    bid, ask = _number(market.get("bestBidQuote")), _number(market.get("bestAskQuote"))
    out = []
    if ask is not None and 0 < ask < 1:
        out.append({"side": "yes", "label": yes_label, "ask": ask, "model": yes_chance})
    if bid is not None and 0 < bid < 1:
        out.append({"side": "no", "label": no_label, "ask": 1 - bid, "model": 1 - yes_chance})
    return out


def qualifying(
    sport: str, event: dict, projection: dict | None, player_rows: list[dict]
) -> list[dict]:
    """The legs of one game that meet the rule now: the best one per subject.

    A subject is a player's stat or the game's total, so a ladder of lines on the same
    thing yields one leg, the one where the model's gap over the price is widest.
    """
    best: dict[str, dict] = {}
    pmfs = {
        (normalise_name(row["name"]), row["stat"]): {int(x): p for x, p in row["pmf"].items()}
        for row in player_rows
        if row.get("pmf")
    }
    blend = ((projection or {}).get("projection") or {}).get("blend") or {}
    league = ((projection or {}).get("projection") or {}).get("league") or {}
    for market in event.get("markets") or []:
        if market.get("status") != "MARKET_STATUS_OPEN" or market.get("comboEnabled") is False:
            continue
        kind, line = market.get("sportsMarketType"), _number(market.get("line"))
        if line is None:
            continue
        if sport == "nba" and kind in PROP_STATS:
            meta = market.get("metadata") or {}
            pmf = pmfs.get((normalise_name(meta.get("playerName")), PROP_STATS[kind]))
            if pmf is None:
                continue
            title = market.get("titleShort") or market.get("title") or market.get("slug")
            subject = f"{meta.get('playerName')} {PROP_STATS[kind]}"
            sides = _sides(market, chance_over(pmf, line - 0.5)["above"], title, f"No: {title}")
        elif sport == "cbb" and kind == TOTAL_TYPE and blend.get("total") is not None:
            tuning = tuning_for(sport)
            sigma = float(blend.get("sigma") or league.get("sigma") or tuning.sigma)
            sigma_total = float(
                blend.get("sigma_total") or league.get("sigma_total") or tuning.sigma_total
            )
            over = side_chance(sport, blend, sigma, sigma_total, "total", "over", line)
            long_side = next((s for s in market.get("marketSides") or [] if s.get("long")), {})
            subject = "game total"
            if str(long_side.get("description") or "Over").lower() == "over":
                sides = _sides(market, over, f"Over {line:g}", f"Under {line:g}")
            else:  # the long side is the under on this market
                sides = _sides(market, 1 - over, f"Under {line:g}", f"Over {line:g}")
        else:
            continue
        for side in sides:
            gap = side["model"] - side["ask"]
            if not PRICE_LOW <= side["ask"] <= PRICE_HIGH or gap < MIN_GAP:
                continue
            if subject not in best or gap > best[subject]["gap"]:
                best[subject] = {**side, "gap": gap, "subject": subject, "slug": market["slug"]}
    return list(best.values())


def pick_ticket(legs: list[dict]) -> list[dict]:
    """The ticket the rule makes of these open legs: the widest gap from each game, the
    best ``MAX_LEGS`` of those; nothing when fewer than ``MIN_LEGS`` games have one."""
    by_game: dict[str, dict] = {}
    for leg in legs:
        held = by_game.get(leg["event_slug"])
        if held is None or leg["gap"] > held["gap"]:
            by_game[leg["event_slug"]] = leg
    chosen = sorted(by_game.values(), key=lambda leg: -leg["gap"])[:MAX_LEGS]
    return chosen if len(chosen) >= MIN_LEGS else []


def result_of(market: dict, side: str) -> str | None:
    """'won', 'lost' or 'void' for a side of a settled market; None while it is open."""
    if market.get("status") != "MARKET_STATUS_RESOLVED":
        return None
    long_side = next((s for s in market.get("marketSides") or [] if s.get("long")), None)
    price = _number((long_side or {}).get("price"))
    if price is None or 0 < price < 1:
        return "void"
    return "won" if (price == 1) == (side == "yes") else "lost"


class PaperTrader:
    def __init__(
        self,
        settings: Settings,
        diary: Diary,
        reader: MarketReader | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.settings = settings
        self.diary = diary
        self.reader = reader or MarketReader()
        self._now = now
        self.stop_event = threading.Event()

    def _note_legs(self, now: datetime, summary: dict) -> None:
        horizon = now + timedelta(hours=LOOK_AHEAD_HOURS)
        for sport in SPORTS:
            for game in self.diary.football_upcoming(sport):
                start = datetime.fromisoformat(game["date"])
                if not now < start <= horizon:
                    continue
                summary["games"] += 1
                game_id = str(game["game_id"])
                line = self.diary.last_pregame_line(sport, game_id)
                projection = self.diary.projection(sport, game_id)
                players = self.diary.player_projections(sport, game_id) if sport == "nba" else []
                if not line or not (players if sport == "nba" else projection):
                    summary["games_without_model"] += 1
                    continue
                try:
                    event = self.reader.event(line["event_slug"])
                except (httpx.HTTPError, ValueError) as exc:
                    summary["errors"].append(short_error(f"{line['event_slug']}: {exc}"))
                    continue
                for leg in qualifying(sport, event, projection, players):
                    summary["legs_new"] += self.diary.record_paper_leg(
                        sport, game_id, line["event_slug"], start, leg, now
                    )

    def _make_ticket(self, now: datetime, summary: dict) -> None:
        zone = ZoneInfo(self.settings.TZ)
        today = now.astimezone(zone).date()
        made_today = sum(
            1
            for t in self.diary.paper_tickets()
            if datetime.fromisoformat(t["created_at"]).astimezone(zone).date() == today
        )
        if made_today >= TICKETS_PER_DAY:
            return
        soon = (now + timedelta(hours=TICKET_HOURS)).isoformat()
        free = [
            leg
            for leg in self.diary.paper_legs(state="open")
            if leg["ticket_id"] is None and now.isoformat() < leg["start"] <= soon
        ]
        chosen = pick_ticket(free)
        if chosen:
            price = 1.0
            for leg in chosen:
                price *= leg["ask"]
            self.diary.record_paper_ticket([leg["id"] for leg in chosen], price, now)
            summary["tickets_new"] += 1

    def _grade(self, now: datetime, summary: dict) -> None:
        due = (now - timedelta(hours=GRADE_AFTER_HOURS)).isoformat()
        stale = (now - timedelta(days=GIVE_UP_DAYS)).isoformat()
        for leg in self.diary.paper_legs(state="open"):
            if leg["start"] > due:
                continue
            try:
                result = result_of(self.reader.market(leg["market_slug"]), leg["side"])
            except (httpx.HTTPError, ValueError) as exc:
                summary["errors"].append(short_error(f"{leg['market_slug']}: {exc}"))
                continue
            if result is None and leg["start"] < stale:
                result = "void"  # never settled: stop asking
            if result is not None:
                self.diary.settle_paper_leg(leg["id"], result, now)
                summary["legs_graded"] += 1
        legs = {leg["id"]: leg for leg in self.diary.paper_legs()}
        for ticket in self.diary.paper_tickets():
            if ticket["state"] != "open":
                continue
            states = [legs[i]["state"] for i in ticket["legs"] if i in legs]
            if "lost" in states:
                self.diary.settle_paper_ticket(ticket["id"], "lost", now)
            elif states and all(s != "open" for s in states):
                state = "void" if "void" in states else "won"
                self.diary.settle_paper_ticket(ticket["id"], state, now)

    def pass_once(self) -> dict:
        now = self._now()
        summary: dict = {
            "last_pass": now.isoformat(),
            "games": 0,
            "games_without_model": 0,
            "legs_new": 0,
            "tickets_new": 0,
            "legs_graded": 0,
            "errors": [],
        }
        self._note_legs(now, summary)
        self._make_ticket(now, summary)
        self._grade(now, summary)
        summary["errors"] = summary["errors"][:3]
        log.info(
            "paper: %d games in view (%d without a model line), %d legs noted, %d tickets, "
            "%d legs graded%s",
            summary["games"],
            summary["games_without_model"],
            summary["legs_new"],
            summary["tickets_new"],
            summary["legs_graded"],
            f"; errors: {summary['errors']}" if summary["errors"] else "",
        )
        return summary

    def run_forever(self, status=None) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                summary = self.pass_once()
            except Exception as exc:  # the thread must survive anything
                log.exception("paper pass failed")
                summary = {
                    "last_pass": self._now().isoformat(),
                    "errors": [short_error(f"{type(exc).__name__}: {exc}")],
                }
            if status is not None:
                status.paper = summary
            self.stop_event.wait(max(60.0, PASS_MINUTES * 60 - (time.monotonic() - started)))

    def start_thread(self, status=None) -> threading.Thread:
        thread = threading.Thread(
            target=self.run_forever, args=(status,), name="paper", daemon=True
        )
        thread.start()
        return thread
