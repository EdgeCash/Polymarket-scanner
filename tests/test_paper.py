from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from scanner import paper
from scanner.config import load_settings
from scanner.diary import Diary
from scanner.web import RuntimeStatus, create_app

NOW = datetime(2026, 12, 5, 22, 0, tzinfo=UTC)


def prop(slug, player, kind, line, bid, ask, status="MARKET_STATUS_OPEN"):
    return {
        "slug": slug,
        "status": status,
        "sportsMarketType": kind,
        "line": line,
        "titleShort": f"{player} {line}+",
        "bestBidQuote": {"value": str(bid)},
        "bestAskQuote": {"value": str(ask)},
        "metadata": {"playerName": player},
        "marketSides": [{"long": True, "description": "Yes", "price": str(ask)}],
    }


def total(slug, line, bid, ask):
    return {
        "slug": slug,
        "status": "MARKET_STATUS_OPEN",
        "sportsMarketType": paper.TOTAL_TYPE,
        "line": line,
        "bestBidQuote": {"value": str(bid)},
        "bestAskQuote": {"value": str(ask)},
        "marketSides": [{"long": True, "description": "Over"}, {"description": "Under"}],
    }


def pmf_around(mean):
    """All the weight on two neighbouring counts: easy to reason about."""
    return {str(mean - 1): 0.2, str(mean + 3): 0.8}


PLAYERS = [
    {"name": "Tyrese Maxey", "stat": "points", "pmf": pmf_around(21)},
    {"name": "Joel Embiid", "stat": "rebounds", "pmf": pmf_around(9)},
]


def test_a_prop_qualifies_only_in_the_price_band_with_the_model_ahead():
    event = {
        "markets": [
            prop("pts-maxey-15", "Tyrese Maxey", "basketball_player_points", 15, 0.93, 0.95),
            prop("pts-maxey-22", "Tyrese Maxey", "basketball_player_points", 22, 0.73, 0.75),
            prop("pts-maxey-24", "Tyrese Maxey", "basketball_player_points", 24, 0.70, 0.72),
            prop("pts-maxey-30", "Tyrese Maxey", "basketball_player_points", 30, 0.22, 0.24),
            prop("reb-embiid-9", "Joel Embiid", "basketball_player_rebounds", 9, 0.76, 0.79),
            prop("pts-nobody", "Some Rookie", "basketball_player_points", 5, 0.73, 0.75),
            prop("x", "Tyrese Maxey", "basketball_player_points", 22, 0.7, 0.75, status="CLOSED"),
        ]
    }
    legs = {leg["subject"]: leg for leg in paper.qualifying("nba", event, None, PLAYERS)}
    # Maxey: 80% to reach 22 or 24; the 24 line at 72c is the wider gap. 30+ never happens,
    # so its No side (1 - 0.22 = 78c against a model 100%) is wider still.
    assert legs["Tyrese Maxey points"]["slug"] == "pts-maxey-30"
    assert legs["Tyrese Maxey points"]["side"] == "no"
    assert round(legs["Tyrese Maxey points"]["ask"], 2) == 0.78
    # Embiid: 80% against 79c is under the minimum gap.
    assert "Joel Embiid rebounds" not in legs and len(legs) == 1


def test_a_total_uses_the_projection_on_either_side():
    projection = {"projection": {"blend": {"margin": 3.0, "total": 153.0}, "league": {}}}
    event = {"markets": [total("t-140", 140.5, 0.69, 0.71), total("t-160", 160.5, 0.24, 0.27)]}
    legs = paper.qualifying("cbb", event, projection, [])
    assert len(legs) == 1  # one subject, the game total
    assert legs[0]["label"] == "Over 140.5" and legs[0]["gap"] >= paper.MIN_GAP
    assert paper.qualifying("cbb", event, None, []) == []
    # Where the under is the market's long side, the labels follow the sides.
    flipped = total("t-140u", 140.5, 0.29, 0.33)
    flipped["marketSides"] = [{"long": True, "description": "Under"}, {"description": "Over"}]
    leg = paper.qualifying("cbb", {"markets": [flipped]}, projection, [])[0]
    assert leg["label"] == "Over 140.5" and leg["side"] == "no" and round(leg["ask"], 2) == 0.71


def test_a_ticket_takes_one_leg_a_game_and_needs_three_games():
    legs = [
        {"id": i, "event_slug": game, "gap": gap, "ask": 0.75}
        for i, (game, gap) in enumerate([("a", 0.05), ("a", 0.09), ("b", 0.06), ("c", 0.04)])
    ]
    chosen = paper.pick_ticket(legs)
    assert [leg["id"] for leg in chosen] == [1, 2, 3]
    assert paper.pick_ticket(legs[:3]) == []


def test_results_and_fees():
    yes_won = {"status": "MARKET_STATUS_RESOLVED", "marketSides": [{"long": True, "price": "1"}]}
    assert paper.result_of(yes_won, "yes") == "won" and paper.result_of(yes_won, "no") == "lost"
    assert paper.result_of({"status": "MARKET_STATUS_OPEN"}, "yes") is None
    half = {"status": "MARKET_STATUS_RESOLVED", "marketSides": [{"long": True, "price": "0.5"}]}
    assert paper.result_of(half, "yes") == "void"
    assert paper.ticket_net(0.4, False, paper.APP_THETA) == -paper.STAKE
    assert paper.ticket_net(0.4, True, paper.API_THETA) > paper.ticket_net(
        0.4, True, paper.APP_THETA
    )
    assert round(paper.combo_fee(0.1336, 0.11), 4) == 0.0172  # the $2.86 on 166 contracts


class FakeReader:
    def __init__(self):
        self.settled = {}

    def event(self, slug):
        return {"markets": [total(f"{slug}-t", 140.5, 0.69, 0.71)]}

    def market(self, slug):
        return self.settled.get(slug, {"status": "MARKET_STATUS_OPEN"})


def test_a_pass_notes_legs_makes_a_ticket_and_grades_it():
    diary, reader = Diary(":memory:"), FakeReader()
    clock = [NOW]
    start = NOW + timedelta(hours=2)
    for n in range(3):
        game = str(100 + n)
        diary._conn.execute(
            "INSERT INTO football_upcoming (sport, game_id, date, slate, extra, fetched_at) "
            "VALUES ('cbb', ?, ?, '{}', '{}', ?)",
            (game, start.isoformat(), NOW.isoformat()),
        )
        diary._conn.execute(
            "INSERT INTO pregame_lines (scanned_at, sport, feed_id, event_slug, start_time, home, "
            "away, book, polymarket) VALUES (?, 'cbb', ?, ?, ?, 'H', 'A', '{}', '{}')",
            (NOW.isoformat(), game, f"cbb-game-{n}", start.isoformat()),
        )
        diary._conn.execute(
            "INSERT INTO projections (sport, game_id, kickoff, home, away, model, made_at, "
            "updated_at, projection, first_projection) VALUES ('cbb', ?, ?, 'H', 'A', 'm', ?, ?, "
            "?, '{}')",
            (
                game,
                start.isoformat(),
                NOW.isoformat(),
                NOW.isoformat(),
                '{"blend": {"margin": 3.0, "total": 153.0}, "league": {}}',
            ),
        )
    trader = paper.PaperTrader(load_settings(), diary, reader, now=lambda: clock[0])
    first = trader.pass_once()
    assert first["games"] == 3 and first["legs_new"] == 3 and first["tickets_new"] == 1
    assert trader.pass_once()["legs_new"] == 0  # the first reading stands
    ticket = diary.paper_tickets()[0]
    assert len(ticket["legs"]) == 3 and round(ticket["price"], 4) == round(0.71**3, 4)
    clock[0] = NOW + timedelta(hours=5)
    won = {"status": "MARKET_STATUS_RESOLVED", "marketSides": [{"long": True, "price": "1"}]}
    lost = {"status": "MARKET_STATUS_RESOLVED", "marketSides": [{"long": True, "price": "0"}]}
    reader.settled = {"cbb-game-0-t": won, "cbb-game-1-t": lost}
    assert trader.pass_once()["legs_graded"] == 2
    assert diary.paper_tickets()[0]["state"] == "lost"
    assert len(diary.paper_legs(state="open")) == 1

    client = TestClient(create_app(load_settings(STATUS_TOKEN="s3"), diary, RuntimeStatus()))
    assert client.get("/paper").status_code == 401
    page = client.get("/paper?token=s3").text
    assert "Over 140.5" in page and "1 settled ticket" in page and "lost" in page
    assert "College basketball totals: Over</th><td class='num'>2<" in page
    assert "NBA player props: No (falls short)" in page


def test_the_page_says_when_the_rule_has_nothing_to_work_with():
    from scanner.paper_page import render_paper

    page = render_paper([], [], {"last_pass": NOW.isoformat(), "games": 0}, "America/Chicago", "")
    assert "nothing to work with" in page and "No ticket has settled yet" in page
