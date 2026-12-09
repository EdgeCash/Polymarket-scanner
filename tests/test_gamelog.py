from __future__ import annotations

import copy
from dataclasses import replace
from datetime import date, datetime, timedelta

import pytest

from scanner.books import BookLine
from scanner.config import load_settings
from scanner.diary import Diary
from scanner.gamelog import (
    FOOTBALL_METRICS,
    LOGS,
    NBA_METRICS,
    NHL_METRICS,
    GameLog,
    GameLogError,
    GameRecord,
    RefreshSummary,
    TeamRef,
    _first_half_yards,
    _team_ref,
    aggregate,
    build_sheet,
    first_half,
    last_n,
    league_ranks,
    margin_ranks,
    parse_calendar,
    parse_game_summary,
    parse_upcoming_summary,
    parse_week_scoreboard,
    rank_values,
    sheet_from_diary,
    streak,
    team_games,
)
from tests.conftest import load_fixture

NOW = datetime.fromisoformat("2026-10-06T12:00:00+00:00")


# -- parsing ----------------------------------------------------------------------


def test_weekly_scoreboard_parses_finished_games_with_lines_and_records():
    season, week, games = parse_week_scoreboard(load_fixture("espn_nfl_week4.json"), "nfl")
    assert (season, week, len(games)) == (2026, 4, 3)
    game = games[0]
    assert game.game_id == "401872964" and game.completed and game.status == "STATUS_FINAL"
    assert (game.home.abbreviation, game.away.abbreviation) == ("CLE", "PIT")
    assert game.home.name == "Cleveland Browns" and game.home.team_id == "5"
    assert (game.home_score, game.away_score) == (27, 24)
    assert game.home_lines == (0, 21, 0, 6) and game.away_lines == (7, 3, 0, 14)
    assert game.records["home"] == {"total": "3-1", "home": "2-0", "road": "1-1"}
    assert game.venue["name"] == "Huntington Bank Field" and game.venue["indoor"] is False
    assert game.neutral is False and game.book is None and game.ranks["home"] is None
    assert game.date.isoformat() == "2026-10-02T00:15:00+00:00"
    assert game.as_dict()["home"]["abbreviation"] == "CLE"
    cfb_season, cfb_week, cfb_games = parse_week_scoreboard(
        load_fixture("espn_cfb_week4.json"), "cfb"
    )
    assert (cfb_season, cfb_week, len(cfb_games)) == (2026, 4, 3)


def test_nfl_summary_becomes_a_game_record_with_both_box_scores():
    record = parse_game_summary(load_fixture("espn_nfl_summary_final.json"), "nfl")
    assert record is not None and record.game_id == "401872964"
    assert (record.season, record.week) == (2026, 4)
    assert (record.home.abbreviation, record.away.abbreviation) == ("CLE", "PIT")
    assert (record.home_score, record.away_score) == (27, 24)
    assert record.home_lines == (0, 21, 0, 6)
    home, away = record.home_stats, record.away_stats
    assert home["points"] == 27 and home["first_half_points"] == 21
    assert away["points"] == 24 and away["first_half_points"] == 10
    assert home["pass_td"] + home["rush_td"] >= 3 and away["pass_td"] + away["rush_td"] >= 3
    assert home["third_att"] > 0 and home["pass_att"] > 0 and home["rush_att"] > 0
    assert home["plays"] is not None and home["sacks_taken"] is not None
    assert home["possession_seconds"] is not None and 0 < home["possession_seconds"] < 3600
    assert home["total_yards"] > 0 and home["penalty_yards"] is not None
    assert record.home.logo == "https://a.espncdn.com/i/teamlogos/nfl/500/cle.png"
    assert (record.home.color, record.away.color) == ("472a08", "000000")
    # First-half splits: touchdowns from the scoring plays, yards from the play-by-play.
    assert (home["first_half_pass_td"], home["first_half_rush_td"]) == (1, 2)
    assert (away["first_half_pass_td"], away["first_half_rush_td"]) == (1, 0)
    assert (home["first_half_pass_yards"], home["first_half_rush_yards"]) == (181, 41)
    assert home["first_half_total_yards"] == 222
    assert (away["first_half_pass_yards"], away["first_half_rush_yards"]) == (109, 60)
    assert home["first_half_total_yards"] < home["total_yards"]
    # The closing line rides along from the summary's pickcenter block.
    assert record.book is not None and record.book.provider == "DraftKings"
    assert (record.book.home_spread, record.book.total) == (2.5, 38.5)
    assert (record.book.home_ml, record.book.away_ml) == (124, -148)
    raw = load_fixture("espn_nfl_summary_final.json")
    del raw["pickcenter"]
    assert parse_game_summary(raw, "nfl").book is None


def test_first_half_yards_come_from_the_drives_and_skip_penalties_and_turnovers():
    home = TeamRef("5", "CLE", "Cleveland Browns")

    def play(kind, yards, period, **extra):
        return {"type": {"text": kind}, "statYardage": yards, "period": {"number": period}, **extra}

    raw = {
        "drives": {
            "previous": [
                {
                    "team": {"id": "5"},
                    "plays": [
                        play("Pass Reception", 10, 1),
                        play("Rush", 5, 2),
                        play("Penalty", 15, 1, isPenalty=True),
                        play("Sack", -7, 2),
                        play("Pass Incompletion", 0, 2),
                        play("Rush", 40, 3),  # second half
                        play("Pass Interception Return", 12, 1),
                        play("Kickoff", 60, 1),
                    ],
                },
                {"team": {"abbreviation": "PIT"}, "plays": [play("Rush", 20, 1)]},
            ]
        }
    }
    assert _first_half_yards(raw, home) == {
        "home": {"pass": 3, "rush": 5, "total": 8},
        "away": {"pass": 0, "rush": 20, "total": 20},
    }
    assert _first_half_yards({"drives": {}}, home) is None
    assert _first_half_yards({"drives": {"previous": "nope"}}, home) is None
    only_second_half = {
        "drives": {"previous": [{"team": {"id": "5"}, "plays": [play("Rush", 9, 4)]}]}
    }
    assert _first_half_yards(only_second_half, home) is None


def test_team_ref_keeps_only_secure_logos_and_six_digit_colours():
    team = {"id": 1, "abbreviation": "aaa", "displayName": "Team A", "color": "abc"}
    assert _team_ref({**team, "logos": [{"href": "https://a.espncdn.com/x.png"}]}).logo == (
        "https://a.espncdn.com/x.png"
    )
    assert _team_ref({**team, "logo": "http://a.espncdn.com/x.png"}).logo is None
    assert (
        _team_ref(team).color is None and _team_ref({**team, "color": "00ff00"}).color == "00ff00"
    )
    assert _team_ref(team).abbreviation == "AAA" and _team_ref({"id": 1}) is None


def test_college_summary_lacks_sacks_so_plays_are_counted_from_attempts():
    record = parse_game_summary(load_fixture("espn_cfb_summary_final.json"), "cfb")
    assert record is not None and (record.home.abbreviation, record.away.abbreviation) == (
        "CCU",
        "LIB",
    )
    assert (record.home_score, record.away_score) == (17, 34)
    assert record.home_stats["sacks_taken"] is None
    assert (
        record.home_stats["plays"] == record.home_stats["pass_att"] + record.home_stats["rush_att"]
    )
    assert record.away_stats["first_half_points"] == 10
    assert record.home.logo == "https://a.espncdn.com/i/teamlogos/ncaa/500/324.png"
    assert record.home.color == "006f71"
    assert record.book is not None and (record.book.home_spread, record.book.total) == (2.5, 50.5)
    assert (
        record.home_stats["first_half_pass_yards"],
        record.home_stats["first_half_rush_yards"],
    ) == (132, 100)
    assert parse_game_summary({"header": {}}, "cfb") is None
    assert parse_game_summary("nonsense", "cfb") is None


def test_upcoming_summary_gives_venue_weather_and_projection():
    extra = parse_upcoming_summary(load_fixture("espn_cfb_summary_upcoming.json"))
    assert extra["weather"] == {"temperature": 74, "precipitation": 0, "gust": 5}
    assert extra["venue"] == {"name": "Veterans Memorial Stadium (AL)", "grass": False}
    assert extra["predictor"] == {"home": 67.7, "away": 32.3}
    assert parse_upcoming_summary({}) == {}


# -- figures ---------------------------------------------------------------------


A, B, C, D = (
    TeamRef("1", "AAA", "Team A"),
    TeamRef("2", "BBB", "Team B"),
    TeamRef("3", "CCC", "Team C"),
    TeamRef("4", "DDD", "Team D"),
)


def stats(
    points,
    first_half,
    pass_yards,
    rush_yards,
    third=(5, 12),
    turnovers=1,
    plays=60,
    sacks=2,
    pass_td=2,
    rush_td=1,
):
    return {
        "points": points,
        "first_half_points": first_half,
        "first_downs": 20,
        "third_conv": third[0],
        "third_att": third[1],
        "fourth_conv": 0,
        "fourth_att": 1,
        "total_yards": pass_yards + rush_yards,
        "pass_yards": pass_yards,
        "pass_comp": 20,
        "pass_att": 30,
        "rush_yards": rush_yards,
        "rush_att": 28,
        "penalties": 6,
        "penalty_yards": 50,
        "turnovers": turnovers,
        "fumbles_lost": 0,
        "interceptions": turnovers,
        "possession_seconds": 1800,
        "plays": plays,
        "sacks_taken": sacks,
        "pass_td": pass_td,
        "rush_td": rush_td,
        "first_half_pass_td": 1,
        "first_half_rush_td": 0,
        "first_half_pass_yards": pass_yards // 2,
        "first_half_rush_yards": rush_yards // 2,
        "first_half_total_yards": pass_yards // 2 + rush_yards // 2,
    }


def game(game_id, day, home, away, home_stats, away_stats, neutral=False, week=None):
    return GameRecord(
        "nfl",
        game_id,
        2026,
        week or day,
        NOW - timedelta(days=40 - day * 7),
        neutral,
        home,
        away,
        home_stats["points"],
        away_stats["points"],
        (home_stats["first_half_points"], 0, 0, 0),
        (away_stats["first_half_points"], 0, 0, 0),
        home_stats,
        away_stats,
    )


RECORDS = [
    game("g1", 1, A, B, stats(30, 17, 250, 120), stats(10, 3, 150, 80, turnovers=3)),
    game("g2", 2, C, A, stats(21, 14, 200, 100), stats(24, 10, 300, 90)),
    game("g3", 3, A, D, stats(14, 7, 180, 60, turnovers=2), stats(28, 21, 260, 140, turnovers=0)),
    game("g4", 4, B, A, stats(17, 10, 220, 110), stats(35, 21, 310, 150, turnovers=0)),
    game("g5", 2, B, D, stats(20, 10, 210, 100), stats(23, 14, 240, 130)),
]


def test_team_games_are_oldest_first_from_either_side():
    games = team_games(RECORDS, "1")
    assert [g.game_id for g in games] == ["g1", "g2", "g3", "g4"]
    assert [g.home for g in games] == [True, False, True, False]
    assert [g.points for g in games] == [30, 24, 14, 35] and [g.allowed for g in games] == [
        10,
        21,
        28,
        17,
    ]
    assert games[0].opponent.abbreviation == "BBB" and games[0].won and not games[2].won
    assert streak(games) == "W1" and streak(games[:3]) == "L1" and streak(games[:2]) == "W2"
    assert streak([]) == "" and last_n(games, 3) == games[1:] and team_games(RECORDS, "9") == []


def test_aggregate_computes_per_game_figures_and_rates():
    games = team_games(RECORDS, "1")
    figures = aggregate(games, "nfl")
    assert figures["ppg"] == pytest.approx((30 + 24 + 14 + 35) / 4)
    assert figures["ppg_allowed"] == pytest.approx((10 + 21 + 28 + 17) / 4)
    assert figures["pass_ypg"] == pytest.approx((250 + 300 + 180 + 310) / 4)
    assert figures["rush_ypg_allowed"] == pytest.approx((80 + 100 + 140 + 110) / 4)
    assert figures["third_pct"] == pytest.approx(100 * 20 / 48)
    assert figures["ypp"] == pytest.approx((370 + 390 + 240 + 460) / 240)
    assert figures["turnovers"] == pytest.approx((1 + 1 + 2 + 0) / 4)
    assert figures["takeaways"] == pytest.approx((3 + 1 + 0 + 1) / 4)
    assert figures["to_margin"] == pytest.approx(figures["takeaways"] - figures["turnovers"])
    assert figures["sacks"] == pytest.approx(2.0) and figures["pace"] == pytest.approx(60.0)
    assert figures["possession"] == pytest.approx(30.0) and figures[
        "penalty_yards"
    ] == pytest.approx(50.0)
    assert first_half(games, "nfl") == {
        "ppg": pytest.approx((17 + 10 + 7 + 21) / 4),
        "ppg_allowed": pytest.approx((3 + 14 + 21 + 10) / 4),
        "pass_ypg": pytest.approx((125 + 150 + 90 + 155) / 4),
        "rush_ypg": pytest.approx((60 + 45 + 30 + 75) / 4),
        "pass_td": 1.0,
        "rush_td": 0.0,
        "pass_ypg_allowed": pytest.approx((75 + 100 + 130 + 110) / 4),
        "rush_ypg_allowed": pytest.approx((40 + 50 + 70 + 55) / 4),
        "pass_td_allowed": 1.0,
        "rush_td_allowed": 0.0,
    }
    empty = aggregate([], "nfl")
    assert all(v is None for v in empty.values())
    assert all(v is None for v in first_half([], "nfl").values())
    assert set(empty) == {m.key for m in FOOTBALL_METRICS}


def test_missing_stats_are_left_out_of_the_averages():
    games = team_games(RECORDS, "1")
    no_sacks = [replace(g, own={**g.own, "sacks_taken": None, "plays": None}) for g in games]
    figures = aggregate(no_sacks, "nfl")
    assert figures["sacks_allowed"] is None and figures["pace"] is None and figures["ypp"] is None
    assert figures["ppg"] == pytest.approx(103 / 4)


def test_ranks_count_strictly_better_teams():
    assert rank_values({"a": 30.0, "b": 20.0, "c": 20.0, "d": None}, True) == {
        "a": 1,
        "b": 2,
        "c": 2,
    }
    assert rank_values({"a": 30.0, "b": 20.0, "c": 25.0}, False) == {"a": 3, "b": 1, "c": 2}
    ranks, size = league_ranks(RECORDS, "season")
    assert size == 4 and ranks["1"]["ppg"] == 1 and ranks["2"]["ppg"] == 4
    assert ranks["3"]["ppg"] == 3 and ranks["4"]["ppg"] == 2
    assert ranks["4"]["ppg_allowed"] == 1 and ranks["1"]["ppg_allowed"] == 2  # lower is better
    assert "pace" not in ranks["1"]  # neither direction is better
    last3, _ = league_ranks(RECORDS, "last3")
    assert last3["4"]["ppg"] == 1 and last3["1"]["ppg"] == 2  # A: 24, 14, 35; D: 28, 23


def test_overall_rank_is_the_season_point_margin():
    # D +8.5, A +6.75, C -3, B -13.7 per game
    assert margin_ranks(RECORDS) == {"4": 1, "1": 2, "3": 3, "2": 4}
    assert margin_ranks([]) == {}


# -- the sheet ----------------------------------------------------------------------


def upcoming_row(game_id="u1", home=A, away=B, book=None, extra=None):
    slate = {
        "sport": "nfl",
        "game_id": game_id,
        "season": 2026,
        "week": 6,
        "date": (NOW + timedelta(hours=30)).isoformat(),
        "completed": False,
        "neutral": False,
        "home": {"team_id": home.team_id, "abbreviation": home.abbreviation, "name": home.name},
        "away": {"team_id": away.team_id, "abbreviation": away.abbreviation, "name": away.name},
        "records": {
            "home": {"total": "3-1", "home": "2-0", "road": "1-1"},
            "away": {"total": "1-3"},
        },
        "ranks": {"home": None, "away": 14},
        "venue": {"name": "Big Stadium", "city": "Troy", "state": "AL", "indoor": False},
        "book": book,
    }
    return {"sport": "nfl", "game_id": game_id, "slate": slate, "extra": extra or {}}


def test_build_sheet_fills_both_teams_and_advantages():
    extra = {
        "weather": {"temperature": 74, "precipitation": 0, "gust": 5},
        "venue": {"grass": False},
        "predictor": {"home": 60.0, "away": 40.0},
    }
    sheet = build_sheet(upcoming_row(extra=extra), RECORDS, extra, {"home": 0.55, "away": 0.47})
    home, away = sheet["home"], sheet["away"]
    assert home["abbreviation"] == "AAA" and home["games"] == 4 and away["games"] == 3
    assert home["split_label"] == "Home" and home["split_games"] == 2  # A's home games: g1, g3
    assert away["split_label"] == "Away" and away["split_games"] == 1  # B away: g4
    assert (
        home["streak"] == "W1"
        and home["rest_days"] == (sheet["kickoff"] - team_games(RECORDS, "1")[-1].date).days
    )
    assert home["last5"][-1] == {"opponent": "BBB", "at": "@", "score": "35-17", "won": True}
    assert away["poll_rank"] == 14 and home["record"]["total"] == "3-1"
    assert sheet["advantages"]["ppg"] == "home" and sheet["advantages"].get("pace") is None
    assert sheet["league_size"] == 4 and sheet["games_in_log"] == 5
    assert sheet["venue"] == {
        "name": "Big Stadium",
        "city": "Troy",
        "state": "AL",
        "indoor": False,
        "grass": False,
    }
    assert sheet["weather"]["temperature"] == 74 and sheet["predictor"]["home"] == 60.0
    assert sheet["polymarket"] == {"home": 0.55, "away": 0.47} and sheet["book"] is None
    assert sheet["implied"] is None and sheet["win_probability"] is None
    assert home["summary_ranks"] == {"offense": 1, "defense": 2, "overall": 2}
    assert away["summary_ranks"] == {"offense": 4, "defense": 4, "overall": 4}
    assert home["logo"] is None and home["color"] is None


def test_build_sheet_turns_the_book_line_into_an_implied_score():
    book = BookLine("DraftKings", -180, 150, None, 47.5, -110, -110, -3.5, -110, -110)
    row = upcoming_row(book=book.as_dict())
    row["slate"]["home"]["logo"] = "https://a.espncdn.com/i/teamlogos/nfl/500/aaa.png"
    row["slate"]["home"]["color"] = "123456"
    sheet = build_sheet(row, RECORDS, {}, None)
    # AAA -3.5 with a total of 47.5: the market expects AAA 25.5, BBB 22.
    assert sheet["implied"] == {"home": 25.5, "away": 22.0}
    assert sheet["win_probability"]["home"] == pytest.approx(0.6164, abs=1e-3)
    assert sheet["win_probability"]["away"] == pytest.approx(0.3836, abs=1e-3)
    assert sheet["book"].provider == "DraftKings"
    assert sheet["home"]["logo"] == "https://a.espncdn.com/i/teamlogos/nfl/500/aaa.png"
    assert sheet["home"]["color"] == "123456" and sheet["away"]["logo"] is None
    no_total = BookLine("DraftKings", -180, 150, None, None, None, None, -3.5, -110, -110)
    assert build_sheet(upcoming_row(book=no_total.as_dict()), RECORDS, {}, None)["implied"] is None


def test_sheet_from_diary_uses_stored_rows_and_the_pregame_line():
    from scanner.models import PregameLineRecord

    diary = Diary(":memory:")
    for record in RECORDS:
        diary.store_football_game(record, NOW)
    _, _, games = parse_week_scoreboard(load_fixture("espn_nfl_week4.json"), "nfl")
    slate_game = replace(games[0], completed=False, date=NOW + timedelta(hours=20))
    diary.store_football_upcoming(slate_game, NOW)
    diary.record_pregame_line(
        PregameLineRecord(
            NOW,
            "nfl",
            slate_game.game_id,
            "nfl-x",
            NOW,
            "CLE",
            "PIT",
            {},
            {"home": 0.6, "away": 0.42},
        )
    )
    sheet = sheet_from_diary(diary, "nfl", slate_game.game_id)
    assert sheet is not None and sheet["home"]["abbreviation"] == "CLE"
    assert (
        sheet["polymarket"]["home"] == 0.6 and sheet["polymarket"]["scanned_at"] == NOW.isoformat()
    )
    assert (
        sheet["home"]["games"] == 0 and sheet["league_size"] == 4
    )  # CLE is not in the synthetic log
    assert sheet_from_diary(diary, "nfl", "nope") is None
    assert diary.football_games("nfl", 2026)[0].game_id == "g1"
    assert diary.football_games("nfl", 2025) == [] and diary.football_game_counts() == {"nfl": 5}


# -- refreshing ------------------------------------------------------------------------


class FakeFeed:
    """Serves the week-4 fixture as the current week, past weeks as given, and summaries by id."""

    def __init__(self):
        current = load_fixture("espn_nfl_week4.json")
        self.current = {"nfl": current, "cfb": load_fixture("espn_cfb_week4.json")}
        self.past = {}  # (sport, week) -> raw scoreboard
        self.calls: list[tuple] = []
        self.fail_summaries = False
        self.broken: set[str] = set()  # game ids whose summary has no usable box score
        self.upcoming_summary = None  # a summary to serve for upcoming-1 instead of the fixture

    def week(self, sport, week=None):
        self.calls.append(("week", sport, week))
        if week is None:
            return self.current[sport]
        return self.past.get(
            (sport, week), {"events": [], "season": {"year": 2026}, "week": {"number": week}}
        )

    def summary(self, sport, game_id):
        self.calls.append(("summary", sport, game_id))
        if self.fail_summaries:
            raise GameLogError("timeout")
        if game_id in self.broken:
            return {"header": {}}
        fixture = "espn_nfl_summary_final.json" if sport == "nfl" else "espn_cfb_summary_final.json"
        raw = load_fixture(fixture)
        raw["header"]["competitions"][0]["id"] = game_id  # the same box score under the asked id
        if game_id == "upcoming-1":
            return self.upcoming_summary or load_fixture("espn_cfb_summary_upcoming.json")
        return raw

    def roster(self, sport, team_id):
        self.calls.append(("roster", sport, team_id))
        return load_fixture("espn_nfl_roster.json")

    def depth_chart(self, sport, team_id):
        self.calls.append(("depth_chart", sport, team_id))
        return load_fixture("espn_nfl_depthchart.json")


def add_upcoming(feed, sport="nfl", game_id="upcoming-1", hours=20):
    import copy

    raw = feed.current[sport]
    event = copy.deepcopy(raw["events"][0])
    event["id"] = game_id
    event["competitions"][0]["id"] = game_id
    event["competitions"][0]["date"] = (NOW + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%MZ")
    event["date"] = event["competitions"][0]["date"]
    event["status"]["type"] = {
        **event["status"]["type"],
        "name": "STATUS_SCHEDULED",
        "state": "pre",
        "completed": False,
    }
    for competitor in event["competitions"][0]["competitors"]:
        competitor["score"] = "0"
        competitor["linescores"] = []
    raw["events"].append(event)


def build():
    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nfl,cfb")
    diary = Diary(":memory:")
    feed = FakeFeed()
    return GameLog(settings, diary, feed=feed, now=lambda: NOW), diary, feed


def test_refresh_stores_each_finished_game_once_within_the_budget():
    log, diary, feed = build()
    summary = log.refresh("nfl", NOW, budget=2)
    assert (summary.season, summary.week) == (2026, 4)
    assert summary.games_stored == 2 and summary.summaries_fetched == 2 and summary.backlog == 1
    assert diary.football_game_counts() == {"nfl": 2}
    assert not diary.football_week_complete("nfl", 2026, 4)
    # The budget ran out on the current week, so earlier weeks wait for the next pass.
    weeks_read = [c for c in feed.calls if c[0] == "week"]
    assert weeks_read == [("week", "nfl", None), ("week", "nfl", 5)]  # this week and next

    feed.calls.clear()
    summary = log.refresh("nfl", NOW + timedelta(minutes=15), budget=40)
    assert summary.games_stored == 1 and summary.backlog == 0
    assert diary.football_week_complete("nfl", 2026, 4) and diary.football_game_counts() == {
        "nfl": 3
    }
    # Past weeks 1-3 came back empty and are marked complete, so they are not read again.
    assert all(diary.football_week_complete("nfl", 2026, w) for w in (1, 2, 3))
    assert [c for c in feed.calls if c[0] == "week"] == [
        ("week", "nfl", None),
        ("week", "nfl", 5),
        ("week", "nfl", 1),
        ("week", "nfl", 2),
        ("week", "nfl", 3),
    ]

    feed.calls.clear()
    summary = log.refresh("nfl", NOW + timedelta(minutes=30))
    assert summary.summaries_fetched == 0 and diary.football_game_counts() == {"nfl": 3}
    assert [c for c in feed.calls if c[0] == "week"] == [("week", "nfl", None), ("week", "nfl", 5)]


def test_games_from_an_older_parser_are_read_again_with_the_leftover_budget():
    log, diary, feed = build()
    log.refresh("nfl", NOW, budget=40)
    stored = diary.football_games("nfl")
    assert len(stored) == 3 and all(g.book is not None for g in stored)
    assert diary.football_games_stale("nfl") == []
    # Two rows written by an older parser (as a deploy would leave them).
    old_ids = [stored[0].game_id, stored[1].game_id]
    for game_id in old_ids:
        diary.mark_football_game_version("nfl", game_id, 1)
    assert diary.football_games_stale("nfl") == old_ids

    feed.calls.clear()
    summary = log.refresh("nfl", NOW + timedelta(minutes=15), budget=1)
    assert summary.games_stored == 0 and summary.reread == 1 and summary.stale == 1
    assert summary.summaries_fetched == 1
    assert [c for c in feed.calls if c[0] == "summary"] == [("summary", "nfl", old_ids[0])]
    assert diary.football_games_stale("nfl") == [old_ids[1]]
    assert diary.football_games("nfl")[0].book is not None

    # A summary that fails leaves the row stale; one that no longer parses is marked
    # current so it is not read on every pass.
    feed.fail_summaries = True
    summary = log.refresh("nfl", NOW + timedelta(minutes=30), budget=40)
    assert (
        summary.reread == 0 and summary.stale == 1 and any("re-read" in e for e in summary.errors)
    )
    feed.fail_summaries = False
    feed.broken.add(old_ids[1])
    summary = log.refresh("nfl", NOW + timedelta(minutes=45), budget=40)
    assert summary.reread == 1 and summary.stale == 0
    assert diary.football_games_stale("nfl") == [] and diary.football_game_counts() == {"nfl": 3}
    feed.calls.clear()
    summary = log.refresh("nfl", NOW + timedelta(minutes=60), budget=40)
    assert summary.reread == 0 and [c for c in feed.calls if c[0] == "summary"] == []


def test_new_games_come_before_re_reads():
    log, diary, feed = build()
    log.refresh("nfl", NOW, budget=1)  # one stored, two still new
    diary.mark_football_game_version("nfl", diary.football_games("nfl")[0].game_id, 1)
    summary = log.refresh("nfl", NOW + timedelta(minutes=15), budget=2)
    assert summary.games_stored == 2 and summary.reread == 0 and summary.stale == 1


def test_refresh_projects_upcoming_games_and_grades_them_once_the_game_lands():
    log, diary, feed = build()
    add_upcoming(feed)  # CLE v PIT again, 20 hours out
    summary = log.refresh("nfl", NOW, budget=40)
    assert summary.projected == 1 and summary.graded == 0
    row = diary.projection("nfl", "upcoming-1")
    assert row is not None and row["home"] == "CLE" and row["away"] == "PIT"
    proj = row["projection"]
    assert proj["games_used"] == {"home": 3, "away": 3} and not proj["thin"]
    assert proj["raw"]["margin"] > 0  # CLE beat PIT in every logged game
    assert proj["book"] is None  # the week fixture carries no line for the added game
    assert sheet_from_diary(diary, "nfl", "upcoming-1")["projection"] == proj

    # The game is played and its record lands in the log: the projection is graded.
    played = replace(diary.football_games("nfl")[0], game_id="upcoming-1")
    diary.store_football_game(played, NOW + timedelta(hours=24))
    summary = log.refresh("nfl", NOW + timedelta(hours=30), budget=40)
    assert summary.projected == 0 and summary.graded == 1
    assert diary.projection("nfl", "upcoming-1")["outcome"] == "graded"


def test_refresh_records_what_the_model_would_stake_at_the_last_polymarket_prices():
    from scanner.models import PregameLineRecord

    log, diary, feed = build()
    add_upcoming(feed)
    prices = {"home": 0.4, "away": 0.62, "total": [40.5, 0.45, 0.57], "spread": [-2.5, 0.4, 0.62]}
    diary.record_pregame_line(
        PregameLineRecord(NOW, "nfl", "upcoming-1", "nfl-x", NOW, "CLE", "PIT", {}, prices)
    )
    summary = log.refresh("nfl", NOW, budget=40)
    rows = diary.stakes_for("nfl", "upcoming-1")
    assert summary.staked == len(rows) == 3
    assert {(r["market"], r["side"]) for r in rows} == {
        ("moneyline", "home"),
        ("total", "over"),
        ("spread", "home"),
    }
    assert all(r["gate_open"] == 0 and r["bankroll"] == 1000 for r in rows)
    assert rows[0]["price_at"] == NOW.isoformat() and rows[0]["outcome"] is None
    sheet = sheet_from_diary(diary, "nfl", "upcoming-1")
    assert sheet["stakes"] == rows and sheet["model_record"]["graded"] == 0

    played = replace(diary.football_games("nfl")[0], game_id="upcoming-1")  # CLE 27-24
    diary.store_football_game(played, NOW + timedelta(hours=24))
    log.refresh("nfl", NOW + timedelta(hours=30), budget=40)
    graded = diary.stakes_for("nfl", "upcoming-1")
    assert all(r["outcome"] == "win" and r["profit"] > 0 for r in graded)
    assert diary.stake_summary()["wins"] == 3

    # With the gate forced open the rows say the sheet showed them.
    open_settings = load_settings(DATABASE_PATH=":memory:", STAKE_GATE_GAMES=0)
    open_diary = Diary(":memory:")
    open_diary.record_pregame_line(
        PregameLineRecord(NOW, "nfl", "upcoming-1", "nfl-x", NOW, "CLE", "PIT", {}, prices)
    )
    GameLog(open_settings, open_diary, feed=feed, now=lambda: NOW).refresh("nfl", NOW, budget=40)
    assert all(r["gate_open"] == 1 for r in open_diary.stakes_for("nfl", "upcoming-1"))


def test_stakes_can_be_switched_off():
    from scanner.models import PregameLineRecord

    settings = load_settings(DATABASE_PATH=":memory:", STAKE_ENABLED=False)
    diary = Diary(":memory:")
    feed = FakeFeed()
    add_upcoming(feed)
    diary.record_pregame_line(
        PregameLineRecord(
            NOW, "nfl", "upcoming-1", "nfl-x", NOW, "CLE", "PIT", {}, {"home": 0.4, "away": 0.62}
        )
    )
    summary = GameLog(settings, diary, feed=feed, now=lambda: NOW).refresh("nfl", NOW, budget=40)
    assert summary.projected == 1 and summary.staked == 0
    assert diary.stakes_for("nfl", "upcoming-1") == []


def test_projections_can_be_switched_off():
    settings = load_settings(DATABASE_PATH=":memory:", PROJECTION_ENABLED=False)
    diary = Diary(":memory:")
    feed = FakeFeed()
    add_upcoming(feed)
    log = GameLog(settings, diary, feed=feed, now=lambda: NOW)
    summary = log.refresh("nfl", NOW, budget=40)
    assert summary.projected == 0 and diary.projection("nfl", "upcoming-1") is None
    assert sheet_from_diary(diary, "nfl", "upcoming-1")["projection"] is None


def test_past_weeks_are_backfilled_and_failures_do_not_stop_the_pass():
    log, diary, feed = build()
    feed.past[("nfl", 2)] = {
        "events": [
            {**e, "id": f"w2-{i}", "competitions": [{**e["competitions"][0], "id": f"w2-{i}"}]}
            for i, e in enumerate(feed.current["nfl"]["events"][:2])
        ],
        "season": {"year": 2026},
        "week": {"number": 2},
    }
    summary = log.refresh("nfl", NOW, budget=10)
    assert summary.games_stored == 5 and diary.football_week_complete("nfl", 2026, 2)
    log, diary, feed = build()
    feed.fail_summaries = True
    summary = log.refresh("nfl", NOW, budget=3)
    assert summary.games_stored == 0 and len(summary.errors) == 3 and summary.backlog == 3
    assert not diary.football_week_complete("nfl", 2026, 4)


def test_upcoming_games_get_their_extras_once_an_hour():
    log, diary, feed = build()
    add_upcoming(feed)
    summary = log.refresh("nfl", NOW, budget=0)
    assert summary.upcoming == 1 and summary.games_stored == 0 and summary.backlog == 3
    rows = diary.football_upcoming("nfl")
    assert len(rows) == 1 and rows[0]["game_id"] == "upcoming-1"
    assert (
        rows[0]["extra"]["weather"]["temperature"] == 74
        and rows[0]["summary_fetched_at"] == NOW.isoformat()
    )
    fetched = [c for c in feed.calls if c[0] == "summary"]
    assert fetched == [("summary", "nfl", "upcoming-1")]
    log.refresh("nfl", NOW + timedelta(minutes=30), budget=0)
    assert len([c for c in feed.calls if c == ("summary", "nfl", "upcoming-1")]) == 1
    log.refresh("nfl", NOW + timedelta(minutes=61), budget=0)
    assert len([c for c in feed.calls if c == ("summary", "nfl", "upcoming-1")]) == 2
    # Three days later the game is gone from the slate.
    log.refresh("nfl", NOW + timedelta(days=3), budget=0)
    assert diary.football_upcoming("nfl") == []


def test_a_listed_game_gets_its_final_once_the_scoreboard_calls_it_finished():
    log, diary, feed = build()
    add_upcoming(feed, hours=1)
    log.refresh("nfl", NOW, budget=0)
    assert "final" not in diary.football_upcoming_game("nfl", "upcoming-1")["extra"]
    event = feed.current["nfl"]["events"][-1]
    event["status"]["type"] = {**event["status"]["type"], "state": "post", "completed": True}
    for competitor in event["competitions"][0]["competitors"]:
        competitor["score"] = "24" if competitor["homeAway"] == "home" else "17"
    later = NOW + timedelta(hours=5)
    log.refresh("nfl", later, budget=0)
    assert diary.football_upcoming_game("nfl", "upcoming-1")["extra"]["final"] == {
        "home": 24,
        "away": 17,
    }
    # The next read of its summary keeps the final, and no finished game gains a row.
    log.refresh("nfl", later + timedelta(minutes=61), budget=0)
    rows = diary.football_upcoming("nfl")
    assert [r["game_id"] for r in rows] == ["upcoming-1"]
    assert rows[0]["extra"]["final"] == {"home": 24, "away": 17}


def test_next_weeks_games_get_sheets_too():
    import copy

    log, diary, feed = build()
    nxt = copy.deepcopy(feed.current["nfl"])
    nxt["events"] = []
    nxt["week"] = {"number": 5}
    feed.past[("nfl", 5)] = nxt
    add_upcoming(feed)  # into the current week's list
    event = copy.deepcopy(feed.current["nfl"]["events"][-1])
    event["id"] = event["competitions"][0]["id"] = "upcoming-2"
    nxt["events"].append(event)
    summary = log.refresh("nfl", NOW, budget=0)
    assert summary.upcoming == 2
    assert {r["game_id"] for r in diary.football_upcoming("nfl")} == {"upcoming-1", "upcoming-2"}


def test_refresh_all_covers_both_leagues_and_a_scoreboard_failure_is_reported():
    log, diary, feed = build()
    summaries = log.refresh_all(NOW)
    assert [s.sport for s in summaries] == ["nfl", "cfb"]
    assert diary.football_game_counts() == {"nfl": 3, "cfb": 3}

    def broken(sport, week=None):
        raise GameLogError("nope")

    feed.week = broken
    summaries = log.refresh_all(NOW)
    assert all(s.errors == [f"{s.sport} scoreboard: nope"] for s in summaries)


# -- basketball and hockey -------------------------------------------------------------


def test_the_log_covers_exactly_the_sports_the_settings_allow():
    from scanner.config import GAMELOG_SPORT_KEYS

    assert tuple(LOGS) == GAMELOG_SPORT_KEYS
    assert [s.daily for s in LOGS.values()] == [False, False, True, True, True]


def test_a_days_scoreboard_names_the_season_on_its_events_and_carries_the_calendar():
    raw = load_fixture("espn_nba_day.json")
    season, week, games = parse_week_scoreboard(raw, "nba")
    assert (season, week) == (2027, None) and len(games) == 4
    bos = next(g for g in games if g.home.abbreviation == "BOS")
    assert bos.completed and (bos.home_score, bos.away_score) == (125, 124)
    assert bos.home_lines == (26, 30, 30, 31, 8) and bos.week is None and bos.season == 2027
    assert bos.records["home"]["total"] == "3-1" and bos.book is None  # a final carries no odds
    days = parse_calendar(raw)
    assert days[0] == date(2026, 10, 3) and days[-1] == date(2027, 4, 11) and len(days) == 174
    assert parse_calendar(load_fixture("espn_nfl_week4.json")) == []  # by week: no day list
    assert parse_calendar({"leagues": [{"calendarType": "day", "calendar": ["x"]}]}) == []
    raw["events"][0]["season"] = {"year": 2027, "type": 1}  # a preseason game is left out
    assert len(parse_week_scoreboard(raw, "nba")[2]) == 3


def test_the_nhl_scoreboard_calls_the_season_record_ytd():
    _, _, games = parse_week_scoreboard(load_fixture("espn_nhl_day.json"), "nhl")
    assert len(games) == 11
    phi = games[0]
    assert phi.home.abbreviation == "PHI" and phi.records["home"]["total"] == "3-7-4"
    shootout = next(g for g in games if g.home.abbreviation == "NSH")
    assert shootout.home_lines == (0, 2, 1, 0, 0) and shootout.away_lines == (2, 1, 0, 0, 1)


def test_nba_summary_box_score_has_shooting_rebounds_and_possessions():
    record = parse_game_summary(load_fixture("espn_nba_summary_final.json"), "nba")
    assert record is not None and record.sport == "nba" and record.season == 2027
    assert record.week is None and (record.home_score, record.away_score) == (125, 124)
    assert record.home.abbreviation == "BOS" and record.away.abbreviation == "BKN"
    home, away = record.home_stats, record.away_stats
    assert home["points"] == 125 and home["first_half_points"] == 56  # 26 + 30
    assert (home["fg_made"], home["fg_att"], home["three_made"], home["ft_att"]) == (42, 93, 11, 38)
    assert home["off_reb"] == 11 and home["def_reb"] == 36 and home["rebounds"] == 47
    assert home["turnovers"] == 14 and away["turnovers"] == 16  # team turnovers count
    assert home["possessions"] == pytest.approx(93 - 11 + 14 + 0.44 * 38)
    assert home["paint_points"] == 52 and away["fast_break_points"] == 11
    assert "pass_td" not in home and "goals_in_play" not in home
    assert record.book is not None and record.book.total == 223.5  # the closing line
    assert record.book.home_spread == -13.5 and record.book.home_ml == -750


def test_nhl_summary_counts_a_shootout_in_the_score_but_not_as_a_goal_in_play():
    record = parse_game_summary(load_fixture("espn_nhl_summary_final.json"), "nhl")
    assert record is not None and (record.home_score, record.away_score) == (3, 4)
    assert record.home.abbreviation == "NSH" and record.away.abbreviation == "NYI"
    home, away = record.home_stats, record.away_stats
    assert (home["points"], away["points"]) == (3, 4)
    assert (home["goals_in_play"], away["goals_in_play"]) == (3, 3)
    assert (home["first_half_points"], away["first_half_points"]) == (0, 2)  # the first period
    assert (home["shots"], away["shots"]) == (23, 28)
    assert home["pp_goals"] == 1 and home["pp_opps"] == 5 and away["pp_opps"] == 5
    assert home["faceoffs_won"] is not None and home["penalty_minutes"] is not None
    assert "fg_att" not in home and record.book is not None  # the closing line: NSH -122
    assert record.book.home_spread == -1.5 and record.book.home_ml == -122


def ball_game(sport, game_id, day, home, away, home_stats, away_stats):
    return GameRecord(
        sport,
        game_id,
        2027,
        None,
        NOW - timedelta(days=day),
        False,
        home,
        away,
        home_stats["points"],
        away_stats["points"],
        (),
        (),
        home_stats,
        away_stats,
    )


def nba_stats(points, fg=(40, 90), threes=(12, 35), ft=(20, 25), oreb=10, tov=14):
    return {
        "points": points,
        "first_half_points": points // 2,
        "fg_made": fg[0],
        "fg_att": fg[1],
        "three_made": threes[0],
        "three_att": threes[1],
        "ft_made": ft[0],
        "ft_att": ft[1],
        "off_reb": oreb,
        "def_reb": 32,
        "rebounds": oreb + 32,
        "assists": 25,
        "steals": 7,
        "blocks": 5,
        "turnovers": tov,
        "fouls": 20,
        "fast_break_points": 12,
        "paint_points": 48,
        "possessions": fg[1] - oreb + tov + 0.44 * ft[1],
    }


def test_nba_figures_rate_offence_and_defence_per_possession():
    records = [
        ball_game("nba", "n1", 3, A, B, nba_stats(110, tov=10), nba_stats(100, tov=16)),
        ball_game("nba", "n2", 1, B, A, nba_stats(104), nba_stats(120, fg=(45, 90), oreb=14)),
    ]
    games = team_games(records, "1")
    figures = aggregate(games, "nba")
    own = sum(g.own["possessions"] for g in games)
    opp = sum(g.opp["possessions"] for g in games)
    assert figures["ppg"] == 115.0 and figures["ppg_allowed"] == 102.0
    assert figures["off_rating"] == pytest.approx(100 * 230 / own)
    assert figures["def_rating"] == pytest.approx(100 * 204 / opp)
    assert figures["fg_pct"] == pytest.approx(100 * 85 / 180)
    assert figures["turnovers"] == 12.0 and figures["takeaways"] == 15.0
    assert figures["to_margin"] == 3.0 and figures["reb_margin"] == pytest.approx(2.0)
    assert figures["pace"] == pytest.approx(own / 2) and figures["threes"] == 12.0
    assert set(figures) == {m.key for m in NBA_METRICS}
    assert first_half(games, "nba") == {"ppg": 57.5, "ppg_allowed": 51.0}
    ranks, size = league_ranks(records, "season", "nba")
    assert size == 2 and ranks["1"]["off_rating"] == 1 and ranks["2"]["ppg_allowed"] == 2
    assert margin_ranks(records, "nba") == {"1": 1, "2": 2}


def nhl_stats(goals, shots, pp=(1, 4), fo=30, in_play=None):
    return {
        "points": goals,
        "first_half_points": 1,
        "goals_in_play": goals if in_play is None else in_play,
        "shots": shots,
        "pp_goals": pp[0],
        "pp_opps": pp[1],
        "faceoffs_won": fo,
        "hits": 20,
        "blocked_shots": 15,
        "takeaways": 6,
        "giveaways": 8,
        "penalties": 3,
        "penalty_minutes": 6,
    }


def test_nhl_figures_use_goals_in_play_for_the_percentages():
    records = [
        ball_game("nhl", "h1", 2, A, B, nhl_stats(4, 30, (2, 4), 35), nhl_stats(1, 20, (0, 2), 25)),
        ball_game(  # B won in a shootout: the score says 3, two goals were scored in play
            "nhl", "h2", 1, B, A, nhl_stats(3, 25, (1, 3), in_play=2), nhl_stats(2, 35, (0, 5), 28)
        ),
    ]
    games = team_games(records, "1")
    figures = aggregate(games, "nhl")
    assert figures["ppg"] == 3.0 and figures["ppg_allowed"] == 2.0
    assert figures["shots"] == 32.5 and figures["shots_allowed"] == 22.5
    assert figures["shot_margin"] == 10.0 and figures["pp_drawn"] == 4.5 and figures["pim"] == 6.0
    assert figures["shooting_pct"] == pytest.approx(100 * 6 / 65)
    assert figures["save_pct"] == pytest.approx(100 - 100 * 3 / 45)
    assert figures["pp_pct"] == pytest.approx(100 * 2 / 9)
    assert figures["pk_pct"] == pytest.approx(80.0)
    assert figures["faceoff_pct"] == pytest.approx(100 * 63 / 118)
    assert set(figures) == {m.key for m in NHL_METRICS}
    assert first_half(games, "nhl") == {"ppg": 1.0, "ppg_allowed": 1.0}
    assert all(v is None for v in aggregate([], "nhl").values())


class FakeDailyFeed:
    """Serves day scoreboards by (sport, YYYYMMDD) and the one box score under any id."""

    def __init__(self):
        self.days: dict[tuple[str, str], dict] = {}
        self.calls: list[tuple] = []

    def day(self, sport, day):
        self.calls.append(("day", sport, day))
        return self.days.get((sport, day), {"leagues": [], "events": []})

    def summary(self, sport, game_id):
        self.calls.append(("summary", sport, game_id))
        name = "espn_nba_summary_final.json" if sport == "nba" else "espn_nhl_summary_final.json"
        raw = load_fixture(name)
        raw["header"]["competitions"][0]["id"] = game_id
        if game_id.startswith("up-"):
            raw["header"]["competitions"][0]["status"]["type"]["completed"] = False
        return raw

    def roster(self, sport, team_id):
        self.calls.append(("roster", sport, team_id))
        return load_fixture("espn_nba_roster.json" if sport == "nba" else "espn_nhl_roster.json")

    def depth_chart(self, sport, team_id):
        self.calls.append(("depth_chart", sport, team_id))
        return {"depthchart": []}

    def starting_goalies(self):
        self.calls.append(("starting_goalies",))
        return getattr(self, "starters_page", "")

    def nhl_schedule(self, day):
        self.calls.append(("nhl_schedule", day))
        return getattr(self, "league_schedule", {"gameWeek": []})

    def nhl_right_rail(self, game_id):
        self.calls.append(("nhl_right_rail", game_id))
        return getattr(self, "right_rail", {"gameInfo": {}})


NBA_NOW = datetime.fromisoformat("2026-10-28T16:00:00+00:00")  # noon in New York on the 28th


def scheduled_copy(event, game_id, when):
    event = copy.deepcopy(event)
    event["id"] = event["competitions"][0]["id"] = game_id
    event["date"] = event["competitions"][0]["date"] = when.strftime("%Y-%m-%dT%H:%MZ")
    event["status"]["type"] = {"name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
    for competitor in event["competitions"][0]["competitors"]:
        competitor["score"] = None
        competitor["linescores"] = []
    return event


def test_a_daily_sport_reads_three_days_and_backfills_the_seasons_calendar():
    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nba")
    diary = Diary(":memory:")
    feed = FakeDailyFeed()
    yesterday = load_fixture("espn_nba_day.json")  # four finals on 27 October, plus the calendar
    feed.days[("nba", "20261027")] = yesterday
    tonight = scheduled_copy(yesterday["events"][0], "up-1", NBA_NOW + timedelta(hours=7))
    today = {**yesterday, "events": [tonight]}
    feed.days[("nba", "20261028")] = today
    before = [d for d in parse_calendar(yesterday) if d < date(2026, 10, 27)]
    played, preseason = before[-1], before[0]
    old = {**yesterday, "events": [copy.deepcopy(yesterday["events"][1])]}
    old["events"][0]["id"] = old["events"][0]["competitions"][0]["id"] = "old-1"
    feed.days[("nba", played.strftime("%Y%m%d"))] = old
    pre = copy.deepcopy(old)
    pre["events"][0]["season"] = {"year": 2027, "type": 1}
    feed.days[("nba", preseason.strftime("%Y%m%d"))] = pre

    log = GameLog(settings, diary, feed=feed, now=lambda: NBA_NOW)
    summary = log.refresh("nba", NBA_NOW, budget=3)
    assert (summary.season, summary.week) == (2027, None)
    assert summary.games_stored == 3 and summary.backlog == 1 and summary.upcoming == 1
    assert [c[2] for c in feed.calls if c[0] == "day"] == ["20261027", "20261028", "20261029"]
    assert not diary.football_week_complete("nba", 2027, 20261027)
    assert diary.football_week_complete("nba", 2027, 20261029)  # nothing listed: done
    assert summary.days_pending == len(before)  # the calendar waits for a later pass
    # The upcoming game is projected from the three stored games (all BOS v BKN here).
    assert summary.projected == 1
    projection = diary.projection("nba", "up-1")["projection"]
    assert projection["sport"] == "nba" and projection["league"]["hfa"] == 2.0
    # Each side's rest is counted from the schedule and moves basketball's margin.
    rest = projection["raw"]["rest"]
    assert set(rest) == {"home", "away", "margin"}
    assert all(r is None or (isinstance(r, int) and r >= 1) for r in (rest["home"], rest["away"]))
    sheet = sheet_from_diary(diary, "nba", "up-1")
    assert sheet["sport"] == "nba" and sheet["home"]["abbreviation"] == "BOS"
    assert sheet["home"]["season"]["off_rating"] is not None and sheet["week"] is None

    feed.calls.clear()
    summary = log.refresh("nba", NBA_NOW + timedelta(minutes=15), budget=40)
    assert summary.games_stored == 2 and summary.backlog == 0  # the fourth final and old-1
    assert summary.days_pending == 0
    days_read = [c[2] for c in feed.calls if c[0] == "day"]
    assert days_read[:3] == ["20261027", "20261028", "20261029"]
    assert days_read[3:] == [d.strftime("%Y%m%d") for d in before]  # oldest first
    assert all(diary.football_week_complete("nba", 2027, int(d.strftime("%Y%m%d"))) for d in before)
    assert diary.football_week_complete("nba", 2027, 20261027)
    assert "pre-1" not in diary.football_game_ids("nba")  # the preseason day stored nothing
    assert diary.football_game_counts() == {"nba": 5}

    feed.calls.clear()
    log.refresh("nba", NBA_NOW + timedelta(minutes=30), budget=40)
    assert [c[2] for c in feed.calls if c[0] == "day"] == ["20261027", "20261028", "20261029"]
    assert [s.sport for s in log.refresh_all(NBA_NOW)] == ["nba"]

    def broken(sport, day):
        raise GameLogError("nope")

    feed.day = broken
    summary = log.refresh("nba", NBA_NOW, budget=40)
    assert summary.errors == [f"nba 2026-10-{d}: nope" for d in (27, 28, 29)]
    assert summary.season is None and summary.games_stored == 0


def test_refresh_all_locks_the_daily_card_when_its_time_comes_and_grades_it():
    log, diary, feed = build()
    add_upcoming(feed, hours=20)  # CLE v PIT at 08:00 UTC tomorrow: 4 AM Eastern
    event = next(e for e in feed.current["nfl"]["events"] if e["id"] == "upcoming-1")
    event["competitions"][0]["odds"] = [
        {"provider": {"name": "DraftKings"}, "overUnder": 40.5, "spread": -3.5}
    ]
    # 8 AM Eastern: yesterday's card is the one due, and tomorrow's game is outside its day.
    log.refresh_all(NOW)
    assert diary.latest_card_date() is None and log.last_card is None
    # 10:05 AM Eastern: today's card locks with the game, the model's side against CLE -3.5.
    due = NOW + timedelta(hours=2, minutes=5)
    summaries = log.refresh_all(due)
    assert not any(s.errors for s in summaries)
    built = log.last_card
    assert built == {
        "card_date": "2026-10-06",
        "picks": 1,
        "late": False,
        "locked_at": due.isoformat(),
    }
    pick = diary.card("2026-10-06")["rows"][0]
    assert pick["game_id"] == "upcoming-1" and pick["market"] in ("spread", "total")
    assert pick["book_value"] in (3.5, 40.5) and pick["outcome"] is None
    log.refresh_all(due + timedelta(minutes=15))  # locked once; nothing changes
    assert diary.card_summary()["days"] == 1 and diary.card_summary()["picks"] == 1

    played = replace(diary.football_games("nfl")[0], game_id="upcoming-1")
    diary.store_football_game(played, NOW + timedelta(hours=24))
    log.refresh_all(NOW + timedelta(hours=30))
    assert diary.card_pick("2026-10-06", 1)["outcome"] in ("win", "loss", "push")

    off = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nfl,cfb", CARD_ENABLED=False)
    quiet = Diary(":memory:")
    GameLog(off, quiet, feed=feed, now=lambda: due).refresh_all(due)
    assert quiet.latest_card_date() is None


def test_college_basketball_is_read_like_the_nba_with_halves_for_periods():
    raw = load_fixture("espn_cbb_day.json")
    season, week, games = parse_week_scoreboard(raw, "cbb")
    assert (season, week) == (2027, None) and len(games) == 4
    duke = next(g for g in games if g.home.abbreviation == "DUKE")
    assert duke.completed and (duke.home_score, duke.away_score) == (84, 50)
    assert duke.home_lines == (33, 51) and duke.away_lines == (18, 32)  # two halves
    assert duke.ranks == {"home": 2, "away": None} and duke.records["home"]["total"] == "1-0"
    neutral = next(g for g in games if g.home.abbreviation == "FLA")
    assert neutral.neutral and neutral.ranks == {"home": 1, "away": 14}
    days = parse_calendar(raw)
    assert days[0] == date(2026, 11, 1) and days[-1] == date(2027, 3, 7) and len(days) == 124

    record = parse_game_summary(load_fixture("espn_cbb_summary_final.json"), "cbb")
    assert record is not None and record.sport == "cbb" and record.season == 2027
    assert record.home.abbreviation == "DUKE" and record.away.abbreviation == "ARMY"
    home, away = record.home_stats, record.away_stats
    assert home["points"] == 84 and home["first_half_points"] == 33  # the first half alone
    assert away["first_half_points"] == 18
    assert (home["fg_made"], home["fg_att"], home["three_att"], home["ft_att"]) == (29, 59, 22, 26)
    assert home["off_reb"] == 14 and away["turnovers"] == 24 and home["paint_points"] == 50
    assert home["possessions"] == pytest.approx(59 - 14 + 13 + 0.44 * 26)
    assert record.book is not None and record.book.home_spread == -44.5
    assert record.book.total == 157.5 and record.book.home_ml is None  # moneyline off
    figures = aggregate(team_games([record], record.home.team_id), "cbb")
    assert figures["ppg"] == 84 and figures["off_rating"] == pytest.approx(
        84 / home["possessions"] * 100
    )
    assert LOGS["cbb"].daily and LOGS["cbb"].half_periods == 1
    assert LOGS["cbb"].start_label == "Tip-off" and LOGS["cbb"].home_label == "home court"


def test_player_lines_are_read_for_every_sport():
    from scanner.gamelog import PlayerLine, parse_players

    nba = parse_game_summary(load_fixture("espn_nba_summary_final.json"), "nba")
    assert len(nba.players) == 27 and sum(p.played for p in nba.players) == 21
    tatum = next(p for p in nba.players if p.name == "Jayson Tatum")
    assert isinstance(tatum, PlayerLine) and tatum.team_id == nba.home.team_id
    assert tatum.position == "F" and tatum.starter is True and tatum.played
    assert tatum.stats["minutes"] == 42 and tatum.stats["points"] == 40
    assert (tatum.stats["fg_made"], tatum.stats["fg_att"], tatum.stats["ft_att"]) == (10, 20, 22)
    assert (
        tatum.stats["rebounds"] == 5 and tatum.stats["assists"] == 8 and tatum.stats["blocks"] == 1
    )
    benched = [p for p in nba.players if not p.played]
    assert len(benched) == 6 and all(p.stats == {} for p in benched)
    assert {p.team_id for p in nba.players} == {nba.home.team_id, nba.away.team_id}

    cbb = parse_game_summary(load_fixture("espn_cbb_summary_final.json"), "cbb")
    assert len(cbb.players) == 31 and sum(p.played for p in cbb.players) == 22
    assert sum(p.stats.get("points", 0) for p in cbb.players if p.team_id == cbb.home.team_id) == 84

    nhl = parse_game_summary(load_fixture("espn_nhl_summary_final.json"), "nhl")
    assert len(nhl.players) == 38 and all(p.played for p in nhl.players)
    saros = next(p for p in nhl.players if p.name == "Juuse Saros")
    assert saros.position == "G" and saros.stats == {
        "toi": 3900,
        "saves": 24,
        "shots_against": 27,
        "goals_against": 3,
    }
    skaters = [p for p in nhl.players if p.position != "G"]
    assert {p.position for p in skaters} == {"C", "LW", "RW", "D"}
    assert sum(p.stats["goals"] for p in skaters) == 6  # the shootout goal is not in play
    assert all(p.stats["toi"] and "shots" in p.stats and "pp_toi" in p.stats for p in skaters)

    nfl = parse_game_summary(load_fixture("espn_nfl_summary_final.json"), "nfl")
    assert len(nfl.players) == 60 and all(p.played and p.starter is None for p in nfl.players)
    rodgers = next(p for p in nfl.players if p.name == "Aaron Rodgers")
    assert rodgers.position is None  # the football groups carry no position
    assert rodgers.stats == {
        "completions": 22,
        "pass_att": 40,
        "pass_yards": 299,
        "pass_td": 3,
        "interceptions_thrown": 2,
    }
    # One line a player, across the groups he appears in.
    multi = [p for p in nfl.players if "rush_yards" in p.stats and "rec_yards" in p.stats]
    assert multi and all(p.stats["rush_att"] is not None for p in multi)
    receiver = max(
        (p for p in nfl.players if "rec_yards" in p.stats), key=lambda p: p.stats["rec_yards"]
    )
    assert receiver.stats["targets"] is not None and receiver.stats["receptions"] is not None
    kicker = next(p for p in nfl.players if "fg_att" in p.stats)
    assert kicker.stats["kicking_points"] is not None and "xp_att" in kicker.stats
    tackler = max(
        (p for p in nfl.players if "tackles" in p.stats), key=lambda p: p.stats["tackles"]
    )
    assert tackler.stats["tackles"] >= 5 and isinstance(tackler.stats["sacks"], int | float)

    cfb = parse_game_summary(load_fixture("espn_cfb_summary_final.json"), "cfb")
    assert len(cfb.players) == 75
    passer = max(
        (p for p in cfb.players if "pass_yards" in p.stats), key=lambda p: p.stats["pass_yards"]
    )
    assert (
        passer.stats["pass_yards"] == 216 and "targets" not in passer.stats
    )  # no targets in college

    assert parse_players({"boxscore": {}}, "nba", "1", "2") == ()
    assert parse_players({}, "mlb", "1", "2") == ()
    stray = {"boxscore": {"players": [{"team": {"id": "9"}, "statistics": []}, "junk"]}}
    assert parse_players(stray, "nba", "1", "2") == ()  # a team not in the game is skipped


def test_player_lines_are_stored_with_the_game_and_read_back_by_team():
    from scanner.diary import FOOTBALL_GAME_VERSION

    diary = Diary(":memory:")
    record = parse_game_summary(load_fixture("espn_nba_summary_final.json"), "nba")
    diary.store_football_game(record, NOW)
    assert FOOTBALL_GAME_VERSION == 4 and diary.football_games_stale("nba") == []
    rows = diary.player_games("nba")
    assert len(rows) == 27 and diary.player_game_counts() == {"nba": 1}
    tatum = next(r for r in rows if r["name"] == "Jayson Tatum")
    assert tatum["team_abbr"] == "BOS" and tatum["opponent_abbr"] == "BKN" and tatum["home"] is True
    assert tatum["season"] == 2027 and tatum["date"] == record.date.isoformat()
    assert tatum["starter"] is True and tatum["played"] is True and tatum["stats"]["points"] == 40
    benched = next(r for r in rows if not r["played"])
    assert benched["stats"] == {} and benched["starter"] is False
    assert len(diary.player_games("nba", season=2027, team_id=record.home.team_id)) == 14
    assert diary.player_games("nba", season=2026) == []
    assert len(diary.player_lines_for_game("nba", record.game_id)) == 27
    # A game stored again (a re-read) replaces its lines rather than doubling them.
    diary.store_football_game(record, NOW + timedelta(hours=1))
    assert len(diary.player_games("nba")) == 27
    # A record read back from the diary carries no lines; storing it keeps the ones held.
    diary.store_football_game(diary.football_games("nba")[0], NOW + timedelta(hours=2))
    assert len(diary.player_games("nba")) == 27
    # The team box scores read back exactly as before: players live in their own table.
    stored = diary.football_games("nba")[0]
    assert stored.players == () and stored.home_stats == record.home_stats
    # An older diary's games are stale until the re-read fills their players in.
    diary.mark_football_game_version("nba", record.game_id, 2)
    assert diary.football_games_stale("nba") == [record.game_id]


def test_refresh_writes_player_lines_for_upcoming_games_and_grades_them():
    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nba")
    diary = Diary(":memory:")
    feed = FakeDailyFeed()
    yesterday = load_fixture("espn_nba_day.json")
    feed.days[("nba", "20261027")] = yesterday
    tonight = scheduled_copy(yesterday["events"][0], "up-1", NBA_NOW + timedelta(hours=7))
    feed.days[("nba", "20261028")] = {**yesterday, "events": [tonight]}
    log = GameLog(settings, diary, feed=feed, now=lambda: NBA_NOW)
    summary = log.refresh("nba", NBA_NOW, budget=40)
    assert summary.projected == 1 and summary.player_lines > 0 and summary.player_graded == 0
    lines = diary.player_projections("nba", "up-1")
    assert len(lines) == summary.player_lines and {r["stat"] for r in lines} == {
        "points",
        "rebounds",
        "assists",
        "three_made",
    }
    assert {r["team_abbr"] for r in lines} == {"BOS", "BKN"}
    top = max((r for r in lines if r["stat"] == "points"), key=lambda r: r["mean"])
    assert top["name"] == "Jayson Tatum" and top["params"]["games"] == 4  # four finals stored
    assert top["params"]["factor"] != 1.0  # the game projection scaled it
    # Within the hour nothing is rewritten; after it, the lines are refreshed in place.
    again = log.refresh("nba", NBA_NOW + timedelta(minutes=15), budget=40)
    assert again.player_lines == 0
    assert diary.player_projection_age("nba", "up-1") == NBA_NOW
    later = log.refresh("nba", NBA_NOW + timedelta(minutes=61), budget=40)
    assert later.player_lines == len(lines)
    assert diary.player_projection_age("nba", "up-1") == NBA_NOW + timedelta(minutes=61)
    # The game lands (the same box score under its id): every line is graded.
    played = replace(
        parse_game_summary(load_fixture("espn_nba_summary_final.json"), "nba"), game_id="up-1"
    )
    assert played.players and played.game_id == "up-1"
    diary.store_football_game(played, NBA_NOW + timedelta(hours=12))
    done = log.refresh("nba", NBA_NOW + timedelta(hours=14), budget=40)
    assert done.player_graded == len(lines)
    assert all(
        r["outcome"] in ("graded", "did_not_play") for r in diary.player_projections("nba", "up-1")
    )
    assert diary.player_projection_summary()["graded"] > 0
    off = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nba", PLAYERS_ENABLED=False)
    quiet = Diary(":memory:")
    GameLog(off, quiet, feed=feed, now=lambda: NBA_NOW).refresh("nba", NBA_NOW, budget=40)
    assert quiet.player_projections("nba", "up-1") == []


def test_the_projection_takes_the_upcoming_games_weather_from_its_extras():
    import pytest

    from scanner.weather import BASELINE, GUST_TO_WIND, RAIN_BASELINE, WIND_PER_MPH

    log, diary, feed = build()
    add_upcoming(feed)
    assert log.refresh("nfl", NOW, budget=10).projected == 1
    raw = diary.projection("nfl", "upcoming-1")["projection"]["raw"]
    # The summary's 5 mph gust, outdoors: a light day, so a touch above the baseline.
    wind = 5 * GUST_TO_WIND
    assert raw["weather"]["gust"] == 5.0 and raw["weather"]["wind"] == pytest.approx(wind, abs=0.05)
    # The forecast is dry (0% rain), so the rain's baseline comes back as well.
    assert raw["weather"]["rain"] == 0.0
    assert raw["weather"]["total"] == pytest.approx(
        WIND_PER_MPH * wind - BASELINE - RAIN_BASELINE, abs=0.01
    )
    assert raw["weather"]["indoors"] is False


# -- injuries and rosters -----------------------------------------------------------------


def test_rosters_are_read_once_a_day_for_the_teams_with_a_game_coming_up(monkeypatch):
    import scanner.gamelog as gamelog_module

    log, diary, feed = build()
    add_upcoming(feed)
    summary = log.refresh("nfl", NOW, budget=0)
    rosters = [c for c in feed.calls if c[0] in ("roster", "depth_chart")]
    teams = {c[2] for c in rosters}
    assert summary.rosters == 2 and len(rosters) == 4 and len(teams) == 2
    stored = diary.roster("nfl", teams.pop())
    by_name = {r["name"]: r for r in stored}
    assert by_name["Bo Nix"]["depth_rank"] == 1 and by_name["Bo Nix"]["depth_slot"] == "QB"
    assert by_name["Tyler Badie"]["status"] == "injured_reserve"
    assert (
        by_name["Sam Ehlinger"]["depth_rank"] == 3 and by_name["Sam Ehlinger"]["group"] == "offense"
    )
    assert diary.roster_counts() == {"nfl": 2}
    # Within the day nothing is read again; after it, both teams are.
    log.refresh("nfl", NOW + timedelta(hours=12), budget=0)
    assert len([c for c in feed.calls if c[0] == "roster"]) == 2
    monkeypatch.setattr(gamelog_module, "ROSTER_FETCHES_PER_PASS", 1)
    later = log.refresh("nfl", NOW + timedelta(hours=25), budget=0)
    assert later.rosters == 1 and later.rosters_pending == 1
    assert len([c for c in feed.calls if c[0] == "roster"]) == 3
    # College has no roster to read, and the switch turns it off everywhere.
    assert log.refresh("cfb", NOW, budget=0).rosters == 0
    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nfl", ROSTERS_ENABLED=False)
    quiet_feed = FakeFeed()
    add_upcoming(quiet_feed)
    GameLog(settings, Diary(":memory:"), feed=quiet_feed, now=lambda: NOW).refresh(
        "nfl", NOW, budget=0
    )
    assert not [c for c in quiet_feed.calls if c[0] == "roster"]


def test_the_injury_report_moves_the_projection_and_drops_the_man_from_the_lines():
    log, diary, feed = build()
    add_upcoming(feed)
    raw = load_fixture("espn_nfl_summary_upcoming.json")
    depth = load_fixture("espn_nfl_depthchart.json")
    nix = next(
        a
        for chart in depth["depthchart"]
        for slot, spot in chart["positions"].items()
        if slot == "qb"
        for a in spot["athletes"]
        if a["displayName"] == "Bo Nix"
    )
    raw["injuries"][0]["injuries"].append(
        {
            "status": "Out",
            "date": "2026-11-20T22:18Z",
            "athlete": {
                "id": nix["id"],
                "displayName": "Bo Nix",
                "position": {"abbreviation": "QB"},
            },
            "details": {"type": "Knee"},
        }
    )
    feed.upcoming_summary = raw
    summary = log.refresh("nfl", NOW, budget=0)
    assert summary.projected == 1 and summary.injured == 1
    row = diary.football_upcoming_game("nfl", "upcoming-1")
    report = row["extra"]["injuries"]
    assert [e["name"] for e in report["home"]][-1] == "Bo Nix" and len(report["away"]) == 4
    projection = diary.projection("nfl", "upcoming-1")["projection"]
    listed = projection["raw"]["injuries"]
    from scanner.injuries import RULES

    quarterback = RULES["nfl"].coefficients["quarterback"]
    nix_cost = next(e for e in listed["home"] if e["name"] == "Bo Nix")
    assert nix_cost["status"] == "out" and nix_cost["cost"] == quarterback  # the starter
    assert listed["home_loss"] == quarterback and listed["margin"] == -quarterback
    # Visitors listed questionable or doubtful with no lines and no depth chart rank cost nothing.
    assert listed["away_loss"] == 0.0
    sheet = sheet_from_diary(diary, "nfl", "upcoming-1")
    assert sheet["injuries"] == report
    # The same game without the report projects 4.5 points more for the home side.
    plain_log, plain_diary, plain_feed = build()
    add_upcoming(plain_feed)
    plain_log.refresh("nfl", NOW, budget=0)
    plain = plain_diary.projection("nfl", "upcoming-1")["projection"]["raw"]
    assert projection["raw"]["margin"] == pytest.approx(plain["margin"] - quarterback)
    assert "injuries" in plain  # the roster's injured list is read even without a report
    assert plain["injuries"]["margin"] == 0.0
    off = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nfl", INJURIES_ENABLED=False)
    off_feed = FakeFeed()
    add_upcoming(off_feed)
    off_feed.upcoming_summary = raw
    off_diary = Diary(":memory:")
    GameLog(off, off_diary, feed=off_feed, now=lambda: NOW).refresh("nfl", NOW, budget=0)
    assert "injuries" not in off_diary.projection("nfl", "upcoming-1")["projection"]["raw"]


def test_hockey_reads_the_scratch_list_near_puck_drop_and_rules_the_goalie_out():
    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nhl")
    diary = Diary(":memory:")
    feed = FakeDailyFeed()
    record = parse_game_summary(load_fixture("espn_nhl_summary_final.json"), "nhl")
    for i in range(6):  # six finals for NSH and NYI, so each side's usual goalie is known
        diary.store_football_game(
            replace(record, game_id=f"g{i}", date=NBA_NOW - timedelta(days=12 - 2 * i)), NBA_NOW
        )
    yesterday = load_fixture("espn_nhl_day.json")
    event = next(e for e in yesterday["events"] if e["id"] == record.game_id)
    puck_drop = NBA_NOW + timedelta(minutes=40)
    feed.days[("nhl", "20261028")] = {
        **yesterday,
        "events": [scheduled_copy(event, "up-1", puck_drop)],
    }
    feed.league_schedule = {
        "gameWeek": [
            {
                "games": [
                    {
                        "id": 2026020999,
                        "startTimeUTC": puck_drop.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "homeTeam": {"abbrev": "NSH"},
                        "awayTeam": {"abbrev": "NYI"},
                    }
                ]
            }
        ]
    }
    log = GameLog(settings, diary, feed=feed, now=lambda: NBA_NOW)
    # Two hours out nobody asks the league; the projection has each side's one goalie.
    early = NBA_NOW - timedelta(minutes=90)
    assert log.refresh("nhl", early, budget=0).scratches == 0
    assert not [c for c in feed.calls if c[0].startswith("nhl_")]
    raw = diary.projection("nhl", "up-1")["projection"]["raw"]
    in_goal = raw["goalies"]["home"]["goalies"]
    assert [(g["name"], g["chance"]) for g in in_goal] == [("Juuse Saros", 1.0)]
    assert raw["goalies"]["margin"] == 0.0  # the usual man is the likely man
    # Forty minutes out the sheet is asked for; not posted yet, so nothing is kept.
    feed.right_rail = load_fixture("nhl_api_right_rail_early.json")
    assert log.refresh("nhl", NBA_NOW, budget=0).scratches == 0
    assert ("nhl_right_rail", "2026020999") in feed.calls
    assert "scratches" not in diary.football_upcoming_game("nhl", "up-1")["extra"]
    # Posted, with the home side's goalie scratched: he is out, and no goalie is left to rate.
    feed.right_rail = {
        "gameInfo": {
            "referees": [{"fullName": {"default": "A Referee"}}],
            "homeTeam": {
                "scratches": [
                    {"firstName": {"default": "Juuse"}, "lastName": {"default": "Saros"}},
                    {"firstName": {"default": "Not"}, "lastName": {"default": "Known"}},
                ]
            },
            "awayTeam": {"scratches": []},
        }
    }
    later = NBA_NOW + timedelta(minutes=15)
    assert log.refresh("nhl", later, budget=0).scratches == 1
    extra = diary.football_upcoming_game("nhl", "up-1")["extra"]
    assert extra["scratches"]["home"] == ["Juuse Saros", "Not Known"]
    assert extra["scratches"]["away"] == [] and extra["scratches"]["read_at"] == later.isoformat()
    raw = diary.projection("nhl", "up-1")["projection"]["raw"]
    saros = next(e for e in raw["injuries"]["home"] if e["name"] == "Juuse Saros")
    assert saros["status"] == "out" and saros["detail"] == "scratch" and saros["cost"] == 0.0
    assert raw["goalies"]["home"] is None and raw["goalies"]["away"] is not None
    # Once read it is not asked for again, and the hourly summary keeps it.
    asked = len([c for c in feed.calls if c[0] == "nhl_right_rail"])
    log.refresh("nhl", later + timedelta(minutes=10), budget=0)
    assert len([c for c in feed.calls if c[0] == "nhl_right_rail"]) == asked
    off = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nhl", SCRATCHES_ENABLED=False)
    quiet = FakeDailyFeed()
    quiet.days, quiet.league_schedule, quiet.right_rail = feed.days, feed.league_schedule, {}
    GameLog(off, Diary(":memory:"), feed=quiet, now=lambda: NBA_NOW).refresh(
        "nhl", NBA_NOW, budget=0
    )
    assert not [c for c in quiet.calls if c[0].startswith("nhl_")]


# -- the college home edge and the stand-in for a report --------------------------------------


def test_the_conference_flag_is_read_stored_and_asked_of_old_college_games_only():
    from scanner.diary import REQUIRED_GAME_VERSION

    _, _, games = parse_week_scoreboard(load_fixture("espn_cfb_week4.json"), "cfb")
    assert [g.conference_game for g in games] == [False, True, True]
    assert games[0].as_dict()["conference_game"] is False
    # A feed that does not say leaves it unknown.
    _, _, nfl = parse_week_scoreboard(load_fixture("espn_nfl_week4.json"), "nfl")
    assert all(g.conference_game is None for g in nfl) or all(
        isinstance(g.conference_game, bool) for g in nfl
    )
    record = parse_game_summary(load_fixture("espn_cfb_summary_final.json"), "cfb")
    assert record.conference_game is False
    diary = Diary(":memory:")
    diary.store_football_game(record, NOW)
    diary.store_football_game(replace(record, game_id="c", conference_game=True), NOW)
    diary.store_football_game(replace(record, game_id="u", conference_game=None), NOW)
    stored = {g.game_id: g.conference_game for g in diary.football_games("cfb")}
    assert stored == {record.game_id: False, "c": True, "u": None}
    # A college game stored by the parser before the flag is read again; a pro game is not.
    assert REQUIRED_GAME_VERSION == {"cbb": 4, "cfb": 4}
    diary.mark_football_game_version("cfb", "c", 3)
    assert diary.football_games_stale("cfb") == ["c"]
    nfl_record = parse_game_summary(load_fixture("espn_nfl_summary_final.json"), "nfl")
    diary.store_football_game(nfl_record, NOW)
    diary.mark_football_game_version("nfl", nfl_record.game_id, 3)
    assert diary.football_games_stale("nfl") == []
    diary.mark_football_game_version("nfl", nfl_record.game_id, 2)
    assert diary.football_games_stale("nfl") == [nfl_record.game_id]


def test_hockey_reads_the_reported_starting_goalie_and_takes_it_over_its_own_guess():
    import json

    settings = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nhl")
    diary = Diary(":memory:")
    feed = FakeDailyFeed()
    record = parse_game_summary(load_fixture("espn_nhl_summary_final.json"), "nhl")
    for i in range(6):
        diary.store_football_game(
            replace(record, game_id=f"g{i}", date=NBA_NOW - timedelta(days=12 - 2 * i)), NBA_NOW
        )
    yesterday = load_fixture("espn_nhl_day.json")
    event = next(e for e in yesterday["events"] if e["id"] == record.game_id)
    puck_drop = NBA_NOW + timedelta(hours=6)
    feed.days[("nhl", "20261028")] = {
        **yesterday,
        "events": [scheduled_copy(event, "up-1", puck_drop)],
    }

    def page(home_goalie, home_status, away_goalie="Semyon Varlamov", away_status=None):
        game = {
            "dateGmt": puck_drop.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "homeTeamAbbreviation": "NSH",
            "awayTeamAbbreviation": "NYI",
            "homeGoalieName": home_goalie,
            "homeNewsStrengthName": home_status,
            "homeNewsDetails": "Led the side out for warmups.",
            "homeNewsSourceName": "A Beat Writer",
            "awayGoalieName": away_goalie,
            "awayNewsStrengthName": away_status,
        }
        data = {"props": {"pageProps": {"data": [game]}}}
        return (
            '<html><script id="__NEXT_DATA__" type="application/json">'
            + json.dumps(data)
            + "</script></html>"
        )

    log = GameLog(settings, diary, feed=feed, now=lambda: NBA_NOW)
    # A man the log has never seen is confirmed for the home side: the usual goalie's
    # chance falls to the 3% the report leaves, and the new man is rated at the league's rate.
    feed.starters_page = page("Nobody Known", "Confirmed")
    summary = log.refresh("nhl", NBA_NOW, budget=0)
    assert summary.starters == 1 and feed.calls.count(("starting_goalies",)) == 1
    extra = diary.football_upcoming_game("nhl", "up-1")["extra"]
    assert extra["starters"]["home"]["name"] == "Nobody Known"
    assert extra["starters"]["home"]["status"] == "confirmed"
    assert extra["starters"]["home"]["source"] == "A Beat Writer"
    assert extra["starters"]["away"] is None  # only the site's own projection: not used
    in_goal = diary.projection("nhl", "up-1")["projection"]["raw"]["goalies"]
    home = in_goal["home"]
    assert home["reported"] == "confirmed" and in_goal["away"]["reported"] is None
    assert [(g["name"], g["chance"]) for g in home["goalies"]] == [
        ("Nobody Known", 0.97),
        ("Juuse Saros", 0.03),
    ]
    assert home["goalies"][0]["player_id"] == "name:nobody known"
    # Saros stopped 24 of 27 in the fixture, under the league's rate, so the unknown man
    # at the league's rate is an edge for the home side.
    assert home["edge"] > 0 and in_goal["margin"] == pytest.approx(home["edge"], abs=0.01)
    # Within the half hour the page is not asked for again; after it, it is, and a
    # change of report is taken up.
    log.refresh("nhl", NBA_NOW + timedelta(minutes=15), budget=0)
    assert feed.calls.count(("starting_goalies",)) == 1
    feed.starters_page = page("Juuse Saros", "Likely")
    later = NBA_NOW + timedelta(minutes=31)
    # (A goalie new to the side but in the carry-over file is known by his own id there:
    # the shipped file has last season's goalies, Saros among them.)
    from scanner import goalies as goalie_model

    assert "Juuse Saros" in goalie_model.career_names(2027).values()
    assert log.refresh("nhl", later, budget=0).starters == 1
    assert feed.calls.count(("starting_goalies",)) == 2
    home = diary.projection("nhl", "up-1")["projection"]["raw"]["goalies"]["home"]
    assert home["reported"] == "likely" and [g["chance"] for g in home["goalies"]] == [1.0]
    assert home["edge"] == 0.0  # the usual man, and nobody else on record to share with
    # The hourly summary keeps the report; a game outside the window asks for nothing.
    log.refresh("nhl", NBA_NOW + timedelta(minutes=70), budget=0)
    assert diary.football_upcoming_game("nhl", "up-1")["extra"]["starters"]["home"]["name"] == (
        "Juuse Saros"
    )
    far = GameLog(settings, Diary(":memory:"), feed=FakeDailyFeed(), now=lambda: NBA_NOW)
    far.feed.days[("nhl", "20261029")] = {
        **yesterday,
        "events": [scheduled_copy(event, "up-2", NBA_NOW + timedelta(hours=30))],
    }
    far.refresh("nhl", NBA_NOW, budget=0)
    assert ("starting_goalies",) not in far.feed.calls
    # Switched off, the page is never asked for and the guess stands.
    off = load_settings(DATABASE_PATH=":memory:", GAMELOG_SPORTS="nhl", STARTERS_ENABLED=False)
    quiet = FakeDailyFeed()
    quiet.days, quiet.starters_page = feed.days, page("Nobody Known", "Confirmed")
    GameLog(off, Diary(":memory:"), feed=quiet, now=lambda: NBA_NOW).refresh(
        "nhl", NBA_NOW, budget=0
    )
    assert ("starting_goalies",) not in quiet.calls


def _stored(diary: Diary, sport: str, fixture: str, game_id: str) -> None:
    record = parse_game_summary(load_fixture(fixture), sport)
    diary.store_football_game(replace(record, game_id=game_id), NBA_NOW)


def _line(diary: Diary, sport: str, game_id: str, n: int = 40) -> None:
    rows = [
        {
            "player_id": f"p{i}", "stat": "points", "team_id": "1", "team_abbr": "A",
            "opponent_abbr": "B", "home": True, "name": f"P{i}", "position": None,
            "kickoff": NBA_NOW, "model": "p2", "mean": 10.0, "sd": 3.0, "median": 10, "p10": 6,
            "p90": 14, "params": {}, "pmf": {str(x): 0.01 for x in range(100)},
        }
        for i in range(n)
    ]  # fmt: skip
    diary.replace_player_projections(sport, game_id, rows, NBA_NOW)


def test_only_the_chosen_sports_keep_their_players():
    settings = load_settings(DATABASE_PATH=":memory:")
    assert settings.player_sports == ("nfl", "nba")
    assert load_settings(DATABASE_PATH=":memory:", PLAYERS_ENABLED=False).player_sports == ()
    with pytest.raises(ValueError):
        load_settings(DATABASE_PATH=":memory:", PLAYER_SPORTS="nba,cricket")
    diary = Diary(":memory:")
    # What an older scanner left: every sport's box scores and lines.
    _stored(diary, "nba", "espn_nba_summary_final.json", "b1")
    _stored(diary, "nhl", "espn_nhl_summary_final.json", "h1")
    _stored(diary, "cbb", "espn_nba_summary_final.json", "c1")
    for sport in ("nba", "nhl", "cbb"):
        _line(diary, sport, "up")
    assert set(diary.player_game_counts()) == {"nba", "nhl", "cbb"}
    log = GameLog(settings, diary, now=lambda: NBA_NOW)
    summary = RefreshSummary(sport="nba")
    log._prune_players(summary)
    # College goes altogether; hockey loses its lines and keeps its box scores, which
    # the goalie and injury models read; the NBA is untouched.
    assert set(diary.player_game_counts()) == {"nba", "nhl"}
    assert diary.player_projections("cbb", "up") == [] == diary.player_projections("nhl", "up")
    assert len(diary.player_projections("nba", "up")) == 40
    assert summary.pruned > 80 and not summary.errors and log._pruned
    again = RefreshSummary(sport="nba")
    log._prune_players(again)
    assert again.pruned == 0
    # From here a college game is stored without its players.
    _stored(diary, "cbb", "espn_nba_summary_final.json", "c2")
    assert "c2" in diary.football_game_ids("cbb") and "cbb" not in diary.player_game_counts()
    assert diary.prune_players(("nba",), ("nba",), batch=7, max_batches=2)["more"] == 1


def test_removing_the_stored_players_makes_room_in_a_diary_that_is_full(tmp_path):
    import sqlite3

    diary = Diary(str(tmp_path / "diary.sqlite"))
    for i in range(12):
        _line(diary, "cbb", f"g{i}")
    _line(diary, "nba", "kept")
    pages = diary._conn.execute("PRAGMA page_count").fetchone()[0]
    diary._conn.execute(f"PRAGMA max_page_count = {pages}")  # not a page more: the disk is full
    with pytest.raises(sqlite3.OperationalError, match="full"):
        for i in range(12):
            _line(diary, "nba", f"new{i}")
    log = GameLog(load_settings(DATABASE_PATH=":memory:"), diary, now=lambda: NBA_NOW)
    summary = RefreshSummary(sport="nba")
    log._prune_players(summary)
    assert summary.pruned == 12 * 40 and not summary.errors
    for i in range(6):
        _line(diary, "nba", f"new{i}")  # the freed pages take the new lines
    assert len(diary.player_projections("nba", "new5")) == 40
    assert diary._conn.execute("PRAGMA page_count").fetchone()[0] <= pages
