from __future__ import annotations

from scanner import ledger


def buy(slug, price, shares, fee, at="2026-12-03T23:16:40.05Z", intent="BUY_LONG", legs=None):
    return {
        "type": "ACTIVITY_TYPE_TRADE",
        "trade": {
            "id": f"t-{slug}-{at}-{intent}",
            "marketSlug": slug,
            "createTime": at,
            "isAggressor": True,
            "aggressorExecution": {
                "order": {"intent": f"ORDER_INTENT_{intent}", "marketMetadata": {"title": "A v B"}},
                "lastShares": str(shares),
                "lastPx": {"value": str(price)},
                "commissionNotionalCollected": {"value": str(fee)},
            },
            "comboLegDetails": legs or [],
        },
    }


def resolve(slug, base_cost, realized, legs=None, fees=0.0):
    return {
        "type": "ACTIVITY_TYPE_POSITION_RESOLUTION",
        "positionResolution": {
            "marketSlug": slug,
            "updateTime": "2026-12-04T05:50:22Z",
            "beforePosition": {
                "realized": {"value": "0"},
                "baseCost": {"value": str(base_cost)},
                "cost": {"value": str(base_cost + fees)},
                "fees": {"value": str(fees)},
                "updateTime": "2026-12-03T23:16:40Z",
            },
            "afterPosition": {"realized": {"value": str(realized)}},
            "comboLegDetails": legs or [],
        },
    }


def leg(slug, state, event, side="YES", league="CBB"):
    return {
        "slug": slug,
        "eventSlug": event,
        "eventGroupTitle": league,
        "outcomeSide": f"OUTCOME_SIDE_{side}",
        "state": f"COMBO_LEG_STATE_{state}",
    }


WON_LEGS = [
    leg("tsc-cbb-a-b-137pt5", "WON", "cbb-a-b"),
    leg("astatc-nba-c-d-pts", "WON", "nba-c-d", league="NBA"),
]
LOST_LEGS = [
    leg("tsc-cbb-a-b-137pt5", "WON", "cbb-a-b"),
    leg("asc-cfb-e-f", "LOST", "cfb-e-f", "NO", "CFB"),
]


def sample():
    # Newest first, as the API hands them over: each resolution before its trade.
    return [
        resolve("crossd-win", 20.0, 80.0, WON_LEGS),
        buy("crossd-win", 0.2, 100, 2.0, legs=WON_LEGS),
        resolve("crossd-lose", 10.0, -10.0, LOST_LEGS),
        buy("crossd-lose", 0.1, 100, 1.0, at="2026-11-25T20:00:00Z", legs=LOST_LEGS),
        resolve("aec-nfl-kc-lar", 29.5, -29.5),
        buy("aec-nfl-kc-lar", 0.705, 100, 1.8, at="2026-11-25T21:00:00Z", intent="BUY_SHORT"),
        buy("aec-nba-x-y", 0.6, 50, 0.5, at="2026-11-20T21:00:00Z", intent="SELL_LONG"),
        buy("aec-nba-x-y", 0.4, 50, 0.5, at="2026-11-20T20:00:00Z"),
        buy("aec-open", 0.5, 10, 0.1, at="2026-12-04T10:00:00Z"),
    ]


def by_slug():
    return {r["slug"]: r for r in ledger.positions(sample())}


def test_a_position_is_what_went_in_and_what_came_back():
    rows = by_slug()
    win = rows["crossd-win"]
    assert win["combo"] and win["settled"] and win["won"]
    assert (
        round(win["stake"], 2) == 22.0 and round(win["net"], 2) == 78.0
    )  # paid 20 + 2 fee, got 100
    assert round(rows["crossd-lose"]["net"], 2) == -11.0
    short = rows["aec-nfl-kc-lar"]  # bought the No side at 1 - 0.705
    assert round(short["stake"], 2) == 31.3 and round(short["net"], 2) == -31.3
    sold = rows["aec-nba-x-y"]  # bought at 40c, sold at 60c, two fees
    assert sold["settled"] and round(sold["net"], 2) == 9.0
    assert not rows["aec-open"]["settled"]


def test_the_order_of_the_rows_does_not_change_the_sums():
    forward = ledger.summarise(ledger.positions(sample()))
    backward = ledger.summarise(ledger.positions(reversed(sample())))
    assert forward["n"] == backward["n"] == 4
    assert round(forward["net"], 2) == round(backward["net"], 2) == 44.7
    assert round(forward["fees"], 2) == 5.8


def test_a_settlement_held_twice_is_counted_once():
    again = resolve("crossd-win", 20.0, 80.0, WON_LEGS)
    again["positionResolution"]["beforePosition"]["marketMetadata"] = {"title": "changed"}
    rows = {r["slug"]: r for r in ledger.positions([*sample(), again])}
    assert round(rows["crossd-win"]["net"], 2) == 78.0


def test_cuts_by_week_size_and_tag():
    rows = ledger.positions(sample())
    weeks = dict(ledger.by_week(rows, "America/Chicago"))
    assert [d.isoformat() for d in weeks] == ["2026-11-30", "2026-11-23", "2026-11-16"]
    assert weeks[next(iter(weeks))]["n"] == 1  # the open position is not counted
    assert dict(ledger.by_size(rows))["2"]["n"] == 2
    tags = dict(ledger.by_tag(rows, {"crossd-win": "system", "crossd-lose": "gut"}))
    assert tags["system"]["won"] == 1 and tags["gut"]["won"] == 0 and tags["untagged"]["n"] == 2
    assert ledger.one_leg_short(rows) == 1


def test_legs_are_set_against_the_price_shown_at_purchase():
    rows = ledger.positions(sample())
    assert ("asc-cfb-e-f", 1795636800) in ledger.legs_wanted(rows)
    shown = {"tsc-cbb-a-b-137pt5": (0.74, 0.28), "asc-cfb-e-f": (0.35, 0.67)}
    legs = ledger.leg_rows(rows, lambda slug, at: shown.get(slug))
    assert len(legs) == 3  # the NBA leg has no price, so it is left out
    no_side = next(leg for leg in legs if leg["slug"] == "asc-cfb-e-f")
    assert no_side["paid"] == 0.67 and not no_side["won"] and no_side["type"] == "spread"
    summary = ledger.leg_summary(legs)
    assert summary["n"] == 3 and round(summary["hit"], 3) == 0.667
    assert round(summary["edge"], 3) == round(2 / 3 - (0.74 + 0.74 + 0.67) / 3, 3)
    groups = dict(ledger.leg_groups(legs, lambda leg: leg["type"], least=1))
    assert groups["total"]["n"] == 2
    assert ledger.price_band(no_side) == "60% to 70%"


def test_the_ledger_page_needs_the_token_and_labels_tickets():
    from fastapi.testclient import TestClient

    from scanner.account import activity_key
    from scanner.config import load_settings
    from scanner.diary import Diary
    from scanner.web import RuntimeStatus, create_app

    diary = Diary(":memory:")
    client = TestClient(create_app(load_settings(STATUS_TOKEN="s3"), diary, RuntimeStatus()))
    assert client.get("/ledger").status_code == 401
    assert "Nothing read from the account yet" in client.get("/ledger?token=s3").text
    for row in sample():
        diary.store_account_activity(activity_key(row), row["type"], None, row)
    diary.store_leg_price("tsc-cbb-a-b-137pt5", 1796339800, 0.74, 0.28)
    page = client.get("/ledger").text  # the cookie from the first visit signs this one in
    assert "+$44.70" in page and "2-leg combo" in page and "1 open ticket" in page
    assert "Did the legs beat their price?" in page
    stranger = TestClient(create_app(load_settings(STATUS_TOKEN="s3"), diary, RuntimeStatus()))
    assert stranger.post("/ledger/tag?slug=crossd-win&tag=system").status_code == 401
    done = client.post("/ledger/tag?slug=crossd-win&tag=system", follow_redirects=False)
    assert done.status_code == 303 and diary.ticket_tags() == {"crossd-win": "system"}
    assert "<th>system</th>" in client.get("/ledger").text
    client.post("/ledger/tag?slug=crossd-win&tag=other", follow_redirects=False)
    assert diary.ticket_tags() == {}
