from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from scanner import account
from scanner.account import AccountError, AccountReader, AccountSync, activity_key, build_sync
from scanner.config import load_settings
from scanner.diary import Diary
from scanner.web import RuntimeStatus, create_app

NOW = datetime(2026, 12, 4, 18, 0, tzinfo=UTC)


class FakeClient:
    """Stands in for the SDK client: answers from a table, records every call."""

    def __init__(self, answers):
        self.answers = answers  # (path, cursor-or-symbol) -> response
        self.calls = []

    def get(self, path, query=None, authenticated=False):
        query = query or {}
        self.calls.append((path, dict(query), authenticated))
        answer = self.answers.get((path, query.get("cursor") or query.get("symbol")))
        if isinstance(answer, Exception):
            raise answer
        return answer or {}

    def __getattr__(self, name):  # any write (post, delete, orders...) fails the test
        raise AssertionError(f"the account reader touched client.{name}")


def trade(i, at="2026-12-03T01:00:00Z"):
    return {"type": "ACTIVITY_TYPE_TRADE", "trade": {"id": f"t{i}", "createTime": at}}


def print_(i, symbol="caoc-abc", at="2026-12-03T02:00:00Z"):
    return {
        "tradeId": f"p{i}",
        "symbol": symbol,
        "price": "0.151",
        "qtyDecimal": "25",
        "aggressorSide": "BUY",
        "executedTime": at,
    }


def make_sync(answers):
    client = FakeClient(answers)
    reader = AccountReader("id", "secret", client=client, sleep=lambda s: None)
    diary = Diary(":memory:")
    return AccountSync(load_settings(), diary, reader, now=lambda: NOW), diary, client


def test_reader_only_ever_gets_the_three_read_paths():
    client = FakeClient({})
    reader = AccountReader("id", "secret", client=client, sleep=lambda s: None)
    with pytest.raises(AccountError):
        reader._get("/v1/orders", {})
    assert client.calls == []
    reader.activities()
    reader.rfq_trades()
    reader.combo("caoc-abc")
    assert [c[0] for c in client.calls] == list(account.READ_PATHS)
    assert all(c[2] for c in client.calls)  # signed


def test_sync_pages_the_activity_and_does_not_store_twice():
    acts = "/v1/portfolio/activities"
    answers = {
        (acts, None): {"activities": [trade(1), trade(2)], "nextCursor": "c2"},
        (acts, "c2"): {"activities": [trade(3)], "eof": True},
    }
    sync, diary, _ = make_sync(answers)
    first = sync.sync_once()
    assert first["activities_new"] == 3 and first["error"] is None
    assert diary.sync_state("activities_backfill") == {"done": True}
    second = sync.sync_once()
    assert second["activities_new"] == 0
    assert second["held"]["activities"] == 3
    assert len(diary.account_activities()) == 3


def test_activity_without_an_id_is_keyed_by_its_content():
    row = {"type": "ACTIVITY_TYPE_TAKER_FEE_REBATE", "amount": "0.12"}
    assert activity_key(row) == activity_key(dict(row))
    assert activity_key(row) != activity_key({**row, "amount": "0.13"})
    assert activity_key(trade(7)) == "trade:t7"
    settled = {"positionResolution": {"marketSlug": "aec-a-b", "updateTime": "t1", "market": {}}}
    resent = {
        "positionResolution": {"marketSlug": "aec-a-b", "updateTime": "t1", "market": {"x": 1}}
    }
    assert activity_key(settled) == activity_key(resent) == "resolution:aec-a-b:t1"


def test_sync_stores_combo_prints_and_their_legs():
    trades, combos = "/v1/rfqs/trades", "/v1/combos"
    legs = [{"symbol": "aec-cbb-a-b", "side": "LONG"}, {"symbol": "aec-cbb-c-d", "side": "LONG"}]
    answers = {
        (trades, None): {"trades": [print_(1), print_(2)], "cursor": "n2"},
        (trades, "n2"): {"trades": [print_(3, symbol="other-xyz")]},
        (combos, "caoc-abc"): {"combos": [{"symbol": "caoc-abc", "legs": legs}]},
        (combos, "other-xyz"): {"combos": []},
    }
    sync, diary, client = make_sync(answers)
    summary = sync.sync_once()
    assert summary["trades_new"] == 3 and summary["combos_new"] == 1
    assert diary.combos() == [{"symbol": "caoc-abc", "legs": legs}]
    assert diary.rfq_trades()[0]["price"] == 0.151
    # A symbol that turned out not to be a combo is not asked for again.
    asked = len([c for c in client.calls if c[0] == combos])
    sync.sync_once()
    assert len([c for c in client.calls if c[0] == combos]) == asked
    assert sync.last["held"] == {"activities": 0, "combo_prints": 3, "combos": 1}


def test_a_failed_read_is_reported_and_the_other_reads_still_run():
    answers = {
        ("/v1/portfolio/activities", None): RuntimeError("401 bad signature"),
        ("/v1/rfqs/trades", None): {"trades": [print_(1)]},
    }
    sync, diary, _ = make_sync(answers)
    summary = sync.sync_once()
    assert "401 bad signature" in summary["error"]
    assert summary["trades_new"] == 1


def test_no_key_no_sync():
    assert build_sync(load_settings(), Diary(":memory:")) is None
    assert build_sync(load_settings(POLYMARKET_KEY_ID="k"), Diary(":memory:")) is None


def test_keys_are_redacted():
    settings = load_settings(POLYMARKET_KEY_ID="key-id-1", POLYMARKET_SECRET_KEY="very-secret")
    shown = str(settings.redacted())
    assert "key-id-1" not in shown and "very-secret" not in shown


def test_export_needs_the_token_and_returns_the_rows():
    settings = load_settings(STATUS_TOKEN="phone-secret")
    diary = Diary(":memory:")
    diary.store_account_activity("trade:t1", "ACTIVITY_TYPE_TRADE", "2026-12-03", trade(1))
    diary.store_rfq_trade(print_(1))
    client = TestClient(create_app(settings, diary, RuntimeStatus()))
    assert client.get("/export/activities.json").status_code == 401
    got = client.get("/export/activities.json?token=phone-secret").json()
    assert got["count"] == 1 and got["rows"][0]["trade"]["id"] == "t1"
    prints = client.get("/export/combo-prints.json?token=phone-secret").json()
    assert prints["rows"][0]["symbol"] == "caoc-abc"
    assert client.get("/export/combos.json?token=phone-secret").json()["count"] == 0
    assert client.get("/export/orders.json?token=phone-secret").status_code == 404


def test_a_rate_limit_ends_the_pass():
    class RateLimitError(Exception):
        pass

    trades = "/v1/rfqs/trades"
    answers = {
        (trades, None): {"trades": [print_(1)], "cursor": "n2"},
        (trades, "n2"): RateLimitError("slow down"),
    }
    sync, diary, client = make_sync(answers)
    summary = sync.sync_once()
    assert "RateLimitError" in summary["error"] and summary["trades_new"] == 1
    assert not [c for c in client.calls if c[0] == "/v1/combos"]  # the pass stopped


def test_only_the_newest_few_pages_of_combo_prints_are_read():
    trades = "/v1/rfqs/trades"
    answers = {(trades, None): {"trades": [print_(0)], "cursor": "c1"}}
    for i in range(1, 20):
        answers[(trades, f"c{i}")] = {"trades": [print_(i)], "cursor": f"c{i + 1}"}
    sync, diary, client = make_sync(answers)
    sync.sync_once()
    assert len([c for c in client.calls if c[0] == trades]) == account.TRADE_PAGES_PER_PASS
