"""The hold-off the ESPN readers share: a refusal stops the asking, an answer restarts it."""

from __future__ import annotations

from datetime import timedelta

import httpx
import pytest

from scanner.books import SPORTS, BookFeed, BookFeedError
from scanner.feedgate import ESPN, FeedGate, FeedRefused
from scanner.gamelog import GameLogError, ScoreboardFeed
from scanner.models import League
from scanner.scores import ScoreFeed, ScoreFeedError
from tests.conftest import at


class Clock:
    def __init__(self):
        self.t = at(0)

    def now(self):
        return self.t

    def forward(self, seconds):
        self.t += timedelta(seconds=seconds)


def counting_client(statuses):
    """A client answering each request with the next status; the list of URLs it was asked."""
    asked = []

    def handler(request):
        asked.append(str(request.url))
        status = statuses[min(len(asked) - 1, len(statuses) - 1)]
        return httpx.Response(status, json={"events": []})

    return httpx.Client(transport=httpx.MockTransport(handler)), asked


def test_a_refusal_closes_the_gate_and_the_pause_doubles_up_to_an_hour():
    clock = Clock()
    gate = FeedGate("ESPN", now=clock.now)
    gate.before()  # open: nothing raised
    gate.record(403)
    with pytest.raises(FeedRefused, match="HTTP 403"):
        gate.before()
    clock.forward(299)
    with pytest.raises(FeedRefused):
        gate.before()
    clock.forward(1)
    gate.before()  # the probe goes out after five minutes
    holds = []
    for _ in range(6):
        gate.record(403)
        retry_in = (gate._retry_at - clock.t).total_seconds()
        holds.append(retry_in)
        clock.forward(retry_in)
    assert holds == [600, 1200, 2400, 3600, 3600, 3600]
    assert gate.blocked_since == at(0)  # the first refusal, however many followed


def test_an_answer_opens_the_gate_and_remembers_the_block():
    clock = Clock()
    gate = FeedGate("ESPN", now=clock.now)
    gate.record(200)
    assert gate.snapshot() is None and gate.last_block is None
    gate.record(429)
    assert gate.snapshot()["status"] == 429
    clock.forward(300)
    gate.record(200)
    assert gate.snapshot() is None and gate.blocked_since is None
    assert gate.last_block == (at(0), at(300))
    gate.record(403)  # a new block starts from the short pause again
    assert (gate._retry_at - clock.t).total_seconds() == 300


def test_a_server_error_neither_closes_nor_opens_the_gate():
    gate = FeedGate("ESPN")
    gate.record(503)
    assert gate.snapshot() is None
    gate.record(403)
    gate.record(500)
    assert gate.snapshot() is not None


def test_one_readers_refusal_stops_every_espn_reader_without_a_request():
    client, asked = counting_client([403])
    with pytest.raises(ScoreFeedError, match="403"):
        ScoreFeed(client=client).fetch(League.NFL)
    assert len(asked) == 1
    with pytest.raises(ScoreFeedError, match="not asking again"):
        ScoreFeed(client=client).fetch(League.CFB)
    with pytest.raises(BookFeedError, match="not asking again"):
        BookFeed(client=client).fetch(SPORTS["nba"], "20261204")
    slept = []
    log_feed = ScoreboardFeed(client=client, sleep=slept.append)
    for _ in range(3):
        with pytest.raises(GameLogError, match="not asking again"):
            log_feed.summary("nba", "401")
    assert len(asked) == 1  # the one refused request; nothing after it left the process
    assert slept == [] and log_feed.request_count == 0


def test_the_nhl_pages_are_still_read_while_espn_refuses():
    ESPN.record(403)
    client, asked = counting_client([200])
    feed = ScoreboardFeed(client=client, gap_seconds=0)
    assert feed.nhl_schedule("2026-12-04") == {"events": []}
    assert len(asked) == 1 and "nhle.com" in asked[0]


def test_readers_ask_again_once_espn_answers():
    client, asked = counting_client([403, 200])
    feed = ScoreFeed(client=client)
    with pytest.raises(ScoreFeedError):
        feed.fetch(League.NFL)
    ESPN._retry_at = ESPN._now()  # the pause has run out
    assert feed.fetch(League.NFL) == []
    assert ESPN.snapshot() is None
    feed.fetch(League.NFL)
    assert len(asked) == 3
