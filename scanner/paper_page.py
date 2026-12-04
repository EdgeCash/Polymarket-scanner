"""The paper-trading page: the rule, what it has noted, and how that has done."""

from __future__ import annotations

import html
from datetime import datetime
from zoneinfo import ZoneInfo

from scanner import paper

SPORT_NAMES = {"nba": "NBA player props", "cbb": "College basketball totals"}
SIDE_NAMES = {
    "nba": (("yes", "Yes (reaches the line)"), ("no", "No (falls short)")),
    "cbb": (("over", "Over"), ("under", "Under")),
}


def _direction(leg: dict) -> str:
    """Which way a leg leans: yes or no for a prop; over or under (from its label, since
    either can be a total market's long side) for a total."""
    if leg["sport"] == "cbb":
        return "under" if leg["label"].startswith("Under") else "over"
    return leg["side"]


def _when(iso: str, tz: str) -> str:
    return datetime.fromisoformat(iso).astimezone(ZoneInfo(tz)).strftime("%b %-d %-I:%M %p")


def _money(value: float) -> str:
    cls = "ok" if value > 0 else "bad" if value < 0 else ""
    sign = "+" if value > 0 else "-" if value < 0 else ""
    return f"<span class='{cls}'>{sign}${abs(value):,.2f}</span>"


def _leg_line(name: str, legs: list[dict]) -> str:
    done = [leg for leg in legs if leg["state"] in ("won", "lost")]
    if not done:
        return f"<tr><th>{html.escape(name)}</th><td class='num'>0</td><td colspan='4'></td></tr>"
    n = len(done)
    paid = sum(leg["ask"] for leg in done) / n
    model = sum(leg["model"] for leg in done) / n
    hit = sum(1 for leg in done if leg["state"] == "won") / n
    return (
        f"<tr><th>{html.escape(name)}</th><td class='num'>{n}</td>"
        f"<td class='num'>{paid:.1%}</td><td class='num'>{model:.1%}</td>"
        f"<td class='num'>{hit:.1%}</td><td class='num'>{(hit - paid) * 100:+.1f}</td></tr>"
    )


def _status_note(status: dict, tz: str) -> str:
    if not status.get("last_pass"):
        return "<p class='note'>No pass has run yet.</p>"
    games, bare = status.get("games", 0), status.get("games_without_model", 0)
    note = (
        f"Last pass {html.escape(_when(status['last_pass'], tz))}: {games} game"
        f"{'s' if games != 1 else ''} starting within {paper.LOOK_AHEAD_HOURS:g} hours"
    )
    if bare:
        note += f", {bare} of them without a model line or a matched Polymarket game"
    if status.get("errors"):
        note += f". Errors: {html.escape('; '.join(status['errors']))}"
    warn = ""
    if games == 0:
        warn = (
            "<p class='bad'>The rule has nothing to work with: no upcoming NBA or college "
            "basketball game with a fresh model line is in view. The model's schedule and "
            "player lines come from ESPN, so while ESPN refuses the scanner no legs can be "
            "noted.</p>"
        )
    return f"<p class='note'>{note}.</p>{warn}"


def render_paper(legs: list[dict], tickets: list[dict], status: dict, tz: str, style: str) -> str:
    by_id = {leg["id"]: leg for leg in legs}
    settled = [t for t in tickets if t["state"] in ("won", "lost")]
    app = sum(paper.ticket_net(t["price"], t["state"] == "won", paper.APP_THETA) for t in settled)
    api = sum(paper.ticket_net(t["price"], t["state"] == "won", paper.API_THETA) for t in settled)
    won = sum(1 for t in settled if t["state"] == "won")
    ticket_rows = []
    for t in tickets[:80]:
        parts = [by_id[i] for i in t["legs"] if i in by_id]
        lines = "<br>".join(
            f"{html.escape(leg['label'])} <span class='note'>({html.escape(leg['event_slug'])}, "
            f"{leg['ask'] * 100:.0f}c, model {leg['model']:.0%}, {leg['state']})</span>"
            for leg in parts
        )
        result = t["state"]
        if t["state"] in ("won", "lost"):
            net = paper.ticket_net(t["price"], t["state"] == "won", paper.APP_THETA)
            result = f"{t['state']} {_money(net)}"
        ticket_rows.append(
            f"<tr><td>{html.escape(_when(t['created_at'], tz))}</td><td>{lines}</td>"
            f"<td class='num'>{t['price'] * 100:.1f}c</td><td class='num'>{result}</td></tr>"
        )
    open_legs = [leg for leg in legs if leg["state"] == "open"][:60]
    open_rows = "".join(
        f"<tr><td>{html.escape(_when(leg['start'], tz))}</td><td>{html.escape(leg['label'])}"
        f" <span class='note'>({html.escape(leg['event_slug'])})</span></td>"
        f"<td class='num'>{leg['ask'] * 100:.0f}c</td><td class='num'>{leg['model']:.0%}</td>"
        f"<td class='num'>{leg['gap'] * 100:+.0f}</td></tr>"
        for leg in open_legs
    )
    leg_table = (
        "<table><tr><th></th><th class='num'>Settled legs</th><th class='num'>Price</th>"
        "<th class='num'>Model said</th><th class='num'>Won</th>"
        "<th class='num'>Points over price</th></tr>"
        + _leg_line("All legs", legs)
        + "".join(
            _leg_line(SPORT_NAMES[s], [leg for leg in legs if leg["sport"] == s])
            for s in paper.SPORTS
        )
        + "".join(
            _leg_line(
                f"{SPORT_NAMES[s]}: {name}",
                [leg for leg in legs if leg["sport"] == s and _direction(leg) == side],
            )
            for s in paper.SPORTS
            for side, name in SIDE_NAMES[s]
        )
        + _leg_line("Legs that went into a ticket", [leg for leg in legs if leg["ticket_id"]])
        + "</table>"
    )
    tickets_note = (
        f"<p>{len(settled)} settled ticket{'s' if len(settled) != 1 else ''}, {won} won. At "
        f"${paper.STAKE:g} a ticket: {_money(app)} at the app's fee, {_money(api)} at the API's "
        "fee (the API figure assumes the published rebate, not yet seen on a real fill).</p>"
        if settled
        else "<p class='note'>No ticket has settled yet.</p>"
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Paper trades</title>{style}<style>th {{ white-space: nowrap; }}</style></head>"
        "<body class='wide'><h1>Paper trades</h1><p class='note'><a href='/health'>Status</a> · "
        "<a href='/ledger'>Ledger</a> · <a href='/props'>Player lines</a></p>"
        "<p class='note'>No money is placed. The scanner follows one written rule and keeps "
        "score, so the rule earns trust (or does not) before anything real rides on it.</p>"
        "<h2>The rule</h2><ul>"
        "<li>Legs: NBA player props (points, rebounds, assists, threes) and college basketball "
        "game totals.</li>"
        f"<li>A leg qualifies when Polymarket sells it at {paper.PRICE_LOW * 100:.0f}c to "
        f"{paper.PRICE_HIGH * 100:.0f}c and the model gives it at least "
        f"{paper.MIN_GAP * 100:.0f} points more than the price. One leg per player stat or "
        "game total: the line with the widest gap.</li>"
        f"<li>A ticket is {paper.MIN_LEGS} to {paper.MAX_LEGS} legs from different games "
        f"starting within {paper.TICKET_HOURS:g} hours, at most {paper.TICKETS_PER_DAY} a day, "
        "priced as its legs' prices multiplied together.</li></ul>"
        + _status_note(status or {}, tz)
        + "<h2>Legs</h2><p class='note'>Every leg the rule noted, whether or not it went into a "
        "ticket. This is the faster test: a leg is worth buying only if legs like it win more "
        "often than their price.</p>"
        + leg_table
        + "<h2>Tickets</h2>"
        + tickets_note
        + (
            "<table><tr><th>Made</th><th>Legs</th><th class='num'>Price</th>"
            "<th class='num'>Result</th></tr>" + "".join(ticket_rows) + "</table>"
            if ticket_rows
            else ""
        )
        + (
            "<h2>Open legs</h2><table><tr><th>Starts</th><th>Leg</th><th class='num'>Price</th>"
            "<th class='num'>Model</th><th class='num'>Gap</th></tr>" + open_rows + "</table>"
            if open_rows
            else ""
        )
        + "</body></html>"
    )
