"""The ledger page: the owner's real results, from the activity the API key reads."""

from __future__ import annotations

import html
from datetime import UTC, datetime, timedelta

from scanner import ledger

RECENT_TICKETS = 60
RECENT_DAYS = 21  # the "lately" column of the leg tables


def _money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def _signed_money(value: float) -> str:
    cls = "good" if value > 0 else "bad" if value < 0 else ""
    return f"<span class='{cls}'>{'+' if value > 0 else ''}{_money(value)}</span>"


def _summary_row(name: str, s: dict) -> str:
    rate = f"{s['won'] / s['n']:.0%}" if s["n"] else "n/a"
    roi = "n/a" if s["roi"] is None else f"{s['roi']:+.0%}"
    return (
        f"<tr><th>{html.escape(name)}</th><td class='num'>{s['n']}</td>"
        f"<td class='num'>{s['won']} ({rate})</td><td class='num'>{_money(s['stake'])}</td>"
        f"<td class='num'>{_money(s['fees'])}</td><td class='num'>{_signed_money(s['net'])}</td>"
        f"<td class='num'>{roi}</td></tr>"
    )


def _summary_table(title: str, rows: list[tuple[str, dict]], note: str = "") -> str:
    if not rows:
        return ""
    head = (
        "<tr><th></th><th class='num'>Tickets</th><th class='num'>Won</th>"
        "<th class='num'>Staked</th><th class='num'>Fees</th><th class='num'>Net</th>"
        "<th class='num'>Return</th></tr>"
    )
    body = "".join(_summary_row(name, s) for name, s in rows)
    note = f"<p class='note'>{note}</p>" if note else ""
    return f"<h2>{html.escape(title)}</h2>{note}<table>{head}{body}</table>"


def _leg_row(name: str, s: dict | None) -> str:
    if s is None:
        return ""
    verdict = "could be chance"
    if abs(s["edge"]) >= 2 * s["noise"]:
        verdict = "<span class='ok'>beating the price</span>"
        if s["edge"] < 0:
            verdict = "<span class='bad'>losing to the price</span>"
    return (
        f"<tr><th>{html.escape(name)}</th><td class='num'>{s['n']}</td>"
        f"<td class='num'>{s['paid']:.1%}</td><td class='num'>{s['hit']:.1%}</td>"
        f"<td class='num'>{s['edge'] * 100:+.1f}</td><td>{verdict}</td></tr>"
    )


def _leg_table(title: str, rows: list[tuple[str, dict | None]]) -> str:
    body = "".join(_leg_row(name, s) for name, s in rows)
    if not body:
        return ""
    head = (
        "<tr><th></th><th class='num'>Legs</th><th class='num'>Price paid</th>"
        "<th class='num'>Won</th><th class='num'>Points over price</th><th></th></tr>"
    )
    return f"<h3>{html.escape(title)}</h3><table>{head}{body}</table>"


def _legs_section(rows: list[dict], prices: dict, now: datetime) -> str:
    legs = ledger.leg_rows(rows, lambda slug, at: prices.get((slug, at)))
    wanted = len(set(ledger.legs_wanted(rows)))
    looked_up = sum(1 for key in set(ledger.legs_wanted(rows)) if key in prices)
    if not legs:
        return (
            "<h2>Did the legs beat their price?</h2><p class='note'>Leg prices are still "
            f"being looked up ({looked_up} of {wanted}).</p>"
        )
    cutoff = (now - timedelta(days=RECENT_DAYS)).isoformat()
    lately = [leg for leg in legs if leg["bought"] >= cutoff]
    pending = (
        f" Prices looked up for {looked_up} of {wanted} legs so far." if looked_up < wanted else ""
    )
    kind = lambda leg: f"{leg['league']} {leg['type']}"  # noqa: E731
    return (
        "<h2>Did the legs beat their price?</h2>"
        "<p class='note'>Every settled combo leg, set against the price its market showed at "
        "the minute the combo was bought. A leg bought at 75% is worth buying only if legs "
        "like it win more than 75% of the time. &quot;Could be chance&quot; means the "
        f"difference is within what luck alone produces on that many legs.{pending}</p>"
        + _leg_table(
            "Overall",
            [
                ("All legs", ledger.leg_summary(legs)),
                (f"Last {RECENT_DAYS} days", ledger.leg_summary(lately)),
                (
                    f"Last {RECENT_DAYS} days, bought at 70% to 80%",
                    ledger.leg_summary([leg for leg in lately if 0.7 <= leg["paid"] < 0.8]),
                ),
                ("Same-game legs", ledger.leg_summary([leg for leg in legs if leg["same_game"]])),
            ],
        )
        + _leg_table("By kind of leg, all time", ledger.leg_groups(legs, kind, least=30))
        + _leg_table(
            f"By kind of leg, last {RECENT_DAYS} days", ledger.leg_groups(lately, kind, least=20)
        )
        + _leg_table("By price paid", sorted(ledger.leg_groups(legs, ledger.price_band, least=1)))
    )


def _ticket_rows(rows: list[dict], tags: dict[str, str], tz: str) -> str:
    out = []
    for r in rows[:RECENT_TICKETS]:
        if r["combo"]:
            lost = sum(1 for leg in r["legs"] if leg["state"] == "LOST")
            leagues = sorted({leg["league"] for leg in r["legs"] if leg["league"]})
            what = f"{len(r['legs'])}-leg combo ({', '.join(leagues[:3])})"
            if r["settled"] and not r["won"] and lost:
                what += f", {lost} leg{'s' if lost != 1 else ''} lost"
        else:
            what = " ".join(p for p in (r["title"], r["outcome"]) if p) or r["slug"]
        result = _signed_money(r["net"]) if r["settled"] else "open"
        tag = tags.get(r["slug"], "")
        buttons = "".join(
            f"<form method='post' action='/ledger/tag?slug={html.escape(r['slug'])}"
            f"&amp;tag={value}' style='display:inline'>"
            f"<button{' disabled' if tag == value else ''}>{value}</button></form> "
            for value in ("system", "gut")
        )
        out.append(
            f"<tr><td>{ledger.local_day(r, tz):%b %-d}</td><td>{html.escape(what)}</td>"
            f"<td class='num'>{_money(r['stake'])}</td><td class='num'>{result}</td>"
            f"<td>{html.escape(tag) or '&mdash;'}</td><td>{buttons}</td></tr>"
        )
    return "".join(out)


def render_ledger(
    activities: list[dict],
    prices: dict,
    tags: dict[str, str],
    tz: str,
    style: str,
    last_sync: str | None,
    now: datetime | None = None,
) -> str:
    now = now or datetime.now(UTC)
    rows = ledger.positions(activities)
    head = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Ledger</title>{style}<style>th {{ white-space: nowrap; }}</style></head>"
        "<body class='wide'><h1>Ledger</h1><p class='note'><a href='/health'>Status</a> · "
        "<a href='/scorecard'>Scorecard</a> · <a href='/paper'>Paper trades</a></p>"
    )
    if not rows:
        return (
            head + "<p class='note'>Nothing read from the account yet. This page fills in once "
            "POLYMARKET_KEY_ID and POLYMARKET_SECRET_KEY are set and the first read has run.</p>"
            "</body></html>"
        )
    settled = [r for r in rows if r["settled"]]
    total = ledger.summarise(rows)
    open_rows = [r for r in rows if not r["settled"]]
    open_note = (
        f" {len(open_rows)} open ticket{'s' if len(open_rows) != 1 else ''} "
        f"({_money(sum(r['stake'] for r in open_rows))} staked) not counted."
        if open_rows
        else ""
    )
    weeks = [(f"Week of {monday:%b %-d}", s) for monday, s in ledger.by_week(settled, tz)]
    days = [(f"{day:%a %b %-d}", s) for day, s in ledger.by_day(settled, tz)]
    sizes = [(f"{name} legs", s) for name, s in ledger.by_size(settled)]
    short = ledger.one_leg_short(rows)
    losing = sum(1 for r in settled if r["combo"] and not r["won"])
    return (
        head + "<p class='note'>Your real results, read from your Polymarket account (read-only). "
        f"Net is after fees. Last read: {html.escape(last_sync or 'not yet')}.{open_note}</p>"
        + f"<p>All time: <b>{_signed_money(total['net'])}</b> on {_money(total['stake'])} staked, "
        f"of which {_money(total['fees'])} was fees.</p>"
        + _summary_table(
            "By kind",
            [
                ("Everything", total),
                ("Combos", ledger.summarise(r for r in rows if r["combo"])),
                ("Single markets", ledger.summarise(r for r in rows if not r["combo"])),
            ],
        )
        + _summary_table(
            "System or gut",
            ledger.by_tag(settled, tags),
            "Label each ticket below as placed by the system's rules or on gut, and the two "
            "are scored apart.",
        )
        + _summary_table(
            "Combos by number of legs",
            sizes,
            f"{short} of {losing} losing combos lost by exactly one leg.",
        )
        + _summary_table("Last 14 days with a ticket", days)
        + _summary_table("By week", weeks)
        + _legs_section(rows, prices, now)
        + "<h2>Recent tickets</h2><table><tr><th>Bought</th><th>Ticket</th>"
        "<th class='num'>Staked</th><th class='num'>Net</th><th>Label</th><th></th></tr>"
        + _ticket_rows(rows, tags, tz)
        + "</table></body></html>"
    )
