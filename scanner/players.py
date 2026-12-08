"""Player projections: each player's line for an upcoming game, as a whole distribution.

What it does, in one breath. A player's rate for a stat is what he has produced
per minute (per second on the ice in hockey, per game in football, where the
box score gives no playing time), shrunk toward the league's rate for his
position while his games are few. In football a passer who started his side's
last game is rated on his starts alone, and a runner or receiver half on his
recent carries or targets. His playing time is projected from his last few
games. The game projection says how the team's scoring should differ from its
average against this opponent at this pace, and that scales the rate. The
stat is then a negative binomial around that mean: a Poisson count whose rate
is itself uncertain, with a dispersion per stat that makes a 25-point scorer
spread over the 15-to-35 range real games show, mixed over the uncertainty in
his minutes. The distribution is computed exactly for the diary (fast enough
for every player of every game each pass) and drawn 100,000 times for the
pages, from the same parameters, so the pictures are the model's own shape.

Only players who played in their team's last game are projected: a man who sat
out is most likely hurt, and the box score cannot say. Goalies are projected as
if they start. Every projected line is graded when the game lands: the miss
against the actual, whether the actual fell above the median, whether it fell
inside the 80% band, and where it fell in the distribution, so the scorecard
can say whether the bands mean what they claim. Nothing here is a
recommendation and nothing is sent or placed.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime

from scanner.config import PLAYER_MAX_PMF, PLAYER_MIN_GAMES, SIM_DRAWS

MODEL_VERSION = "p2"

# Each sport's projected stats: the box-score key, and how many players a team
# gets projected for it (the leaders by projected mean). Exposure is the stat
# the rate is per (minutes, seconds on ice); None means per game.
SPORT_STATS: dict[str, dict[str, int]] = {
    "nba": {"points": 8, "rebounds": 8, "assists": 8, "three_made": 6},
    "cbb": {"points": 7, "rebounds": 7, "assists": 5},
    "nhl": {"shots": 10, "goals": 10, "assists": 10, "saves": 1},
    "nfl": {
        "pass_yards": 1,
        "rush_yards": 2,
        "rec_yards": 4,
        "receptions": 4,
        "pass_td": 1,
        "td": 6,
        "pass_att": 1,
        "completions": 1,
        "rush_att": 2,
        "scrimmage_yards": 4,
        "fantasy_points": 6,
    },  # fmt: skip
    "cfb": {
        "pass_yards": 1,
        "rush_yards": 2,
        "rec_yards": 4,
        "receptions": 4,
        "pass_td": 1,
        "td": 6,
        "pass_att": 1,
        "completions": 1,
        "rush_att": 2,
        "scrimmage_yards": 4,
        "fantasy_points": 6,
    },  # fmt: skip
}
# A stat made of others in the box score, each part with its weight: "td" is a
# touchdown run or caught (the anytime scorer's count; a thrown one is the passer's,
# and returns are not here), scrimmage yards are run and caught together, and fantasy
# points are the usual full-point-a-catch scoring (two-point tries, returns and
# kicking are not in a player's line and are not counted).
DERIVED_STATS: dict[str, dict[str, float]] = {
    "td": {"rush_td": 1, "rec_td": 1},
    "scrimmage_yards": {"rush_yards": 1, "rec_yards": 1},
    "fantasy_points": {
        "pass_yards": 0.04,
        "pass_td": 4,
        "interceptions_thrown": -2,
        "rush_yards": 0.1,
        "rush_td": 6,
        "rec_yards": 0.1,
        "rec_td": 6,
        "receptions": 1,
        "fumbles_lost": -2,
    },
}
# The same stats as the model builds them: from its own lines for the parts, so a
# passer's starts, a runner's recent work and a scorer's shrunk rate all carry over.
# The parts that only cost points have no line and go in at the season's average.
COMPOSED_OF: dict[str, dict[str, float]] = {
    "scrimmage_yards": {"rush_yards": 1, "rec_yards": 1},
    "fantasy_points": {
        "pass_yards": 0.04,
        "pass_td": 4,
        "rush_yards": 0.1,
        "rec_yards": 0.1,
        "receptions": 1,
        "td": 6,
        "interceptions_thrown": -2,
        "fumbles_lost": -2,
    },
}


def stat_value(stats: dict, stat: str):
    """A stat from a box-score line, summing its parts where it is a derived one."""
    parts = DERIVED_STATS.get(stat)
    if parts is None:
        return stats.get(stat)
    values = [(stats.get(part), weight) for part, weight in parts.items()]
    if all(v is None for v, _ in values):
        return None
    total = sum((v or 0) * weight for v, weight in values)
    return round(total, 2) if isinstance(total, float) else total


EXPOSURE: dict[str, str | None] = {
    "nba": "minutes",
    "cbb": "minutes",
    "nhl": "toi",
    "nfl": None,
    "cfb": None,
}
EXPOSURE_CAP = {"nba": 48.0, "cbb": 40.0, "nhl": 65 * 60.0}
EXPOSURE_FLOOR_SD = {"nba": 4.0, "cbb": 4.0, "nhl": 120.0}
# Shrinkage: how much league-average play is added to a player's own before
# his rate is trusted, in exposure units (or games, for football). Fit on a sample
# of 2025-26 box scores (scripts/fit_players.py): basketball's miss is flat from
# half to double these; hockey's falls a little with more; football's falls as the
# prior lightens now that it is shrunk toward its role's rate rather than toward
# every man who touched the ball (two games: the college passing miss 77 yards
# against 80 at four, the NFL's 59 against 60).
PRIOR_EXPOSURE = {"nba": 72.0, "cbb": 60.0, "nhl": 7200.0, "nfl": 2.0, "cfb": 2.0}
# The negative binomial's dispersion per stat: variance = mean + mean² / k.
# Smaller is wider. Set by hand, then moved to what the first days of grading
# showed (7 November 2026, 3,400 lines): basketball and hockey counting stats
# were too wide (90-96% of actuals inside the 80% band), points a touch narrow
# (75%), football yards far too narrow (27-57%). A stat near zero (goals) is
# close to Poisson whatever k is. The scorecard's "inside the band" is the dial.
DISPERSION: dict[str, float] = {
    "points": 10.0,
    "rebounds": 14.0,
    "assists": 12.0,
    "three_made": 8.0,
    "shots": 16.0,
    "goals": 3.0,
    "saves": 15.0,
    "pass_yards": 5.0,
    "rush_yards": 2.5,
    "rec_yards": 2.0,
    "receptions": 8.0,
    "pass_td": 4.0,
    "td": 30.0,
    "pass_att": 30.0,
    "completions": 30.0,
    "rush_att": 8.0,
    "scrimmage_yards": 2.0,
    "fantasy_points": 4.0,
}
# Where a sport's own grading disagrees with the shared dial, its own number wins
# (fit by maximum likelihood on a sample of 2025-26 box scores, scripts/fit_players.py).
DISPERSION_BY_SPORT: dict[str, dict[str, float]] = {
    # Basketball's counting stats were too wide (87-93% inside the 80% band), its points
    # too narrow in the tails; college more so, where foul trouble and routs cut minutes.
    "nba": {"points": 6.0, "rebounds": 20.0, "assists": 20.0, "three_made": 20.0},
    "cbb": {"points": 4.0, "rebounds": 8.0, "assists": 8.0},
    "nhl": {"shots": 10.0, "assists": 20.0, "saves": 14.0},
    # Football yards are nearly as wide as they are long: a receiver's game swings by
    # about his average, so the bands at k of 2 held 70% instead of 80%.
    "nfl": {
        "pass_yards": 8.0, "rush_yards": 1.5, "rec_yards": 1.0, "receptions": 10.0, "pass_td": 30.0,
    },
    "cfb": {
        "pass_yards": 3.0, "rush_yards": 1.5, "rec_yards": 1.0, "receptions": 6.0, "pass_td": 30.0,
        "pass_att": 12.0, "completions": 12.0,  # a college passer's work swings more
    },
}  # fmt: skip
# Football yards spread with their mean, not with its square: one dispersion for every
# man gave a 110-yard receiver a band out to 300 and still caught too few of the
# fourth receiver's games (the 80% band held 71% of the bottom third of lines and 88%
# of the top). With the variance this many times the mean (k = mean / this) the band
# holds 78-83% in every third, on the 2025 and 2026 NFL and the 2026 college box scores.
VARIANCE_PER_MEAN: dict[str, dict[str, float]] = {
    "nfl": {
        "pass_yards": 23.0, "rush_yards": 23.0, "rec_yards": 30.0,
        "scrimmage_yards": 27.0, "fantasy_points": 3.5,
    },
    "cfb": {
        "pass_yards": 35.0, "rush_yards": 37.0, "rec_yards": 29.0,
        "scrimmage_yards": 27.0, "fantasy_points": 3.5,
    },
}  # fmt: skip
# A projected blowout costs the men who play most some of their minutes: in the
# sample, basketball's top-half players by playing time played 3-7% less when the
# projected margin passed nine, and the bench more. The expected playing time of a
# player at or above BLOWOUT_SHARE of the game comes down BLOWOUT_RATE for every
# point of the game's expected margin beyond BLOWOUT_FROM, up to BLOWOUT_MAX; the
# margin is the blend's, since the book's line is the better blowout forecast.
BLOWOUT_FROM = 3.0
BLOWOUT_RATE = 0.004
BLOWOUT_MAX = 0.08
BLOWOUT_SHARE = 0.6
# Which game-level factor scales a stat: the team's projected scoring against its
# average (opponent and pace together), or the game's pace alone.
TEAM_SCALED = {
    "points",
    "assists",
    "three_made",
    "shots",
    "goals",
    "pass_yards",
    "rush_yards",
    "rec_yards",
    "receptions",
    "pass_td",
    "td",
    "pass_att",
    "completions",
    "rush_att",
}
PACE_SCALED = {"rebounds"}
FACTOR_CLAMP = (0.7, 1.4)
# How much of the team factor a football stat takes, as a power. A side projected for
# 70% of its usual points does not throw for 70% of its usual yards: on the 2025 and
# 2026 NFL box scores a passer in such a game was given 175 yards and threw for 225,
# and one projected 30% up was given 278 and threw for 213. The power that misses
# least is near zero for yards and catches, nought for a passer's throws and completions
# (a side behind throws more, not less) and a little over half for touchdowns, which
# are points (scripts/fit_players.py prints it).
FACTOR_POWER: dict[str, dict[str, float]] = {
    "nfl": {
        "pass_yards": 0.15, "rush_yards": 0.2, "rec_yards": 0.15, "receptions": 0.1, "pass_td": 0.6,
        "td": 0.6, "pass_att": 0.0, "completions": 0.0, "rush_att": 0.2,
    },
    "cfb": {
        "pass_yards": 0.15, "rush_yards": 0.2, "rec_yards": 0.15, "receptions": 0.1, "pass_td": 0.6,
        "td": 0.6, "pass_att": 0.0, "completions": 0.0, "rush_att": 0.2,
    },
}  # fmt: skip
# Football's box score has no playing time, but it has the work a man was given:
# throws, carries and targets. Half of a runner's or receiver's line is his recent
# work (weighted like minutes elsewhere) times what he makes of each touch, so a man
# whose role has grown or shrunk is not held to his season's average.
FOOTBALL_VOLUME = {
    "pass_yards": "pass_att",
    "pass_td": "pass_att",
    "rush_yards": "rush_att",
    "rec_yards": "targets",
    "receptions": "targets",
    "pass_att": "pass_att",
    "completions": "pass_att",
    "rush_att": "rush_att",
}
# League touches added before a man's yield on each is trusted.
VOLUME_PRIOR = {"rush_yards": 30.0, "rec_yards": 20.0, "receptions": 20.0, "rush_att": 30.0}
VOLUME_SHARE = 0.5
# A passer who threw at least this often in a game started it (or played most of it).
# The man who started his side's last game is rated on his starts alone: the snaps a
# backup took at the end of other men's games say nothing about a game he starts, and
# counting them had such passers 43 yards light on the sample.
STARTER_ATTEMPTS = 15
# Touchdowns are too few to rate a man on his own: a season is a handful. His line is
# his carries and targets (catches where the box score has no targets, as in college),
# half the season's and half the recent, times his own scoring rate on each, shrunk
# hard toward the league's (this many league carries and targets added). On the 2025
# and 2026 NFL box scores that called a score better than his touchdowns a game did
# (log loss 0.488 against 0.514), and the college sample agreed.
TD_PRIOR = {"rush": 150.0, "catch": 80.0}
RECENT_GAMES = 5  # playing time is projected from this many recent games
RECENT_WEIGHTS = (0.35, 0.25, 0.2, 0.1, 0.1)
EXPOSURE_GRID = 15  # the mixture over playing time uses this many quantiles
GOALIE = "G"
# A man whose chance of missing the game (from the injury report) is at least this
# gets no line: out, doubtful and injured reserve. Questionable and day-to-day keep theirs.
ABSENT_FROM = 0.75


@dataclass
class PlayerSeason:
    player_id: str
    name: str
    team_id: str
    team_abbr: str
    position: str | None
    games: list[dict] = field(default_factory=list)  # oldest first, played games only
    last_team_game: str | None = None  # the team's latest game id
    played_last: bool = False

    def total(self, stat: str) -> float:
        return float(sum(stat_value(g["stats"], stat) or 0 for g in self.games))

    def exposure_total(self, key: str | None) -> float:
        if key is None:
            return float(len(self.games))
        return float(sum(g["stats"].get(key) or 0 for g in self.games))


def seasons(rows: list[dict], sport: str) -> dict[str, PlayerSeason]:
    """Every player's season from the diary's player lines, with who played his team's last game."""
    out: dict[str, PlayerSeason] = {}
    last_game: dict[str, tuple[str, str]] = {}  # team -> (date, game_id)
    for row in rows:
        key = (row["date"], row["game_id"])
        if row["team_id"] not in last_game or key > last_game[row["team_id"]]:
            last_game[row["team_id"]] = key
    for row in rows:
        season = out.get(row["player_id"])
        if season is None:
            season = PlayerSeason(
                row["player_id"], row["name"], row["team_id"], row["team_abbr"], row["position"]
            )
            out[row["player_id"]] = season
        # A traded player keeps his lines; his team is wherever he played last.
        season.team_id, season.team_abbr = row["team_id"], row["team_abbr"]
        if row["position"]:
            season.position = row["position"]
        if row["played"]:
            season.games.append(row)
    for season in out.values():
        _, game_id = last_game.get(season.team_id, (None, None))
        season.last_team_game = game_id
        season.played_last = any(g["game_id"] == game_id for g in season.games)
    return out


def _role_players(seasons_by_id: dict[str, PlayerSeason], sport: str) -> dict[str, set[str]]:
    """Per stat, the players in the role the lines are for: each team's leaders by the
    stat, as many as the sport projects a side. Football's box scores carry no playing
    time or position, so without this a starting quarterback would be shrunk toward
    the rate of every man who threw a pass, backups and trick plays included, and
    the sample showed the lines running 10 to 60 yards light."""
    out: dict[str, set[str]] = {}
    by_team: dict[str, list[PlayerSeason]] = {}
    for season in seasons_by_id.values():
        by_team.setdefault(season.team_id, []).append(season)
    for stat, count in SPORT_STATS[sport].items():
        chosen = out.setdefault(stat, set())
        for squad in by_team.values():
            ranked = sorted((s for s in squad if s.total(stat) > 0), key=lambda s: -s.total(stat))
            chosen.update(s.player_id for s in ranked[:count])
    return out


def league_rates(seasons_by_id: dict[str, PlayerSeason], sport: str) -> dict[str, dict[str, float]]:
    """Per-position (and overall, under "") rates per exposure unit for each projected stat.

    Per game (football), the rate is the role's: each team's leaders in the stat.
    """
    exposure = EXPOSURE[sport]
    roles = _role_players(seasons_by_id, sport) if exposure is None else {}
    totals: dict[str, dict[str, list[float]]] = {}
    for season in seasons_by_id.values():
        for position in ("", season.position or ""):
            bucket = totals.setdefault(position, {})
            for stat in SPORT_STATS[sport]:
                if stat == "saves" and (season.position or "") != GOALIE:
                    continue
                if stat != "saves" and (season.position or "") == GOALIE and sport == "nhl":
                    continue
                made = season.total(stat)
                if exposure is None and (made <= 0 or season.player_id not in roles[stat]):
                    continue  # per game: the league rate is the role's
                sums = bucket.setdefault(stat, [0.0, 0.0])
                sums[0] += made
                sums[1] += season.exposure_total(exposure)
    out: dict[str, dict[str, float]] = {}
    for position, stats in totals.items():
        out[position] = {
            stat: (made / played) if played > 0 else 0.0 for stat, (made, played) in stats.items()
        }
    return out


def dispersion_for(sport: str, stat: str, mean: float | None = None) -> float:
    """The stat's negative-binomial k; for football yards it grows with the line's mean."""
    per_mean = VARIANCE_PER_MEAN.get(sport, {}).get(stat)
    if per_mean and mean and mean > 0:
        return mean / per_mean
    return DISPERSION_BY_SPORT.get(sport, {}).get(stat, DISPERSION[stat])


def blowout_factor(sport: str, projection: dict | None, exposure_mu: float) -> float:
    """How much of his usual playing time a heavy-minutes player keeps in a projected rout."""
    if sport not in EXPOSURE_CAP or projection is None:
        return 1.0
    if exposure_mu < BLOWOUT_SHARE * EXPOSURE_CAP[sport]:
        return 1.0
    part = projection.get("blend") or projection.get("raw") or {}
    margin = part.get("margin")
    if margin is None:
        return 1.0
    return 1.0 - min(BLOWOUT_RATE * max(abs(float(margin)) - BLOWOUT_FROM, 0.0), BLOWOUT_MAX)


def _weighted_recent(values: list[float]) -> float:
    recent = list(reversed(values[-RECENT_GAMES:]))
    weights = RECENT_WEIGHTS[: len(recent)]
    return sum(v * w for v, w in zip(recent, weights, strict=False)) / sum(weights)


def _sd(values: list[float], floor: float) -> float:
    if len(values) < 2:
        return floor
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return max(math.sqrt(var), floor)


def exposure_projection(season: PlayerSeason, sport: str) -> tuple[float, float]:
    """(expected playing time, its spread) from the player's recent games; (1, 0) per game."""
    key = EXPOSURE[sport]
    if key is None:
        return 1.0, 0.0
    values = [float(g["stats"].get(key) or 0) for g in season.games]
    if not values:
        return 0.0, EXPOSURE_FLOOR_SD[sport]
    mu = _weighted_recent(values)
    sd = _sd(values[-10:], EXPOSURE_FLOOR_SD[sport])
    return min(mu, EXPOSURE_CAP[sport]), sd


def rate_for(
    season: PlayerSeason, stat: str, sport: str, rates: dict[str, dict[str, float]]
) -> tuple[float, float]:
    """(the player's shrunk rate per exposure unit, the league rate it was shrunk toward)."""
    league = rates.get(season.position or "", {}).get(stat)
    if league is None or league == 0.0:
        league = rates.get("", {}).get(stat, 0.0)
    prior = PRIOR_EXPOSURE[sport]
    made = season.total(stat)
    played = season.exposure_total(EXPOSURE[sport])
    return (made + prior * league) / (played + prior), league


def volume_rates(seasons_by_id: dict[str, PlayerSeason], sport: str) -> dict[str, float]:
    """Football: the league's yield per throw, carry or target among each side's leaders."""
    if EXPOSURE[sport] is not None:
        return {}
    roles = _role_players(seasons_by_id, sport)
    out = {}
    for stat in SPORT_STATS[sport]:
        if stat not in FOOTBALL_VOLUME:
            continue  # touchdowns and the composed stats have their own way
        key = FOOTBALL_VOLUME[stat]
        made = sum(s.total(stat) for s in seasons_by_id.values() if s.player_id in roles[stat])
        work = sum(s.total(key) for s in seasons_by_id.values() if s.player_id in roles[stat])
        out[stat] = made / work if work > 0 else 0.0
    return out


def football_rate(
    season: PlayerSeason,
    stat: str,
    sport: str,
    rates: dict[str, dict[str, float]],
    per_touch: dict[str, float],
) -> tuple[float, float]:
    """(a football player's expected stat a game, the league rate it was shrunk toward).

    A passer who started his side's last game is rated on his starts alone. A runner
    or receiver is half his season's average and half his recent work times his yield
    per touch. Where the box score carries no such work (no targets), the season's
    average stands.
    """
    base, league = rate_for(season, stat, sport, rates)
    key = FOOTBALL_VOLUME[stat]
    work = [float(g["stats"].get(key) or 0) for g in season.games]
    if key == "pass_att":
        last = next((g for g in season.games if g["game_id"] == season.last_team_game), None)
        starts = [g for g, w in zip(season.games, work, strict=True) if w >= STARTER_ATTEMPTS]
        if last is None or not starts or (last["stats"].get(key) or 0) < STARTER_ATTEMPTS:
            return base, league
        made = sum(float(g["stats"].get(stat) or 0) for g in starts)
        prior = PRIOR_EXPOSURE[sport]
        return (made + prior * league) / (len(starts) + prior), league
    total = sum(work)
    if total <= 0:
        return base, league
    prior = VOLUME_PRIOR[stat]
    yield_per = (season.total(stat) + prior * per_touch.get(stat, 0.0)) / (total + prior)
    by_work = _weighted_recent(work) * yield_per
    return VOLUME_SHARE * by_work + (1.0 - VOLUME_SHARE) * base, league


def touchdown_yields(seasons_by_id: dict[str, PlayerSeason], sport: str) -> dict:
    """The league's touchdowns per carry and per target (per catch without targets)."""
    if EXPOSURE[sport] is not None or "td" not in SPORT_STATS[sport]:
        return {}
    total = {
        key: sum(s.total(key) for s in seasons_by_id.values())
        for key in ("rush_td", "rec_td", "rush_att", "targets", "receptions")
    }
    catch = "targets" if total["targets"] > 0 else "receptions"
    return {
        "catch": catch,
        "rush_rate": total["rush_td"] / total["rush_att"] if total["rush_att"] else 0.0,
        "catch_rate": total["rec_td"] / total[catch] if total[catch] else 0.0,
    }


def touchdown_rate(season: PlayerSeason, yields: dict) -> tuple[float, float]:
    """(a player's expected touchdowns run or caught a game, the league's per carry)."""
    if not yields or not season.games:
        return 0.0, 0.0
    mean = 0.0
    for work_key, made_key, kind in (
        ("rush_att", "rush_td", "rush"),
        (yields["catch"], "rec_td", "catch"),
    ):
        work = [float(g["stats"].get(work_key) or 0) for g in season.games]
        total, prior = sum(work), TD_PRIOR[kind]
        per = (season.total(made_key) + prior * yields[f"{kind}_rate"]) / (total + prior)
        usual = VOLUME_SHARE * _weighted_recent(work) + (1 - VOLUME_SHARE) * total / len(work)
        mean += usual * per
    return mean, yields["rush_rate"]


def game_factors(projection: dict | None, slate: dict, records_avg: dict) -> dict[str, dict]:
    """Per side: how the team's projected scoring and the game's pace compare with the usual.

    ``records_avg`` carries each team's average points this season and the
    league's average per side; without a projection both factors are 1.
    """
    out = {}
    raw = (projection or {}).get("raw") or {}
    league = (projection or {}).get("league") or {}
    league_points = league.get("points") or records_avg.get("league")
    for side in ("home", "away"):
        team_id = slate[side]["team_id"]
        team_avg = records_avg.get(team_id)
        projected = raw.get(side)
        team = 1.0
        if projected is not None and team_avg:
            team = min(max(projected / team_avg, FACTOR_CLAMP[0]), FACTOR_CLAMP[1])
        pace = 1.0
        if raw.get("total") is not None and league_points:
            pace = min(max(raw["total"] / (2.0 * league_points), FACTOR_CLAMP[0]), FACTOR_CLAMP[1])
        out[team_id] = {"team": team, "pace": pace}
    return out


# -- the distribution ------------------------------------------------------------------------


def _nb_log_pmf(x: int, mean: float, k: float) -> float:
    if mean <= 0:
        return 0.0 if x == 0 else -math.inf
    p = k / (k + mean)
    return (
        math.lgamma(x + k)
        - math.lgamma(k)
        - math.lgamma(x + 1)
        + k * math.log(p)
        + x * math.log(1.0 - p)
    )


def _exposure_grid(mu: float, sd: float, cap: float) -> list[tuple[float, float]]:
    """(playing time, weight) at the quantiles of a normal, clipped to what a game allows."""
    if sd <= 0:
        return [(max(min(mu, cap), 0.0), 1.0)]
    from statistics import NormalDist

    dist = NormalDist(mu, sd)
    weight = 1.0 / EXPOSURE_GRID
    return [
        (max(min(dist.inv_cdf((i + 0.5) / EXPOSURE_GRID), cap), 0.0), weight)
        for i in range(EXPOSURE_GRID)
    ]


def distribution(params: dict) -> dict[int, float]:
    """The stat's probability for each value, mixed over the player's playing time."""
    rate, k, factor = params["rate"], params["k"], params["factor"]
    grid = _exposure_grid(params["exposure_mu"], params["exposure_sd"], params["exposure_cap"])
    means = [(rate * e * factor, w) for e, w in grid]
    top = max(m for m, _ in means)
    limit = int(top + 6 * math.sqrt(top + top * top / k) + 5)
    pmf: dict[int, float] = {}
    for mean, w in means:
        if mean <= 0:
            pmf[0] = pmf.get(0, 0.0) + w
            continue
        for x in range(limit + 1):
            prob = math.exp(_nb_log_pmf(x, mean, k)) * w
            if prob < PLAYER_MAX_PMF and x > mean:
                break
            pmf[x] = pmf.get(x, 0.0) + prob
    total = sum(pmf.values())
    return {x: p / total for x, p in sorted(pmf.items())}


def summarise_pmf(pmf: dict[int, float]) -> dict:
    """Mean, median, the 80% band and the spread of a distribution."""
    mean = sum(x * p for x, p in pmf.items())
    var = sum((x - mean) ** 2 * p for x, p in pmf.items())
    cumulative = 0.0
    quantiles = {}
    for x, p in pmf.items():
        cumulative += p
        for name, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
            if name not in quantiles and cumulative >= q:
                quantiles[name] = x
    return {"mean": mean, "sd": math.sqrt(var), **quantiles}


def chance_over(pmf: dict[int, float], line: float) -> dict[str, float]:
    """The share above, on and below a line (a .5 line never pushes)."""
    above = sum(p for x, p in pmf.items() if x > line)
    push = sum(p for x, p in pmf.items() if x == line)
    return {"above": above, "push": push, "below": max(1.0 - above - push, 0.0)}


def pit(pmf: dict[int, float], actual: int) -> float:
    """Where the actual fell in the distribution, half of its own bar counted: 0 low, 1 high."""
    below = sum(p for x, p in pmf.items() if x < actual)
    return below + 0.5 * pmf.get(actual, 0.0)


# -- the simulation ------------------------------------------------------------------------


def _poisson(lam: float, rng: random.Random) -> int:
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit = math.exp(-lam)
    count, product = 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def simulate_player(params: dict, draws: int = SIM_DRAWS, seed: int | None = None) -> dict:
    """Draw the player's games: playing time, then the stat as a Poisson with an uncertain rate.

    The same model as :func:`distribution`, played out rather than summed, for
    the pages' pictures. Returns the histogram and the summary the draws give.
    """
    rng = random.Random(seed)
    rate, k, factor = params["rate"], params["k"], params["factor"]
    mu, sd, cap = params["exposure_mu"], params["exposure_sd"], params["exposure_cap"]
    hist: dict[int, int] = {}
    for _ in range(draws):
        exposure = max(min(rng.gauss(mu, sd), cap), 0.0) if sd > 0 else max(min(mu, cap), 0.0)
        mean = rate * exposure * factor
        if mean <= 0:
            value = 0
        else:
            lam = rng.gammavariate(k, mean / k)
            value = _poisson(lam, rng)
        hist[value] = hist.get(value, 0) + 1
    pmf = {x: n / draws for x, n in sorted(hist.items())}
    return {"draws": draws, "seed": seed, "hist": {str(x): n for x, n in sorted(hist.items())},
            **summarise_pmf(pmf)}  # fmt: skip


# -- projecting a game ---------------------------------------------------------------------


def project_game(
    sport: str,
    slate: dict,
    kickoff: datetime,
    projection: dict | None,
    player_rows: list[dict],
    records_avg: dict,
    now: datetime,
    availability: dict[str, float] | None = None,
    starting: set[str] | None = None,
) -> list[dict]:
    """Every projected line for a game: one row per (player, stat), the leaders by mean.

    ``player_rows`` are the diary's player lines for the sport's season,
    ``records_avg`` each team's average points and the league's per side, and
    ``availability`` each listed man's chance of missing the game from the injury
    report (scanner.injuries): a man likely out gets no line, and in the sports with
    playing time his minutes go to the men who stay, in proportion to their own; a man
    in doubt keeps his line, marked with the chance. ``starting`` names the men reported
    to start (hockey's goalie): they get a line whether or not they played last time.
    """
    stats = SPORT_STATS.get(sport)
    if not stats:
        return []
    availability = availability or {}
    starting = starting or set()
    by_id = seasons(player_rows, sport)
    rates = league_rates(by_id, sport)
    per_touch = volume_rates(by_id, sport)
    td_yields = touchdown_yields(by_id, sport)
    factors = game_factors(projection, slate, records_avg)
    exposure_key = EXPOSURE[sport]
    cap = EXPOSURE_CAP.get(sport, 1.0)
    out: list[dict] = []
    for side in ("home", "away"):
        team = slate[side]
        team_id = team["team_id"]
        opponent = slate["away" if side == "home" else "home"]
        regulars = [
            s
            for s in by_id.values()
            if s.team_id == team_id
            and (s.played_last or s.player_id in starting)
            and len(s.games) >= PLAYER_MIN_GAMES
        ]
        squad = [s for s in regulars if availability.get(s.player_id, 0.0) < ABSENT_FROM]
        boost = 1.0
        if exposure_key is not None:
            absent = sum(exposure_projection(s, sport)[0] for s in regulars if s not in squad)
            staying = sum(exposure_projection(s, sport)[0] for s in squad)
            if absent > 0 and staying > 0:
                boost = 1.0 + absent / staying
        candidates: dict[str, list[dict]] = {stat: [] for stat in stats}
        for season in squad:
            is_goalie = (season.position or "") == GOALIE and sport == "nhl"
            mu, sd = exposure_projection(season, sport)
            if mu <= 0:
                continue
            rout = blowout_factor(sport, projection, mu)
            mu *= rout
            if boost > 1.0 and not is_goalie:
                mu = min(mu * boost, cap)

            def part(
                stat: str,
                season=season,
                is_goalie=is_goalie,
                own=factors[team_id],
                other=factors[opponent["team_id"]],
            ) -> tuple[float, float, float] | None:
                """(rate, league rate, factor) of one stat for this man, None for no line."""
                if stat == "td":
                    rate, league = touchdown_rate(season, td_yields)
                    if rate <= 0:
                        return None  # a man with no carry or target
                elif exposure_key is None and season.total(stat) <= 0:
                    return None  # football: only the men who have recorded the stat
                elif exposure_key is None:
                    rate, league = football_rate(season, stat, sport, rates, per_touch)
                else:
                    rate, league = rate_for(season, stat, sport, rates)
                factor = own["team"] if stat in TEAM_SCALED else 1.0
                factor **= FACTOR_POWER.get(sport, {}).get(stat, 1.0)
                if stat in PACE_SCALED:
                    factor = own["pace"]
                if is_goalie:
                    # A goalie faces the other side's shots: scale by their scoring instead.
                    factor = other["team"]
                return rate, league, factor

            for stat in stats:
                if (stat == "saves") != is_goalie:
                    continue
                if stat in COMPOSED_OF:
                    # The sum of the man's own lines for the parts, each already scaled.
                    rate = 0.0
                    for name, weight in COMPOSED_OF[stat].items():
                        if name in stats:
                            made = part(name)
                            rate += weight * made[0] * made[2] if made else 0.0
                        else:
                            rate += weight * season.total(name) / len(season.games)
                    if rate <= 0:
                        continue
                    league, factor = rates.get("", {}).get(stat, 0.0), 1.0
                else:
                    made = part(stat)
                    if made is None:
                        continue
                    rate, league, factor = made
                params = {
                    "rate": rate,
                    "league_rate": league,
                    "exposure_mu": mu,
                    "exposure_sd": sd,
                    "exposure_cap": cap,
                    "factor": factor,
                    "k": dispersion_for(sport, stat, rate * mu * factor),
                    "games": len(season.games),
                    "prior": PRIOR_EXPOSURE[sport],
                    "blowout": rout,
                    "boost": round(boost, 3),
                    "availability": availability.get(season.player_id, 0.0),
                }
                pmf = distribution(params)
                summary = summarise_pmf(pmf)
                candidates[stat].append(
                    {
                        "sport": sport,
                        "game_id": slate["game_id"],
                        "player_id": season.player_id,
                        "stat": stat,
                        "team_id": team_id,
                        "team_abbr": team["abbreviation"],
                        "opponent_abbr": opponent["abbreviation"],
                        "home": side == "home",
                        "name": season.name,
                        "position": season.position,
                        "kickoff": kickoff,
                        "model": MODEL_VERSION,
                        "params": params,
                        "pmf": {str(x): p for x, p in pmf.items()},
                        **summary,
                    }
                )
        for stat, limit in stats.items():
            ranked = sorted(candidates[stat], key=lambda r: -r["mean"])[:limit]
            out.extend(ranked)
    return out


def team_averages(records: list, sport: str) -> dict:
    """Each team's average points this season and the league's per side, for the factors."""
    points: dict[str, list[int]] = {}
    for record in records:
        points.setdefault(record.home.team_id, []).append(record.home_score)
        points.setdefault(record.away.team_id, []).append(record.away_score)
    out = {team: sum(v) / len(v) for team, v in points.items() if v}
    everything = [p for v in points.values() for p in v]
    out["league"] = sum(everything) / len(everything) if everything else None
    return out


# -- grading ---------------------------------------------------------------------------------


def grade_line(row: dict, actual: int | None) -> dict:
    """How a projected line did: None actual means the player did not play."""
    if actual is None:
        return {"outcome": "did_not_play"}
    pmf = {int(x): p for x, p in row["pmf"].items()}
    return {
        "outcome": "graded",
        "actual": actual,
        "error": actual - row["mean"],
        "abs_error": abs(actual - row["mean"]),
        "over_median": actual > row["median"],
        "on_median": actual == row["median"],
        "in_band": row["p10"] <= actual <= row["p90"],
        "pit": pit(pmf, actual),
    }


def summarise_grades(rows: list[dict]) -> dict:
    """The scorecard's numbers over graded lines: the miss, the bias and the calibration by stat."""
    graded = [r for r in rows if r.get("outcome") == "graded"]

    def tally(subset: list[dict]) -> dict:
        n = len(subset)
        if not n:
            return {"graded": 0}
        over = sum(1 for r in subset if r["over_median"])
        on = sum(1 for r in subset if r.get("on_median"))
        # A discrete stat lands on its median often (a goal line of 0 or 1 nearly
        # always), so the honest "above the median" counts those ties as half.
        deciles = [0] * 10
        for r in subset:
            deciles[min(int(r["pit"] * 10), 9)] += 1
        return {
            "graded": n,
            "mae": sum(r["abs_error"] for r in subset) / n,
            "bias": sum(r["error"] for r in subset) / n,
            "over_median": over / n,
            "on_median": on / n,
            "centred": (over + 0.5 * on) / n,
            "in_band": sum(1 for r in subset if r["in_band"]) / n,
            "pit_deciles": [d / n for d in deciles],
        }

    return {
        "projected": len(rows),
        "did_not_play": sum(1 for r in rows if r.get("outcome") == "did_not_play"),
        **tally(graded),
        "by_sport": {
            s: {
                "graded": sum(1 for r in graded if r["sport"] == s),
                "by_stat": {
                    stat: tally([r for r in graded if r["sport"] == s and r["stat"] == stat])
                    for stat in SPORT_STATS.get(s, {})
                    if any(r["sport"] == s and r["stat"] == stat for r in graded)
                },
            }
            for s in sorted({r["sport"] for r in graded})
        },
    }
