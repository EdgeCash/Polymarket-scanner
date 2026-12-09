"""Settings, read from environment variables.

Every alert threshold lives here with the default from the build brief. Only the
owner changes them, by setting the variable on the host. Secrets are ``SecretStr``
so they never appear in logs or the status page.
"""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed operating constants from the brief. These are not settings: changing them
# changes the safety rules, which the brief says needs the owner's say-so.
SCORE_STALE_SECONDS = 15.0  # a score read older than this cannot trigger an alert
PRICE_STALE_SECONDS = 5.0  # a price read older than this cannot trigger an alert
FRESHNESS_SKEW_SECONDS = 3.0  # a read stamped this far "after now" is fine: same clock
MODEL_ESPN_MAX_DISAGREEMENT = 0.05  # model and ESPN must agree within 5 cents
ESPN_MISSING_MARGIN = 0.02  # fair = model - 2 cents when ESPN has no number
DEFAULT_THETA = 0.0695  # taker fee coefficient from the fee schedule, 1 Oct 2026
CLINCHED_FAIR_PRICE = 0.995  # a clinched over is priced at 99.5 cents, not 100
KNEEL_FAIR_PRICE = 0.999  # leader has the ball and can kneel the clock out
MODEL_MAX_PRICE = 0.995  # the model alone never prices anything above 99.5 cents
NFL_TWO_MINUTE_WARNING = 120.0  # the NFL clock stops once at 2:00, like an extra timeout
KNEEL_SECONDS_PER_DOWN = 40.0  # a kneel burns a 40 second play clock
GAME_LIST_REFRESH_SECONDS = 60.0  # how often the Polymarket game list is re-read
POLYMARKET_MAX_RPS = 3.0  # the brief says under 5/s; the host's outbound IP is shared
CLINCHED_REPOLL_SECONDS = 60.0  # a clinched line is re-read at most this often
PERIOD_REPOLL_SECONDS = 120.0  # a decided quarter or half market is re-read at most this often
PERIOD_READS_PER_PASS = 3  # decided period markets read per pass, narrowest margin first
OBSERVATION_INTERVAL_SECONDS = 30.0  # one observation per game at most this often
RATE_LIMIT_BACKOFF_SECONDS = 60.0  # first pause after a 429; doubles each time
RATE_LIMIT_BACKOFF_MAX_SECONDS = 900.0  # never pause longer than 15 minutes
FEED_FAILURE_ALERT_SECONDS = 120.0  # a source failing this long sends a message
FEED_FAILURE_REPEAT_SECONDS = 900.0  # and repeats at most every 15 minutes
SOURCE_BLOCK_ALERT_SECONDS = 1800.0  # a source refusing us this long sends a message
SOURCE_BLOCK_REPEAT_SECONDS = 6 * 3600.0  # and repeats at most every six hours
WAKE_BEFORE_KICKOFF_SECONDS = 30 * 60  # the loop wakes 30 minutes before kickoff
FOLLOW_UP_SECONDS = (30, 120)  # re-read the buy price this long after an alert

LEAGUE_NAMES = ("nfl", "cfb")
# Sports the pre-game scan can cover: every ESPN scoreboard that carries a book's line.
PREGAME_SPORT_KEYS = (
    "mlb",
    "nba",
    "wnba",
    "cbb",
    "nhl",
    "nfl",
    "cfb",
    "epl",
    "mls",
    "ucl",
    "laliga",
    "bundesliga",
    "seriea",
    "ligue1",
)
PREGAME_MAX_RPS = 1.0  # the pre-game thread's own, slower request ceiling
PREGAME_GRADE_DELAY_HOURS = 3.0  # a gap is graded once the game should be over
GAMELOG_BACKFILL_PER_PASS = 40  # finished games fetched into the log per pass
GAMELOG_REQUEST_GAP_SECONDS = 0.25  # pause between ESPN summary requests
GAMELOG_UPCOMING_HOURS = 48.0  # how far ahead matchup sheets are prepared
GAMELOG_UPCOMING_REFRESH_MINUTES = (
    60.0  # how often an upcoming game's weather and venue are re-read
)
GAMELOG_SPORT_KEYS = ("nfl", "cfb", "nba", "nhl", "cbb")  # sports with a game log (gamelog.LOGS)
SIM_DRAWS = 100_000  # simulated games behind each card pick's picture
CARD_WINDOW_HOURS = 24.0  # a card covers the games that start within a day of its lock
CARD_TRUST_MIN_CLOSED = 20  # closed lines a sport needs before its record weighs the ranking
CARD_LATE_MINUTES = 30.0  # a card locked later than this after its time is marked late
PLAYER_MIN_GAMES = 2  # games a player needs before his line is projected
PLAYER_REFRESH_MINUTES = 60.0  # how often a game's player lines are projected again
PLAYER_MAX_PMF = 1e-6  # the tail of a stored distribution is cut below this probability
ROSTER_REFRESH_HOURS = 24.0  # how often a team's roster (and depth chart) is read again
ROSTER_FETCHES_PER_PASS = 12  # teams whose roster is read in one pass, nearest game first
ROSTER_SPORT_KEYS = ("nfl", "nba", "nhl")  # sports whose rosters and injury reports ESPN carries
SCRATCH_WINDOW_MINUTES = 50.0  # the NHL's scratch list is asked for this close to puck drop
STARTER_WINDOW_HOURS = 12.0  # reported starting goalies are read for games this close
STARTER_REFRESH_MINUTES = 30.0  # and the page is asked for at most this often
SECRET_FIELDS = (
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "STATUS_TOKEN",
    "POLYMARKET_KEY_ID",
    "POLYMARKET_SECRET_KEY",
    "ESPN_RELAY_KEY",
)


class Settings(BaseSettings):
    """All runtime settings. Field names match the environment variable names."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # Switches
    ALERTS_ENABLED: bool = False
    CLINCHED_OVERS_ENABLED: bool = True
    LEAGUES: str = "nfl,cfb"
    DRY_RUN: bool = False
    # Set to true once, from the host's variables page, to prove the phone is
    # reachable: one test message goes out at startup whatever ALERTS_ENABLED says.
    SEND_TEST_MESSAGE_ON_START: bool = False

    # Polling
    SCORE_POLL_SECONDS: float = Field(5, gt=0)
    PRICE_POLL_SECONDS: float = Field(3, gt=0)

    # Winner alert rules
    MAX_MINUTES_LEFT: float = Field(8, gt=0)
    MIN_FAIR: float = Field(0.93, ge=0, le=1)
    MIN_EDGE: float = Field(0.03, ge=0, le=1)
    MIN_DOLLARS_AVAILABLE: float = Field(50, ge=0)
    SCORE_COOLDOWN_SECONDS: float = Field(20, ge=0)
    REPEAT_ALERT_MINUTES: float = Field(5, ge=0)
    MAX_ALERTS_PER_DAY: int = Field(10, ge=0)
    CFB_EXTRA_MARGIN: float = Field(0.01, ge=0, le=1)

    # Clinched-over rules
    MIN_EDGE_CLINCHED: float = Field(0.02, ge=0, le=1)
    CLINCH_COOLDOWN_SECONDS: float = Field(60, ge=0)

    # Quarter and half markets whose result is already known (totals, team totals,
    # spreads). Evaluated and written to the diary whenever PERIOD_MARKETS_ENABLED
    # is on; sent to the phone only when PERIOD_ALERTS_ENABLED and ALERTS_ENABLED
    # are both on. They use the clinched-over edge and cooldown and their own
    # daily cap, so they never use up the winner alerts' cap.
    PERIOD_MARKETS_ENABLED: bool = True
    PERIOD_ALERTS_ENABLED: bool = False

    # Observation window: winner candidates with between MAX_MINUTES_LEFT and this
    # many minutes left are evaluated and recorded, never sent, so the late-game
    # filter can be judged on data. 0 turns it off. Not an alert threshold.
    OBSERVATION_MINUTES_LEFT: float = Field(15, ge=0)

    # Pre-game scan: every sport ESPN posts a book's line for, compared with
    # Polymarket's buy prices, recorded and graded, never sent. PREGAME_MIN_EDGE is
    # the recording threshold (edge after fee), not an alert threshold.
    PREGAME_ENABLED: bool = True
    PREGAME_SPORTS: str = ",".join(PREGAME_SPORT_KEYS)
    PREGAME_SCAN_MINUTES: float = Field(15, gt=0)
    PREGAME_MIN_EDGE: float = Field(0.03, ge=0, le=1)
    PREGAME_HORIZON_HOURS: float = Field(36, gt=0)

    # Game log and matchup sheets: every finished game's box score kept in the diary
    # for the sports in GAMELOG_SPORTS, and a sheet per upcoming game on the status site.
    GAMELOG_ENABLED: bool = True
    GAMELOG_SPORTS: str = ",".join(GAMELOG_SPORT_KEYS)
    # The projection model: fitted from each sport's game log every pass, written to
    # every upcoming sheet beside the book's line, graded in the diary, never sent.
    PROJECTION_ENABLED: bool = True
    # What the model would stake on Polymarket: a quarter-Kelly share of BANKROLL on
    # the blended probability against the last Polymarket price seen, after the
    # fee, when the edge clears STAKE_MIN_EDGE. Recorded and graded from day one;
    # shown on the sheet only once the model has STAKE_GATE_GAMES graded games in
    # that sport with the closing line moving its way. Never placed.
    STAKE_ENABLED: bool = True
    BANKROLL: float = Field(1000, ge=0)
    STAKE_MIN_EDGE: float = Field(0.03, ge=0, le=1)
    STAKE_KELLY_FRACTION: float = Field(0.25, gt=0, le=1)
    STAKE_MAX_SHARE: float = Field(0.05, gt=0, le=1)
    STAKE_GATE_GAMES: int = Field(50, ge=0)
    # The daily card: the model's CARD_PICKS sides with the biggest edge over the
    # book's price, chosen by a fixed rule at CARD_LOCK_TIME in CARD_TZ, locked, graded at
    # the final and shown on the public /card page with the whole record. Never sent.
    # Player lines: every leader's stat line for every upcoming game, as a whole
    # distribution, recorded and graded at the final. Never sent.
    PLAYERS_ENABLED: bool = True
    # The sports that get player lines. The others (college and hockey by default) get
    # none, and what was stored for them is removed: their lines, and their players' box
    # scores where nothing else reads them (hockey's stay for the goalie and injury
    # models). College alone was most of the diary's size.
    PLAYER_SPORTS: str = "nfl,nba"
    # Injuries and rosters: each upcoming game's injury report (read with its summary),
    # and each side's roster and depth chart (read daily) move the projection's margin
    # and drop the men listed out from the player lines. Recorded and graded with and
    # without the adjustment. College publishes no reports, so it is unmoved.
    INJURIES_ENABLED: bool = True
    ROSTERS_ENABLED: bool = True
    ROSTER_SPORTS: str = ",".join(ROSTER_SPORT_KEYS)
    # The NHL's own scratch list, read from the league's API in the last minutes before
    # a game: the men who will not dress join the injury report as out.
    SCRATCHES_ENABLED: bool = True
    # Reported NHL starting goalies (confirmed or likely), read from Daily Faceoff's
    # public page on game days: the named man replaces the goalie model's guess.
    STARTERS_ENABLED: bool = True
    CARD_ENABLED: bool = True
    CARD_PICKS: int = Field(5, ge=1, le=20)
    CARD_LOCK_TIME: str = "10:00"
    CARD_TZ: str = "America/New_York"

    # Storage, time, web
    DATABASE_PATH: str = "/data/diary.db"
    TZ: str = "America/Chicago"
    PORT: int = Field(8080, ge=1, le=65535)
    LOG_LEVEL: str = "INFO"
    # The git commit this build came from, shown on the health page so a deploy
    # can be checked from the phone. Railway sets RAILWAY_GIT_COMMIT_SHA itself.
    GIT_COMMIT: str = Field(
        "", validation_alias=AliasChoices("GIT_COMMIT", "RAILWAY_GIT_COMMIT_SHA")
    )

    # The running service's own public address (https://<domain>), for the monthly
    # cron: it runs in its own container with no diary, so it asks this one to send.
    SCANNER_URL: str | None = None

    # Secrets. Never logged, never shown.
    TELEGRAM_BOT_TOKEN: SecretStr | None = None
    TELEGRAM_CHAT_ID: SecretStr | None = None
    STATUS_TOKEN: SecretStr | None = None
    # The owner's Polymarket US API key (polymarket.us/developer). With both set the
    # scanner reads the owner's activity and the exchange's anonymous combo prints into
    # the diary (scanner/account.py); it never places, changes or cancels an order.
    POLYMARKET_KEY_ID: SecretStr | None = None
    POLYMARKET_SECRET_KEY: SecretStr | None = None
    ACCOUNT_SYNC_MINUTES: float = Field(15, gt=0)
    # ESPN refuses some hosts' networks outright. With both set, every ESPN request goes
    # through the relay in relay/ (run somewhere ESPN answers) instead of straight out.
    ESPN_RELAY_URL: str | None = None
    ESPN_RELAY_KEY: SecretStr | None = None
    # Paper trading (scanner/paper.py): follow the written rule with no money behind it.
    PAPER_ENABLED: bool = True

    @field_validator("LEAGUES")
    @classmethod
    def _check_leagues(cls, value: str) -> str:
        names = [part.strip().lower() for part in value.split(",") if part.strip()]
        unknown = [n for n in names if n not in LEAGUE_NAMES]
        if unknown:
            raise ValueError(f"unknown league(s) {unknown}; choose from {LEAGUE_NAMES}")
        if not names:
            raise ValueError("LEAGUES must name at least one league")
        return ",".join(names)

    @field_validator("PREGAME_SPORTS")
    @classmethod
    def _check_pregame_sports(cls, value: str) -> str:
        names = [part.strip().lower() for part in value.split(",") if part.strip()]
        unknown = [n for n in names if n not in PREGAME_SPORT_KEYS]
        if unknown:
            raise ValueError(
                f"unknown pre-game sport(s) {unknown}; choose from {PREGAME_SPORT_KEYS}"
            )
        return ",".join(names)

    @property
    def pregame_sports(self) -> tuple[str, ...]:
        return tuple(n for n in self.PREGAME_SPORTS.split(",") if n)

    @field_validator("GAMELOG_SPORTS")
    @classmethod
    def _check_gamelog_sports(cls, value: str) -> str:
        names = [part.strip().lower() for part in value.split(",") if part.strip()]
        unknown = [n for n in names if n not in GAMELOG_SPORT_KEYS]
        if unknown:
            raise ValueError(
                f"unknown game log sport(s) {unknown}; choose from {GAMELOG_SPORT_KEYS}"
            )
        return ",".join(names)

    @property
    def gamelog_sports(self) -> tuple[str, ...]:
        return tuple(n for n in self.GAMELOG_SPORTS.split(",") if n)

    @field_validator("PLAYER_SPORTS")
    @classmethod
    def _check_player_sports(cls, value: str) -> str:
        names = [part.strip().lower() for part in value.split(",") if part.strip()]
        unknown = [n for n in names if n not in GAMELOG_SPORT_KEYS]
        if unknown:
            raise ValueError(f"unknown player sport(s) {unknown}; choose from {GAMELOG_SPORT_KEYS}")
        return ",".join(names)

    @property
    def player_sports(self) -> tuple[str, ...]:
        """The sports whose player lines are written, graded and kept."""
        if not self.PLAYERS_ENABLED:
            return ()
        return tuple(n for n in self.PLAYER_SPORTS.split(",") if n and n in self.gamelog_sports)

    @field_validator("ROSTER_SPORTS")
    @classmethod
    def _check_roster_sports(cls, value: str) -> str:
        names = [part.strip().lower() for part in value.split(",") if part.strip()]
        unknown = [n for n in names if n not in ROSTER_SPORT_KEYS]
        if unknown:
            raise ValueError(f"unknown roster sport(s) {unknown}; choose from {ROSTER_SPORT_KEYS}")
        return ",".join(names)

    @property
    def roster_sports(self) -> tuple[str, ...]:
        if not self.ROSTERS_ENABLED:
            return ()
        return tuple(n for n in self.ROSTER_SPORTS.split(",") if n and n in self.gamelog_sports)

    @field_validator("CARD_LOCK_TIME")
    @classmethod
    def _check_card_lock_time(cls, value: str) -> str:
        from datetime import time

        try:
            hours, minutes = value.strip().split(":")
            parsed = time(int(hours), int(minutes))
        except ValueError as exc:
            raise ValueError("CARD_LOCK_TIME must be HH:MM, for example 10:00") from exc
        return parsed.strftime("%H:%M")

    @field_validator("CARD_TZ")
    @classmethod
    def _check_card_tz(cls, value: str) -> str:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"CARD_TZ {value!r} is not a known time zone") from exc
        return value

    @property
    def card_lock_time(self):
        from datetime import time

        return time.fromisoformat(self.CARD_LOCK_TIME)

    @property
    def short_commit(self) -> str:
        """The first seven characters of the build's commit, or ``unknown``."""
        commit = "".join(self.GIT_COMMIT.split())
        return commit[:7] if commit else "unknown"

    @property
    def leagues(self) -> tuple[str, ...]:
        return tuple(self.LEAGUES.split(","))

    @property
    def telegram_configured(self) -> bool:
        return bool(
            self.TELEGRAM_BOT_TOKEN
            and self.TELEGRAM_BOT_TOKEN.get_secret_value()
            and self.TELEGRAM_CHAT_ID
            and self.TELEGRAM_CHAT_ID.get_secret_value()
        )

    def redacted(self) -> dict[str, Any]:
        """Settings as a plain dict with every secret replaced by a marker."""
        out: dict[str, Any] = {}
        for name, value in self.model_dump().items():
            if isinstance(value, SecretStr):
                out[name] = "<set>" if value.get_secret_value() else "<empty>"
            elif value is None and name in SECRET_FIELDS:
                out[name] = "<not set>"
            else:
                out[name] = value
        return out


def load_settings(**overrides: Any) -> Settings:
    """Build settings from the environment, with keyword overrides for tests."""
    return Settings(**overrides)
