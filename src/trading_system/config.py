"""Every setting of the bot, read from the environment and `.env` and checked at start."""

import math
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Settings(BaseSettings):
    """The settings; a value that makes no sense stops the start."""

    alpaca_api_key: SecretStr
    alpaca_secret_key: SecretStr
    data_feed: str = "iex"
    is_paper: bool = True

    oracle_enabled: bool = False
    # null: every signal passes. backend: the second opinion comes from the Go backend's
    # POST /oracle/evaluate (oracle/backend.py); the bot never calls the model itself.
    oracle_provider: Literal["null", "backend"] = "null"
    # shadow: the model is asked and its answers are recorded, but the loop is told APPROVE
    # whatever it said, so nothing about the orders changes. active: its verdict counts.
    oracle_mode: Literal["shadow", "active"] = "shadow"
    # From a container the PC is host.docker.internal (Docker Desktop forwards it to the
    # backend, which listens on the PC's loopback only). Never a place for a key in the URL.
    oracle_backend_url: str = "http://host.docker.internal:8080"
    # The backend's ORACLE_TOKEN (at least 32 characters, or the backend does not serve the
    # route). Only in `.env` and only in the trader service of compose.yaml; never in git.
    oracle_backend_token: SecretStr = SecretStr("")
    oracle_timeout_seconds: int = Field(10, gt=0, le=120)
    # Added to the signal_id on the wire and nowhere else (oracle/backend.py). The backend caches and
    # journals by signal_id alone, not by mode: two bots asking about the same signal would share one
    # model call, the later one would be answered from the first one's cache with the first one's account
    # in the question, and the journal would hold one row, in the first one's mode. No service sets it
    # (owner, 2026-11-21, 8f64e6b): paper3 trades the same stocks as trader and shares its verdicts on
    # purpose. A caller that sets it gets questions of its own; the bot's own records keep the plain id.
    oracle_signal_id_suffix: str = ""
    # The name this program gives the backend, in a header of every question and every ping: the four
    # containers that ask share one token, and the backend's journal and its page of the state could not
    # tell them apart (2026-12-27). Not a part of the question: the model never sees it and the backend's
    # cache does not go by it. Empty: no header.
    oracle_caller_name: str = ""

    # The level of the log (DEBUG, INFO, WARNING, ERROR, CRITICAL); read by cli.main.
    log_level: str = "INFO"
    # The rotated log file of the `run` loop (cli.log_file_for). One process per file: two loops in one
    # file rotate it under each other, which the dry run and paper3 did until 2026-12-27.
    log_file: str = "var/alpaca_trading.log"
    database_url: str = "sqlite:///./var/trading.db"
    # The strategy research's own candle file (daily bars of the research universe, see
    # data/universe.py). A cache that `fetch-daily` rebuilds, kept out of trading.db so a big
    # write cannot hold up the trading loop and the backups of trading.db stay small.
    research_database_url: str = "sqlite:///./var/research.db"
    # The news kept for the Oracle and for judging it later (data/news.py): a cache that
    # `fetch-news` fills from Alpaca every few minutes, not a record, so also its own file.
    news_database_url: str = "sqlite:///./var/news.db"
    # The daily bars of the crypto research (data/crypto.py, plan section 15): a cache that
    # `fetch-crypto-daily` rebuilds, in a file of its own, NEVER in research.db: the stocks there
    # are the baseline `measure-signals` compares with, and crypto must not touch them.
    crypto_database_url: str = "sqlite:///./var/crypto.db"
    # The 15-minute and 1-hour bars of the whole observation universe (the research universe and the
    # watchlist, ~155 symbols), kept for the Oracle observer and for the hours research
    # (runtime/observe.py, research/intraday.py): a cache `fetch-observe` rebuilds, in a file of its own
    # so that ~1 million rows never weigh on trading.db or its backups.
    observe_database_url: str = "sqlite:///./var/observe.db"
    # Where the trading loop writes its pulse (see runtime/heartbeat.py); `health` reads it.
    heartbeat_path: str = "./var/heartbeat.json"
    metrics_enabled: bool = False
    metrics_host: str = "127.0.0.1"
    metrics_port: int = 9100

    timeframe_minutes: int = Field(15, gt=0)
    htf_timeframe_minutes: int = Field(60, gt=0)
    lookback_days: int = Field(30, gt=0)
    htf_lookback_days: int = Field(30, gt=0)  # was 90; same signals, a third of the fetch time
    # The live loop reads its bars from the candle store of its own database, brought up to date at
    # every pass (data/live_bars.py, 2026-12-17); false: the whole window is downloaded every pass.
    live_bars_from_store: bool = True
    # How many days of bars that store keeps: once a day the live loop deletes the older ones. 0 keeps
    # everything. The observation store (observe.db) is never pruned: the registered experiments are
    # judged on its bars.
    live_bars_keep_days: int = Field(0, ge=0)

    position_size_pct: float = Field(0.04, ge=0.0, le=1.0)
    max_open_positions: int = Field(5, gt=0)
    max_gross_exposure_pct: float = Field(0.20, ge=0.0, le=1.0)
    max_planned_risk_per_trade_pct: float = Field(0.002, ge=0.0, le=1.0)
    max_total_planned_open_risk_pct: float = Field(0.05, ge=0.0, le=1.0)
    max_daily_loss_pct: float = Field(0.02, ge=0.0, le=1.0)

    # A stop of 0 is no stop, and a target of 0 is no target: both have to be above zero.
    stop_loss_pct: float = Field(0.04, gt=0.0, le=1.0)
    take_profit_pct: float = Field(0.05, gt=0.0, le=1.0)
    # How far above the last price the entry limit sits (see risk/entry_plan.py).
    entry_limit_buffer_pct: float = Field(0.001, ge=0.0, le=0.05)
    # An entry is planned around the last trade (data/live_price.py): no entry if that trade is
    # older than this, or further from the last closed bar than this. Measured on the IEX feed
    # (2026-11-02, mid-session): most watchlist symbols trade every few seconds, the quietest
    # ones (MARA, OPEN) go 1 to 2 minutes between prints.
    live_price_max_age_seconds: int = Field(120, gt=0)
    live_price_max_deviation_pct: float = Field(0.05, ge=0.0, le=1.0)
    # A position without an active stop halts trading and raises an alarm. Closing it at market
    # is a separate, explicit choice (see ExecutionEngine.emergency_check_unprotected_positions).
    emergency_close_unprotected: bool = False
    # What stopping the system does (SIGTERM, Ctrl+C, `docker stop`). False: nothing, so a restart
    # carries on by itself. True: new entries are paused, and the next start waits for
    # `resume-entries`. `run --pause-on-exit` asks for True for one run.
    pause_on_shutdown: bool = False

    watchlist: str = (
        "AAPL,MSFT,NVDA,AMD,GOOGL,TSLA,INTC,META,AMZN,SOFI,PLTR,"
        "COIN,MSTR,SHOP,ORCL,MU,NKE,AAL,RIG,MARA,OPEN,PATH"
    )
    # A named, frozen list that REPLACES the WATCHLIST above for the loop that sets it
    # (docs/paper-third-account.md, section 6: the 55-stock portfolio of the paper3 service, made by
    # scripts/select_paper3_portfolio.py and scripts/freeze_paper3_portfolio.py). "" keeps the WATCHLIST.
    watchlist_preset: Literal["", "paper3_portfolio"] = ""

    # Journal the state of the world at every signal (docs/strategy-research-plan.md, section 16.1):
    # off by default; compose switches it on for the loops that should record it.
    signal_context_enabled: bool = False
    # The free key of finnhub.io for the earnings dates in that record (data/earnings_calendar.py). Empty:
    # they are read from Nasdaq's public page, which stopped answering in December 2026. Only in `.env`.
    finnhub_api_key: SecretStr = SecretStr("")

    # The fractional paper trial on the second account (docs/fractional-paper-trial.md). The account holds
    # a million dollars of paper money; the broker will not limit the bot, so these do: the loop works
    # with a virtual capital of the budget (moved by what the account makes or loses) and refuses any
    # single order above the ceiling.
    fractional_budget_usd: float = Field(500.0, gt=0)
    fractional_max_order_usd: float = Field(50.0, gt=0)
    # While this file exists the loop makes no new entry (it is made when a position stays unprotected).
    fractional_halt_path: str = "./var/fractional_halt"
    # Which symbols the trial trades (docs/fractional-paper-trial.md, section 5): "observation" is the
    # watchlist plus the observed stocks (without SPY); "watchlist" is the 22 of the live loop only.
    fractional_symbols: Literal["observation", "watchlist"] = "observation"
    # How a position of the trial ends (section 7): "target" is the stop and a sale by the software at
    # TAKE_PROFIT_PCT (the first run); "trailing" is a stop STOP_LOSS_PCT under the highest price, no target.
    fractional_exit: Literal["target", "trailing"] = "target"
    # The key id of the LIVE LOOP's account. The fractional loop refuses to start on that key (or when
    # this is empty): a mistake in the compose file must not let the trial place orders in the account
    # whose protection check would halt the live loop. Compose fills it from ALPACA_API_KEY.
    fractional_forbidden_key_id: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("oracle_backend_url")
    @classmethod
    def check_oracle_backend_url(cls, v: str) -> str:
        """An http(s) address with a host and nothing a secret could hide in. The trailing
        slash is dropped so that the path of a route can be appended."""
        v = v.strip()
        parts = urlsplit(v)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("ORACLE_BACKEND_URL must be an http:// or https:// address")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError(
                "ORACLE_BACKEND_URL must be a plain address: the token goes in "
                "ORACLE_BACKEND_TOKEN, not in the URL"
            )
        return v.rstrip("/")

    @field_validator("oracle_signal_id_suffix")
    @classmethod
    def check_oracle_signal_id_suffix(cls, v: str) -> str:
        """What the backend accepts in a signal_id (letters, digits, - and _, 128 at most; ours is 64
        long), and short enough to leave room for it."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{0,16}", v):
            raise ValueError(
                "ORACLE_SIGNAL_ID_SUFFIX must be at most 16 letters, digits, - or _ (the backend "
                "takes nothing else in a signal_id)"
            )
        return v

    @field_validator("oracle_caller_name")
    @classmethod
    def check_oracle_caller_name(cls, v: str) -> str:
        """What the backend takes for a name; it leaves any other out without a word."""
        if v and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", v):
            raise ValueError(
                "ORACLE_CALLER_NAME must be at most 32 small letters, digits or - (not first)"
            )
        return v

    @field_validator("log_level")
    @classmethod
    def check_log_level(cls, v: str) -> str:
        """The level in capitals, if logging knows it."""
        level = v.strip().upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
        return level

    @field_validator("is_paper")
    @classmethod
    def check_is_paper(cls, v: bool) -> bool:
        """Refuses live trading."""
        if v is False:
            raise ValueError("Live trading is not supported. IS_PAPER must be true.")
        return v

    @model_validator(mode="after")
    def check_the_settings_agree(self) -> "Settings":
        """Limits that contradict each other, found at start and not on the first signal."""
        if self.position_size_pct > self.max_gross_exposure_pct:
            raise ValueError(
                f"POSITION_SIZE_PCT ({self.position_size_pct}) is larger than "
                f"MAX_GROSS_EXPOSURE_PCT ({self.max_gross_exposure_pct}): no position could ever "
                "be opened"
            )
        if self.max_planned_risk_per_trade_pct > self.max_total_planned_open_risk_pct:
            raise ValueError(
                f"MAX_PLANNED_RISK_PER_TRADE_PCT ({self.max_planned_risk_per_trade_pct}) is larger "
                f"than MAX_TOTAL_PLANNED_OPEN_RISK_PCT ({self.max_total_planned_open_risk_pct})"
            )
        if self.fractional_max_order_usd > self.fractional_budget_usd:
            raise ValueError(
                f"FRACTIONAL_MAX_ORDER_USD ({self.fractional_max_order_usd}) is larger than "
                f"FRACTIONAL_BUDGET_USD ({self.fractional_budget_usd})"
            )
        # A bar deleted inside the window (or in the overlap an update looks at again) would be
        # downloaded and deleted again every day.
        needed = max(self.lookback_days, self.htf_lookback_days) + 10
        if 0 < self.live_bars_keep_days < needed:
            raise ValueError(
                f"LIVE_BARS_KEEP_DAYS ({self.live_bars_keep_days}) is too short: the loop reads "
                f"back {needed - 10} days, so keep at least {needed}, or 0 for everything"
            )
        # Not read yet: the 15-minute and 1-hour bars are fixed in the data layer. Another value
        # would be accepted and silently ignored, which is worse than refusing it.
        if self.timeframe_minutes != 15 or self.htf_timeframe_minutes != 60:
            raise ValueError(
                "TIMEFRAME_MINUTES must be 15 and HTF_TIMEFRAME_MINUTES 60: the bar sizes are "
                "not configurable yet"
            )
        return self

    @property
    def watchlist_symbols(self) -> list[str]:
        """The symbols the live loop trades: the named preset when one is set, else the WATCHLIST
        (validated, upper-cased and de-duplicated already)."""
        if self.watchlist_preset == "paper3_portfolio":
            from trading_system.data.paper3_portfolio import PAPER3_SYMBOLS

            return list(PAPER3_SYMBOLS)
        return [s for s in self.watchlist.split(",") if s]

    @field_validator(
        "position_size_pct",
        "max_gross_exposure_pct",
        "max_planned_risk_per_trade_pct",
        "max_total_planned_open_risk_pct",
        "max_daily_loss_pct",
        "stop_loss_pct",
        "take_profit_pct",
        "entry_limit_buffer_pct",
        "live_price_max_deviation_pct",
    )
    @classmethod
    def check_finite_pct(cls, v: float) -> float:
        """Refuses NaN and infinity."""
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Percentage must be a finite number.")
        return v

    @field_validator("watchlist")
    @classmethod
    def check_watchlist(cls, v: str) -> str:
        """The symbols in capitals, once each; only letters and digits."""
        if not v:
            return ""
        symbols = [s.strip().upper() for s in v.split(",") if s.strip()]
        valid_symbols = []
        seen = set()
        for sym in symbols:
            if not sym.isalnum():
                raise ValueError(f"Invalid symbol: {sym}")
            if sym not in seen:
                seen.add(sym)
                valid_symbols.append(sym)
        return ",".join(valid_symbols)
