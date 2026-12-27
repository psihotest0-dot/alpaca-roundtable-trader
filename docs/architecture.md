# Architecture

Every function and class, file by file, is in [functions.md](functions.md), which is made from the code. This file says what the parts are for and how they fit together.

## Components

The system is split into the following subdomains:
- **Domain**: Core entities and models.
- **Broker**: Alpaca interactions and API integrations.
- **Data**: Market data ingestion and processing.
- **Strategy**: Trading logic and signal generation.
- **Oracle**: Optional second opinion on a signal (`APPROVE` / `VETO` / `HOLD`), behind the `OracleProvider` interface.
- **Risk**: Position sizing and entry approval (final say).
- **Execution**: The ONLY component authorized to send orders to the broker.
- **Storage**: Persistence layer (SQLite for MVP).
- **Runtime**: Application lifecycle management.
- **Observability**: Logging, metrics, and monitoring.
- **Commands**: One function for each command of the command line (`cli.py` is only the table of them).
- **Backtest**: The replay of the stored candles with the live system's own strategy, risk engine and entry plan.
- **Research**: Measurements of daily and intraday signals, and the forward records and their judges. It sends no orders.
- **Fractional**: The trial with fractional shares in the second paper account: its own loop, orders and journal.
- **Common**: Small helpers shared by the others (retries, timeouts, times, texts).

## Data Flow

```
Strategy signal -> Oracle (APPROVE / VETO / HOLD) -> Risk -> Execution -> Alpaca
```

Each arrow can stop the signal. The Oracle is optional: with `ORACLE_ENABLED=false` the signal goes straight to Risk.

## Oracle

The strategy produces a signal, the Oracle says yes, no or not now, and Risk still decides. The Oracle never proposes orders, sizes or prices.

- **Contract** (`oracle/contract.py`): `OracleProvider.evaluate(OracleRequest) -> OracleDecision`. A provider does not raise: a timeout or an unreadable reply is a `HOLD` with `failed=True`, never a veto.
- **Answers**: `APPROVE` lets the signal go on to Risk. `VETO` ends that signal for good. `HOLD` means "not now": the signal waits until it expires, and the model is asked again only when the live price has come back towards the closed bar by 0.2 % since its answer, at least 4 minutes later (`runtime/cycle.py`; the bars never change while a signal lives). A question that got no answer is put again on every tick.
- **Input** (`oracle/inputs.py`): numbers and fixed labels computed by this project (indicators of the last closed bar, the last 12 bars, the volume ratio, the live price, the account and the risk limits), and up to 5 recent news articles about the stock. The articles are the only text from the outside world, so the only place a prompt injection could ride on: `oracle/news_input.py` chooses, cleans and shortens them, and the backend puts them in the prompt as quoted data.
- **Record** (`oracle/recording.py`): every answer is stored in `oracle_decisions`. A final `APPROVE` or `VETO` is read back from the record, also after a restart, so the model is not asked twice about the same signal. `export-oracle-decisions` writes the record for the backtest replay.
- **Providers**: `NullOracle` (`ORACLE_PROVIDER=null`) approves everything. `BackendOracle` (`ORACLE_PROVIDER=backend`, `oracle/backend.py`) asks the owner's Go backend (`POST /oracle/evaluate`, bearer token), which serves the model through its Lemonade server; the bot never calls the model itself. It reads the reply strictly and turns anything outside the contract into a `HOLD` that failed, with a kind (`unavailable`, `timeout`, `unauthorized`, `bad_request`, `bad_reply`, `internal`) and never the body or the token; it does not retry (the next tick asks again) and pauses 30 s after a failure so that one outage costs a bar once.
- **Shadow mode** (`ORACLE_MODE=shadow`, the default; `oracle/shadow.py`): the wrappers are `Shadow(Recording(Backend))`. The model is asked and its real answer is recorded (with `mode`, `error_kind`, `request_id`, `model`), and the loop is told `APPROVE`. In `active` mode the verdict counts. Order inside a signal: live price, risk's first look (a refusal is recorded once and ends the signal without a question to the model), the Oracle, risk on a fresh snapshot, execution.

## Storage

- **Trading state** lives in this project's own SQLite files, migrated with Alembic: `trading.db`, and one more for each loop with an account of its own, `paper3.db` and `fractional2.db`. Only this project reads or writes them. Since 2026-11-03 they are in the Docker volume `alpaca_trader_var` (`/app/var`), the only copy; the host has none. A checked, compressed archive of each is written to `var/backups` on the PC every 6 hours.
- **The Go backend** runs in its own Docker containers (four of them) with its own SQL database. That database belongs to the backend: it is not shared with this project and is not a store for it. The two talk over HTTP only: the bot asks `POST /oracle/evaluate` (see Oracle above), and the backend's Prometheus reads the loops' `/metrics`.
- **News** (Phase 5): Alpaca's news API is refreshed every 5 minutes into the cache `var/news.db` (`data/news.py`, `storage/news.py`; two tables, no chunking). When the Oracle is on, each request carries up to 5 cleaned articles about the signal's stock, 3 from the last day and 2 from the rest of the week, each with its age (`oracle/news_input.py`) and the journal records which. Chroma and the RSS pipeline were removed on 2026-11-05.
- **Market data** (Phase 3.2): the closed candles from Alpaca (15 minutes and 1 hour) are kept in the table `market_bars` of `trading.db`. `fetch-history` fills and updates it (`data/history.py`; the price policy is in `decisions.md`) and the backtest reads it. Since 2026-12-17 the live loop reads it too (`data/live_bars.py`): each pass brings the store of its own database up to date, downloading again only the last 7 days, and reads its window of 30 days from there. `LIVE_BARS_FROM_STORE=false` brings back the download of the whole window.

## Operations (Phase 6)

Eight containers from one image, on one volume (`compose.yaml`; the commands are in `operations.md`). Four of them are loops:

- `alpaca-trader` runs the trading loop in dry-run mode. Every tick it writes a heartbeat file; every pass over a closed 15-minute bar is journalled in `audit_events` (with the account's equity), every risk decision in `risk_decisions`, every alert in `audit_events` and as a `CRITICAL` log line starting with `ALERT:`.
- `alpaca-trader-paper3` runs the same loop with real paper orders in the third paper account and with the Oracle's word counting (`paper-third-account.md`).
- `alpaca-trader-observe` puts the signals of several hundred more stocks to the Oracle and records the strategy candidates; it places no orders.
- `alpaca-trader-fractional` is the trial with fractional shares in the second paper account (`fractional-paper-trial.md`).

The other four keep the data:

- `alpaca-trader-data` keeps the candle store up to date once an hour.
- `alpaca-trader-news` keeps the news cache up to date every 5 minutes.
- `alpaca-trader-forward` updates the daily bars once an hour and records the weekly signal's picks of the evening.
- `alpaca-trader-backup` archives the databases outside Docker.

Each has a Docker healthcheck, and the four loops serve `/metrics` for Prometheus on the PC's loopback (ports 9101 to 9104). `trading_system health` judges the loop from its heartbeat (stopped ticking, unreadable market clock, no completed look-up for 20 minutes with the market open, broken signals in the last look-up). `trading_system report` is the day in numbers, built from the same records. `reconcile` and `resume-entries` compare the account with our records before a halt is lifted. The containers run as an ordinary user, and their logs are rotated.
