# Functions and classes, file by file

This file is made from the code by `python tools/functions.py`. Do not edit it by hand: change the
docstring of the function and run the script again. What each part is for and why it is made so:
[architecture.md](architecture.md) and [decisions.md](decisions.md).

The first paragraph of each docstring is shown; the rest, the types and the defaults are in the code.

## trading_system

### [__main__.py](../src/trading_system/__main__.py)

`python -m trading_system`: runs the command line.

### [cli.py](../src/trading_system/cli.py)

The command line: `python -m trading_system <command>`. The commands are in commands/.

- `log_file_for(command)`: Only the long-running loop writes the log file. A short command (a healthcheck every minute, `status`, `report`) that also opened it would add a handler for a few seconds to a file that is being rotated under it; its output goes to the console only. A second loop on the same volume needs a LOG_FILE of its own (compose.yaml).
- `log_level()`: LOG_LEVEL from the settings. INFO when the settings cannot be read: the logger is set up before any command, also before `validate-config`, which reports what is wrong with them.
- `main(argv)`: Runs one command and returns its exit code; without one, prints the help.

### [config.py](../src/trading_system/config.py)

Every setting of the bot, read from the environment and `.env` and checked at start.

- **`Settings`**: The settings; a value that makes no sense stops the start.
  - `check_oracle_backend_url(v)`: An http(s) address with a host and nothing a secret could hide in. The trailing slash is dropped so that the path of a route can be appended.
  - `check_oracle_signal_id_suffix(v)`: What the backend accepts in a signal_id (letters, digits, - and \_, 128 at most; ours is 64 long), and short enough to leave room for it.
  - `check_oracle_caller_name(v)`: What the backend takes for a name; it leaves any other out without a word.
  - `check_log_level(v)`: The level in capitals, if logging knows it.
  - `check_is_paper(v)`: Refuses live trading.
  - `check_the_settings_agree()`: Limits that contradict each other, found at start and not on the first signal.
  - `watchlist_symbols`: The symbols the live loop trades: the named preset when one is set, else the WATCHLIST (validated, upper-cased and de-duplicated already).
  - `check_finite_pct(v)`: Refuses NaN and infinity.
  - `check_watchlist(v)`: The symbols in capitals, once each; only letters and digits.

### [config_check.py](../src/trading_system/config_check.py)

`validate-config`: is the configuration usable, judged for real (Phase 6.4).

- **`ConfigReport`**: What is wrong with the settings, and what is only worth a look.
  - `valid`: True if nothing is wrong.
- `known_names()`: Every name the settings or compose.yaml read.
- `unknown_key_warnings(env_file)`: One warning per name in the file that no setting reads. Only names are read.
- `oracle_warnings(settings)`: What is wrong with an Oracle that is switched on, said without its token: the length of the token is shown, never a character of it. Warnings, not errors: a shadow Oracle that cannot be reached costs nothing, and the bot keeps trading.
- `earnings_warnings(settings)`: A warning if the signal context is on without a key for the earnings dates.
- `check_config(env_file)`: Reads the settings as the bot would and names every problem, never the value.

## trading_system/backtest

### [backtest/analysis.py](../src/trading_system/backtest/analysis.py)

Reading a backtest result (Phase 3.4 and 3.5): what a trade is worth on average, how steady that is over time and across symbols, how it holds up under higher costs, and whether the Oracle kept us out of bad trades.

- `welch_t(first, second)`: How many standard errors apart the averages of two groups are (Welch's t, which does not assume equal spread). 0 with fewer than two values in a group. If neither group has any spread, the averages either agree (0) or differ for certain (infinity).
- `t_statistic(returns)`: The average over its standard error. Below 2 in absolute value the average cannot be told from luck. 0 when there are fewer than two values or no spread.
- **`Expectancy`**: What an average trade brings, and whether it can be told from luck.
- `expectancy(trades)`: The Expectancy of the closed trades; zeros when there are none.
- `sharpe_ratio(result)`: Mean over standard deviation of the daily returns, scaled to a year of 252 days. The risk-free rate is taken as zero. 0 with fewer than two days.
- **`SymbolRow`**: One symbol's closed trades.
- `by_symbol(result)`: One row per symbol that traded, best money result first.
- **`PeriodRow`**: One stretch of days of the replay: the account's change and the trades closed in it.
- `by_period(result, periods)`: The replay cut into `periods` consecutive stretches of equal length (in trading days), each with its own result. Parameters are the same throughout, so a result that holds in every stretch is steadier evidence than the same total made in one.
- **`CostRow`**: The result of the same replay at one slippage.
- `cost_sweep(settings, bt_config, df_15m, df_1h, strategy, slippage_levels, atr_exit)`: The same replay at several levels of slippage per side. Costs are the most certain thing a backtest knows about the future, so a result that disappears at twice the assumed cost is not a result.
- **`GroupStats`**: A group of trades: how many, the average, the share won, the t statistic.
- `_group(pcts)`: The GroupStats of these returns; zeros for an empty list.
- **`OracleValue`**: The trades the Oracle let through against the signals it did not, played out as shadow trades.
- `oracle_value(result)`: None if there were no shadow trades (no Oracle replayed, or it approved everything).
- `format_analysis(result, periods, symbols)`: The analysis of a replay as text, cut into `periods` stretches of days.
- `format_cost_sweep(rows)`: The replays at higher slippage as a table.
- `format_oracle_value(value)`: The Oracle's worth as text; the verdict needs a t of 2.

### [backtest/comparison.py](../src/trading_system/backtest/comparison.py)

Several strategies, the same data, the same costs and the same risk engine, side by side.

- **`ComparisonRow`**: One strategy's line in the comparison.
- `compare_strategies(settings, bt_config, df_15m, df_1h, names)`: Replays each named strategy over the same candles and costs; an unknown name raises ValueError.
- `format_comparison(rows)`: The comparison as a table, one strategy a line.

### [backtest/engine.py](../src/trading_system/backtest/engine.py)

The replay of stored candles through the strategy, the risk engine and the bracket's exits.

- **`ReplayOracleError`**: The `--replay-oracle` file is missing, unreadable or holds no usable decisions.
- **`BacktestEngine`**: One replay, bar by bar, with the live loop's order of decisions.
  - `__init__(settings, bt_config, df_15m, df_1h, prefilter, strategy, atr_exit)`: `strategy`: what produces the signals; by default the one the live loop runs.
  - `_clock()`: The time of the decision being replayed: the risk engine's clock.
  - `_load_replay_oracle(path)`: Read the decisions of `export-oracle-decisions`: signal id -> an entry with a true or false `approved` (or, in older files, the bare true or false).
  - `run()`: Replays every 15-minute bar in order and returns the result.
  - `_start_day_if_new(current_time)`: At the first bar of a New York day, notes the equity the daily loss is measured from.
  - `_look_for_entries(current_time)`: Decides on the signals of the bar that has just closed: the replayed Oracle, risk, entry.
  - `_prepare()`: Brings every symbol's bars into one shape (sorted, one row per instant, UTC) and, if the prefilter is on, marks the bars where a signal is possible at all.
  - `_may_signal(symbol, current_time)`: Whether the last bar closed by `current_time` could be a signal bar for `symbol`.
  - `_strategy_inputs(current_time)`: What the strategy is shown at `current_time`: for each symbol the bars of the live loop's window (LOOKBACK_DAYS of 15-minute bars, HTF_LOOKBACK_DAYS of 1-hour bars) that started before now. Nothing from the future, and no more history than the live loop has.
  - `_window(frame, current_time, span)`: The bars of `span` before `current_time`, without the one that starts at it.
  - `_apply_oracle(sig)`: True if the replayed Oracle approved the signal or there is no replay file; a signal missing from the file is not approved.
  - `_bars_before(symbol, moment)`: The bars of `symbol` that had closed by `moment`, or None if there are none.
  - `_account_at(current_time)`: The account as the risk engine sees it at the decision: positions marked at the last closed bar (what was known then, not the close of the bar being replayed).
  - `_entry_price(symbol, current_time)`: The price an entry at `current_time` would be planned around: the first print of the bar that just started, through the same freshness and distance check as the live price. (price, "") or (None, why not).
  - `_exit_settings(symbol, current_time)`: The settings an entry's plan is built from: the live ones, or, with an ATR exit, a copy whose stop and target percentages are the ATR ones of this signal (the ATR of the live window of bars up to the signal bar). (None, why) when there is no ATR.
  - `_shadow(sig, current_time)`: Plays out a signal the Oracle did not approve, as if it had been traded (Phase 3.5).
  - `_enter(sig, current_time)`: One signal through the live price check, the real risk engine, and a fill.
  - `_process_bar_executions(current_time)`: Closes the positions whose stop or target the bar reached; regular session only.
  - `_calculate_equity(current_time)`: Cash plus the positions at their last known close.
  - `_generate_report()`: The result of the whole replay, open positions valued at the last close.

### [backtest/exits.py](../src/trading_system/backtest/exits.py)

How a bar closes a long position: the one rule, used by real and by shadow trades.

- `resolve_exit(open_px, high, low, stop_loss, take_profit)`: (reason, price before slippage) if this bar hits the stop or the target, else None.

### [backtest/loader.py](../src/trading_system/backtest/loader.py)

The stored candles as the backtest wants them.

- **`NoStoredCandles`**: The database has no candles for the watchlist in the window.
- `load_candles(settings, days, now)`: (15-minute frames, 1-hour frames) of the last `days` days, for the watchlist symbols that have both.

### [backtest/models.py](../src/trading_system/backtest/models.py)

What a backtest is given and what it returns.

- **`BacktestConfig`**: The money and the costs of a replay, and the Oracle decisions to replay.
- **`BacktestTrade`**: One trade of the replay, from entry to exit.
- **`ShadowTrade`**: A signal the Oracle did not approve, played out as if it had been traded (Phase 3.5). Not part of the account: it never took cash or a place.
- **`BacktestPosition`**: A position the replay holds, with the levels that close it.
- **`BacktestResult`**: The outcome of a replay: the money, the trades and the signals that did not trade.
  - `daily_returns()`: (day, change of the equity over that day as a fraction), the first day measured from the initial capital.

### [backtest/shadow.py](../src/trading_system/backtest/shadow.py)

What a signal that was not traded would have done (Phase 3.5).

- `simulate_shadow_trade(symbol, signal_id, verdict, bars, entry_time, entry_price, stop_loss, take_profit, slippage_pct, fee_pct, limit_price)`: `bars`: the symbol's 15-minute bars, sorted, indexed by their start time (UTC). The position is held from the bar that starts at `entry_time`; the stop and the target are watched on that bar too, as for a real position. A position that neither level reaches before the data ends is closed at the last close and marked "OPEN".
- `_closed(symbol, signal_id, verdict, entry_time, entry_price, exit_time, raw_exit, reason, slippage_pct, fee_pct, limit_price, stop_price)`: The trade with its costs: the exit's slippage (none on a trade still open) and the fee on both sides, as a per-trade percentage on the cost basis.
- `simulate_trailing_trade(symbol, signal_id, verdict, bars, entry_time, entry_price, stop_loss, peak, trail_pct, slippage_pct, fee_pct, limit_price)`: A trailing stop without a target (docs/strategy-research-plan.md, section 18, registered on 2026-12-17 before any code). The stop starts at `stop_loss` (the live plan's) and the peak at `peak` (the limit). On each regular-session bar from the entry bar on, in this order: the bar's low is checked against the stop as it stood BEFORE the bar (a gap below it fills at the open), and only then the bar's high raises the peak and the stop becomes the higher of itself and `peak * (1 - trail_pct)`, unrounded; it never falls. The pessimistic order: a bar that makes a new high and then falls cannot close the trade at the stop that high would have raised. A trade the stop has not reached when the data ends is closed at the last close and marked "OPEN".
- **`SignalToPlay`**: A signal to be played out. `label` is carried to the trade's `verdict` field: what the Oracle said for `judge-oracle`, the strategy's name for the candidates' judge.
- `_entry_bar(signal, frame)`: The bar a signal's trade starts on, or None if the stock has no such bar.
- **`PlayedOut`**: The shadow trades of a list of signals, and how many signals could not be played.
- `play_out(signals, bars, settings, one_at_a_time, exit_rule, trail_pct)`: Plays each signal out as the backtest would trade it: entry at the open of the bar after the signal's bar (or after the model's answer, if the signal carries one: see `_entry_bar`), the entry plan of the live settings (limit buffer, stop, target), the backtest's slippage and fee, and the first of stop and target the stored regular-session bars reach.

## trading_system/broker

### [broker/alpaca_broker.py](../src/trading_system/broker/alpaca_broker.py)

The bot's door to Alpaca's trading API; paper accounts only.

- **`AlpacaBroker`**: Alpaca's trading client with timeouts; reads are tried again, orders are sent once.
  - `get_clock()`: The market clock: open or closed, and the next change.
  - `get_account()`: The account: equity, cash, buying power.
  - `get_positions()`: All open positions.
  - `get_open_orders()`: All open orders, legs nested under their parent.
  - `get_recent_orders_for_symbol(symbol, limit)`: The latest orders of any status for one symbol, legs nested under their parent.
  - `get_recent_orders_for_symbols(symbols)`: The same for several symbols in ONE request: the newest 500 orders of them all together, so an order that is not among them may still exist (get_recent_orders_for_symbol asks for one).
  - `get_orders_since(after)`: The newest 500 orders of any status submitted after `after`, legs nested under their parent (the `held` stop of a filled bracket is among them, as in no list of open orders).
  - `get_fills(after)`: The executions (fills) since `after`, oldest first, as Alpaca reports them: dicts with id, order_id, price, qty, side, symbol, type and transaction_time.
  - `get_portfolio_history(days)`: Alpaca's own end-of-day equity of the account for the last `days` days (one point per trading day; see observability/equity_check.py for what its stamps mean).
  - `get_order_by_id(order_id)`: One order by Alpaca's id.
  - `get_order_by_client_id(client_order_id)`: One order by our own id.
  - `get_asset(symbol)`: What Alpaca knows of a symbol: tradable, fractionable, the price step.
  - `get_calendar(start, end)`: The trading days and their hours between two dates.
  - `submit_order(order_data)`: Sends an order to Alpaca.
  - `cancel_order_by_id(order_id)`: Asks Alpaca to cancel an order.
  - `replace_stop_price(order_id, stop_price)`: Moves a standing stop order to another price without cancelling it: Alpaca puts a new order in its place (the old one becomes `replaced`), or refuses and leaves the old one standing.

### [broker/order_mapping.py](../src/trading_system/broker/order_mapping.py)

Alpaca orders as the domain sees them.

- `map_status(value)`: Our status for Alpaca's; an unknown one needs reconciliation.
- `map_side(value)`: BUY for "buy", else SELL.
- `map_type(value)`: Our type for Alpaca's; ValueError for an unknown one.
- `_decimal(value)`: A Decimal, or None for nothing.
- `to_broker_order(order, client_order_id)`: The domain record of an Alpaca order (the order itself, not its legs).
- `legs_of(order)`: The child orders of a bracket, as returned with nested=True or by order id.

## trading_system/commands

### [commands/__init__.py](../src/trading_system/commands/__init__.py)

The bodies of the command line's commands (cli.py), one function each.

### [commands/backtests.py](../src/trading_system/commands/backtests.py)

Replays of the strategy over the stored candles.

- `backtest(args, load_settings)`: `backtest`: replays the stored candles and prints the result with its analysis.
- `compare_strategies(args, load_settings)`: `compare-strategies`: replays several strategies on the same candles, side by side.

### [commands/checks.py](../src/trading_system/commands/checks.py)

Checks, reports, exports and the backup.

- `inject_offline_dummy_keys()`: Puts dummy Alpaca keys in the environment where there are none, for commands that only read our own files.
- `validate_config(_args, _load_settings)`: `validate-config`: prints what is wrong with the settings; 1 if they are not valid.
- `doctor(args, load_settings)`: `doctor`: checks the settings and, with --network, Alpaca, the corporate actions and the Oracle's backend.
- `health(_args, load_settings)`: `health`: the container's healthcheck; 1 if the loop, or the Oracle it needs, is not well.
- `oracle_probe(args, load_settings)`: `oracle-probe`: one test question to the Oracle, step by step.
- `report(args, load_settings)`: `report`: one trading day in numbers.
- `equity_check(args, load_settings)`: `equity-check`: our journal's equity against Alpaca's history; 1 if they differ.
- `corporate_actions(args, load_settings)`: `corporate-actions`: the splits, mergers and spin-offs around today for our symbols.
- `export_oracle_decisions(args, load_settings)`: `export-oracle-decisions`: writes the recorded decisions to a file for the backtest.
- `backup_db(args, load_settings)`: `backup-db`: writes a checked, compressed archive of a database and drops the oldest ones.

### [commands/downloads.py](../src/trading_system/commands/downloads.py)

Commands that bring the stores up to date from Alpaca.

- `fetch_history(args, load_settings)`: `fetch-history`: brings the 15-minute and 1-hour bars of the watchlist up to date.
- `fetch_observe(args, load_settings)`: `fetch-observe`: the same for the observation universe and the Oracle's extra stocks, into observe.db.
- `fetch_daily(args, load_settings)`: `fetch-daily`: the daily bars of the research universe, into research.db.
- `fetch_news(args, load_settings)`: `fetch-news`: brings the news cache up to date, or fills it `--days` back.
- `fetch_crypto_daily(args, load_settings)`: `fetch-crypto-daily`: the daily bars of the crypto pairs, into crypto.db.

### [commands/loops.py](../src/trading_system/commands/loops.py)

The long-running loops and the commands that steer or show them.

- `run(args, load_settings)`: `run`: the trading loop, dry-run or with real paper orders (`--paper`).
- `observe(_args, load_settings)`: `observe`: the Oracle observer, which places no orders.
- `fractional_run(_args, load_settings)`: `fractional-run`: the fractional trial in the second paper account.
- `fractional_report(_args, load_settings)`: `fractional-report`: the trial's journal against its written criteria.
- `fractional_resume(_args, load_settings)`: `fractional-resume`: lifts the trial's halt if every position has a standing stop.
- `pause_entries(_args, load_settings)`: `pause-entries`: stops new entries until they are resumed.
- `resume_entries(args, load_settings)`: `resume-entries`: lifts the halt after comparing the account with our records, or by force.
- `reconcile(_args, load_settings)`: `reconcile`: compares the account with our records; 1 if something is wrong.
- `status(_args, load_settings)`: `status`: prints the halt, its reason and the day's start equity.

### [commands/parser.py](../src/trading_system/commands/parser.py)

The commands, their options and their help texts.

- `create_parser()`: The parser of the command line, with every command and its options.

### [commands/research.py](../src/trading_system/commands/research.py)

Measurements, forward records and judgements of the experiments.

- `measure_signals(args, load_settings)`: `measure-signals`: measures a daily signal on the development part and counts it as a trial.
- `measure_crypto(args, load_settings)`: `measure-crypto`: the same for the crypto pairs, with a count of their own.
- `measure_intraday(args, load_settings)`: `measure-intraday`: the same for a signal held to the close of the day.
- `forward(args, load_settings)`: `forward-record` and `forward-report`: writes down today's picks, or judges the recorded ones.
- `judge_oracle(_args, load_settings)`: `judge-oracle`: the registered questions about the Oracle; may use up a look.
- `judge_candidates(_args, load_settings)`: `judge-candidates`: the forward candidates, the two exits and the overlays; may use up a look.
- `news_events(args, load_settings)`: `news-events`: what the event register read in the news of the last days.
- `paper_report(_args, load_settings)`: `paper-report`: the report on the closed paper trades (research/paper_report.py).

## trading_system/common

### [common/alpaca_client.py](../src/trading_system/common/alpaca_client.py)

What every alpaca-py client of the program needs and the library does not give (2026-12-27).

- **`_TimeoutAdapter`**: The transport of a session, with a timeout for the requests that were given none.
  - `send(request, stream, timeout, verify, cert, proxies)`: Sends the request, with our limits when the caller set none.
- `with_timeout(client)`: The same alpaca-py client, whose requests cannot wait for ever.
- `reveal(key)`: The text of a key that the settings keep as a secret.
- `keys_of(settings)`: The account's key id and secret, the first two arguments of every alpaca-py client.

### [common/retry.py](../src/trading_system/common/retry.py)

Bounded retry for read-only calls to the broker and the data API.

- `is_transient_error(exc)`: True for failures that can go away on their own: network errors, timeouts, rate limits and server errors.
- `retry_read_request(max_retries, base_delay, max_delay, is_retryable)`: Retry decorator for read-only requests using bounded exponential backoff with jitter.

### [common/text.py](../src/trading_system/common/text.py)

Small pieces of text that several modules write or read in the same way.

- `enum_text(value)`: "filled" for alpaca-py's OrderStatus.FILLED as well as for "filled" or "FILLED".
- `percent(value, digits)`: A share as a signed percentage; "n/a" when it could not be computed.
- `t_text(value)`: A t statistic; "n/a" when it could not be computed.

### [common/times.py](../src/trading_system/common/times.py)

Moments and time zones: what every module that stores or compares times needs.

- `aware(moment)`: The same moment with a time zone. A naive one is UTC: that is how SQLite hands back the times it was given.
- `to_utc(moment)`: The moment in UTC. Times go into SQLite as the fields they have, so they must be UTC first.

## trading_system/data

### [data/alpaca_data.py](../src/trading_system/data/alpaca_data.py)

The market data from Alpaca, in the one shape of data/bars.py.

- `_aware(moment)`: `moment` as a UTC time; a naive one is taken to be UTC already.
- **`AlpacaData`**: Market Data Adapter using Alpaca's StockHistoricalDataClient.
  - `fetch_bars_bulk(symbols, timeframe, start, end, feed)`: Bars for all `symbols` in ONE request (alpaca-py pages through the results).
  - `fetch_latest_prices(symbols)`: The last trade of every symbol in ONE request. Symbols that have not traded are left out. The caller decides whether a price is fresh enough (data.live_price).
  - `load_universe(symbols, now, lookback_days, htf_lookback_days)`: 15-minute and 1-hour bars for every symbol, cleaned, cut to closed bars and aligned, ready for strategy.trend.generate_signals. Two requests in total.
  - `assemble(symbols, bars_15m, bars_1h, now)`: The raw bars of both timeframes made into what the strategy reads: cleaned, cut to the bars closed at `now` and aligned. Shared by the download (`load_universe`) and the candle store (data/live_bars.py), so both paths hand the strategy the same frames.
  - `clean_and_deduplicate(df)`: Ensures UTC timestamps, sorts, and removes duplicates.
  - `align_and_filter(df_15m, df_1h, current_time)`: Applies business logic: 1. Keep only closed bars (if timestamp is the start of the bar, we assume bar is closed if current_time >= timestamp + timeframe). 2. Align 15m and 1h without lookahead. 3. Drop incomplete hourly bars. 4. Detect missing/stale data (do not forward fill).

### [data/bars.py](../src/trading_system/data/bars.py)

The one shape bars have inside the system.

- **`BarsContractError`**: The bars cannot be brought into the canonical shape.
- `normalize_bars(df)`: Return `df` in the one shape bars have inside the system.
- `utc_stamp(instant)`: The instant as a pandas Timestamp in UTC; a naive one is taken as UTC.

### [data/company_names.py](../src/trading_system/data/company_names.py)

Official company names by symbol, from Alpaca's list of assets.

### [data/corporate_actions.py](../src/trading_system/data/corporate_actions.py)

Corporate actions: splits, spin-offs, mergers and name changes of the stocks we hold or watch.

- **`CorporateActionsIncomplete`**: A single day alone holds more events than one call can return: the list cannot be made complete, and a half list must not pass for a whole one.
- **`CorporateEvent`**: One corporate action that changes what a holder has.
- `_symbols_of(item, fields)`: The symbols in these fields, in capitals, once each.
- `_number(value)`: A number as text, "?" if there is none.
- `_describe(kind, item)`: One plain line about the event.
- `event_from(kind, item)`: The event as we keep it, or None for one that carries no date at all.
- **`_Client`**: The part of Alpaca's client used here.
  - `get_corporate_actions(request_params)`: The corporate actions that fit the request.
- **`CorporateActionsFeed`**: Reads corporate actions from Alpaca's market-data API (the same keys as the bars).
  - `_fetch(symbols, start, end)`: The events of one request and how many the API returned in it (the second number is what tells a full, cut-off answer from a complete one).
  - `_window(symbols, start, end)`: The events of a stretch of days, halved and asked again when one call cannot hold them all.
  - `events(symbols, start, end)`: The events from `start` to `end` (both included) that change the holders of any of `symbols`, oldest first and without repeats.
- `format_events(events)`: One line per event: the date, the symbols, what happens.
- **`_Holdings`**: The part of the broker that says what we hold.
  - `get_positions()`: The open positions.
  - `get_open_orders()`: The open orders.
- `held_symbols(broker)`: The symbols of the open positions and of the open orders, sorted: the ones an event would hit at once.
- **`_Feed`**: Where the events come from.
  - `events(symbols, start, end)`: The events of these symbols between two days.
- `check_holdings(feed, broker, today, days)`: The lines `doctor --network` prints: what, if anything, is due within `days` days for the positions and open orders. A warning to read, never a reason to stop on its own.

### [data/crypto.py](../src/trading_system/data/crypto.py)

Daily crypto bars for the crypto research (docs/strategy-research-plan.md, section 15).

- `eligible_pairs(counts, days)`: The pairs the rule keeps. `counts` maps a pair to (bars since HISTORY_START, bars with zero volume); `days` is how many days that span has. Sorted by name.
- **`CryptoUpdate`**: What an update of the crypto bars wrote, and the pairs nothing came for.
- **`CryptoDailyFeed`**: Alpaca's crypto daily bars, with no key (or with one, if a client is given).
  - `fetch(symbols, start, end)`: Daily bars per pair from `start` to `end` (UTC). A pair with no bars is left out.
- `closed_only(bars, now)`: Only the daily bars that had ended by `now` (a bar's day is over at the next UTC midnight).
- `update_crypto_daily(feed, repo, symbols, start, now)`: Download the closed daily bars of `symbols` from `start` and store them, replacing what was stored for each pair: the history is cheap to fetch and never re-adjusted.

### [data/earnings_calendar.py](../src/trading_system/data/earnings_calendar.py)

Who reports earnings on which day (docs/strategy-research-plan.md, section 16.1).

- `fetch_day(day)`: symbol -> timing for one day, from Nasdaq's page. Raises on a reply that is not what it should be.
- `finnhub_day(api_key)`: `fetch_day` from Finnhub. The key goes in a header, never in the address, which errors and logs repeat; and no part of a reply that is not understood is repeated either.
- `source_for(finnhub_api_key)`: Finnhub when there is a key for it, else Nasdaq's page. One source at a time, not a chain: the record is of one calendar, and a fallback that is down would cost its timeout on every bar.
- `next_weekdays(day, count)`: The next `count` weekdays after `day`. A holiday is not known here; it lists nobody.
- **`EarningsInfo`**: Whether a company reports within two sessions, and whether that is known.
- **`EarningsCalendar`**: The earnings dates of each day, read once and kept in a small file.
  - `_load()`: The kept days; empty if the file is missing or broken.
  - `_save(cache, today)`: Keeps the days, without those over two weeks old; a failure is only logged.
  - `reports(day)`: symbol -> timing for `day`, or None when the page could not be read for it.
  - `lookup(symbol, signal_day)`: Whether `symbol` reports in a way that can move the price while a position bought at `signal_day` is held (section 16.1): after the close or unspecified on the day itself, or at any time on either of the next two weekdays.

### [data/history.py](../src/trading_system/data/history.py)

Keeps the candle store up to date from Alpaca (Phase 3.2).

- **`TimeframeSpec`**: How a series is asked for: Alpaca's name, the bar's length, the feed.
- **`HistoryReport`**: What an update wrote, downloaded again and got nothing for.
  - `rows_written`: All the rows written.
- `prices_drifted(stored, fresh)`: True if the oldest bars the two copies share disagree about price, or if nothing can be compared (then the stored copy cannot be trusted either).
- `update_history(data, repo, symbols, timeframes, start, now)`: Brings the store to hold the closed bars of `symbols` from `start` to `now`, in the given timeframes (TIMEFRAMES: "15m", "1h"; RESEARCH_TIMEFRAMES: "1d"). Downloads only what is missing, as one request for all symbols that need the same thing.
- `_update_timeframe(data, repo, symbols, name, start, now, report)`: Brings one timeframe up to date: whole histories where they are missing or stale, the last week elsewhere.
- `_chunks(symbols)`: The symbols in groups small enough for one request.
- `_download(data, symbols, spec, start, now)`: The closed bars only: the bar still forming at `now` is not a candle yet.
- `stale_symbols(repo, symbols, timeframe, tolerance)`: Symbols whose newest stored bar is more than `tolerance` older than the newest bar of any of them, with that bar's time (None: nothing is stored at all).

### [data/live_bars.py](../src/trading_system/data/live_bars.py)

The live loop's bars from its own candle store, not a whole download every pass (2026-12-17).

- **`StoredBars`**: `load_universe` of AlpacaData, through the candle store. The live price and everything else still come from AlpacaData itself.
  - `load_universe(symbols, now, lookback_days, htf_lookback_days)`: The bars `AlpacaData.load_universe` would give, after the store is brought up to date. Raises when the update fails: the caller skips the pass and tries again.
  - `_prune(now)`: Once a day, the bars older than `keep_days` go. A failure costs nothing but room: it is logged and tried again the next day, and the pass goes on.

### [data/live_price.py](../src/trading_system/data/live_price.py)

The price an entry is planned around: the last trade, not the last bar close (task 1.3a).

- **`UnusableLivePrice`**: There is no live price that can be traded on; the message says why.
- **`LivePrice`**: The last trade: its price and its time.
- `check_live_price(live, reference_close, now, max_age_seconds, max_deviation_pct)`: The price to plan an entry around, or UnusableLivePrice.

### [data/news.py](../src/trading_system/data/news.py)

Keeps the news cache up to date from Alpaca's news API (Benzinga and fiscal.ai).

- **`_TextExtractor`**: Keeps the text of an HTML article, a new line at each block.
  - `handle_starttag(tag, attrs)`: Starts to skip a script or a style; a block starts a new line.
  - `handle_endtag(tag)`: Ends the skipping; a block ends its line.
  - `handle_data(data)`: Keeps the text that is not skipped.
- `strip_html(text)`: The text of some HTML: tags and scripts gone, entities decoded, white space collapsed, one paragraph per line. Plain text passes through, only tidied.
- `to_item(article)`: Alpaca's article as ours: plain text, cut at the limit.
- **`NewsFeed`**: Alpaca's news API behind one read-only call.
  - `fetch(symbols, start, end)`: The articles about any of `symbols` published from `start` to `end`, oldest first.
- **`NewsReport`**: What an update of the news stored, and the windows that hit the request limit.
- `first_start(latest, now, days)`: Where an update begins. `days` asked for explicitly: that far back. Nothing stored: a week. Otherwise a little behind the newest stored article (to take in late changes), but never further back than a month.
- `update_news(feed, repo, symbols, now, days)`: Brings the cache up to `now` for `symbols`, a day at a time.

### [data/oracle_extra.py](../src/trading_system/data/oracle_extra.py)

The extra stocks only the Oracle observer asks about (docs/oracle-provider-task.md, section 5.2).

### [data/paper3_portfolio.py](../src/trading_system/data/paper3_portfolio.py)

The paper3 portfolio: 30 risky and 25 normal stocks (docs/paper-third-account.md, section 6).

### [data/universe.py](../src/trading_system/data/universe.py)

The stocks the strategy research (Phase 3b, docs/strategy-research-plan.md) is run on.

- `research_universe()`: Every symbol of the research universe, once, in the order of SECTORS.
- `observation_universe(watchlist)`: Every symbol whose 15-minute and 1-hour bars are kept for observation: the research universe (with SPY, the market) and the watchlist, sorted.
- `observed_symbols(watchlist)`: The symbols the Oracle observer asks about: the observation universe less the watchlist (the live loop already asks about those) and less the market ETF.
- `oracle_extra_symbols(watchlist)`: The extra stocks only the Oracle observer asks about (docs/oracle-provider-task.md, section 5.2): `ORACLE_EXTRA` less anything the observation universe already holds, sorted. They are NOT part of `observation_universe`: the hours research and the candidates' forward test (variants 18-20) were registered over that set and must not move.
- `news_symbols(watchlist)`: Every symbol whose news is kept: the observation universe and the Oracle's extra stocks, so that a signal on an extra stock reaches the model with the same kind of input as any other.

## trading_system/domain

### [domain/enums.py](../src/trading_system/domain/enums.py)

The fixed words of the domain: directions, order sides, types and states, the Oracle's answers.

- **`SignalDirection`**: What a signal wants; risk lets only LONG through.
- **`OracleVerdict`**: The only three things the Oracle can say about a signal.
- **`OrderSide`**: Buy or sell.
- **`OrderType`**: The kinds of order.
- **`OrderStatus`**: The life of an order, from before it is sent to its end.

### [domain/models.py](../src/trading_system/domain/models.py)

What the parts of the bot hand to each other, checked by pydantic.

- `_now_utc()`: The time now, in UTC.
- **`StrategySignal`**: A strategy's wish to enter, made from one closed bar.
  - `compute_signal_id()`: The same signal always gets the same id: a hash of version, symbol, timeframe, bar and direction.
- **`OracleDecision`**: What the Oracle said about one signal. It never proposes an order, a size or a price.
  - `_short_reason(value)`: Cuts the reason at 500 characters.
  - `_failure_is_not_an_opinion()`: A call that failed can only be a HOLD, and only such a call has an error kind.
  - `approved`: True only for an APPROVE.
- **`RiskDecision`**: Risk's yes or no, with the reason.
- **`OrderIntent`**: The order risk allows: what execution is asked to send.
- **`BrokerOrder`**: An order as we know it; our client_order_id is its identity.
- **`PositionSnapshot`**: A position at one moment.
- **`AccountSnapshot`**: The account at one moment.
- **`TradingState`**: What must survive a restart: the halt and the day's start equity.

## trading_system/execution

### [execution/engine.py](../src/trading_system/execution/engine.py)

The only part of the live loop that sends orders.

- **`ExecutionEngine`**: Sends the allowed orders with their stop and target, and watches that every position has a stop.
  - `_generate_client_order_id(signal_id)`: The id of the signal's order: always the same, so it cannot be sent twice.
  - `halt_trading(reason)`: Stops new entries and records why.
  - `_validate_price_increment(price, asset)`: True if the price sits on the asset's step.
  - `submit_order(intent)`: Sends the entry with its stop and target, or simulates it; None if it must not be sent.
  - `_after_failed_submission(error, inflight_order)`: What a submission that raised left behind. Never a blind resubmit.
  - `store_broker_order(alpaca_order, client_order_id)`: Saves an order as the broker reports it, together with its legs, and returns it. Saving the same order again updates the row (its client_order_id is the key).
  - `cancel_bracket_order(client_order_id)`: Cancels a bracket order. Alpaca behavior, seen on a real paper order (CIFR, 2026-12-04): cancelling the parent of a PARTIALLY FILLED bracket cancels its stop and take-profit legs too, for the whole quantity. The shares already bought are then left without a stop, which `emergency_check_unprotected_positions` mends (see `_restore_protection`).
  - `check_bounded_entry_expiry(max_age_minutes)`: Cancels open entries older than `max_age_minutes`, and a PARTIALLY FILLED entry at once.
  - `emergency_check_unprotected_positions()`: Halts trading when a position has no active protective stop (C7).
  - `_restore_protection(gaps)`: Puts an OCO exit on the shares of a long position that a cancelled, partially filled bracket of ours left without a stop, and returns the gaps that remain.
  - `_restore_after_partial_fill(gap)`: Puts a stop and a target back on a position whose partly filled entry was cancelled; True if they were sent.
  - `_cancelled_partial_entry(symbol)`: The latest buy bracket of `symbol` that bought shares: if it is cancelled with every leg ended, it and the stop and target prices of its legs; otherwise None.
  - `_not_waited_on(gaps, open_orders)`: The gaps that halt. Two kinds wait for up to PARTIAL_FILL_GRACE, logged and not halted: a position bought by a PARTIALLY FILLED entry (still open, or cancelled by check_bounded_entry_expiry a moment ago), which waits for its bracket's legs, and one whose target is being filled in parts (`_target_is_filling`), which waits for the rest of the sale. Past that, or without either, it halts.
  - `_target_is_filling(gap, open_orders, now)`: True if the position's target (a limit order on the closing side) is partly filled, or was filled a moment ago, after the positions were read.
  - `unprotected_positions(positions, open_orders)`: Positions without an active stop, as of now. Read-only: it halts nothing and closes nothing (that is `emergency_check_unprotected_positions`). Raises if the broker cannot be read. The lists can be passed in when the caller has them already.
  - `_recent_orders_of_all(symbols)`: The recent orders of these symbols in one request; empty if it failed.
  - `_recent_orders_of(symbol)`: Where the stop of a filled bracket is found. A failed lookup leaves the position flagged: the check fails towards the alarm, not towards silence.
  - `_emergency_close(gap)`: Market order for the part of a position that no stop covers: a sell for a long position, a buy for a short one.
- `is_not_found(error)`: The broker answered 404: it has no such order.
- `is_refusal(error)`: The broker read the order and refused it (a 4xx): nothing was placed. A timeout (408) and a rate limit (429) are not refusals of the order itself.
- **`UnprotectedPosition`**: A position, and how much of it a stop covers.
- `_with_legs(orders)`: The orders and, below them, their child legs. Alpaca returns legs nested under the parent when asked with nested=True, and as separate orders otherwise.
- `_is_stop(order, closing_side)`: True for a stop order on the side that closes the position.
- `_bracket_stop_quantity(orders, symbol, closing_side)`: Shares protected by the stop legs of brackets whose entry has filled completely, of an OCO exit that is working (its take-profit is the parent, its stop leg `held`), or of a bracket cancelled after a partial fill whose legs still work (Alpaca does not keep them, seen 2026-12-04; `_restore_protection` puts an OCO exit there instead).
- `_of_symbols(positions, gaps)`: The positions of the symbols that have a gap.
- `_filled(order)`: The filled quantity of an order, 0 if none.
- `find_unprotected_positions(positions, open_orders, recent_orders_of)`: Positions whose size is not fully covered by stop orders on the closing side: sell stops for a long position, buy stops for a short one.

## trading_system/fractional

### [fractional/__init__.py](../src/trading_system/fractional/__init__.py)

The fractional paper trial on the second account (docs/fractional-paper-trial.md).

### [fractional/cycle.py](../src/trading_system/fractional/cycle.py)

The loop of the fractional paper trial (docs/fractional-paper-trial.md).

- `_decimal(value, what)`: The value as a Decimal; ValueError if Alpaca sent none.
- `_when(order)`: When the order was placed, or None.
- `_may_pass(error)`: No network, too many requests or a fault at Alpaca, as opposed to a refusal of the order.
- **`FractionalCycle`**: The fractional trial's loop: entries, stops and exits in an account of its own.
  - `watchlist`: The symbols the trial trades (docs/fractional-paper-trial.md, section 5).
  - `_journal(event, details, now)`: Whatever cannot be written is a gap in the journal and nothing else.
  - `_alert(key, title, message, now)`: A CRITICAL `ALERT:` line and a journal entry; the same key is said once a day.
  - `halted()`: True while the marker file stops new entries.
  - `halt(reason, now)`: Stops new entries with a marker file and raises an alert.
  - `resume(now)`: Lifts the halt if every position has a standing stop. Returns the symbols that still have none (then the halt stays).
  - `baseline_equity(now)`: The account's equity when the trial began, written once to the journal and read from it afterwards. Written without a safety net: a baseline that is lost would be taken again at the next start, and the virtual capital would silently jump.
  - `_virtual_equity(account, now)`: The trial's own capital: the budget, moved by what the account made or lost.
  - `run_entries(now, expected_bar_start)`: One pass over a closed bar; a crash is journalled and raised on.
  - `_numbers(now)`: The virtual capital and the gross exposure after the pass, for the report. A pass is not stopped by a number it could not read.
  - `_publish(equity, positions, gross)`: The same numbers for Grafana: the VIRTUAL capital, not the million the account holds.
  - `_publish_account(now)`: Publishes the account's numbers, at most once a minute.
  - `_run_entries(now, expected_bar_start)`: The pass itself: bars, signals, the Oracle, sizes, orders.
  - `_try_to_enter(held, now)`: What became of the signal; None if it broke. One broken signal must not stop the others.
  - `_release(signal_id)`: Forgets a signal that no longer waits.
  - `_enter(signal, bars_15m, bars_1h, now)`: One signal to a DAY limit order, past the Oracle if there is one. A refusal is journalled with its reason. The cheap checks come first: the model is not asked about a signal that has no place.
  - `_submit_entry(request, now)`: Sends the entry. No answer does not mean no order (a timeout, a server error): Alpaca is asked for it by our own id. If that says nothing either, the entry fails here, and an order that does stand is still looked after: every tick cancels what is too old and protects what was bought.
  - `_usable_price(symbol, reference)`: The last trade if an entry can be planned around it, or `UnusableLivePrice`.
  - `_live_price(symbol)`: The last trade. When signals can wait, a price that cannot be read is one that is not there yet (`check_live_price` says so); without an Oracle it is an error of the pass, as it was.
  - `_day_start_equity(account, now)`: The virtual capital at the last close, for the day's result the model is told; None if Alpaca does not say.
  - `_size(symbol, price, now)`: The entry the account has room for at this moment, or `Refused`: the size, the virtual capital and the gross exposure it was sized on, the positions and the account.
  - `_after_entry(order, limit, reference, now)`: Waits a little for the fill, so that the stop goes on at once, and journals the fill. Returns the order's status when the wait ended.
  - `revisit_held(now)`: Looks again at every signal that waits (a HOLD, no answer, no usable price) while it is valid. Returns how many were bought. Called on every tick that did not look for new entries.
  - `run_housekeeping(now)`: Between the bars: stale entries, the positions, the numbers; one step's failure does not stop the others.
  - `_cancel_stale_entries(now)`: Cancels the entries that have waited too long.
  - `_manage_positions(now)`: Every position: sold if it is at its target, otherwise given the stop it lacks, or with a trailing stop the higher one it has earned.
  - `_peak(symbol, average, price, market_open, now)`: The highest price of the position since its entry, starting from the entry price. It moves only with the market open and only to a price that two looks in a row have seen; it never falls.
  - `_journalled_peak(symbol, now)`: The peak after a restart, as a ratio to the entry price: the highest one a stop of this position was placed or raised by (at most MIN_STOP_RAISE under the real one).
  - `_raise_stops(symbol, average, peak, price, stops, stop_pct, now)`: Moves the standing stops up to where the peak puts them, by replacing their price: the old stop stands until the new one does. A refusal leaves the old one, so nothing is unprotected.
  - `_note_raise_refused(symbol, order_id, error, details, now)`: Records a stop that was not raised, and when to try again.
  - `_cancel_entry_rest(order, now)`: Cancels what is still open of a purchase that has filled in part, and waits for it. False: it still stands, so Alpaca would refuse to sell the symbol; the next tick tries again.
  - `_note_unprotected(symbol, quantity, missing, market_open, now)`: Counts the time without a stop while the market is open; after five minutes the entries stop.
  - `_protect(symbol, quantity, average, peak, price, missing, stop_pct, market_open, now)`: Sees that a position has its stop: places the part that is missing, unless a refusal is too recent.
  - `_market_sell(symbol, quantity, event, details, now)`: Cancels the standing stops of the symbol, waits until they let go of the quantity, and sells all of it at market. A stop that has not let go by the end of the wait leaves the position as it is: the next tick tries again.

### [fractional/plan.py](../src/trading_system/fractional/plan.py)

Sizing and prices of the fractional paper trial (docs/fractional-paper-trial.md, section 2).

- **`Refused`**: The entry is not made; the message says why. It is a decision, not an error.
- **`HardCapExceeded`**: The order is above the hard ceiling. Sizing makes this impossible, so it means a bug: the cycle raises the alarm instead of just logging a refusal.
- **`Sized`**: A fractional order: how much, at what prices, and the most it can cost.
- `virtual_equity(budget, equity_now, baseline)`: The budget, moved by what this account has made or lost since the trial began.
- `floor_quantity(quantity)`: The quantity rounded down to a step Alpaca accepts.
- `size_entry(equity, reference_price, open_positions, open_gross, open_risk, max_positions, position_size_pct, max_gross_pct, max_trade_risk_pct, max_total_risk_pct, limit_buffer_pct, stop_loss_pct, take_profit_pct, max_order_notional)`: The quantity and prices of one entry, or `Refused`.
- `stop_price_for(average_entry, stop_loss_pct)`: The stop of a position: the stop percentage below the REAL average entry price (not the limit, which the live plan measures from), or below the peak since then for a trailing stop, rounded down to a tick. Raises `Refused` if the stop is not a usable price.
- `target_price_for(average_entry, take_profit_pct)`: The price at which the software sells (no exchange order: a stop and a target cannot share one quantity).
- `_is_live_stop(order)`: True for a stop-sell order that stands.
- `stop_cover(orders)`: Per symbol, the quantity that standing stop-sell orders cover. Orders from `get_open_orders` (nested), so the stop legs of a bracket are found as well; each order is counted once.
- `live_stops_of(orders, symbol)`: The standing stop-sell orders of one symbol (to cancel before a market sale).

### [fractional/report.py](../src/trading_system/fractional/report.py)

The report of the fractional paper trial (docs/fractional-paper-trial.md, section 3), read from the journal. It counts what the loop did and states the written criteria of operational readiness; it says nothing about profit, which the trial does not test.

- **`Report`**: The numbers of the trial, read from its journal.
  - `enough`: True once there are enough trading days and entries for a verdict.
  - `failures()`: The criteria that were broken, in words.
- `_opening_grace(start)`: True in the first minutes after the opening bell.
- `_through(refusal)`: True if Alpaca refused because the price was already through the stop.
- `_lowered(entries, stops)`: How many stops were placed under the one before them for the same position. Compared as shares of the entry price, which a split changes together with the stop; a cent of rounding is allowed.
- `build(audit, now)`: Reads the journal into a Report.
- `_avg(values)`: The average as text, "n/a" for nothing.
- `format_report(r)`: The report as text, with the verdict.

## trading_system/observability

### [observability/alerts.py](../src/trading_system/observability/alerts.py)

The bot's alerts: a CRITICAL log line and a counter for Prometheus.

- **`AlertManager`**: Interface for sending critical alerts.
  - `send_alert(title, message)`: Sends an alert with the given title and message.
- **`LoggingAlertManager`**: Implements AlertManager by logging the alert, and counts it for Prometheus (whose Alertmanager is what sends anything out). No undocumented external services are used.
  - `send_alert(title, message)`: Logs the alert and counts it.

### [observability/equity_check.py](../src/trading_system/observability/equity_check.py)

Does our own journal of the account's equity agree with Alpaca's history of it?

- **`DayComparison`**: One day's equity, Alpaca's and ours.
  - `difference`: The journal's equity against Alpaca's, as a fraction of Alpaca's.
- **`EquityCheck`**: The days compared, the missing ones and the tolerance.
  - `differing`: The days that differ by more than the tolerance.
  - `ok`: Nothing compared is not a pass: a check that looked at nothing proves nothing.
- `alpaca_equity_by_day(history)`: {trading day: equity} from a PortfolioHistory (daily points).
- `journal_equity_by_day(journal, first, last)`: {New York day: the equity of the day's last pass} from the `entries_cycle` events.
- `compare_equity(alpaca, journal, tolerance)`: Compares the days both have; days before our journal began are only counted.
- `format_equity_check(check)`: The comparison as text.

### [observability/health.py](../src/trading_system/observability/health.py)

Judges the loop from its heartbeat file.

- **`Verdict`**: Healthy or not, and why.
- `_moment(value)`: The time written in the file, or None.
- `evaluate_heartbeat(beat, now, grace_seconds, quiet_minutes)`: Whether the trading loop is doing its job, from the last thing it wrote.

### [observability/logging.py](../src/trading_system/observability/logging.py)

The log as JSON lines, with the secrets taken out.

- **`SensitiveDataRedactor`**: Redacts sensitive information from log records.
  - `redact(data)`: The same data with every secret replaced.
  - `_redact_value(key, value)`: Hides the whole value if its name sounds secret.
  - `_redact_string(text)`: Hides the parts of a text that look like a secret.
- **`JSONFormatter`**: JSON Formatter for structured logs. Includes explicit fields to match trading observability requirements.
  - `format(record)`: The record as one line of JSON.
- `setup_json_logger(name, level, log_file, max_bytes, backup_count)`: Gives the logger one JSON handler for the console and, if asked, one for a rotated file.

### [observability/metrics.py](../src/trading_system/observability/metrics.py)

Prometheus metrics of the trading system.

- `_safely(function)`: The wrapped function never raises: a broken metric is a missing number, not a stopped loop.
- `beat(market_open, open_since, when)`: The loop ticked. `market_open` None (the clock could not be read) leaves the gauges alone. `open_since`: when the current stretch of open market began.
- `entries_pass(outcome, signals, errors, when)`: One look for entries on a bar finished. A pass that did look (ok or skipped) stamps `alpaca_last_entries_timestamp_seconds`; one that has to be tried again or crashed does not.
- `alert_raised()`: Counts one alert of the loop.
- `rejected(reason)`: Risk said no. The reason is cut at its first colon and at 80 characters, so that a number inside a message cannot make a new series.
- `account(equity, positions, gross_exposure, peak_equity)`: `peak_equity` None (the journal could not be read) leaves the last known peak alone.
- `protection_checked(unprotected, when)`: The protection check completed and found `unprotected` positions without a stop.
- `halted(is_halted)`: Whether new entries are halted, as of this tick.
- `reconciled(when)`: Every order could be refreshed from the broker.
- `candidate_pass(counts, errors)`: The observer ran the candidates on a bar. `counts`: signals per strategy (-1: that strategy broke).
- `earnings_looked_up(known, when)`: A signal's earnings dates were looked up; `known`: the calendar could be read for all its days.
- `start_metrics_server(port, host)`: Starts the Prometheus metrics scrape server.

### [observability/report.py](../src/trading_system/observability/report.py)

The daily report (Phase 6.2): what the system did on one New York trading day.

- `day_bounds(day)`: [start, end) of a New York calendar day, in UTC.
- **`DailyReport`**: The numbers of one New York trading day.
- `_reason(text)`: A refusal without its numbers: "Daily loss guard breached: 0.0212 >= 0.02" counts with the other daily-loss refusals.
- `build_daily_report(session_factory, day, state)`: Reads the day's journal, risk decisions and orders into a report.
- `_counts(counter)`: The reasons and how often, the most frequent first.
- `format_daily_report(report)`: The day as text.

## trading_system/oracle

### [oracle/__init__.py](../src/trading_system/oracle/__init__.py)

The second opinion on a signal: `create_oracle` builds the one the settings ask for.

### [oracle/backend.py](../src/trading_system/oracle/backend.py)

The Oracle that asks the Go backend for a second opinion (task 2.2).

- **`PingResult`**: Whether the backend serves its Oracle route and accepts the token (it does not call the model). `kind` is one of the kinds above when `ok` is False.
- `_one_line(text, limit)`: The backend's reason as one printable line: it is model output, and it goes to the log.
- `_without_none(values)`: The dictionary without its empty values.
- `_prompt_version(value)`: The backend's label of the prompt behind a reply (12 lowercase hex, since 2026-11-06 22:11 German time). It is an extra field, not one of the six of the contract, so a reply without it, or with something else in it, is still a good reply: the label is then absent (None).
- `_token_is_usable(token)`: True if the token can go in a header.
- **`BackendOracle`**: Asks the owner's Go backend; anything but a clean answer is a HOLD that failed.
  - `from_settings(settings)`: The Oracle the settings describe.
  - `evaluate(request)`: Asks about one signal; never raises.
  - `_evaluate(request, signal_id)`: The call itself: one request, its answer read strictly.
  - `_body(request)`: The request as the backend's contract wants it.
  - `_call(method, path, body, timeout)`: One HTTP call: the status and at most MAX_REPLY_BYTES of the reply. No redirect is followed (the token must not go anywhere the address did not name).
  - `_answer(signal_id, content)`: A 200 reply, read strictly: anything outside the contract is a failure.
  - `_refused(signal_id, status, content)`: A reply that is not a 200: no verdict, a kind from the status, a code if the body names one the contract knows.
  - `_transport_failure(signal_id, kind, reason)`: A failed call that also pauses the next ones for a while.
  - `_failed(signal_id, kind, reason)`: A HOLD that says the call failed, and how.
  - `ping()`: `GET /oracle/ping`: is the route on and the token right? It does not call the model, so it is cheap enough for `doctor` and `health`. Never raises.
- `_kind_for_status(status, code)`: Why a call that did not return 200 gave no verdict.
- `_error_code(content)`: The `error` of a refusal if it is one the contract lists, else None (never free text).

### [oracle/checks.py](../src/trading_system/oracle/checks.py)

Looking at the backend Oracle from outside the loop: the ping for `doctor` and `health`, and the probe that proves the whole road with one artificial signal (task 2.2, T7).

- `backend_is_on(settings)`: True if the settings use the backend.
- `ping_backend(settings)`: The backend's answer to a ping, or None when no backend Oracle is switched on.
- `health_findings(settings, ping)`: (problems, warnings) about the backend Oracle for the healthcheck.
- **`ProbeResult`**: Whether the test question worked, and what was seen.
- `probe_signal(symbol, now)`: An artificial signal, marked by its version. Its id comes from the exact moment, so every probe is a new question and not an answer from the backend's cache.
- `run_probe(settings, session_factory, symbol)`: One artificial signal through the same stack as the loop (record and shadow wrappers included), then what the record says the MODEL answered. Writes one row to `strategy_signals` (the record's foreign key) and one to `oracle_decisions`, both marked `oracle-probe`; places no order and touches no risk state.

### [oracle/contract.py](../src/trading_system/oracle/contract.py)

What an Oracle is, whatever model or service stands behind it (Phase 2).

- **`OracleNews`**: One article about the stock, as much of it as the Oracle is to see: plain, single-line text with no addresses or markup, a headline of at most 160 characters and a summary of at most 300.
- **`OracleRequest`**: The facts the Oracle judges a signal by (see oracle/inputs.py, which builds it).
- **`OracleProvider`**: An implementation answers every request with an OracleDecision and does not raise: a timeout or an unreadable reply is a HOLD with `failed=True`.
  - `evaluate(request)`: The opinion on one signal; a provider does not raise.

### [oracle/events.py](../src/trading_system/oracle/events.py)

The event register: what the news says HAPPENED to a stock, as a closed list of facts with a quote (docs/oracle-provider-task.md, section 5.8; registered 2026-12-22, a record only).

- **`EventType`**: The kinds of event the register knows.
- **`Status`**: One per stock, in the order they win.
- **`Event`**: One event read from a headline.
  - `as_details(now)`: The event as the journal keeps it.
- `_plain(text)`: Lower case, no accents, initials joined ("D.R." is "dr"), every run of anything but letters, digits and & as one space, with a space at both ends, so that ` name ` finds whole words only.
- `_short_name(official)`: The part of an official name a headline can be expected to use: up to the first word that is neither common nor very short ("D.R. Horton", "Dollar Tree", "Caterpillar").
- `names_of(symbol)`: The spellings of the company's name to look for, already plain.
- `_named(symbol, text)`: True if the text names the company.
- `_speaker(symbol, headline)`: The headline opens with this firm's own name and is not about a rating it was GIVEN.
- `_is_about(kind, symbol, headline, match)`: False when the company plays another part in the headline than the event needs.
- `_acts(symbol, headline, match)`: False when the company is named only AFTER the event: somebody else did it.
- `read_article(article, symbol)`: The events one article holds for one of its stocks, at most one of a type.
- `events_for(repo, symbol, now, max_age)`: The events of `symbol` in the articles we had SEEN by `now`, newest first. Round-ups are left out by the same line as for the model (`news_input.MAX_SYMBOLS`).
- `status_of(events)`: The one status of a stock. `None`: the news could not be read.

### [oracle/events_report.py](../src/trading_system/oracle/events_report.py)

The check of the event register's READING (docs/oracle-provider-task.md, section 5.8): how many events of each kind the rules find, a random sample to be read by hand (at least 90 % must be right), and how many of the calendar's reports have a `results` event. No price is read and nothing is judged.

- **`Found`**: An event and the stock it was found for.
- **`EventsReport`**: What the register read in a stretch of days.
- `_calendar(path)`: The kept earnings calendar, or None.
- `read_register(repo, symbols, now, days, calendar_path)`: Reads the stored news of these stocks, and the reports in the calendar that it missed.
- `format_register(report, sample, seed)`: The report as text, with a sample to check by hand.

### [oracle/factory.py](../src/trading_system/oracle/factory.py)

Builds the Oracle the settings ask for.

- `create_oracle(settings, repository)`: The Oracle the settings ask for, or None when it is switched off (ORACLE_ENABLED).

### [oracle/facts.py](../src/trading_system/oracle/facts.py)

What was true when the Oracle was asked (docs/oracle-provider-task.md, section 5.5; registered 2026-12-22): one `oracle_facts` row in the journal per question, written before the answer is waited for, so that no answer can colour it.

- `signed_away_pct(price, bar_close)`: How far the live price is from the closed bar, in per cent, with its sign (minus: it fell).
- `facts_of(request, bar_close, price, asked_at, news_known, events)`: The journal row of one question. `news_known` false: the store was not read, which is not the same as "no news". `events` None: the register could not be read, and its status is "unknown".

### [oracle/inputs.py](../src/trading_system/oracle/inputs.py)

What the Oracle is told about a signal (Phase 2.1b).

- `_number(value, digits)`: A plain float, or None for a missing or non-finite value (JSON has no NaN).
- `build_oracle_request(signal, bars_15m, bars_1h, config, live_price, context, news)`: The question about a signal: indicators, the last bars, the account and the news.

### [oracle/judge.py](../src/trading_system/oracle/judge.py)

Judging the Oracle on its own recorded answers (docs/oracle-provider-task.md, section 5).

- `period_key(period)`: The period as the journal writes it: "model|label", "unlabelled" for no label.
- **`Counts`**: How many signals were asked about and what came back.
  - `answered`: The final answers.
- **`Detail`**: The numbers behind a verdict.
- **`Judgement`**: The verdict on one question, its reason and its counts.
- `collect(session_factory, oracle_repo)`: Per signal id: the model's latest word and the signal itself, for the sample only.
- `_asked_late(entry)`: True if the signal was last put to the model after it had expired. The live loop's risk refuses such a signal before the Oracle (risk/engine.py); the observer had no such look until 2026-11-19 and its first pass of a session asked about the cross on the last bar of the day before, 18 to 66 hours late (docs/oracle-provider-task.md, section 5.3). Those answers say nothing about a signal that could have been traded, so they are not in the sample, whatever the model answered.
- `is_answered(entry)`: True for a final answer that did not fail.
- `period_of(entry)`: The model and the prompt label an answer came from.
- `assign_periods(sample)`: (the period of each signal, the current period, the periods oldest first).
- `count(sample, period)`: Counts the answers of a sample.
- `_shadow_pnl(sample, bars, settings)`: (verdict, pnl, entry time) for each answered signal that has resolved; and how many have not, and how many had no bar to enter on.
- `_edge(trades, positive, negative)`: The mean of one group minus the other's; NaN if one is empty.
- `_looks_taken(audit, key, question, now)`: Looks already taken in this period for this question. A journal row without the field is from before question B existed: it is a look at A.
- `_control_t(trades, negative)`: The same t with the labels dealt out at random (a fixed seed): far from 0, the instrument itself is suspect.
- **`_CurrentPeriod`**: What both questions start from.
- `_current_period(session_factory, oracle_repo, audit, question, now)`: The current period's sample, its counts and the looks already taken at it.
- `judge(session_factory, oracle_repo, bars, audit, settings, now)`: The judgement of the current period, or only the counts when it is not time. A look is journalled (with its period) when taken.
- `_new_york_day(moment)`: The New York date of a moment.
- `_not_approved_trades(sample, bars, settings)`: (label, pnl, entry time) of every resolved shadow trade of a signal the model replied to: "APPROVE" for a final approval, NOT_APPROVED for a VETO or a signal left on HOLD. Also how many have not reached a level and how many had no bar to enter on.
- `_daily_t(trades)`: The t of the per-day differences (the approved's mean minus the not approved's mean, on each day that has a trade in both groups), and how many such days there are. nan below the minimum: the signals of one day move together, so this is the check that one strong day is not the result.
- `judge_not_approved(session_factory, oracle_repo, bars, audit, settings, now)`: Question B for the current period: would skipping every signal the model did not approve (a VETO, or a HOLD it never lifted) have been better? Counts only until the minimum of signals AND of trading days is there; one look, a second at double the minimum with a higher bar; a look is journalled with its period and `question: B`.
- `format_not_approved(j)`: Question B as text.
- `format_judgement(j)`: Question A as text.

### [oracle/news_input.py](../src/trading_system/oracle/news_input.py)

What the Oracle may be told of the news (Phase 5): a few recent articles about the stock, cut down to a clean headline and a short summary.

- `clean_for_model(text, limit)`: `text` as one line of plain characters of at most `limit`, cut at a word and marked with an ellipsis if it was cut.
- `_same_story(headline)`: The headline without case and punctuation, so that one story gives one text.
- `select_news(repo, symbol, now)`: The news the Oracle may see about `symbol` at `now`, newest first: up to RECENT_ITEMS of the last 24 hours, then up to OLDER_ITEMS of the days before, up to a week. No repository, no news.

### [oracle/null.py](../src/trading_system/oracle/null.py)

The Oracle that approves everything.

- **`NullOracle`**: The Oracle for when there is none: every signal passes. Selected with ORACLE_PROVIDER=null; with ORACLE_ENABLED=false the Oracle is not consulted at all.
  - `evaluate(request)`: Approves.

### [oracle/recording.py](../src/trading_system/oracle/recording.py)

Records what the Oracle says, and does not ask twice about a decision it has made (2.3).

- **`RecordingOracle`**: Keeps every answer, and gives a final one again without asking.
  - `evaluate(request)`: The recorded final answer, or a new one, which is recorded.
  - `_final_decision(signal_id)`: The recorded final answer; None also when the record cannot be read.

### [oracle/shadow.py](../src/trading_system/oracle/shadow.py)

Shadow mode: the Oracle is asked and heard, and the loop is told yes (task 2.2).

- **`ShadowOracle`**: Asks the model and tells the loop APPROVE, whatever it said.
  - `evaluate(request)`: Asks, so that the answer is on record, and approves.

### [oracle/yardstick.py](../src/trading_system/oracle/yardstick.py)

Questions C and D: the fast yardstick and the simple rule (docs/oracle-provider-task.md, sections 5.6 and 5.7; registered 2026-12-22 before the first recorded fact and before any result). The docs call them by the Cyrillic letters that follow A, Б/В: Г is "C" here and Д is "D".

- `rule_takes(facts)`: What RULE does with the signal of an `oracle_facts` row. None: a number it needs is not known.
- **`Asked`**: A signal with a reply and the facts of the question that got it.
- **`Placed`**: Where on SPY's clock a signal's yardstick starts. It says nothing about any price.
- **`Placement`**: The signals that can be measured, and how many cannot yet.
- **`Sample`**: What both questions look at: the current period, only the signals with an `oracle_facts` row.
- **`Difference`**: The mean of what one side took minus the mean of the other, with a t clustered by day.
- **`Look`**: The numbers of one look.
- **`YardstickJudgement`**: The verdict on question C or D, and its counts.
- `_facts_by_signal(audit, now)`: The facts recorded for each signal, in the order they were written.
- `_facts_of_answer(rows, decided_at)`: The newest row from before the answer: a signal put on HOLD can be asked about again, and each question has a row of its own.
- `read_sample(session_factory, oracle_repo, audit, now)`: The current period's signals, with the facts recorded at their questions.
- **`Yardstick`**: The bars of the observation store, on SPY's clock.
  - `_session(symbol)`: The regular-session bars of a symbol, read once.
  - `place(signals)`: Where each signal starts and whether its session has passed. Reads times, not prices.
  - `move(placed, bars)`: The stock's move minus SPY's over `bars` bars from the start, as a fraction.
- `clustered(moves, taken, other, days)`: Mean of `taken` minus mean of `other`; the two may overlap (question C) or not (D). The error comes from the sums per day of each signal's share in the difference: the signals of one day are one observation. nan where a group is empty or there are fewer than two days.
- `_look(yardstick, placed, question)`: Measures the two groups over the next session, its halves and the random control.
- `_judge(question, sample, yardstick, audit, now)`: Judges one question when its time has come; a look is journalled.
- `_finite(value)`: The number, or None for NaN and infinity.
- `judge_yardstick(session_factory, oracle_repo, bars, audit, now)`: Questions C and D for the current period, in that order, on one reading of the sample.
- `_say(name, d, sides)`: One difference between two groups, as a line.
- `_format_look(j, sides)`: The look as lines; none if there was none.
- `format_rule_question(j)`: Question C as text.
- `format_near_move(j)`: Question D as text.

## trading_system/research

### [research/__init__.py](../src/trading_system/research/__init__.py)

Strategy research (Phase 3b, docs/strategy-research-plan.md): measure what prices do after a signal, not what an account would do.

### [research/anatomy.py](../src/trading_system/research/anatomy.py)

The anatomy of a closed trade (docs/strategy-research-plan.md, section 16.2 and 16.3, "A2").

- **`Trade`**: One closed round trip of one symbol.
  - `log_return`: The trade's return as a logarithm.
  - `entry_day`: The New York day of the entry.
  - `group`: The stock's group, "other" if unknown.
  - `hold_hours`: How long it was held, in hours.
- `pair_round_trips(fills)`: Round trips from the account's fills: per symbol, in time order, a trip opens when the position goes from nothing to something and closes when it is nothing again. The entry price is the volume-weighted price of the buys, the exit price that of the sells. A trip still open is left out.
- `_vwap(rows)`: The average price of the fills, by quantity.
- `_instant(value)`: The time in UTC, as a datetime.
- `trades_from_trips(trips, exit_reason, entry_facts)`: `exit_reason(order_id)` names how an exit order ended the trip (STOP, TARGET or OTHER); `entry_facts(order_id)` gives what is known about the entry order: `limit_price`, `stop_price` and `context` (all optional).
- `r_plan(trade)`: (exit - entry) / (limit - stop): the move in units of the risk the plan took.
- `r_atr(trade)`: The trade's return divided by the ATR percent of its signal bar, if the context has one.
- `leg_split(trade, daily)`: (nights, days) as log returns, summing to the trade's. The nights are the sum over every night between the entry day and the exit day of ln(next open / close of the day); the days are the rest. `daily` has `open` and `close`, indexed by the New York date. None if a day is missing.
- **`Columns`**: The descriptive columns of section 16.2 over a set of trades: the mean return in ATR units and the split into nights and days. One definition for `paper-report` and `judge-candidates`.
- `columns(trades, daily)`: `daily`: the daily bars by symbol (`open` and `close` by New York date), or None when none were fetched. A trade without an ATR, or without the daily bars it needs, is left out of that column and only counted, never filled in.
- `describe_atr(c)`: The average result in ATRs, as text.
- `describe_legs(c)`: What the nights and the days brought, as text.
- **`SplitResult`**: The trades split in two, and whether the sides differ.
- `_daily_means(trades)`: The mean result of each entry day, in planned risks.
- `_welch(a, b)`: Welch's t of two samples; NaN if it cannot be computed.
- `_side_mean(trades)`: The mean result of these trades, in planned risks; None if no plan is known.
- `run_split(name, trades)`: One split of section 16.3: the mean R of the two sides, the t of the difference of their daily means (the unit is the day), the sign in each half of the sample by time, and the verdict.
- **`Report`**: The closed trades to describe, how many are open, how many entries filled, the daily bars.
- `_share(count, total)`: The count as a share of the total; "-" for nothing.
- `_median(values)`: The median as text; "-" for nothing.
- `format_report(report)`: Operational numbers always; numbers about the result only from MIN_CLOSED_TRADES closed trades (section 16.2), the same discipline as `judge-oracle`.

### [research/atr_candidate.py](../src/trading_system/research/atr_candidate.py)

The ATR exit candidate, judged forward in time (docs/strategy-research-plan.md, section 13.1, registered on 2026-11-07 before any code and before any result).

- **`Pair`**: One signal played out with both exits.
- **`Detail`**: The numbers behind a verdict.
- **`AtrJudgement`**: The verdict on a candidate exit, its counts and its numbers.
- `pair_up(base, candidate)`: The control's trades (live exit) beside the same signals' trades with the candidate exit, in the order of entry; a signal the candidate did not play has no pair.
- `_pairs(signals, bars, settings)`: The same signals played with the live exit and with the candidate's.
- `_mean(values)`: The mean; NaN for nothing.
- `_detail(pairs)`: The numbers of a look: means, paired t, halves, days.
- `_verdict(detail, bar)`: The verdict, and which criteria failed.
- `judge_atr_exit(audit, bars, settings, now, daily)`: The judgement of the ATR exit, or only the counts when it is not time. A look is journalled when taken, once everything it shows is computed (`daily`: the daily bars of the nights).
- `judge_paired_exit(audit, bars, settings, now, daily, name, play, bars_t)`: The rules of a paired exit candidate (section 13.1, and 18 for the trailing stop): counts below the minimum, at most MAX_LOOKS looks journalled under `name`, the bar `bars_t` (first, second).
- `format_atr_exit(j)`: The ATR exit's judgement as text.
- `format_paired_exit(j, title, unplayed)`: The judgement of a candidate exit as text.

### [research/candidates.py](../src/trading_system/research/candidates.py)

The two candidates to repair the live strategy, run forward in time (docs/strategy-research-plan.md, section 12.1, registered on 2026-11-07 before any code and before any signal).

- `journal_signal(audit, strategy, signal, when)`: Records a candidate's signal.
- `record_pass(audit, candidates, control, bars_15m, bars_1h, now, bar_start, context)`: Journals the signals of the control (already found by the observer) and of each candidate for the bar that just closed, then marks the pass. One candidate that breaks does not stop the others: its error is logged and counted. Returns the number of signals per strategy, plus `candidate_errors`.
- `journalled_signals(audit, now)`: Per strategy, the signals journalled, each (symbol, closed bar) once (a bar that was passed over twice must not count twice).
- `_price(value)`: The price as a number, or None.
- **`TradeColumns`**: The descriptive numbers of section 16.2 and 16.3 for trades played out from journalled signals: the return in units of the ATR journalled with the signal (`signal_context`, recorded from 2026-11-20 on; a signal without one is counted, never filled in), the nights and days (from `daily`; without it, none) and the five splits (the R of the plan by the signal's recorded state). The contexts are read once.
  - `trades(played)`: The played-out trades as `anatomy.Trade`s, each with its signal's context, if any.
  - `splits(played)`: The five splits of section 16.3, in their registered order.
- `format_columns(first, second)`: The lines a look prints for two sets of trades, e.g. ("candidate", ...), ("control", ...).
- `_r(value)`: A result in risk units, as text.
- `format_splits(whose, splits)`: The five splits of a look, as numbers only: no "shows something" here. The bar of section 16.3 (t 2.6, 50 trades a side, the same sign in both halves) is paper3's; for the candidates the splits are descriptive and are not read as evidence (section 16.3, last paragraph).
- `run_days(audit, now, candidate)`: (trading days on which the candidates were run, passes in which a candidate broke). With a `candidate`, only the passes that ran it count: the cycle event carries the name of every strategy it ran, so a candidate added later counts its days from its own first pass.
- **`Detail`**: The numbers behind a verdict.
- **`CandidateResult`**: One candidate's counts, verdict and numbers.
- **`Judgement`**: All the candidates, judged over the same days.
- `_trades(signals, bars, settings)`: Plays the signals out, one open trade a symbol: the trades, the number of signals, the shadow trades.
- `_mean(values)`: The mean; NaN for nothing.
- `_detail(trades, control)`: The numbers of a look, against the control.
- `_verdict(detail, bar)`: The verdict, and which criteria failed.
- `mature_signals(audit, now)`: The journalled signals old enough to count (their entry is MATURITY old), per strategy.
- `judge_candidates(audit, bars, settings, now, daily)`: The judgement of each candidate, or only the counts when it is not time. The looks taken are journalled at the end, once everything they show is computed (`daily` gives the daily bars of the nights; without it, the look shows no nights).
- `format_candidates(j)`: The judgement as text.

### [research/context.py](../src/trading_system/research/context.py)

The state of the world at every signal (docs/strategy-research-plan.md, section 16.1, "A1").

- **`MarketState`**: Where SPY stands against its 200-day average, and how volatile it is.
- `compute_market_state(spy, today)`: The market on the last completed day before `today` (New York date) from SPY's daily bars. Fewer than MIN_SPY_DAYS bars give all `None`.
- `bar_facts(bars_15m, closed_bar, config)`: (ATR(14) of the 15-minute bars up to the signal bar as a percent of its close, that close).
- `minutes_since_open(closed_bar)`: Minutes from 09:30 New York time to the START of the signal bar (the first bar is 0).
- `contexts_by_bar(audit_repo, now)`: Every `signal_context` journalled up to `now`, by (symbol, signal bar as UTC ISO text). Of the duplicates (one bar from several sources, or after a restart) the first is kept (section 16.1).
- **`ContextRecorder`**: Journals a `signal_context` for each signal it is given. Never raises.
  - `_market(today)`: The market's state, read once a day.
  - `record(signals, bars_15m, when, source)`: One event per new (symbol, bar, source). Returns how many were written.
  - `_earnings(symbol, closed_bar)`: What is known of the company's next report; unknown on any error.

### [research/crypto.py](../src/trading_system/research/crypto.py)

The crypto research: one signal on a few coins, measured the way the stock signals are (docs/strategy-research-plan.md, section 15, registered on 2026-11-14 before any result).

- `build_crypto_panel(frames)`: A panel from `open`, `close` and `volume` per pair, indexed by UTC date. BTC sets the calendar, which must have every day; the other coins are laid on it.
- `frames_from_stored(stored)`: `open`, `close` and `volume` per pair, indexed by the UTC date of each stored daily bar.
- `load_crypto_panel(repo, symbols, end)`: The development part of the stored crypto bars: every day before `end`, which is the start of the hold-out and cannot be later.
- `crypto_trend_30(panel)`: A coin is "on" on a day if its close is above its close 30 calendar days earlier (a positive 30-day return). A missing bar on either date means "off": there is no signal without both.
- `random_half(panel)`: A random half of the coins each day. The control: whatever the measurement says about it is what chance says, and the measurement must say about zero.
- `development_note()`: What a reader must know about the crypto data.

### [research/forward.py](../src/trading_system/research/forward.py)

The signal, forward in time: pick today, judge later (docs/strategy-research-plan.md, section 10).

- `close_time(day)`: The regular close of the day, in UTC.
- `open_time(day)`: The regular open of the day, in UTC.
- `next_weekday(day)`: The next day that is not a Saturday or a Sunday.
- `last_complete_day(dates, now)`: The newest day of `dates` whose bar can be taken as final at `now`.
- `load_all_panel(repo, symbols)`: Every stored daily bar, up to the newest. Only this module uses it, and only for days from FORWARD_START: the development loader (`panel.load_panel`) still stops at the hold-out.
- `random_tenth_on(day, symbols)`: The placebo's pick for one day: a tenth of the symbols, drawn from the date alone, so the same day always draws the same stocks and no later price can matter.
- `picks_on(panel, signal, day)`: The stocks `signal` selects at the close of `day`, from the prices up to that close.
- **`RecordResult`**: What a run of `forward-record` wrote, or why nothing.
  - `line()`: The same as one line.
- `_entries(audit, now)`: The recorded picks since the start.
- `record_picks(audit, repo, now)`: Writes the picks of the newest complete day, once. Safe to call every hour.
- **`Variant`**: One recorded signal, filter and horizon, with its numbers and verdict.
  - `label`: Its name in the report.
- **`ForwardReport`**: The state of the whole forward test.
- `_valid_picks(entries, panel)`: Per signal and day, the first record that was made in time; and how many were late.
- `_on_frame(panel, picks, regime)`: The picks as a table of days and stocks, without the days the filter rules out.
- `evaluate(audit, repo, now)`: Judges every variant on the picks that were recorded in time.
- `_verdict(signal, m, elapsed)`: The verdict by the written criteria.
- `format_report(report)`: The report as text.

### [research/intraday.py](../src/trading_system/research/intraday.py)

What prices do in the hours after an intraday signal, against what they do anyway.

- **`Session`**: The regular sessions as arrays: days down, the 26 bar slots, then the stocks. Missing = NaN.
- `load_bars(repo, symbols, end)`: The development part of the stored 15-minute bars, as `Session` arrays. Refuses to go past the start of the hold-out.
- `build_session(stored)`: `Session` arrays from bars per symbol (UTC index; open, high, close). Only the regular session counts: bars starting 09:30 to 15:45 New York time, on the quarter hour.
- `forward_to_close(session)`: Per day, entry slot and stock: the return from that bar's open to the close of the session.
- `orb_30m_long(session)`: (fired, entry_slot): per day and stock, whether the signal fired, and the slot of the bar it enters at. The first close above the opening range's high, from 10:00 to 13:45.
- `random_entry(session)`: The control: a random tenth of the stocks each day, drawn from the date alone.
- **`IntradayCriteria`**: The written criteria, met or not.
  - `all_met`: True if every one is met.
- **`IntradayMeasurement`**: What a signal did from its bar to the close.
  - `usable`: True if at least one day could be compared.
- `measure_intraday(session, signal, cost)`: Measures a signal against all the stocks over the same windows.
- `record_intraday_trial(audit, m, universe_size)`: One more variant tried (same journal as the daily ones, so the count is one count).
- `format_intraday(m)`: The measurement as text.
- `development_note()`: What a reader must know about the 15-minute data.

### [research/measure.py](../src/trading_system/research/measure.py)

What prices do after a signal, against what they do anyway.

- **`MeasureRules`**: What differs from one market to the next; the measurement itself does not. The default is the stock market of the research plan's sections 8 to 9. The crypto rules are in research/crypto.py (plan section 15).
- **`Slice`**: The average difference per day (a fraction: 0.01 is 1 %) over some set of days.
- **`Criteria`**: The written criteria, met or not.
  - `all_met`: True if every one is met.
- **`Measurement`**: What a daily signal did over one horizon.
  - `usable`: True if at least one day could be compared.
- `forward_returns(panel, horizon)`: Per stock and for SPY: the return from the open of the next day to the close `horizon` days after the signal day. Missing where the window leaves the panel or touches a blanked day.
- `_slice(label, values, mask, events, lag)`: The numbers of the chosen days.
- `measure(panel, on, signal, horizon, cost, rules)`: The signal `on` (True where it is on, shaped like the panel) over the panel's days.
- `_criteria(net, by_year, independent_events, net_values, days, years, min_events)`: Checks the written criteria.
- `format_measurement(m)`: The measurement as text.
- `development_note()`: What a reader must know about the daily data.

### [research/overlays.py](../src/trading_system/research/overlays.py)

Variants 21, 22 and 23, judged forward in time (docs/strategy-research-plan.md, section 17, registered on 2026-12-06 before any code and before any number).

- **`Point`**: One trade's value in a series.
- **`Row`**: A played-out trade with the context journalled for its signal ({} if none).
- **`View`**: The trades on a view's side, and those they are compared with.
- **`Detail`**: The numbers behind a verdict.
- **`OverlayJudgement`**: The verdict on one view, its counts and its numbers.
- `_rows(signals, bars, settings, contexts)`: The played trades, with the state of the world at their signals.
- `_point(row, value)`: The trade as a point, with its own result or another value.
- `earnings_view(rows)`: Variant 21: no report in the next two sessions, against every trade with a known calendar.
- `risk_parity_view(rows)`: Variant 22: inverse-ATR weights (mean 1 over the sample, kept within [1/3, 3]), paired with the same trades at weight 1.
- `stress_view(rows)`: Variant 23: the dip trades taken at a SPY volatility percentile of at least 67, against those below it.
- `_positive(value)`: True for a number above zero.
- `_mean(values)`: The mean; NaN for nothing.
- `_detail(view)`: The numbers of a look, against the comparison.
- `_spread(values)`: The standard deviation; 0 for fewer than two values.
- `_verdict(detail, bar, paired)`: The verdict, and which criteria failed.
- `judge_overlays(audit, bars, settings, now)`: The judgement of variants 21, 22 and 23, or only their counts when it is not time. The looks taken are journalled at the end, once everything they show is computed.
- `format_overlays(results)`: The judgements as text.

### [research/panel.py](../src/trading_system/research/panel.py)

The daily bars of the research universe as aligned tables (dates down, symbols across).

- **`Panel`**: Daily bars of many stocks side by side, with the market next to them.
  - `dates`: The days.
  - `symbols`: The stocks.
- `build_panel(frames, artifacts)`: A panel from `open` and `close` columns per symbol, indexed by date. SPY (the market) sets the calendar and is kept apart from the stocks.
- `frames_from_stored(stored)`: `open` and `close` per symbol, indexed by the New York date of each stored daily bar.
- `load_panel(repo, symbols, end)`: The development part of the stored daily bars: every day before `end`, which is the start of the hold-out and cannot be later.
- `big_moves(panel, threshold)`: Daily moves beyond `threshold` that are still in the panel, largest first. The report lists them: each one is either a real move or an artifact that must be cut out.

### [research/paper_report.py](../src/trading_system/research/paper_report.py)

`paper-report`: what the real paper orders of one account have done (plan section 16.2).

- `exit_reason_of(order_type)`: A sell that was a stop order is a stop, one that was a limit order is the target.
- `daily_frame(bars)`: `open` and `close` indexed by the New York date, as the research panel keeps them.
- **`DailyBars`**: The daily SIP bars for the nights of section 16.2 (adjusted for splits and dividends, as every bulk fetch is), as `daily_frame`s by symbol. Read-only, and each symbol is fetched once: a second call asks Alpaca only for the symbols it has not fetched from that start or earlier.
- `entry_lookup(session_factory, audit, now)`: `broker order id -> {limit_price, stop_price, context}` for an entry order, from our own journal.
- `gather(broker, data, session_factory, audit, now, since)`: Builds the report for the fills since `since`. The daily bars for the nights are fetched only from the number of closed trades at which the result is shown.
- `run(settings)`: The report for the account of this process's keys, as text.

### [research/signals.py](../src/trading_system/research/signals.py)

The signals under test: for each day and stock, "on" or not, from the prices up to that day's close and nothing later. A signal is a table of True/False with the shape of the panel.

- **`Signal`**: A research signal: how it is built and how long it is held.
- `_rank(values, method)`: Each stock's place among the stocks of its day, 0 to 1, missing where it has no value or the day has too few stocks.
- `momentum_12_1(panel)`: The tenth of the stocks that rose most over the last year, leaving out the last month.
- `reversal_1w(panel)`: The tenth of the stocks that fell most over the last five trading days.
- `high_52w(panel)`: The tenth of the stocks whose close is nearest to their highest close of the last 252 trading days (today included): close / highest close, 1.0 at a new high. Variant 20 of the research plan (section 14), run forward in time only, and therefore NOT in `SIGNALS` below: nothing here offers it to `measure-signals`, which would look at it on the past. A stock needs all 252 days. Ties (several stocks at a new high on a broad rally) are broken by symbol, so the pick is always the same tenth, never a larger group.
- `random_tenth(panel)`: A tenth of the stocks, drawn at random each day. The control: whatever the measurement says about it is what chance says, and the measurement must say about zero.
- `with_regime_filter(on, panel, name)`: `on` kept only on the days the market is in the named regime: "spy200" = SPY closes above its 200-day average (known at that close).

### [research/stats.py](../src/trading_system/research/stats.py)

The one statistic the measurements stand on: the mean of a daily series whose observations overlap, with a standard error that knows it.

- **`HacMean`**: A mean with a standard error that allows for overlapping windows.
- `hac_mean(values, mask, lag)`: The mean of `values` where `mask` is true (and the value exists), with a Newey-West standard error. A day left out stays in the time axis, so the lags still mean "days apart".

### [research/trailing_candidate.py](../src/trading_system/research/trailing_candidate.py)

The trailing stop without a target, judged forward in time: variant 24 (docs/strategy-research-plan.md, section 18, registered on 2026-12-17 before any code and before any result).

- `_pairs(signals, bars, settings)`: The same signals played with the live exit and with the trailing stop.
- `judge_trailing_exit(audit, bars, settings, now, daily)`: The judgement of the trailing stop, or only the counts when it is not time. A look is journalled when taken, once everything it shows is computed (`daily`: the daily bars of the nights).
- `format_trailing_exit(j)`: The trailing stop's judgement as text.

### [research/trials.py](../src/trading_system/research/trials.py)

The count of variants tried.

- `variant_key(signal, regime_filter, horizon)`: The name a variant is counted under.
- `record_trial(audit, measurement, regime_filter, universe_size, market, when)`: Journals a measurement, so that every variant tried is counted.
- `trial_counts(audit, market)`: (runs, distinct variants) recorded so far for one market.

## trading_system/risk

### [risk/daily_equity.py](../src/trading_system/risk/daily_equity.py)

The baseline of the daily loss guard: the account's equity at the start of the trading day.

- `trading_day(moment)`: The exchange's calendar date at `moment`. A naive `moment` is taken as UTC.
- `day_marker(day)`: How a trading day is stored in runtime_state.daily_equity_date: midnight UTC of that date. Only the date part is ever read back (SQLite returns it without a timezone).
- `has_start_equity_for(state, day)`: True if `state` already holds a baseline recorded for the trading day `day`.
- `choose_start_equity(equity, previous_close_equity)`: The previous close's equity when the broker reports a positive one, else the current equity.
- `with_daily_start_equity(state, now, equity, previous_close_equity)`: `state` with the baseline for the trading day of `now`.

### [risk/engine.py](../src/trading_system/risk/engine.py)

The rules that size an entry or refuse it: the last word before execution.

- **`RiskEngine`**: Judges a signal against the account, the positions and the limits.
  - `__init__(settings, clock)`: `clock` says what time it is for the signal-expiry and trading-day checks. The live system leaves the default (the real time); the backtest passes the time of the bar it is replaying, so that the same rules judge a signal from last month.
  - `evaluate_signal(signal, account, positions, active_orders, current_price, state)`: The decision and, if it is yes, the order that is allowed.
- `_refused(signal, why)`: A no, with its reason.
- `_entry_price(order)`: The price of a pending entry; evaluate_signal has refused unpriced ones already.

### [risk/entry_plan.py](../src/trading_system/risk/entry_plan.py)

The entry plan: limit, stop and take-profit prices of one long bracket order (C3).

- **`InvalidEntryPlan`**: The prices cannot form a valid bracket; the message says why.
- **`EntryPlan`**: The three prices of an entry: limit, stop, target.
- **`AtrExit`**: Stop and target as multiples of the ATR (a CANDIDATE, docs/strategy-research-plan.md, section 13.1). The live path does not read it: it plans with `stop_loss_pct` and `take_profit_pct`.
- `atr_exit_percentages(atr, close, rule)`: (stop %, target %) as fractions of the price for an ATR exit: the multiples of the ATR as a share of the signal bar's close, ready for `build_entry_plan`. Raises InvalidEntryPlan for an ATR or a close that is not a usable positive number, or a stop of 100 % or more.
- `price_tick(price)`: The smallest price step at this price.
- `_round_to_tick(price, rounding)`: The price on a step, rounded the way asked.
- `build_entry_plan(reference_price, limit_buffer_pct, stop_loss_pct, take_profit_pct)`: Prices for a long bracket order around `reference_price`.

## trading_system/runtime

### [runtime/account_check.py](../src/trading_system/runtime/account_check.py)

A look at the account against our records, before anyone trusts it (Phase 6.5).

- **`AccountCheck`**: The account against our records, at one moment.
  - `problems`: Reasons not to resume trading. Empty means the account agrees with our records.
  - `ok`: True if there is no reason not to trade.
- `check_account(broker, execution, order_repo, now)`: Refreshes our orders, reads the account and finds what does not agree.
- `format_account_check(check)`: The check as text.

### [runtime/cycle.py](../src/trading_system/runtime/cycle.py)

One pass of the trading loop, with everything it needs handed in (task 1.7).

- **`EntriesReport`**: What a pass over the newest bar did.
- **`Outcome`**: What became of one signal on one pass.
- **`HeldSignal`**: A signal that waits for an answer, with the bars it came from.
- **`ModelHold`**: The model's own HOLD on a signal: when it was asked, and how far the price then was from the closed bar (percent, whatever the direction).
- `_away_pct(price, bar_close)`: How far the price is from the bar's close, in per cent.
- `_amount(value, what)`: A number Alpaca sends as text. Every field of its models can come back empty (the paper account leaves several empty), and an empty amount is not zero: the cycle stops with a message that says which one, instead of a bare error from `Decimal(str(None))`.
- `ensure_daily_start_equity(broker, state_repo, state, now)`: `state` with today's start-of-day equity, recorded once per trading day.
- **`TradingCycle`**: One pass of the trading loop, from the closed bar to the orders.
  - `watchlist`: The symbols this loop trades.
  - `run_entries(now, expected_bar_start)`: One pass over the newest bar, recorded: the outcome goes into the journal, and an error in a signal raises an alert. (The pass itself is `_run_entries`.)
  - `_publish_account(force)`: The account's numbers for the metrics (equity, open positions, gross exposure): after each look for entries, and from the housekeeping at most once a minute (`force=False`) so that they are real also while the market is closed. Two reads from the broker; whatever goes wrong is a missing number and nothing else: the metrics must not be able to stop the trading.
  - `_peak(equity)`: The highest equity the account has had: by the journal, which has one number per look for entries since the first one, and by what this process has seen itself. None while the journal cannot be read: "not known" must not look like "at its highest".
  - `_journal(now, bar_start, report)`: Writes what the pass did to the journal; a failure costs only the record.
  - `_equity_now()`: The equity for the journal, or None.
  - `_alert(title, message)`: A CRITICAL log line, and a journal entry that outlives the log.
  - `_run_entries(now, expected_bar_start)`: Signals from the newest closed bar, through risk, into orders.
  - `_journal_context(signals, bars_15m, now)`: The state of the world at each signal, into the journal (plan section 16.1). Best effort.
  - `revisit_held(now)`: Looks again at every signal that waits, while the signal is still valid. Returns how many signals were ordered. Called on every tick of the runner that did not look for new entries. A signal the model put on HOLD is not put to it again before the price has moved (`_worth_asking`); one that got no answer, or had no usable price, is tried every time.
  - `_release(signal_id)`: Forgets a signal that no longer waits.
  - `_worth_asking(signal, away_pct, now)`: False while a signal the model has put on HOLD looks to it as it did then.
  - `_enter(signal, state, bars_15m, bars_1h, now)`: One signal through live price, risk (a first look, when there is an Oracle), Oracle, risk and execution. The cheap checks come first: no Oracle call is spent on a signal that cannot be traded at a usable price or that risk would refuse.
  - `_usable_price(symbol, bar_close)`: The last trade if an entry can be planned around it, else None. None is not final: a quiet symbol prints again in a minute. The signal is tried on the next tick and lapses with its own expiry if the price never becomes usable.
  - `_save_risk_decision(decision)`: Keeps the decision; a failure costs only the record.
  - `_ask_oracle(signal, state, bars_15m, bars_1h, price, now, account, positions)`: The Oracle's verdict on a signal, told the account as `_enter` has just seen it. A provider is meant never to raise; if one does, that is a HOLD marked as a failure, not a veto: an Oracle that could not answer has said nothing about the signal.
  - `_journal_facts(request, bar_close, price, now, news_known)`: One row of what is true at this question (docs/oracle-provider-task.md, section 5.5), written before the answer. A record and never a condition: whatever breaks here, the question is still put.
  - `_news_for(signal, now)`: The news the Oracle may see about the signal's stock, and a line in the journal of which articles it was shown (so that its verdicts can be judged against them later). News is a help and never a condition: a cache that cannot be read means no news, not no signal. None: there is no cache or it could not be read, so nobody knows whether there is news.
  - `_snapshot(now)`: The account as it is right now. Taken per signal: an order placed for the previous signal of this cycle must count towards the limits of the next one.
  - `run_housekeeping(now)`: What has to happen whether or not anything is traded, and also while trading is halted: orders brought up to date from the broker, stale entries cancelled, positions without a stop found, fills recorded. A halt stops new entries; it must not stop anyone from watching the ones that exist.
  - `_publish_halt()`: Whether trading is halted, for the metrics. Read again on every tick: `resume-entries` and `pause-entries` run in a process of their own.
  - `_reconcile(now)`: Refreshes our orders from the broker.
  - `_record_fills(now)`: Stores the new fills, from the last one on record.

### [runtime/heartbeat.py](../src/trading_system/runtime/heartbeat.py)

The loop's pulse, as a small file that other processes can read.

- **`Heartbeat`**: The file the loop writes to show that it is alive.
  - `beat(fields, now)`: Replaces the file with `fields` and the time. Written whole under another name and renamed, so a reader never sees half a file.
- `read_heartbeat(path)`: What the loop last wrote, or None if there is no file or it cannot be read.

### [runtime/late_bars.py](../src/trading_system/runtime/late_bars.py)

Counts the signals that are lost because a stock's bar came late (2026-12-27).

- **`LateBars`**: Counts the signals lost because a bar came late.
  - `look(bars_15m, bars_1h, expected_bar_start, now)`: (symbols without the newest bar, signals on bars that came after their pass). Called once a pass, with the bars it works on. A count, never a condition: whatever breaks here is logged.
  - `_look(bars_15m, bars_1h, expected, now)`: How many symbols lack the bar now, and how many signals were lost on earlier ones.
  - `_was_a_signal(symbol, bar, bars, hourly, now)`: What the strategy would have said about the symbol, had the bar been there in its time.

### [runtime/observe.py](../src/trading_system/runtime/observe.py)

The Oracle observer: the live strategy over ~133 more stocks, asked about, never traded.

- **`ObservationCycle`**: The observer's pass: signals, questions and candidates, never an order.
  - `run_housekeeping(now)`: Nothing to keep: there are no orders, positions or fills of this cycle's own.
  - `revisit_held(now)`: Nothing waits here.
  - `run_entries(now, expected_bar_start)`: One pass over a closed bar; a crash is recorded and raised on.
  - `_observe(now, expected_bar_start)`: The pass itself: updates the store, finds the signals, asks the Oracle, records the candidates.
  - `_update_extra(now)`: The extra stocks' bars, from their own, shorter window. Whatever goes wrong here is logged and leaves the pass on the registered symbols alone: a stock with stale bars gives only expired signals, and those are not asked about.
  - `_journal_candidates(control, bars_15m, bars_1h, now, bar_start)`: The candidates' signals (and the control's) into the journal. Whatever goes wrong here is logged and leaves the Oracle's work untouched.
  - `_load(now)`: The stored bars of the observed symbols, cut and aligned as the live loop does.
  - `_ask_about(signal, state, bars_15m, bars_1h, now)`: Puts one signal to the Oracle. False if there was no usable price to put with it. The verdict is ignored: it is recorded by the Oracle's own record, which is the point.
  - `_record(now, bar_start, report, detail)`: Writes what the pass did to the journal.

### [runtime/orchestrator.py](../src/trading_system/runtime/orchestrator.py)

Builds the loops from the settings and starts them.

- **`Orchestrator`**: Puts the parts together for each command.
  - `session_factory`: One engine per Orchestrator, created on first use so that an injected state repository never needs a database.
  - `build_cycle(is_paper)`: Wires the broker, the data, the engines and the repositories into one cycle.
  - `_stored_bars(data)`: The live loop's bars from the candle store of its own database (data/live_bars.py), or None when LIVE_BARS_FROM_STORE is off and the whole window is downloaded every pass.
  - `_context_recorder(source)`: The recorder of the state of the world at each signal (plan section 16.1), or None when SIGNAL_CONTEXT_ENABLED is off. Nothing is opened until the first signal.
  - `build_observation_cycle()`: The Oracle observer (runtime/observe.py): a cycle that can ask the Oracle about signals and can place no order. It reads the bars from the observation store.
  - `run_observation(handle_signals)`: Runs the observer until SIGINT or SIGTERM. Nothing is paused on the way out: it holds no orders and no positions.
  - `build_fractional_cycle()`: The fractional paper trial's loop (docs/fractional-paper-trial.md): REAL paper orders, in the account of the keys this process was given, which must not be the live loop's.
  - `_signal_question()`: The asking half of the live cycle, for the fractional loop (runtime/question.py).
  - `run_fractional(handle_signals)`: Runs the fractional loop until SIGINT or SIGTERM. Positions and stops stay as they are on the way out: the stops are the broker's, and the next start renews what has expired.
  - `_start_metrics()`: Serves /metrics when METRICS_ENABLED is on (docs: the backend's Prometheus scrapes it). A port that cannot be taken is an error in the log and nothing more: the metrics are an addition, they must not stop the trading.
  - `_open_news()`: The news cache for the Oracle, or None if the Oracle is off or the cache cannot be opened (then the Oracle is asked without news; the cache is filled by `fetch-news`).
  - `run(is_paper, handle_signals, pause_on_shutdown)`: Runs until SIGINT or SIGTERM (Ctrl+C, `docker stop`).
  - `_stop_on_signals(runner)`: Makes SIGINT and SIGTERM end the runner's wait at once. Returns a function that puts the previous handlers back, or None when this is not the main thread (where Python allows no signal handlers).
  - `pause_entries()`: Stops new entries until they are resumed.
  - `resume_entries()`: Lifts the halt without looking at the account.
  - `reconcile_now(is_paper)`: Compares the account with our records once (see runtime/account_check.py).
  - `resume_entries_checked(force)`: Lifts a halt only after the account has been looked at again. Returns (resumed, the check). Not halted: nothing to do, no check. Problems found: the halt stays, unless `force` says the owner has seen them and goes on anyway.
  - `status()`: Prints the halt and the day's start equity.

### [runtime/question.py](../src/trading_system/runtime/question.py)

The question half of the live cycle, for a loop that places its orders some other way.

- **`SignalQuestion`**: Asks the Oracle about a signal by the live loop's rules, for a loop of another kind.
  - `put(signal, bars_15m, bars_1h, price, now, equity, day_start_equity, positions)`: The model's word on the signal, or None: it has put the signal on HOLD and nothing it could see has changed since, so it is not asked again now.
  - `forget(signal_id)`: The signal is finished: bought, vetoed, refused or expired.
  - `run_entries(now, expected_bar_start)`: Not supported: this class only asks.
  - `run_housekeeping(now)`: Not supported: this class only asks.

### [runtime/reconciliation.py](../src/trading_system/runtime/reconciliation.py)

Keeping the database in line with the broker: order states and fills.

- **`OrderReconciliation`**: What a refresh of the orders found.
- `reconcile_orders(broker, execution, order_repo, now)`: Refreshes every order that may still change from the broker's record of it.
- `_listed_orders(broker, orders)`: The broker's word on the orders, by our id, from one request; legs count as orders. Empty when there are too few to be worth a list, or it could not be read (then each is asked about).
- `_handle_unknown_order(order, order_repo, report, now)`: Decides about an order the broker does not know: never sent, or to be looked at.
- `record_fills(broker, order_repo, after)`: Stores the executions since `after` and returns (how many were new, where to resume).

### [runtime/runner.py](../src/trading_system/runtime/runner.py)

The schedule of the trading loop (task 1.7).

- **`Runner`**: Wakes the cycle at the right moments, until it is told to stop.
  - `stop()`: Asks the loop to stop.
  - `_sleep_until_stopped(seconds)`: Waits `seconds`, or until stop() is called, in slices of one second.
  - `stopped`: True once it has been asked to stop.
  - `run()`: Ticks until it is stopped.
  - `tick()`: One round: housekeeping, the entry look-up if it is due, then wait until the next thing that needs doing.
  - `_pause(seconds, market_open, clock_error)`: Says how the loop is (and when it will next say so), then waits.
  - `_beat(next_within, market_open, clock_error)`: Shows that the loop is alive; never raises.
  - `_revisit_held(now)`: Looks again at the waiting signals; an error does not stop the loop.
  - `_look_for_entries(now)`: True if the entry look-up ran on this tick (whatever its outcome).
  - `_seconds_until_next_event(now)`: How long to sleep: until the next bar, but no longer than the poll.

### [runtime/schedule.py](../src/trading_system/runtime/schedule.py)

When the trading cycle runs: once per closed 15-minute bar, not once per minute.

- `bar_boundary(now)`: The latest bar boundary: `now` rounded down to a multiple of the bar length (UTC; the US exchange's offset from UTC is a whole number of hours, so its boundaries agree). The bar that ended there is the newest closed bar.
- `expected_bar_start(now)`: The start time (Alpaca stamps bars with it) of the newest closed bar at `now`.
- `is_regular_session(moment)`: Whether `moment` falls in the regular session: a weekday from 09:30 up to (not including) 16:00 New York time. The live loop looks for entries only then, and the backtest follows it. Holidays and early closes are not known here: there are simply no bars on those days (or after the early close).
- `regular_session_mask(index)`: `is_regular_session` for every instant of `index` at once (naive instants are UTC).

## trading_system/storage

### [storage/backup.py](../src/trading_system/storage/backup.py)

Archive copies of the SQLite database.

- `archive_name(name)`: The file names of the archives of `name`.
- **`BackupError`**: The database could not be copied, or the copy is not a usable database.
- **`BackupResult`**: The archive that was written, and what was removed.
- `database_file(database_url)`: The file behind a SQLite URL. Other databases have no single file to copy.
- `_snapshot(source, target)`: A consistent copy of `source` in `target`, as one self-contained file.
- `_check(snapshot)`: The snapshot opens, passes SQLite's integrity check and carries a migration revision (so it is one of our databases and not an empty file).
- `archives(out_dir, name)`: The archives of `name` in `out_dir`, oldest first (the timestamp in the name sorts as text).
- `backup_database(database_url, out_dir, keep, now, name)`: Writes `<name>-YYYYMMDD-HHMMSS.db.gz` (UTC) to `out_dir` and keeps the newest `keep` archives of that name. Raises BackupError, and then changes nothing in `out_dir`.

### [storage/database.py](../src/trading_system/storage/database.py)

SQLite as the bot uses it: the engine, the sessions, the waiting time.

- `set_sqlite_pragma(dbapi_connection, connection_record)`: Foreign keys and WAL, on every new connection.
- `get_engine(database_url)`: The engine of a database address; SQLite waits for a lock instead of failing.
- `get_session_factory(engine)`: The sessions of an engine.
- `sqlite_file(url)`: The file a SQLite URL names, or None for any other database (or one in memory).
- `same_database(first, second)`: True if two addresses are one database.

### [storage/models.py](../src/trading_system/storage/models.py)

The tables of the bot's own database.

- **`Base`**: The parent of the tables.
- **`StrategySignalModel`**: The signals, once each.
- **`OracleDecisionModel`**: Every answer of the Oracle.
- **`MarketBarModel`**: A closed candle from Alpaca (Phase 3.2). A cache, not a record: `fetch-history` can rebuild all of it. Prices are floats, as they are in the data frames the strategy reads.
- **`RiskDecisionModel`**: Every decision of risk, with its reason.
- **`OrderIntentModel`**: The orders risk allowed.
- **`BrokerOrderModel`**: The orders, by our own id.
- **`FillModel`**: The executions of the orders.
- **`RuntimeStateModel`**: The one row that must survive a restart: the halt and the day's start equity.
- **`AuditEventModel`**: The journal: what the system did, one JSON object a row.
- **`ReconciliationCheckpointModel`**: A table of the first schema; no code writes or reads it.

### [storage/news.py](../src/trading_system/storage/news.py)

The news cache (`news.db`, setting NEWS_DATABASE_URL): what Alpaca's news API said about our symbols, kept so that the Oracle can be told "what was said about AMZN in the last day" without a call to Alpaca at every decision, and so that its verdicts can be judged against what was known.

- **`NewsBase`**: The parent of the news tables.
- **`NewsArticleModel`**: The articles, by Alpaca's id.
- **`NewsSymbolModel`**: Which article is about which stock.
- **`NewsItem`**: An article as the cache takes it (data/news.py builds it from Alpaca's).
- **`StoredNews`**: An article as it is read back.
- **`SaveReport`**: How many articles were new, changed or already there.
- **`NewsRepository`**: Writes and reads the news cache.
  - `save(items, seen_at)`: Stores the articles. A new one gets `first_seen_at = seen_at`. One already stored is replaced only if the provider changed it since (`updated_at` is later), keeping its `first_seen_at`; otherwise it is left alone. The same article twice in `items` counts once (the later copy wins).
  - `_row(item, seen_at)`: The article as a table row.
  - `for_symbol(symbol, before, max_age, limit, max_symbols, seen_by)`: The newest articles about `symbol` published at or before `before` and not older than `max_age`, newest first, at most `limit`.
  - `latest_created_at()`: The publication time of the newest stored article, or None if there is none.
  - `count()`: How many articles are stored.
- **`SameNewsDatabaseError`**: The news file was pointed at another database that is not its own.
- `open_news_store(news_url, *other_urls)`: The news repository on its own file, created with its tables if it is new. Refuses to work if the URL names the same database as any of `other_urls` (the trading and research files).

### [storage/repositories.py](../src/trading_system/storage/repositories.py)

Repositories over the SQLAlchemy models.

- **`SignalRepository`**: Keeps the signals, once each.
  - `save_signal(signal)`: Saves a signal. Returns True if saved, False if it already exists (duplicate).
- **`RiskDecisionRepository`**: Why a signal was traded or not. The decision is the only place that says it: the log says it once and rotates away.
  - `save(decision)`: Needs the signal to be saved first (the table points at it).
- **`AuditRepository`**: A journal of what the system did, one JSON object per event. Small and append-only: the reports read it, and the metrics take the account's highest equity from it.
  - `record(event_type, details, when)`: Writes one event to the journal.
  - `events(event_type, start, end)`: (when, details) of the events of a type in [start, end), oldest first.
  - `highest(event_type, field)`: The largest number `field` has had in the details of the events of a type (it may be kept as text), or None if no event has one.
- **`OrderRepository`**: Keeps the order intents, the orders and their fills.
  - `save_intent(intent)`: Saves an order intent and returns its id.
  - `save_broker_order(order)`: Inserts the order, or updates it when this client_order_id is already stored.
  - `list_unsettled_orders()`: Orders that may still change at the broker: every status but the final ones.
  - `save_fill(broker_order_id, execution_id, price, quantity, timestamp)`: Saves a fill. Returns True if saved, False if it already exists.
  - `fills_known_until()`: Up to when the record of the executions is complete, as far as the record itself can tell: the newest stored fill, or before the first one the oldest order that was really sent. None: no order ever went to a broker, so no fill can be missing.
- **`OracleDecisionRepository`**: What the Oracle said, answer by answer.
  - `save(decision)`: Keeps one answer.
  - `final_decision_for(signal_id)`: The latest APPROVE or VETO for the signal. A HOLD, and an answer that never came, are not decisions and are never returned.
  - `replay_export()`: One entry per signal the Oracle was asked about, for the backtest's `--replay-oracle`: its final decision, or, if it never made one (HOLD until the signal lapsed, or no answer), the latest answer.
  - `_decision(row)`: The row as a decision, its time in UTC.
- **`MarketBarRepository`**: Closed candles by symbol and timeframe (Phase 3.2). Frames go in and come out in the canonical shape of data.bars, so the strategy and the backtest read them like any other bars. Times are stored as UTC.
  - `replace(symbol, timeframe, bars, adjustment, fetched_at, everything)`: Stores the bars, replacing what is stored for the same instants (a bar that was corrected later wins). With `everything` all stored rows of the symbol and timeframe go first, in the same transaction: the history is replaced, not extended. Returns the number of rows written.
  - `load(symbols, timeframe, start, end)`: The stored bars of each symbol that has any, from `start` (inclusive) to `end` (exclusive); either may be left open.
  - `delete_before(moment)`: Deletes the bars of every symbol and timeframe that start before `moment`; returns how many. Only for a store that is a cache of the live loop (data/live_bars.py): the bars of the observation store are what the registered experiments are judged on.
  - `span(symbol, timeframe)`: The first and the last stored bar start, or None if nothing is stored.
  - `has_other_adjustment(symbol, timeframe, adjustment)`: True if any stored bar of the series was downloaded on another price basis.
- `_optional(value)`: A missing value in a data frame is NaN (or None); the database wants NULL.
- `_optional_int(value)`: The value as a whole number, or None.
- **`StateRepository`**: Keeps the one row of runtime state.
  - `get_state()`: Returns the runtime state, creating the default row on the very first call.
  - `save_state(state)`: Writes the state over the old one.
  - `save_daily_start_equity(equity, equity_date)`: Records the start-of-day equity and its trading day, touching nothing else.
  - `_read()`: The state, or None before the first run.

### [storage/research.py](../src/trading_system/storage/research.py)

The strategy research's own candle file (`research.db`, setting RESEARCH_DATABASE_URL).

- **`SameDatabaseError`**: The research file was pointed at the trading database.
- `open_research_store(research_url, trading_url)`: The candle repository on the research file, created with its table if it is new.
- `open_observe_store(observe_url, trading_url)`: The candle repository on the observation file (15-minute and 1-hour bars of ~155 symbols). Same shape and the same rule as the research file: never trading.db.
- `open_crypto_store(crypto_url, trading_url, research_url)`: The candle repository on the crypto file (daily bars of a few coins, plan section 15). Same shape as the research file, with one more rule: it must not be the research file either, because the stocks in research.db are the baseline of `measure-signals`.

## trading_system/strategy

### [strategy/atr.py](../src/trading_system/strategy/atr.py)

The ATR of a window of bars, as the live code computes it (for the ATR exit candidate, docs/strategy-research-plan.md, section 13.1). Nothing in the live path reads this.

- `atr_and_close(window, config)`: (ATR, close) at the LAST bar of `window`: the 15-minute bars up to and including the signal bar, which is what the live loop's indicators see (`calculate_indicators`, Wilder, `atr_period`). None when it is not defined (too few bars, or no usable numbers).

### [strategy/base.py](../src/trading_system/strategy/base.py)

What a strategy is, so that several can be run and compared on the same data.

- **`BaseStrategy`**: What every strategy offers: a name, a version and signals from closed bars.
  - `version`: Identifies the strategy and its parameters. It goes into every signal's id, so a changed parameter is a different strategy in the records.
  - `generate_signals(data_15m, data_1h, eval_time)`: LONG signals for the bars that had closed by `eval_time`. `data_15m` and `data_1h` hold, per symbol, the bars the strategy is shown (the live loop's window).
  - `candidate_bars(bars_15m, bars_1h)`: Optional speed-up for the backtest. For one symbol's 15-minute bars (sorted, one row per instant; `bars_1h` are its hourly bars, same shape), a boolean array: True where a signal is POSSIBLE on that bar. It may say True for a bar that gives no signal, but must never say False for one that does: the strategy still decides. None (the default) means no hint, ask about every bar.

### [strategy/config.py](../src/trading_system/strategy/config.py)

The numbers of the live strategy.

- **`StrategyConfig`**: The periods and the bounds of the trend strategy; its version goes into every signal's id.

### [strategy/dip_cross.py](../src/trading_system/strategy/dip_cross.py)

`dip_in_uptrend`: buy a sharp dip inside a rising hourly trend (docs/strategy-research-plan.md, section 14, variant 19, registered on 2026-11-09 before any code and before any signal).

- **`DipInUptrendStrategy`**: Buys a dip (RSI under the bound) while the hourly trend is up; variant 19.
  - `version`: The version, with the two numbers of the rule in it.
  - `generate_signals(data_15m, data_1h, eval_time)`: The signals of the bar that closed before `eval_time`.
  - `candidate_bars(bars_15m, bars_1h)`: Possible where the session RSI is below the line and the bar starts late enough, put back on the rows of the full frame (False outside the session).

### [strategy/ema_crossover.py](../src/trading_system/strategy/ema_crossover.py)

The two strategies of the original Money_bot, ported (Phase 3.3a).

- **`EmaCrossoverConfig`**: The numbers of the original bot's crossover strategy.
- **`EmaCrossoverStrategy`**: The crossover with a pullback of the original bot (Money_bot).
  - `version`: The version from its settings.
  - `_indicators(bars)`: The columns the original adds before it judges: short_ema, long_ema (and volume_sma for the strict bot), each empty until its window is full.
  - `_htf_ema(hourly)`: The hourly trend line; empty until there are enough bars.
  - `generate_signals(data_15m, data_1h, eval_time)`: The signals of the bar that closed before `eval_time`.
  - `candidate_bars(bars_15m, bars_1h)`: Possible where the uptrend, the pullback, the volume and the hourly EMA 200 all (nearly) hold, from indicators computed once for the whole history.

### [strategy/registry.py](../src/trading_system/strategy/registry.py)

The strategies that can be chosen by name (`backtest --strategy NAME`, `compare-strategies`).

- `strategy_names()`: The names the backtest can be asked for.
- `get_strategy(name)`: The strategy of that name; ValueError with the choices for an unknown one.

### [strategy/session_cross.py](../src/trading_system/strategy/session_cross.py)

Two candidates to repair the live strategy (docs/strategy-research-plan.md, section 12).

- `_minutes(instants)`: The New York minute of the day of each instant (the clock change is handled by the zone).
- `_instants(frame)`: The start of each row as a UTC time, from the `timestamp` column or the index.
- `session_mask_15m(instants)`: True for the 15-minute bars of the regular session.
- `session_mask_1h(instants)`: True for the hourly bars of the regular session.
- `_in_session(frame, mask_of)`: The bars of the regular session only.
- **`SessionTrendCrossStrategy`**: The live strategy over regular-session bars only, optionally without the first minutes.
  - `version`: The version, with the rule in it.
  - `generate_signals(data_15m, data_1h, eval_time)`: The live strategy's signals over the cleaned bars, without those that start too early.
  - `_starts_late_enough(signal, earliest)`: True if the signal's bar starts late enough in the session.
  - `candidate_bars(bars_15m, bars_1h)`: `trend_cross`'s hint computed on the session bars only and put back on the rows of the full frame (False for a bar outside the session), minus the bars before the late start.

### [strategy/trend.py](../src/trading_system/strategy/trend.py)

The live strategy's indicators and its signals.

- `calculate_indicators(df, config, is_htf)`: Pure function to calculate indicators for a dataframe of OHLCV bars. Returns a copy of the dataframe with added indicator columns.
- `generate_signals(data_15m, data_1h, config, eval_timestamp)`: Pure function to generate strategy signals. eval_timestamp: The time the evaluation is taking place. Used to determine if a bar is fully closed.
- `filter_signals(signals, active_symbols)`: Filter out signals for symbols that already have an active position or active entry order. `active_symbols` should contain symbols that have an open position or pending order.

### [strategy/trend_cross.py](../src/trading_system/strategy/trend_cross.py)

The strategy the live loop runs: a 15-minute EMA cross-up with the RSI in a band, confirmed by the 1-hour trend (`strategy.trend.generate_signals`), as a plugin.

- **`TrendCrossStrategy`**: The strategy the live loop runs.
  - `version`: The version from its settings.
  - `generate_signals(data_15m, data_1h, eval_time)`: The signals of the bar that closed before `eval_time`.
  - `candidate_bars(bars_15m, bars_1h)`: Possible where the fast EMA crosses above the slow one and the RSI is in its band (both read off indicators computed once for the whole history).
