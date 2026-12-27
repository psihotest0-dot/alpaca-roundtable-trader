"""The report of the fractional paper trial (docs/fractional-paper-trial.md, section 3), read from the
journal. It counts what the loop did and states the written criteria of operational readiness; it
says nothing about profit, which the trial does not test.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from statistics import mean, median
from typing import Any
from zoneinfo import ZoneInfo

from trading_system.fractional.plan import PRICE_THROUGH_STOP

NEW_YORK = ZoneInfo("America/New_York")
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)

# The written criteria (section 3; for a run with the Oracle section 7). Not to be changed without an entry
# in the document.
MIN_TRADING_DAYS = 20
MIN_ENTRIES = 15
MAX_GAP_SECONDS = 120.0  # fill to first stop
OPENING_GRACE = timedelta(minutes=5)  # after 09:30 New York the first look may take this long
GROSS_CEILING = 0.20
SECOND_RUN_GROSS_CEILING = 0.40  # ten places of 4 % (section 7); of an entry, when it is sent
SAME_MOMENT = timedelta(milliseconds=5)


@dataclass
class Report:
    """The numbers of the trial, read from its journal."""

    trading_days: int = 0
    passes: int = 0
    crashed_passes: int = 0
    entries: int = 0
    fills: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    stale_cancelled: int = 0
    stops_placed: int = 0
    unprotected_episodes: int = 0
    late_gaps: list[float] = field(default_factory=list)  # gaps over the limit, outside the opening
    gaps: list[float] = field(default_factory=list)
    pass_start_gaps: int = 0  # rows from before 2026-12-22 that measured the pass, not the gap
    stops_refused: int = 0
    target_sales: int = 0
    stop_sales: int = 0
    sale_problems: int = 0
    alerts: Counter[str] = field(default_factory=Counter)
    versus_limit: list[float] = field(default_factory=list)
    versus_reference: list[float] = field(default_factory=list)
    gross_over_ceiling: int = 0
    baseline: str = "not recorded yet"
    unexplained_refusals: int = 0
    expected_refusals: int = 0  # the price was already through the stop (criterion 2)
    highest_gross: float = 0.0
    # The second run, with the Oracle deciding (section 7)
    with_oracle: bool = False
    verdicts: Counter[str] = field(default_factory=Counter)  # the model's answers, one per question
    no_answers: int = 0
    held_expired: int = 0
    rests_cancelled: int = 0  # entries that filled in part (descriptive)
    stops_raised: int = 0  # the trailing stop
    raises_refused: int = 0
    stops_lowered: int = 0  # criterion 6: under the stop before it, for the same position
    entries_over_ceiling: int = 0
    entries_without_approval: int = 0
    # Descriptive, from 2026-12-27 (no criterion reads them)
    entries_unanswered: int = 0  # Alpaca gave no answer to the order; it was looked up by its id
    late_signals: int = 0  # crosses on bars that came after their pass (runtime/late_bars.py)

    @property
    def enough(self) -> bool:
        """True once there are enough trading days and entries for a verdict."""
        return self.trading_days >= MIN_TRADING_DAYS and self.entries >= MIN_ENTRIES

    def failures(self) -> list[str]:
        """The criteria that were broken, in words."""
        out = []
        if self.late_gaps:
            out.append(
                f"{len(self.late_gaps)} position(s) stood without a stop for over "
                f"{MAX_GAP_SECONDS:.0f} s with the market open (longest {max(self.late_gaps):.0f} s)"
            )
        if self.unexplained_refusals:
            out.append(f"{self.unexplained_refusals} order(s) refused by Alpaca")
        if self.with_oracle:
            # Section 7: the ceiling is one of entries, a rise in price after them does not break it
            if self.entries_over_ceiling:
                out.append(
                    f"{self.entries_over_ceiling} entr(ies) that took the gross exposure over "
                    f"{SECOND_RUN_GROSS_CEILING:.0%} of the capital"
                )
            if self.entries_without_approval:
                out.append(
                    f"{self.entries_without_approval} entr(ies) without the Oracle's APPROVE before them"
                )
        elif self.gross_over_ceiling:
            out.append(
                f"{self.gross_over_ceiling} pass(es) with gross exposure over 20 % of the capital"
            )
        if self.stops_lowered:
            out.append(f"{self.stops_lowered} stop(s) placed lower than the one before")
        if self.alerts.get("Fractional entries stopped"):
            out.append("the entries were halted for a position without a stop")
        if self.alerts.get("Fractional order above the hard ceiling"):
            out.append("an order reached the hard ceiling")
        if self.sale_problems:
            out.append(f"{self.sale_problems} sale(s) refused")
        return out


def _opening_grace(start: datetime) -> bool:
    """True in the first minutes after the opening bell."""
    local = start.astimezone(NEW_YORK)
    opened = local.replace(hour=9, minute=30, second=0, microsecond=0)
    return opened <= local <= opened + OPENING_GRACE


def _through(refusal: dict[str, Any]) -> bool:
    """True if Alpaca refused because the price was already through the stop."""
    return PRICE_THROUGH_STOP in str(refusal.get("message", ""))


def _lowered(entries: list[Any], stops: list[Any]) -> int:
    """How many stops were placed under the one before them for the same position. Compared as shares of
    the entry price, which a split changes together with the stop; a cent of rounding is allowed."""
    count = 0
    for symbol in {str(d["symbol"]) for _, d in stops}:
        entered = [when for when, d in entries if d.get("symbol") == symbol]
        highest: dict[int, Decimal] = {}  # by how many entries of the symbol came before
        for when, d in sorted(stops, key=lambda row: row[0]):
            if d["symbol"] != symbol or not d.get("average_entry"):
                continue  # journalled before 2026-12-24
            average = Decimal(d["average_entry"])
            ratio = Decimal(d["stop_price"]) / average
            position = sum(moment <= when for moment in entered)
            best = highest.get(position, ratio)
            count += ratio < best - Decimal("0.01") / average
            highest[position] = max(best, ratio)
    return count


def build(audit: Any, now: datetime) -> Report:
    """Reads the journal into a Report."""
    end = now + timedelta(days=1)

    def events(name: str) -> list[tuple[datetime, dict[str, Any]]]:
        return list(audit.events(name, EPOCH, end))

    report = Report()
    for _, d in events("fractional_baseline")[:1]:
        report.baseline = f"{d['equity']} (budget {d['budget']})"
        report.with_oracle = d.get("oracle") == "active"

    days = set()
    for when, d in events("fractional_cycle"):
        report.passes += 1
        days.add(when.astimezone(NEW_YORK).date())
        if str(d.get("skipped") or "").startswith("crashed"):
            report.crashed_passes += 1
        gross_pct = d.get("gross_pct")
        if gross_pct is not None:
            report.highest_gross = max(report.highest_gross, float(gross_pct))
            report.gross_over_ceiling += float(gross_pct) > GROSS_CEILING + 1e-9
    report.trading_days = len(days)

    # An order Alpaca rejected at once was sent but is not an entry (criterion 2 counts it below)
    entries_rejected = len(events("fractional_entry_rejected"))
    entries = events("fractional_entry")
    report.entries = len(entries) - entries_rejected
    last_word: dict[str, list[tuple[datetime, str]]] = {}
    for when, d in events("fractional_oracle"):
        if d.get("failed"):
            report.no_answers += 1
            continue
        report.verdicts[str(d["verdict"])] += 1
        last_word.setdefault(str(d["signal_id"]), []).append((when, str(d["verdict"])))
    report.held_expired = len(events("fractional_held_expired"))
    if report.with_oracle:
        for when, d in entries:
            said = [v for asked, v in last_word.get(str(d.get("signal_id")), []) if asked <= when]
            report.entries_without_approval += not said or said[-1] != "APPROVE" or "VETO" in said
            report.entries_over_ceiling += (
                float(d["gross_after_pct"]) > SECOND_RUN_GROSS_CEILING + 1e-9
            )
    for _, d in events("fractional_refused"):
        report.refused[str(d.get("reason", ""))[:60]] += 1
    pass_starts: dict[str, list[datetime]] = {}
    for when, d in events("fractional_fill"):
        report.fills += 1
        pass_starts.setdefault(str(d.get("symbol")), []).append(when)
        report.versus_limit.append(float(d["versus_limit_pct"]))
        report.versus_reference.append(float(d["versus_reference_pct"]))
    report.stale_cancelled = len(events("fractional_entry_cancelled"))
    report.rests_cancelled = len(events("fractional_entry_rest_cancelled"))
    report.unprotected_episodes = len(events("fractional_unprotected"))
    for when, d in events("fractional_stop_placed"):
        report.stops_placed += 1
        gap = d.get("gap_seconds")
        if gap is None:
            continue
        started = when - timedelta(seconds=float(gap))
        # A fill is journalled with the time its pass began. A gap that began at that very moment is
        # one of those counted from the start of the pass (until 2026-12-22): it holds the download of
        # the bars, not the time the shares stood without a stop.
        begun = pass_starts.get(str(d.get("symbol")), [])
        if any(abs(started - moment) < SAME_MOMENT for moment in begun):
            report.pass_start_gaps += 1
            continue
        report.gaps.append(float(gap))
        if float(gap) > MAX_GAP_SECONDS and not _opening_grace(started):
            report.late_gaps.append(float(gap))
    raises = events("fractional_stop_raised")
    report.stops_raised = len(raises)
    unanswered = events("fractional_entry_unanswered")
    report.entries_unanswered = len(unanswered)
    report.stops_lowered = _lowered(entries + unanswered, events("fractional_stop_placed") + raises)
    # trading.db, the journal of the first run, holds the late signals of other loops too
    report.late_signals = sum(d.get("loop") == "fractional" for _, d in events("late_signal"))
    refusals = events("fractional_stop_refused")
    report.stops_refused = len(refusals)
    report.expected_refusals = sum(_through(d) for _, d in refusals)
    not_raised = events("fractional_stop_raise_refused")
    report.raises_refused = len(not_raised)
    report.target_sales = len(events("fractional_target_sold"))
    report.stop_sales = len(events("fractional_stop_sold"))
    report.sale_problems = len(events("fractional_sale_refused"))
    for _, d in events("fractional_alert"):
        report.alerts[str(d.get("title", ""))] += 1
    # Every refusal of a stop or an entry is Alpaca's word and is written down. One kind is expected
    # (criterion 2): the price is already through the stop. With the market open the loop sells instead;
    # with it closed it can only try again, and until 2026-12-24 those tries were counted here.
    # A raise refused for the same reason leaves the standing stop to do its work; one that met no network
    # or a fault at Alpaca was not refused, and the old stop stood meanwhile.
    report.unexplained_refusals = (
        report.stops_refused
        - report.expected_refusals
        + sum(not _through(d) and not d.get("no_answer") for _, d in not_raised)
        + entries_rejected
    )
    return report


def _avg(values: list[float]) -> str:
    """The average as text, "n/a" for nothing."""
    return f"{mean(values):+.3f} %" if values else "n/a"


def format_report(r: Report) -> str:
    """The report as text, with the verdict."""
    lines = [
        "Fractional paper trial (docs/fractional-paper-trial.md): an operational test, not a test of profit.",
        *(
            ["  the second run (section 7): the Oracle decides, only an APPROVE is bought"]
            if r.with_oracle
            else []
        ),
        f"  baseline equity of the account: {r.baseline}",
        f"  trading days with a pass: {r.trading_days} (need {MIN_TRADING_DAYS}); entries: {r.entries} "
        f"(need {MIN_ENTRIES}); passes: {r.passes}, crashed: {r.crashed_passes}",
        f"  entries filled: {r.fills} of {r.entries}; stale entries cancelled: {r.stale_cancelled}; "
        + (
            f"filled in part, the rest cancelled: {r.rests_cancelled}; "
            if r.rests_cancelled
            else ""
        )
        + f"refused before sending: {sum(r.refused.values())}"
        + (
            f" ({', '.join(f'{n} x {why}' for why, n in r.refused.most_common(3))})"
            if r.refused
            else ""
        ),
        f"  fill versus limit: {_avg(r.versus_limit)} on average; versus the signal bar's close: "
        f"{_avg(r.versus_reference)} (descriptive, the dry run assumed 0.05 % a side)",
        f"  stops placed: {r.stops_placed}; episodes without a stop with the market open: "
        f"{r.unprotected_episodes}"
        + (
            f"; gap from fill or notice to stop: median {median(r.gaps):.0f} s, longest {max(r.gaps):.0f} s"
            if r.gaps
            else ""
        )
        + (
            f"; {r.pass_start_gaps} older gap(s) left out (counted from the start of the pass, "
            "docs/fractional-paper-trial.md, section 3)"
            if r.pass_start_gaps
            else ""
        ),
        f"  stops refused by Alpaca: {r.stops_refused}"
        + (
            f" ({r.expected_refusals} as expected: the price was already through the stop)"
            if r.expected_refusals
            else ""
        )
        + f"; sold at the target: {r.target_sales}; "
        f"sold below the stop: {r.stop_sales}; sales refused: {r.sale_problems}",
        f"  alerts: {sum(r.alerts.values())}"
        + (f" ({', '.join(f'{n} x {t}' for t, n in r.alerts.most_common())})" if r.alerts else ""),
    ]
    if r.with_oracle:
        said = ", ".join(f"{n} x {v}" for v, n in r.verdicts.most_common()) or "none"
        lines.append(
            f"  the Oracle's answers: {said}; questions without an answer: {r.no_answers}; "
            f"signals that expired while they waited: {r.held_expired}"
        )
        lines.append(
            f"  trailing stop: raised {r.stops_raised} time(s); raises that did not go through (the old stop stood): "
            f"{r.raises_refused}"
        )
        lines.append(
            f"  highest gross exposure at the end of a pass: {r.highest_gross:.2%} (descriptive: a rise "
            "in price after an entry breaks no criterion)"
        )
    if r.entries_unanswered or r.late_signals:
        lines.append(
            f"  entries sent without an answer and looked up: {r.entries_unanswered}; signals lost to "
            f"bars that came late: {r.late_signals} (descriptive)"
        )
    problems = r.failures()
    if not r.enough:
        lines.append(
            "  verdict: not enough yet (the written minimum is "
            f"{MIN_TRADING_DAYS} trading days and {MIN_ENTRIES} entries)."
            + (f" Already against the criteria: {'; '.join(problems)}." if problems else "")
        )
    elif problems:
        lines.append(f"  verdict: NOT ready for a next step: {'; '.join(problems)}.")
    else:
        lines.append(
            "  verdict: the criteria of operational readiness are met. What follows (a bigger "
            "budget, real money, another strategy) is the owner's decision with a new definition."
        )
    return "\n".join(lines)
