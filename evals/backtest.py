"""
evals/backtest.py  —  Phase 6: Backtest Evaluation
====================================================

What this module does
---------------------
1.  For ~20 tickers (10 US + 10 Indian), run the full InvestDebate pipeline
    using only price data available *before* a cutoff date (default: 6 months
    before today). This simulates what the system would have said at that
    historical point in time.

2.  Measure the actual 3-month forward return that followed the cutoff.

3.  Report:
      • Hit rate  —  % of verdicts that "came true" (conservative definition)
      • Directional hit rate  —  BUY/AVOID only, HOLD excluded
      • Confusion matrix  —  rows = verdict, cols = actual outcome
      • Fact-check catch rate  —  % of runs where the gate fired ≥ 1 error
      • Retry loop frequency  —  % of runs where retry_count > 0

4.  Run a **fact-check injection test**: for a small set of tickers, we
    deliberately mutate the evidence pack with wrong numbers and confirm the
    Fact-Check Gate detects them.  This is a *functional* test, not part of
    the directional hit-rate metric.

Hit definition (intentionally conservative)
-------------------------------------------
  BUY   → hit  if 3-month return > +5 %
  AVOID → hit  if 3-month return < -5 %
  HOLD  → always counted as a hit  (acknowledging uncertainty is correct)

Directional rate excludes HOLD.  It is the more honest figure.

Limitations (documented inline and in results.md)
--------------------------------------------------
  ① Data leakage: the LLM's training data likely extends to the cutoff period.
  ② Non-determinism: re-running the same ticker may give a different verdict.
  ③ Small sample (n = 20): no results are statistically significant.
  ④ Cutoff simulation is approximate: yfinance timezone rounding varies.
  ⑤ HOLD inflation: counting HOLD as a hit overstates overall_hit_rate.
  ⑥ This system is educational, not a trading signal.

Usage
-----
    python -m evals.backtest                     # run all 20 tickers
    python -m evals.backtest --dry-run           # price fetch + confusion only, no LLM
    python -m evals.backtest --cutoff 2024-06-30 # custom cutoff date
    python -m evals.backtest --tickers AAPL TSLA # subset
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

# Allow running as   python -m evals.backtest   from the investdebate/ directory,
# or as   python evals/backtest.py   from anywhere.
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

# Backtests simulate different historical cutoffs per run; a per-ticker evidence
# cache would leak one cutoff's data into the next.  Must be set before app imports.
os.environ["DATA_CACHE_TTL_SEC"] = "0"

import yfinance as yf

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ── Configuration ──────────────────────────────────────────────────────────────

# Default cutoff: six months before today (adjust at run time with --cutoff)
_TODAY = date.today()
DEFAULT_CUTOFF = date(_TODAY.year, _TODAY.month, 1) - timedelta(days=30 * 6)
DEFAULT_CUTOFF = DEFAULT_CUTOFF.replace(day=1)  # first of that month, clean

FORWARD_DAYS            = 90    # ~3 months forward return window
DIRECTIONAL_THRESHOLD   = 0.05  # 5 % — minimum move to count as directional
SLEEP_BETWEEN_TICKERS   = 3     # seconds — avoids yfinance rate-limits
FETCH_MAX_RETRIES       = 2
FETCH_BACKOFF_SEC       = 2

# 20 tickers: 10 US large-cap, 10 Indian NSE large-cap
TICKERS: list[str] = [
    # ── United States ──────────────────────────────────────────────────────
    "AAPL",   # Apple Inc.
    "MSFT",   # Microsoft Corp.
    "GOOGL",  # Alphabet Inc.
    "AMZN",   # Amazon.com Inc.
    "TSLA",   # Tesla Inc.
    "JPM",    # JPMorgan Chase & Co.
    "JNJ",    # Johnson & Johnson
    "XOM",    # Exxon Mobil Corp.
    "BAC",    # Bank of America Corp.
    "NVDA",   # NVIDIA Corp.
    # ── India (NSE) ────────────────────────────────────────────────────────
    "RELIANCE.NS",    # Reliance Industries
    "TCS.NS",         # Tata Consultancy Services
    "HDFCBANK.NS",    # HDFC Bank
    "INFY.NS",        # Infosys
    "ICICIBANK.NS",   # ICICI Bank
    "HINDUNILVR.NS",  # Hindustan Unilever
    "SBIN.NS",        # State Bank of India
    "BAJFINANCE.NS",  # Bajaj Finance
    "LT.NS",          # Larsen & Toubro
    "ITC.NS",         # ITC Limited
]

RESULTS_DIR = Path(__file__).parent / "results"


# ── Price helpers ──────────────────────────────────────────────────────────────

def _price_on_or_after(ticker: str, target: date) -> Optional[float]:
    """Return the closing price on or just after `target` (buffer = 10 days)."""
    for attempt in range(FETCH_MAX_RETRIES + 1):
        try:
            end = target + timedelta(days=10)
            hist = yf.Ticker(ticker).history(
                start=str(target), end=str(end), auto_adjust=True
            )
            if not hist.empty:
                return float(hist["Close"].iloc[0])
            return None
        except Exception as exc:
            if attempt < FETCH_MAX_RETRIES:
                log.warning("Price fetch attempt %d/%d failed for %s: %s",
                            attempt + 1, FETCH_MAX_RETRIES + 1, ticker, exc)
                time.sleep(FETCH_BACKOFF_SEC * (attempt + 1))
            else:
                log.warning("All price fetch attempts failed for %s: %s", ticker, exc)
                return None
    return None


def _forward_return(ticker: str, cutoff: date, forward_days: int) -> Optional[float]:
    """
    Fractional price change from cutoff to cutoff + forward_days.
    Returns None when either price is unavailable.
    """
    p0 = _price_on_or_after(ticker, cutoff)
    p1 = _price_on_or_after(ticker, cutoff + timedelta(days=forward_days))
    if p0 is None or p1 is None or p0 == 0:
        return None
    return (p1 - p0) / p0


# ── Actual-outcome label ───────────────────────────────────────────────────────

def _outcome_label(fwd_return: float, threshold: float) -> str:
    """
    Map a forward return to a human-readable outcome bucket.
    Used for the confusion matrix.
    """
    if fwd_return > threshold:
        return "ROSE"
    if fwd_return < -threshold:
        return "FELL"
    return "FLAT"


# ── Hit logic ─────────────────────────────────────────────────────────────────

def _is_hit(verdict: str, fwd: float, threshold: float) -> bool:
    """
    Conservative hit definition — HOLD always counts.
    See module docstring for rationale.
    """
    if verdict == "HOLD":
        return True
    if verdict == "BUY":
        return fwd > threshold
    if verdict == "AVOID":
        return fwd < -threshold
    return False


def _is_directional_hit(verdict: str, fwd: float, threshold: float) -> Optional[bool]:
    """HOLD → None (excluded from the directional rate denominator)."""
    if verdict == "HOLD":
        return None
    return _is_hit(verdict, fwd, threshold)


# ── Cutoff patch ───────────────────────────────────────────────────────────────

def _patch_cutoff(cutoff: date):
    """
    Monkey-patch `app.tools.market_data.fetch_price_history` so it only
    returns prices up to `cutoff`, simulating the system running on that date.

    Returns (original_fn, module) so the caller can unpatch when done.
    """
    import app.tools.market_data as md

    original = md.fetch_price_history

    def _capped_fetch(ticker: str):
        import yfinance as _yf
        start = cutoff - timedelta(days=365)
        try:
            hist = _yf.Ticker(ticker).history(
                start=str(start), end=str(cutoff), auto_adjust=True
            )
            if hist.empty:
                return [], f"yfinance returned empty history for {ticker} (cutoff {cutoff})"
            rows = [
                {
                    "date":   idx.date(),
                    "open":   float(row["Open"]),
                    "high":   float(row["High"]),
                    "low":    float(row["Low"]),
                    "close":  float(row["Close"]),
                    "volume": int(row["Volume"]),
                }
                for idx, row in hist.iterrows()
            ]
            return rows, None
        except Exception as exc:
            return [], str(exc)

    md.fetch_price_history = _capped_fetch
    return original, md


def _unpatch(original_fn, md_module) -> None:
    md_module.fetch_price_history = original_fn


# ── Single-ticker debate run ───────────────────────────────────────────────────

def _run_debate(ticker: str, cutoff: date, forward_days: int) -> dict:
    """
    Invoke the full debate pipeline for `ticker` with price data capped at
    `cutoff`, then measure the actual forward return.

    Returns a result dict with all metrics for this ticker.
    """
    from app.graph.state import GraphState
    from app.graph.workflow import debate_graph

    log.info("Starting: %-16s  cutoff=%s", ticker, cutoff)
    original, md_mod = _patch_cutoff(cutoff)

    result: dict = {
        "ticker":               ticker,
        "cutoff":               str(cutoff),
        "forward_days":         forward_days,
        "verdict":              None,
        "confidence_score":     None,
        "forward_return_pct":   None,
        "outcome_label":        None,   # ROSE / FLAT / FELL
        "is_hit":               None,
        "is_directional_hit":   None,
        "fact_check_fired":     False,
        "fact_check_failure_count": 0,
        "retry_fired":          False,
        "retry_count":          0,
        "run_failed":           False,
        "run_error":            None,
        "fetch_errors":         [],
        "reachable_sources":    {},
    }

    try:
        initial = GraphState(ticker=ticker)
        raw     = debate_graph.invoke(initial)
        state   = GraphState(**raw) if isinstance(raw, dict) else raw

        result["verdict"]           = state.verdict.verdict if state.verdict else None
        result["confidence_score"]  = state.confidence.score if state.confidence else None
        result["fetch_errors"]      = list(state.fetch_errors)
        result["run_failed"]        = state.run_failed
        result["retry_count"]       = state.retry_count
        result["retry_fired"]       = state.retry_count > 0
        result["reachable_sources"] = dict(state.reachable_sources)

        # Fact-check gate fired if any trace entry from FactCheckGate has failures
        fc_entries = [t for t in state.trace if t.agent == "FactCheckGate"]
        all_fc_failures = [f for t in fc_entries for f in t.fact_check_failures]
        result["fact_check_fired"]        = bool(all_fc_failures)
        result["fact_check_failure_count"] = len(all_fc_failures)

    except Exception as exc:
        log.error("Run error for %s: %s", ticker, exc, exc_info=True)
        result["run_error"] = str(exc)
    finally:
        _unpatch(original, md_mod)

    # Fetch forward return (no cutoff restriction — this is ground truth)
    fwd = _forward_return(ticker, cutoff, forward_days)
    if fwd is not None:
        result["forward_return_pct"] = round(fwd * 100, 2)
        result["outcome_label"]       = _outcome_label(fwd, DIRECTIONAL_THRESHOLD)
        if result["verdict"]:
            result["is_hit"]             = _is_hit(result["verdict"], fwd, DIRECTIONAL_THRESHOLD)
            result["is_directional_hit"] = _is_directional_hit(result["verdict"], fwd, DIRECTIONAL_THRESHOLD)

    log.info(
        "Done:    %-16s  verdict=%-5s  fwd=%+6.1f%%  hit=%s",
        ticker,
        result["verdict"] or "N/A",
        result["forward_return_pct"] or 0.0,
        result["is_hit"],
    )
    return result


# ── Fact-check injection test ─────────────────────────────────────────────────

def run_injection_test(tickers: list[str], cutoff: date) -> dict:
    """
    For each ticker in `tickers`, deliberately inject a wrong numeric claim
    into the evidence pack *after* the Researcher has run, then verify that the
    Fact-Check Gate detects it.

    This tests the gate's *recall* — given a known error, does it catch it?

    Returns a summary dict with catch_rate and per-ticker details.
    """
    from app.graph.state import GraphState
    from app.verify.fact_check import run_fact_check

    log.info("── Injection test on %d tickers ──", len(tickers))
    details = []
    caught = 0

    for ticker in tickers:
        log.info("  Injection: %s", ticker)
        original, md_mod = _patch_cutoff(cutoff)
        try:
            # 1. Run researcher to get evidence pack
            from app.agents.researcher import run_researcher
            initial = GraphState(ticker=ticker)
            researcher_result = run_researcher(initial)
            state_dict = {**initial.model_dump(), **researcher_result}
            state = GraphState(**state_dict)

            if not state.evidence_pack:
                details.append({
                    "ticker": ticker,
                    "injected": False,
                    "caught": False,
                    "reason": "no evidence pack produced",
                })
                continue

            # 2. Find first numeric evidence item and inject a ×10 wrong value
            inject_target = None
            for ev in state.evidence_pack:
                if isinstance(ev.value_or_text, (int, float)):
                    inject_target = ev
                    break

            if inject_target is None:
                details.append({
                    "ticker":   ticker,
                    "injected": False,
                    "caught":   False,
                    "reason":   "no numeric evidence to inject into",
                })
                continue

            original_value = inject_target.value_or_text
            injected_value = original_value * 10.0  # a 10× error is always detectable

            # Build a mutated evidence pack
            mutated_pack = []
            for ev in state.evidence_pack:
                if ev.id == inject_target.id:
                    mutated_pack.append(ev.model_copy(update={"value_or_text": injected_value}))
                else:
                    mutated_pack.append(ev)

            # 3. Build a fake Argument (bull_case) that cites the evidence ID with
            #    the original (correct) number.  The gate compares the cited number
            #    against value_or_text in the (now ×10 corrupted) evidence pack and
            #    detects the mismatch — that is exactly what we are testing.
            #
            #    NOTE: run_fact_check inspects bull_case / bear_case / verdict, NOT
            #    analyst_brief.  Putting the citation in analyst_brief would always
            #    yield 0 failures and a 0% catch rate.
            from app.graph.state import Argument
            # Format as a plain decimal string — the fact-check regex does not
            # match scientific notation (1.23e+06), so we avoid :.4g for large
            # values and use a format that always produces digits: :.6f capped to
            # strip trailing zeros.  Anything up to 1e15 prints cleanly this way.
            if abs(original_value) < 1e9:
                val_str = f"{original_value:.6f}".rstrip("0").rstrip(".")
            else:
                # Very large value: round to nearest integer, still decimal
                val_str = f"{original_value:.0f}"
            fake_bull = Argument(
                claims=[
                    f"{inject_target.description} is {val_str} ({inject_target.id})"
                ],
            )

            # Inject mutated evidence pack + bull_case into state
            state_with_injection = state.model_copy(update={
                "evidence_pack": mutated_pack,
                "bull_case":     fake_bull,
            })

            # 4. Run the fact-check gate
            fc_result = run_fact_check(state_with_injection)
            was_caught = bool(fc_result.failures)
            if was_caught:
                caught += 1

            details.append({
                "ticker":          ticker,
                "evidence_id":     inject_target.id,
                "description":     inject_target.description,
                "original_value":  original_value,
                "injected_value":  injected_value,
                "injected":        True,
                "caught":          was_caught,
                "failure_count":   len(fc_result.failures),
                "failures":        fc_result.failures[:3],  # first 3 for brevity
            })

        except Exception as exc:
            log.error("Injection test error for %s: %s", ticker, exc)
            details.append({
                "ticker":   ticker,
                "injected": False,
                "caught":   False,
                "reason":   str(exc),
            })
        finally:
            _unpatch(original, md_mod)

        time.sleep(1)  # small pause between injection tickers

    injected_count = sum(1 for d in details if d.get("injected"))
    catch_rate = (caught / injected_count) if injected_count > 0 else None

    log.info("Injection test: caught %d / %d injected errors (catch_rate=%.0f%%)",
             caught, injected_count, (catch_rate or 0) * 100)

    return {
        "injected_count": injected_count,
        "caught_count":   caught,
        "catch_rate":     round(catch_rate, 3) if catch_rate is not None else None,
        "details":        details,
    }


# ── Confusion matrix ───────────────────────────────────────────────────────────

def _confusion_matrix(results: list[dict]) -> dict:
    """
    Build a confusion matrix: rows = verdict (BUY/HOLD/AVOID),
    cols = actual outcome (ROSE/FLAT/FELL).

    Only completed runs with both a verdict and a forward return are included.
    """
    matrix: dict[str, dict[str, int]] = {
        "BUY":   {"ROSE": 0, "FLAT": 0, "FELL": 0},
        "HOLD":  {"ROSE": 0, "FLAT": 0, "FELL": 0},
        "AVOID": {"ROSE": 0, "FLAT": 0, "FELL": 0},
    }
    for r in results:
        v = r.get("verdict")
        o = r.get("outcome_label")
        if v in matrix and o in matrix[v]:
            matrix[v][o] += 1
    return matrix


# ── Aggregate metrics ─────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    """Compute all Phase 6 aggregate metrics from individual run results."""

    completed    = [r for r in results if r["run_error"] is None and r["verdict"] is not None]
    with_return  = [r for r in completed if r["forward_return_pct"] is not None]

    # Overall hit rate (HOLD always hits → inflated)
    hit_pool = [r for r in with_return if r["is_hit"] is not None]
    overall_hit_rate = (
        sum(1 for r in hit_pool if r["is_hit"]) / len(hit_pool)
        if hit_pool else None
    )

    # Directional hit rate (HOLD excluded)
    dir_pool = [r for r in with_return if r["is_directional_hit"] is not None]
    dir_hit_rate = (
        sum(1 for r in dir_pool if r["is_directional_hit"]) / len(dir_pool)
        if dir_pool else None
    )

    # Verdict distribution
    verdicts = [r["verdict"] for r in completed]
    verdict_dist = {
        "BUY":   verdicts.count("BUY"),
        "HOLD":  verdicts.count("HOLD"),
        "AVOID": verdicts.count("AVOID"),
    }

    # Fact-check and retry rates
    fc_rate = (
        sum(1 for r in completed if r["fact_check_fired"]) / len(completed)
        if completed else None
    )
    retry_rate = (
        sum(1 for r in completed if r["retry_fired"]) / len(completed)
        if completed else None
    )
    mean_retries = (
        sum(r["retry_count"] for r in completed) / len(completed)
        if completed else None
    )

    # Confidence calibration
    conf_hits   = [r["confidence_score"] for r in with_return
                   if r["is_hit"] is True  and r["confidence_score"] is not None]
    conf_misses = [r["confidence_score"] for r in with_return
                   if r["is_hit"] is False and r["confidence_score"] is not None]
    mean_conf_hits   = round(sum(conf_hits)   / len(conf_hits),   1) if conf_hits   else None
    mean_conf_misses = round(sum(conf_misses) / len(conf_misses), 1) if conf_misses else None

    # Confusion matrix
    confusion = _confusion_matrix(with_return)

    # Data-source reachability per analyst agent
    agent_names = ["FundamentalsAnalyst", "NewsAnalyst", "SentimentAnalyst", "ChartReader"]
    reachability = {}
    if completed:
        for agent in agent_names:
            reach = sum(
                1 for r in completed
                if agent in r.get("reachable_sources", {}) and r["reachable_sources"][agent]
            )
            reachability[agent] = {
                "reachable": reach,
                "total": len(completed),
                "rate": round(reach / len(completed), 3),
            }

    # LLM-call failure rate (how often did ALL LLM calls fail → no verdict)
    all_runs      = [r for r in results if r["run_error"] is None]
    no_verdict    = [r for r in all_runs if r["verdict"] is None]
    llm_fail_rate = len(no_verdict) / len(all_runs) if all_runs else None

    return {
        "n_tickers":              len(results),
        "n_completed":            len(completed),
        "n_with_return":          len(with_return),
        "n_no_verdict":           len(no_verdict),
        "llm_failure_rate":       round(llm_fail_rate, 3) if llm_fail_rate is not None else None,
        "overall_hit_rate":       round(overall_hit_rate, 3) if overall_hit_rate is not None else None,
        "directional_hit_rate":   round(dir_hit_rate,  3)   if dir_hit_rate  is not None else None,
        "verdict_distribution":   verdict_dist,
        "confusion_matrix":       confusion,
        "fact_check_fire_rate":   round(fc_rate,    3) if fc_rate    is not None else None,
        "retry_fire_rate":        round(retry_rate, 3) if retry_rate is not None else None,
        "mean_retries_per_run":   round(mean_retries, 2) if mean_retries is not None else None,
        "mean_confidence_hits":   mean_conf_hits,
        "mean_confidence_misses": mean_conf_misses,
        "reachability":           reachability,
        "limitations": [
            "n=20 is statistically insignificant — no result should be treated as reliable.",
            "HOLD always counts as a hit, so overall_hit_rate is inflated; use directional_hit_rate.",
            "LLM training data likely includes knowledge of these companies up to its cutoff.",
            "Cutoff simulation is approximate — yfinance timezone rounding varies by market.",
            "LLM outputs are non-deterministic: re-running yields different verdicts.",
            "Free-tier LLM rate limits may cause all LLM calls to fail, leaving no verdict.",
            "This is educational software. Accuracy is near-random for stock price prediction.",
        ],
    }


# ── Results saving ─────────────────────────────────────────────────────────────

def _save(output: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, default=str)
    log.info("Saved → %s", path)


# ── Main entry point ──────────────────────────────────────────────────────────

def main(
    tickers:     list[str]  = TICKERS,
    cutoff:      date       = DEFAULT_CUTOFF,
    forward_days: int       = FORWARD_DAYS,
    dry_run:     bool       = False,
    inject_test: bool       = True,
) -> None:
    """
    Run the Phase 6 backtest evaluation.

    Parameters
    ----------
    tickers      : list of ticker symbols to evaluate
    cutoff       : simulate the system running on this date
    forward_days : number of days forward for the return window
    dry_run      : skip LLM calls; collect price data and confusion matrix only
    inject_test  : run the fact-check injection test on a 5-ticker subset
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    out_path  = RESULTS_DIR / f"backtest_{timestamp}.json"

    log.info("=" * 70)
    log.info("Phase 6 Backtest Evaluation")
    log.info("  tickers      : %d", len(tickers))
    log.info("  cutoff       : %s", cutoff)
    log.info("  forward_days : %d", forward_days)
    log.info("  dry_run      : %s", dry_run)
    log.info("=" * 70)

    results = []

    for i, ticker in enumerate(tickers, 1):
        log.info("[%d/%d] %s", i, len(tickers), ticker)

        if dry_run:
            # Dry run: only fetch prices, no LLM calls
            fwd = _forward_return(ticker, cutoff, forward_days)
            result: dict = {
                "ticker":               ticker,
                "cutoff":               str(cutoff),
                "forward_days":         forward_days,
                "verdict":              None,
                "confidence_score":     None,
                "forward_return_pct":   round(fwd * 100, 2) if fwd is not None else None,
                "outcome_label":        _outcome_label(fwd, DIRECTIONAL_THRESHOLD) if fwd is not None else None,
                "is_hit":               None,
                "is_directional_hit":   None,
                "fact_check_fired":     False,
                "fact_check_failure_count": 0,
                "retry_fired":          False,
                "retry_count":          0,
                "run_failed":           False,
                "run_error":            None,
                "fetch_errors":         [],
                "reachable_sources":    {},
                "dry_run":              True,
            }
        else:
            result = _run_debate(ticker, cutoff, forward_days)

        results.append(result)

        # Checkpoint after every ticker — partial results survive a crash
        metrics = compute_metrics(results)
        output: dict = {
            "phase":  "Phase 6 — Backtest Evaluation",
            "config": {
                "cutoff_date":           str(cutoff),
                "forward_days":          forward_days,
                "directional_threshold": DIRECTIONAL_THRESHOLD,
                "dry_run":               dry_run,
                "tickers":               tickers,
            },
            "metrics": metrics,
            "results": results,
        }
        _save(output, out_path)

        if i < len(tickers):
            time.sleep(SLEEP_BETWEEN_TICKERS)

    # ── Injection test (optional, run on first 5 tickers only) ────────────────
    injection_summary: Optional[dict] = None
    if inject_test and not dry_run:
        injection_summary = run_injection_test(tickers[:5], cutoff)

    # ── Final metrics ─────────────────────────────────────────────────────────
    metrics = compute_metrics(results)
    output["metrics"]           = metrics
    output["injection_test"]    = injection_summary
    _save(output, out_path)

    # ── Console summary ───────────────────────────────────────────────────────
    _print_summary(metrics, injection_summary, out_path)


def _print_summary(metrics: dict, injection: Optional[dict], out_path: Path) -> None:
    print()
    print("=" * 60)
    print("PHASE 6 BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Tickers evaluated  : {metrics['n_tickers']}")
    print(f"  Completed runs     : {metrics['n_completed']}")
    print(f"  LLM failure rate   : {_pct(metrics['llm_failure_rate'])}")
    print()
    print(f"  Overall hit rate   : {_pct(metrics['overall_hit_rate'])}  (HOLD always = hit)")
    print(f"  Directional rate   : {_pct(metrics['directional_hit_rate'])}  (BUY/AVOID only)")
    print()

    dist = metrics["verdict_distribution"]
    print(f"  Verdict distribution:")
    print(f"    BUY   = {dist['BUY']}")
    print(f"    HOLD  = {dist['HOLD']}")
    print(f"    AVOID = {dist['AVOID']}")
    print()

    # Confusion matrix
    cm = metrics.get("confusion_matrix", {})
    if any(sum(v.values()) for v in cm.values()):
        print("  Confusion matrix (verdict → actual outcome):")
        print(f"    {'':8s}  {'ROSE':>6s}  {'FLAT':>6s}  {'FELL':>6s}")
        for verdict in ("BUY", "HOLD", "AVOID"):
            row = cm.get(verdict, {})
            print(f"    {verdict:8s}  {row.get('ROSE',0):>6d}  {row.get('FLAT',0):>6d}  {row.get('FELL',0):>6d}")
        print()

    print(f"  Fact-check fire rate : {_pct(metrics['fact_check_fire_rate'])}")
    print(f"  Retry fire rate      : {_pct(metrics['retry_fire_rate'])}")
    print(f"  Mean retries/run     : {metrics.get('mean_retries_per_run')}")

    if injection:
        print()
        print(f"  Injection test catch rate: {_pct(injection.get('catch_rate'))}"
              f"  ({injection['caught_count']}/{injection['injected_count']} injected errors detected)")

    print()
    print("⚠  LIMITATIONS")
    for lim in metrics.get("limitations", []):
        print(f"   • {lim}")
    print()
    print(f"Full results saved to: {out_path}")
    print("=" * 60)


def _pct(v: Optional[float]) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%"


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="InvestDebate Phase 6 — Backtest Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Override ticker list (e.g. --tickers AAPL MSFT TSLA)",
    )
    parser.add_argument(
        "--cutoff", default=str(DEFAULT_CUTOFF),
        help=f"Cutoff date YYYY-MM-DD (default: {DEFAULT_CUTOFF})",
    )
    parser.add_argument(
        "--forward-days", type=int, default=FORWARD_DAYS,
        help=f"Forward return window in calendar days (default: {FORWARD_DAYS})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Fetch prices only, skip all LLM calls",
    )
    parser.add_argument(
        "--no-inject", action="store_true",
        help="Skip the fact-check injection test",
    )

    args = parser.parse_args()

    cutoff_date = datetime.strptime(args.cutoff, "%Y-%m-%d").date()

    main(
        tickers      = args.tickers or TICKERS,
        cutoff       = cutoff_date,
        forward_days = args.forward_days,
        dry_run      = args.dry_run,
        inject_test  = not args.no_inject,
    )
