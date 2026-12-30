"""
evals/backtest_lite.py
----------------------
Backtest-lite evaluation for InvestDebate.

What it measures
----------------
1. Verdict hit-rate:
   For each ticker, run the system using only data available BEFORE a cutoff
   date, record the verdict (BUY / HOLD / AVOID), then compare to the actual
   3-month return that followed the cutoff.

   "Hit" definition (conservative):
     BUY   → hit if 3-month return > +5%
     AVOID → hit if 3-month return < -5%
     HOLD  → always counted as a hit (HOLD is honest under uncertainty)

   This is intentionally lenient for HOLD so the system isn't rewarded for
   being confidently wrong, and isn't penalised for being appropriately
   uncertain.

2. Fact-check catch-rate:
   Fraction of runs where the fact-check gate fired at least once.

3. Retry-loop fire-rate:
   Fraction of runs where retry_count > 0.

4. Confidence calibration:
   Mean confidence score for hits vs misses.  If the system were well-
   calibrated, hits should have higher confidence than misses.  We report
   this honestly — it will probably not be well-calibrated.

Methodology
-----------
- We use yfinance to fetch price data.  To simulate a cutoff date, we pass
  `end=cutoff_date` to yfinance when fetching the evidence pack, so the
  Researcher never sees prices after the cutoff.
- We then fetch the actual 3-month return using post-cutoff price data.
- The LLM is called for real (costs API quota on free tier).
- Results are saved to evals/results/backtest_{timestamp}.json.

Limitations (reported honestly in the results file)
----------------------------------------------------
- Free-tier LLMs are non-deterministic; the same ticker may give different
  verdicts on different runs.
- 20 tickers is too small for statistical significance.
- The cutoff simulation is approximate: yfinance may include data from the
  cutoff date itself depending on market timezone.
- HOLD verdicts are always counted as hits, inflating the hit-rate.
  The true "directional" hit rate (BUY/AVOID only) is also reported.
- This is NOT a proper out-of-sample backtest.  The LLM training data likely
  includes information about these companies up to its knowledge cutoff.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

# Allow running from the evals/ directory or from investdebate/
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

# Backtests simulate different historical cutoffs per run; a per-ticker evidence
# cache would leak one cutoff's data into the next.  Must be set before app imports.
os.environ["DATA_CACHE_TTL_SEC"] = "0"

import yfinance as yf

from app.graph.state import GraphState
from app.graph.workflow import debate_graph

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ── Configuration ──────────────────────────────────────────────────────────────

# Cutoff: run the system as if today were this date
CUTOFF_DATE = date(2024, 9, 30)

# Evaluation window: measure return this many days after cutoff
FORWARD_DAYS = 90  # ~3 months

# Minimum absolute return to count as a clear directional move
DIRECTIONAL_THRESHOLD = 0.05  # 5%

# Tickers to evaluate — mix of US large-caps and Indian large-caps
TICKERS: list[str] = [
    # US
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
    "JPM",  "JNJ",  "XOM",   "BAC",  "NVDA",
    # Indian NSE
    "RELIANCE.NS", "TCS.NS",   "HDFCBANK.NS", "INFY.NS",  "ICICIBANK.NS",
    "HINDUNILVR.NS","SBIN.NS", "BAJFINANCE.NS","LT.NS",    "ITC.NS",
]

RESULTS_DIR = Path(__file__).parent / "results"

# Seconds to wait between tickers to avoid rate-limiting
SLEEP_BETWEEN_TICKERS = 5

# Retry config for transient network errors
FETCH_MAX_RETRIES = 2
FETCH_BACKOFF_SEC = 2


# ── Price helpers ──────────────────────────────────────────────────────────────

def _get_price_on_or_after(ticker: str, target_date: date) -> Optional[float]:
    """Return the closing price on or just after target_date."""
    for attempt in range(FETCH_MAX_RETRIES + 1):
        try:
            end = target_date + timedelta(days=10)  # buffer for weekends/holidays
            hist = yf.Ticker(ticker).history(
                start=str(target_date), end=str(end), auto_adjust=True
            )
            if hist.empty:
                return None
            return float(hist["Close"].iloc[0])
        except Exception as exc:
            if attempt < FETCH_MAX_RETRIES:
                log.warning("Price fetch failed for %s on %s (attempt %d/%d): %s",
                            ticker, target_date, attempt + 1, FETCH_MAX_RETRIES + 1, exc)
                time.sleep(FETCH_BACKOFF_SEC * (attempt + 1))
                continue
            log.warning("Price fetch failed for %s on %s after %d retries: %s",
                        ticker, target_date, FETCH_MAX_RETRIES + 1, exc)
            return None


def _three_month_return(ticker: str, cutoff: date, forward_days: int) -> Optional[float]:
    """
    Return the fractional price change from cutoff to cutoff+forward_days.
    Returns None if either price is unavailable.
    """
    price_at_cutoff  = _get_price_on_or_after(ticker, cutoff)
    price_at_forward = _get_price_on_or_after(ticker, cutoff + timedelta(days=forward_days))
    if price_at_cutoff is None or price_at_forward is None:
        return None
    if price_at_cutoff == 0:
        return None
    return (price_at_forward - price_at_cutoff) / price_at_cutoff


# ── Verdict hit logic ─────────────────────────────────────────────────────────

def _is_hit(verdict: str, forward_return: float, threshold: float) -> bool:
    """
    Conservative hit definition:
      BUY   → hit if return > +threshold
      AVOID → hit if return < -threshold
      HOLD  → always a hit (uncertainty acknowledged)
    """
    if verdict == "HOLD":
        return True
    if verdict == "BUY":
        return forward_return > threshold
    if verdict == "AVOID":
        return forward_return < -threshold
    return False


def _is_directional_hit(verdict: str, forward_return: float, threshold: float) -> Optional[bool]:
    """
    Strict hit: HOLD excluded from count.
    Returns None for HOLD (excluded from directional rate calculation).
    """
    if verdict == "HOLD":
        return None
    return _is_hit(verdict, forward_return, threshold)


# ── Monkey-patch yfinance cutoff ───────────────────────────────────────────────

def _patch_yf_cutoff(cutoff: date):
    """
    Monkey-patch yfinance calls in market_data.py and chart_reader.py so they
    never return data after the cutoff date.

    We do this by wrapping fetch_price_history to pass end=cutoff_date.
    The Researcher will see only pre-cutoff prices, simulating running the
    system at the cutoff date.
    """
    import app.tools.market_data as md_module

    original_fetch = md_module.fetch_price_history

    def cutoff_fetch(ticker: str):
        # Override: pass end date to yfinance
        import yfinance as _yf
        from datetime import timedelta
        start = cutoff - timedelta(days=365)
        try:
            tk = _yf.Ticker(ticker)
            hist = tk.history(
                start=str(start), end=str(cutoff), auto_adjust=True
            )
            if hist.empty:
                return [], f"yfinance returned empty price history for {ticker}"
            rows = [
                {
                    "date": idx.date(),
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

    md_module.fetch_price_history = cutoff_fetch
    return original_fetch, md_module


def _unpatch_yf(original_fetch, md_module):
    md_module.fetch_price_history = original_fetch


# ── Single ticker run ─────────────────────────────────────────────────────────

def run_single(ticker: str, cutoff: date, forward_days: int) -> dict:
    """
    Run the full debate pipeline for one ticker with price data capped at
    cutoff, then measure the forward return.

    Returns a result dict.
    """
    log.info("Running: %s  (cutoff=%s)", ticker, cutoff)

    # Patch price history to respect cutoff
    original, md_module = _patch_yf_cutoff(cutoff)

    result = {
        "ticker": ticker,
        "cutoff": str(cutoff),
        "forward_days": forward_days,
        "verdict": None,
        "confidence_score": None,
        "forward_return_pct": None,
        "is_hit": None,
        "is_directional_hit": None,
        "fact_check_fired": False,
        "retry_fired": False,
        "fetch_errors": [],
        "run_error": None,
        "reachable_sources": {},
    }

    try:
        initial = GraphState(ticker=ticker)
        raw = debate_graph.invoke(initial)
        state = GraphState(**raw) if isinstance(raw, dict) else raw

        result["verdict"]          = state.verdict.verdict if state.verdict else None
        result["confidence_score"] = state.confidence.score if state.confidence else None
        result["fetch_errors"]     = state.fetch_errors
        result["fact_check_fired"] = any(
            t.agent == "FactCheckGate" and t.fact_check_failures
            for t in state.trace
        )
        result["retry_fired"] = state.retry_count > 0
        result["reachable_sources"] = state.reachable_sources

    except Exception as exc:
        log.error("Run failed for %s: %s", ticker, exc)
        result["run_error"] = str(exc)
    finally:
        _unpatch_yf(original, md_module)

    # Now fetch the forward return (no cutoff restriction)
    fwd = _three_month_return(ticker, cutoff, forward_days)
    if fwd is not None:
        result["forward_return_pct"] = round(fwd * 100, 2)
        if result["verdict"]:
            result["is_hit"] = _is_hit(
                result["verdict"], fwd, DIRECTIONAL_THRESHOLD
            )
            result["is_directional_hit"] = _is_directional_hit(
                result["verdict"], fwd, DIRECTIONAL_THRESHOLD
            )

    log.info(
        "%s → verdict=%s  fwd_return=%.1f%%  hit=%s",
        ticker,
        result["verdict"],
        result["forward_return_pct"] or 0,
        result["is_hit"],
    )
    return result


# ── Aggregate metrics ─────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    """Compute aggregate evaluation metrics from a list of run results."""
    completed = [r for r in results if r["run_error"] is None and r["verdict"] is not None]
    with_return = [r for r in completed if r["forward_return_pct"] is not None]

    # Overall hit rate (HOLD always hits)
    hit_results = [r for r in with_return if r["is_hit"] is not None]
    hit_rate = (
        sum(1 for r in hit_results if r["is_hit"]) / len(hit_results)
        if hit_results else None
    )

    # Directional hit rate (HOLD excluded)
    directional = [r for r in with_return if r["is_directional_hit"] is not None]
    dir_hit_rate = (
        sum(1 for r in directional if r["is_directional_hit"]) / len(directional)
        if directional else None
    )

    # Verdict distribution
    verdicts = [r["verdict"] for r in completed]
    verdict_dist = {
        "BUY":   verdicts.count("BUY"),
        "HOLD":  verdicts.count("HOLD"),
        "AVOID": verdicts.count("AVOID"),
    }

    # Fact-check / retry rates
    fc_rate = (
        sum(1 for r in completed if r["fact_check_fired"]) / len(completed)
        if completed else None
    )
    retry_rate = (
        sum(1 for r in completed if r["retry_fired"]) / len(completed)
        if completed else None
    )

    # Confidence calibration: mean score for hits vs misses
    hits   = [r["confidence_score"] for r in with_return
              if r["is_hit"] is True  and r["confidence_score"] is not None]
    misses = [r["confidence_score"] for r in with_return
              if r["is_hit"] is False and r["confidence_score"] is not None]
    mean_conf_hits   = round(sum(hits)   / len(hits),   1) if hits   else None
    mean_conf_misses = round(sum(misses) / len(misses), 1) if misses else None

    # Data source reachability per agent
    agent_names = ["FundamentalsAnalyst", "NewsAnalyst", "SentimentAnalyst", "ChartReader"]
    reachability = {}
    for agent in agent_names:
        total = len(completed)
        if total > 0:
            reachable_count = sum(
                1 for r in completed
                if agent in r.get("reachable_sources", {}) and r["reachable_sources"][agent]
            )
            reachability[agent] = {
                "reachable": reachable_count,
                "total": total,
                "rate": round(reachable_count / total, 3),
            }

    return {
        "n_tickers":            len(results),
        "n_completed":          len(completed),
        "n_with_return":        len(with_return),
        "overall_hit_rate":     round(hit_rate, 3)     if hit_rate     is not None else None,
        "directional_hit_rate": round(dir_hit_rate, 3) if dir_hit_rate is not None else None,
        "verdict_distribution": verdict_dist,
        "fact_check_fire_rate": round(fc_rate,    3)   if fc_rate      is not None else None,
        "retry_fire_rate":      round(retry_rate, 3)   if retry_rate   is not None else None,
        "mean_confidence_hits":   mean_conf_hits,
        "mean_confidence_misses": mean_conf_misses,
        "reachability":         reachability,
        "limitations": [
            "Sample size (20 tickers) is too small for statistical significance.",
            "HOLD verdicts are always counted as hits, inflating overall_hit_rate.",
            "Use directional_hit_rate (BUY/AVOID only) for a harder test.",
            "LLM training data likely includes post-cutoff knowledge of these companies.",
            "Cutoff simulation is approximate — yfinance timezone handling varies.",
            "Non-deterministic LLM outputs mean results vary between runs.",
            "This is educational software, not a validated trading system.",
        ],
    }


# ── Entry point ───────────────────────────────────────────────────────────────

def main(tickers: list[str] = TICKERS) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = date.today().isoformat()
    out_path = RESULTS_DIR / f"backtest_{timestamp}.json"

    log.info("Starting backtest-lite: %d tickers, cutoff=%s, forward=%d days",
             len(tickers), CUTOFF_DATE, FORWARD_DAYS)

    results = []
    for i, ticker in enumerate(tickers, 1):
        log.info("[%d/%d] %s", i, len(tickers), ticker)
        r = run_single(ticker, CUTOFF_DATE, FORWARD_DAYS)
        results.append(r)

        # Save after each ticker so partial results survive a crash
        metrics = compute_metrics(results)
        output = {
            "config": {
                "cutoff_date":           str(CUTOFF_DATE),
                "forward_days":          FORWARD_DAYS,
                "directional_threshold": DIRECTIONAL_THRESHOLD,
                "tickers":               tickers,
            },
            "metrics": metrics,
            "results": results,
        }
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, default=str)

        if i < len(tickers):
            time.sleep(SLEEP_BETWEEN_TICKERS)

    metrics = compute_metrics(results)
    log.info("=" * 60)
    log.info("Backtest complete. Results saved to %s", out_path)
    log.info("Overall hit rate:      %.1f%%", (metrics["overall_hit_rate"] or 0) * 100)
    log.info("Directional hit rate:  %.1f%%", (metrics["directional_hit_rate"] or 0) * 100)
    log.info("Fact-check fire rate:  %.1f%%", (metrics["fact_check_fire_rate"] or 0) * 100)
    log.info("Retry fire rate:       %.1f%%", (metrics["retry_fire_rate"] or 0) * 100)
    log.info("=" * 60)

    # Print limitations prominently
    print("\n⚠  EVALUATION LIMITATIONS")
    for lim in metrics["limitations"]:
        print(f"   • {lim}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="InvestDebate backtest-lite")
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Override the default ticker list (e.g. --tickers AAPL MSFT)",
    )
    parser.add_argument(
        "--cutoff", default=str(CUTOFF_DATE),
        help=f"Cutoff date YYYY-MM-DD (default: {CUTOFF_DATE})",
    )
    parser.add_argument(
        "--forward-days", type=int, default=FORWARD_DAYS,
        help=f"Forward return window in days (default: {FORWARD_DAYS})",
    )
    args = parser.parse_args()

    if args.cutoff != str(CUTOFF_DATE):
        from datetime import datetime
        CUTOFF_DATE = datetime.strptime(args.cutoff, "%Y-%m-%d").date()
    if args.forward_days != FORWARD_DAYS:
        FORWARD_DAYS = args.forward_days

    main(tickers=args.tickers or TICKERS)
