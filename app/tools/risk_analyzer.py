"""
app/tools/risk_analyzer.py
--------------------------
Risk metrics computed in code from price history and yfinance fundamentals.

Reuses annualised_volatility / max_drawdown from indicators.py so the Risk tab
and the Technical signal card never disagree.

All numbers are heuristics for education, not advice. The composite risk score
is NOT a calibrated probability.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from app.tools.indicators import annualised_volatility, max_drawdown

TRADING_DAYS = 252
# Approximate India 10Y G-sec yield (%). Hardcoded: update it from time to time.
RISK_FREE_RATE_PCT = 6.5
MIN_RETURNS = 30  # need about six weeks of daily bars for stable statistics


def _num(x: Any) -> Optional[float]:
    """Return x as a finite float, else None (yfinance may give None or strings)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def _log_returns(prices: list[float]) -> list[float]:
    return [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]


def _sharpe(returns: list[float], rf_pct: float) -> Optional[float]:
    n = len(returns)
    mean = sum(returns) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in returns) / (n - 1))
    if std == 0:
        return None
    ann_ret = mean * TRADING_DAYS * 100
    ann_std = std * math.sqrt(TRADING_DAYS) * 100
    return (ann_ret - rf_pct) / ann_std


def _sortino(returns: list[float], rf_pct: float) -> Optional[float]:
    """Downside deviation is taken over ALL returns against the daily risk-free target."""
    n = len(returns)
    target = rf_pct / 100 / TRADING_DAYS
    downside = math.sqrt(sum(min(0.0, r - target) ** 2 for r in returns) / n)
    if downside == 0:
        return None  # no downside observed: ratio undefined (never infinity, JSON can't carry it)
    ann_ret = sum(returns) / n * TRADING_DAYS * 100
    return (ann_ret - rf_pct) / (downside * math.sqrt(TRADING_DAYS) * 100)


def _var_95(returns: list[float]) -> float:
    """Historical 1-day 95% VaR as a positive percentage loss."""
    worst = sorted(returns)[int(len(returns) * 0.05)]
    return max(0.0, -worst) * 100


def _health_score(de: Optional[float], cr: Optional[float]) -> Optional[float]:
    """0-100, higher is healthier. None when neither input is available."""
    if de is None and cr is None:
        return None
    score = 50.0
    if de is not None:
        if 0 <= de < 0.5:
            score += 25
        elif 0 <= de < 1.0:
            score += 15
        elif 0 <= de < 2.0:
            score += 5
        else:  # high leverage or negative equity
            score -= 10
    if cr is not None:
        if 1.5 <= cr <= 2.5:
            score += 25
        elif 1.0 <= cr < 1.5:
            score += 10
        elif cr > 2.5:
            score += 15
        else:
            score -= 10
    return max(0.0, min(100.0, score))


def classify_risk(score: float) -> str:
    if score < 25:
        return "low"
    if score < 50:
        return "moderate"
    if score < 75:
        return "high"
    return "very_high"


def _composite(vol: float, dd: float, sharpe: Optional[float],
               health: Optional[float], var95: float) -> float:
    """Weighted 0-100 risk score (higher = riskier). Missing parts are dropped and weights renormalised."""
    parts = [
        (0.25, min(100.0, vol * 2)),                   # 50% annual volatility -> 100
        (0.20, min(100.0, abs(dd))),                   # drawdown percent as-is
        (0.15, min(100.0, var95 * 20)),                # 5% daily VaR -> 100
    ]
    if sharpe is not None:
        parts.append((0.20, max(0.0, min(100.0, (2.0 - sharpe) / 3.0 * 100))))  # Sharpe 2 -> 0, -1 -> 100
    if health is not None:
        parts.append((0.20, 100.0 - health))
    total_w = sum(w for w, _ in parts)
    return max(0.0, min(100.0, sum(w * s for w, s in parts) / total_w))


def compute_risk_metrics(
    prices: list[float],
    fundamentals: Optional[dict] = None,
    risk_free_rate_pct: float = RISK_FREE_RATE_PCT,
) -> dict:
    """
    prices: daily closes, oldest first.
    fundamentals: the label dict from market_data.fetch_fundamentals
                  (uses "Debt/Equity" and "Current Ratio").
    Raises ValueError when there is too little history.
    """
    clean = [p for p in (_num(x) for x in prices) if p is not None and p > 0]
    if len(clean) < MIN_RETURNS + 1:
        raise ValueError(f"Not enough price history for risk metrics (need {MIN_RETURNS + 1} closes, got {len(clean)}).")

    returns = _log_returns(clean)
    vol = annualised_volatility(clean)
    dd = max_drawdown(clean)
    sharpe = _sharpe(returns, risk_free_rate_pct)
    sortino = _sortino(returns, risk_free_rate_pct)
    var95 = _var_95(returns)

    f = fundamentals or {}
    raw_de = _num(f.get("Debt/Equity"))
    de = raw_de / 100 if raw_de is not None else None  # yfinance reports D/E in percent (45 means 0.45)
    cr = _num(f.get("Current Ratio"))
    health = _health_score(de, cr)

    score = _composite(vol, dd, sharpe, health, var95)
    r2 = lambda x: None if x is None else round(x, 2)
    missing = [name for name, v in (("Debt/Equity", de), ("Current Ratio", cr), ("Sharpe ratio", sharpe),
                                    ("Sortino ratio", sortino)) if v is None]
    return {
        "volatility_pct": r2(vol),
        "max_drawdown_pct": r2(dd),
        "sharpe_ratio": r2(sharpe),
        "sortino_ratio": r2(sortino),
        "var_95_pct": r2(var95),
        "debt_to_equity": r2(de),
        "current_ratio": r2(cr),
        "financial_health_score": r2(health),
        "risk_score": r2(score),
        "risk_level": classify_risk(score),
        "risk_free_rate_pct": risk_free_rate_pct,
        "observations": len(returns),
        "missing": missing,
    }
