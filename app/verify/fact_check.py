"""
app/verify/fact_check.py
------------------------
Deterministic fact-checker — no LLM involved.

What it does
------------
1. Extracts every evidence ID cited in Optimist claims, Skeptic claims,
   Optimist rebuttal, Skeptic rebuttal, and Judge bull/bear/risk points.
2. Verifies each cited ID exists in the evidence pack.
3. For every numeric value mentioned alongside an evidence citation in the
   same sentence, checks that the number matches evidence value_or_text
   within NUMERIC_TOLERANCE (relative).
4. Returns a FactCheckResult listing failures per agent.

The graph uses this result to retry Judge-owned citation failures only.
Optimist/Skeptic failures are reported to confidence because rerunning the
Judge cannot change those agent outputs.

Evidence ID format
------------------
IDs look like E1, E12, E123 — digits only after the 'E'.
The regex captures them wherever they appear: "(E3)", "E3,", "(E3, E7)", etc.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# How far a quoted number can deviate from the evidence value and still pass.
# 2 % handles rounding differences (e.g. "48.6%" vs 48.65 stored).
NUMERIC_TOLERANCE = 0.02

# Regex: matches E followed by one or more digits, not surrounded by other word chars
_ID_RE = re.compile(r"\bE(\d+)\b")

# Regex: a numeric token — optional sign, digits, optional decimal, optional %.
# Must match BEFORE sentence-splitting so decimals like 28.5 are seen whole.
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")


@dataclass
class FactCheckResult:
    """Result of one fact-check pass over the current graph state."""

    failures: list[str] = field(default_factory=list)
    # Each entry is a human-readable description:
    #   "Optimist claim 2: cited E99 which does not exist"
    #   "Judge bear_point 1: quoted 55.0 near E7 but E7 value is 28.5"

    cited_ids: set[str] = field(default_factory=set)
    # All IDs that were cited across all outputs (for coverage calculation)

    total_citations: int = 0
    # How many (text, id) citation pairs were checked

    passed_citations: int = 0
    # How many passed (id exists AND numeric check passed)

    def merge(self, other: FactCheckResult) -> None:
        self.failures.extend(other.failures)
        self.cited_ids.update(other.cited_ids)
        self.total_citations += other.total_citations
        self.passed_citations += other.passed_citations

    @property
    def pass_rate(self) -> float | None:
        """
        None  — zero citations were checked (fact-check is N/A, not "perfect").
        0–1   — fraction of checked citations that passed.

        Returning None instead of 1.0 for the zero-citation case prevents the
        confidence score from being inflated by a trivial "100% pass rate" when
        no agents produced any evidence-cited claims (e.g. all LLM calls failed).
        """
        if self.total_citations == 0:
            return None
        return self.passed_citations / self.total_citations

    @property
    def has_failures(self) -> bool:
        return len(self.failures) > 0


# ── Helpers ────────────────────────────────────────────────────────────────────


def _extract_ids(text: str) -> list[str]:
    """Return all evidence IDs found in text, in order."""
    return [f"E{m.group(1)}" for m in _ID_RE.finditer(text)]


def _extract_numbers(text: str) -> list[float]:
    """
    Return all numeric tokens in text as floats, excluding digits that are
    part of an evidence ID like E1, E12, E123.

    Percentages have '%' stripped before conversion.
    """
    # First blank out all evidence IDs so their digits aren't matched as numbers
    sanitised = _ID_RE.sub("EID", text)
    nums = []
    for m in _NUM_RE.finditer(sanitised):
        try:
            nums.append(float(m.group(0).rstrip("%")))
        except ValueError:
            pass
    return nums


def _numeric_value(ev_value: Any) -> float | None:
    """Convert evidence value_or_text to float if possible, else None."""
    if isinstance(ev_value, (int, float)):
        return float(ev_value)
    if isinstance(ev_value, str):
        try:
            return float(ev_value.rstrip("%"))
        except ValueError:
            return None
    return None


def _within_tolerance(quoted: float, actual: float) -> bool:
    """True if quoted is within NUMERIC_TOLERANCE of actual (relative check)."""
    if actual == 0:
        return abs(quoted) < 1e-6
    return abs(quoted - actual) / abs(actual) <= NUMERIC_TOLERANCE


def _check_text(
    text: str,
    label: str,
    evidence_index: dict[str, Any],
    result: FactCheckResult,
) -> None:
    """
    Check one text string (a single claim, rebuttal, etc.).

    Each claim is treated as one unit — we do NOT split on '.' because
    that would break decimal numbers like 28.5 into '28' and '5'.
    We split only on clause boundaries (';' and explicit newlines) where
    LLM outputs sometimes list multiple sub-claims.

    For each cited evidence ID:
      - Verify the ID exists.
      - Extract numbers from the clause containing the citation.
      - If the evidence value is numeric AND numbers appear in the clause,
        verify at least one matches within NUMERIC_TOLERANCE.
    """
    # Split only on semicolons and newlines — never on '.' to preserve decimals.
    clauses = re.split(r"[;\n]", text)

    for clause in clauses:
        ids_in_clause = _extract_ids(clause)
        nums_in_clause = _extract_numbers(clause)

        for eid in ids_in_clause:
            result.cited_ids.add(eid)
            result.total_citations += 1

            # ── 1. ID existence check ──────────────────────────────────────
            if eid not in evidence_index:
                result.failures.append(
                    f"{label}: cited {eid} which does not exist in the evidence pack"
                )
                continue  # can't do numeric check without the evidence item

            ev_val = evidence_index[eid]
            actual = _numeric_value(ev_val)

            # ── 2. Numeric consistency check ───────────────────────────────
            # Only runs when the evidence value is numeric AND the clause
            # contains at least one number.  Text evidence (news/filing)
            # is skipped because its value_or_text is a string.
            if actual is not None and nums_in_clause:
                if not any(_within_tolerance(q, actual) for q in nums_in_clause):
                    result.failures.append(
                        f"{label}: quoted numbers {nums_in_clause} near {eid} "
                        f"but {eid} value is {ev_val} "
                        f"(tolerance {NUMERIC_TOLERANCE*100:.0f}%)"
                    )
                    continue

            result.passed_citations += 1


def validate_text(
    text: str,
    label: str,
    evidence_index: dict[str, Any],
    *,
    require_citation: bool = False,
) -> FactCheckResult:
    """Validate one claim or rebuttal against the evidence pack."""
    result = FactCheckResult()
    if require_citation and not _extract_ids(text):
        result.total_citations = 1
        result.failures.append(f"{label}: no evidence citation")
        return result
    _check_text(text, label, evidence_index, result)
    return result


# ── Public entry point ─────────────────────────────────────────────────────────


def run_fact_check(
    state,
    *,
    include_debate: bool = True,
    include_verdict: bool = True,
) -> FactCheckResult:
    """
    Check all agent outputs in state against the evidence pack.

    Accepts GraphState (or any object with the same attributes).
    Returns a FactCheckResult — does not mutate state.
    """
    # Build a fast ID → value_or_text lookup
    evidence_index: dict[str, Any] = {
        ev.id: ev.value_or_text for ev in state.evidence_pack
    }

    result = FactCheckResult()

    # ── Collect all texts to check, with labels ────────────────────────────────
    checks: list[tuple[str, str]] = []  # (text, label)

    if include_debate and state.bull_case:
        for i, claim in enumerate(state.bull_case.claims, 1):
            checks.append((claim, f"Optimist claim {i}"))
        if state.bull_case.rebuttal:
            checks.append((state.bull_case.rebuttal, "Optimist rebuttal"))

    if include_debate and state.bear_case:
        for i, claim in enumerate(state.bear_case.claims, 1):
            checks.append((claim, f"Skeptic claim {i}"))
        if state.bear_case.rebuttal:
            checks.append((state.bear_case.rebuttal, "Skeptic rebuttal"))

    if include_verdict and state.verdict:
        for i, pt in enumerate(state.verdict.bull_points, 1):
            checks.append((pt, f"Judge bull_point {i}"))
        for i, pt in enumerate(state.verdict.bear_points, 1):
            checks.append((pt, f"Judge bear_point {i}"))
        for i, r in enumerate(state.verdict.key_risks, 1):
            checks.append((r, f"Judge key_risk {i}"))

    for text, label in checks:
        result.merge(validate_text(text, label, evidence_index))

    return result
