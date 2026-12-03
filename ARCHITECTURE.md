# InvestDebate — Architecture Deep Dive

> This document is for contributors and reviewers who want to understand
> the internals. The [README](README.md) covers usage; this covers implementation.

---

## Table of Contents

1. [LangGraph State Management](#1-langgraph-state-management)
2. [Evidence Pack and ID Flow](#2-evidence-pack-and-id-flow)
3. [Fact-Check Gate Logic](#3-fact-check-gate-logic)
4. [Confidence Score Computation](#4-confidence-score-computation)
5. [LLM Client — Rate Limiting and Caching](#5-llm-client--rate-limiting-and-caching)
6. [SSE Streaming Architecture](#6-sse-streaming-architecture)
7. [Auth Layer](#7-auth-layer)

---

## 1. LangGraph State Management

### The GraphState object

Every node in the graph receives a `GraphState` and returns a **partial dict**.
LangGraph merges the partial dict into the shared state automatically.

```python
class GraphState(BaseModel):
    # ── Inputs
    ticker:   str
    run_id:   str = Field(default_factory=lambda: str(uuid4()))

    # ── Evidence (written by Researcher, read by everyone)
    evidence_pack: list[Evidence] = Field(default_factory=list)

    # ── Specialist briefs (written by Phase 5 agents)
    fundamentals_brief: Optional[FundamentalsBrief] = None
    news_brief:         Optional[NewsBrief]          = None
    sentiment_brief:    Optional[SentimentBrief]     = None
    analyst_brief:      Optional[AnalystBrief]       = None   # merged

    # ── Technical analysis
    technicals:          Optional[str]  = None     # text summary
    indicators_snapshot: dict           = {}        # {sma_50, rsi_14, signal, ...}
    sparkline_prices:    list[float]    = []        # last ≤50 closes for SVG

    # ── Debate outputs
    bull_case:  Optional[Argument]      = None
    bear_case:  Optional[Argument]      = None
    verdict:    Optional[JudgeVerdict]  = None
    confidence: Optional[ConfidenceBreakdown] = None

    # ── Control flow
    retry_count:         int   = 0
    fact_check_failures: list[str] = []
    run_failed:          bool  = False
    run_failure_reasons: list[str] = []

    # ── Audit trail
    trace:          list[AgentCall] = []
    fetch_errors:   list[str]       = []
    failed_agents:  list[str]       = []
    reachable_sources: dict[str, list[str]] = {}
```

### Why Pydantic v2 instead of TypedDict

LangGraph supports both. We chose Pydantic v2 for:
- Automatic JSON serialisation via `model_dump(mode="json")`
- Runtime validation catches malformed LLM outputs immediately
- `model_copy(update={...})` for safe partial updates in tests
- IDE autocompletion across all 11 agent files

**Trade-off:** Pydantic v2 is slower to instantiate than TypedDict. This
matters for the SSE hot-path (`_serialize_evidence`), where we call
`model_dump(mode="json")` per evidence item. Profiling shows this is <1 ms
for typical packs of 20–40 items — acceptable.

### Node return contract

Every node returns a dict with **only the keys it modified**. LangGraph
merges these with `GraphState.__class__(**{**existing, **update})`. Because
all fields have defaults, omitting a field leaves it unchanged.

```python
# Correct — returns only what changed
def run_researcher(state: GraphState) -> dict:
    pack = _fetch_evidence(state.ticker)
    return {"evidence_pack": pack, "fetch_errors": errors}

# Wrong — do not return the full state
def run_researcher(state: GraphState) -> dict:
    return state.model_dump()   # ← this overwrites everything
```

### Conditional edge: fact-check routing

```python
def _gate_routing(state: GraphState) -> Literal["retry", "confidence"]:
    has_failures = bool(state.fact_check_failures)
    retries_left = state.retry_count < MAX_RETRIES
    if has_failures and retries_left:
        return "retry"
    return "confidence"
```

The retry path loops back to `judge`, not to the full pipeline. The
evidence pack is never re-fetched on a retry — only the Judge re-runs,
with the fact-check failures injected into its system prompt as a
correction hint.

---

## 2. Evidence Pack and ID Flow

### Assignment

The Researcher assigns sequential IDs starting from `E1`. The counter
increments regardless of evidence type. A pack of 35 items ends at `E35`.

```python
# researcher.py — simplified
evidence_pack = []
counter = 1
for price_row in price_history[-30:]:
    evidence_pack.append(Evidence(
        id=f"E{counter}", type="price", source="yfinance",
        date=price_row["date"], value_or_text=price_row["close"],
        unit="USD", description="Daily close price",
    ))
    counter += 1
```

### Citation convention

Every claim in every agent output must end with one or more evidence IDs
in parentheses:

```
"Revenue grew 12.4% YoY to $94.9B (E5)"
"RSI-14 is at 72.3, indicating overbought conditions (E18, E22)"
```

The Judge's structured output (`JudgeVerdict`) carries `bull_points`,
`bear_points`, and `key_risks` — all `list[str]`. The fact-check gate
parses each string for evidence IDs and verifies them.

### Why sequential, not UUID-based?

- Short IDs keep prompts concise. Longer prompts are more expensive and
  produce more positional errors in weaker models.
- Humans reading the trace can follow `E1`…`E12` more easily than UUIDs.
- The ID space is per-run — no collision risk.

### Evidence types and their sources

```
price       ← yfinance Ticker.history()
                 open, high, low, close, volume per trading day
                 last 365 days (or less for newer listings)

fundamental ← yfinance Ticker.info dict
                 trailingPE, forwardPE, priceToBook, debtToEquity,
                 currentRatio, freeCashflow, revenueGrowth, grossMargins,
                 operatingMargins, netIncomeToCommon, dividendYield,
                 marketCap, enterpriseValue, beta
                 (some fields absent for banks, REITs, non-US tickers)

news        ← Google News RSS (feedparser)
                 title + link per headline, up to 20 items
                 optional LLM cleanup pass to deduplicate and normalise

filing      ← SEC EDGAR full-text search
                 10-K or 10-Q: Risk Factors and MD&A sections
                 first 400 chars per section as text evidence
                 US-only; Indian tickers skip this step
```

---

## 3. Fact-Check Gate Logic

File: [`app/verify/fact_check.py`](app/verify/fact_check.py)

### What is checked

1. **ID existence** — every `En` token found in the output must have a
   matching `Evidence.id` in the evidence pack.

2. **Numeric match** — for every numeric token in the same sentence as an
   evidence ID, check if it matches `Evidence.value_or_text` within
   `NUMERIC_TOLERANCE = 2 %`.

### Regex patterns

```python
_ID_RE  = re.compile(r"\bE(\d+)\b")          # E1, E12, E123
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?") # -3.5%, 94.9, 0.72
```

### Algorithm

```
for each agent output field (bull_case.claims, bear_case.claims,
                              judge.bull_points, judge.bear_points,
                              judge.key_risks, analyst_brief.positives, ...):
    for each string item:
        ids = _ID_RE.findall(item)
        nums = _NUM_RE.findall(item)
        for id in ids:
            if id not in evidence_pack_index:
                failures.append(f"...cited E{id} which does not exist")
            else:
                ev = evidence_pack_index[id]
                if isinstance(ev.value_or_text, (int, float)):
                    for num in nums:
                        n = parse_num(num)   # strip %, normalise
                        if not within_tolerance(n, ev.value_or_text, 2%):
                            failures.append(f"...quoted {n} near E{id} but E{id}={ev.value_or_text}")
```

### Tolerance calculation

```python
def within_tolerance(quoted: float, actual: float, tol: float) -> bool:
    if actual == 0:
        return abs(quoted) < 1e-6
    return abs((quoted - actual) / actual) <= tol
```

Percentage values stored as fractions (e.g. `0.124` for 12.4%) are matched
against quoted percentages (e.g. `12.4`) by normalising: if `actual < 1`
and `quoted > 1`, we divide `quoted` by 100 before comparing. This handles
the common LLM mistake of quoting `12.4%` when the evidence stores `0.124`.

### pass_rate

```python
@property
def pass_rate(self) -> Optional[float]:
    if self.total_citations == 0:
        return None   # no citations to check — not a failure
    return self.passed_citations / self.total_citations
```

`None` is distinct from `0.0`. When `pass_rate is None` it means the agent
produced no citations at all — this may be normal for a HOLD verdict on a
data-poor ticker, or it may indicate the LLM ignored the citation instruction.
The confidence scorer treats `None` as "not applicable" rather than penalising.

### Retry injection

When the gate fails and `retry_count < MAX_RETRIES`, the
`RetryCoordinator` node stores `state.fact_check_failures` (the list of
failure strings) and passes them to the Judge on the next invocation:

```python
# judge.py — simplified
if state.fact_check_failures:
    correction_hint = (
        "Previous output had fact-check failures. Correct them:\n"
        + "\n".join(f"- {f}" for f in state.fact_check_failures[:5])
    )
else:
    correction_hint = ""
```

---

## 4. Confidence Score Computation

File: [`app/verify/confidence.py`](app/verify/confidence.py)

### Five components

```
Component           Weight    How it's computed
─────────────────────────────────────────────────────────────
evidence_coverage   0.30      fraction of {price, fundamental,
                              news, filing*} evidence types
                              present in the evidence pack.
                              * filing absent for non-US counts as 0.5

data_recency        0.20      fraction of evidence items whose
                              date >= today - RECENCY_DAYS (30).
                              items older than STALE_DAYS (180) = 0.

fact_check_pass     0.25      FactCheckResult.pass_rate
                              minus RETRY_PENALTY (0.10) × retry_count.
                              N/A (excluded from weighted avg)
                              when pass_rate is None.

argument_gap        0.15      mean absolute deviation of judge
                              sub_scores from 5.0, normalised to [0,1].
                              weight halved to 0.075 when
                              evidence_coverage < 0.50 (thin evidence
                              means LLM bias, not real signal).

signal_agreement    0.10      1.0 if fundamentals_score and
                              sentiment_score agree (both ≥5 or both <5).
                              0.5 if one is exactly 5.0 (neutral).
                              0.0 if they disagree.
                              N/A when <2 real signals available.
```

### Renormalisation

When a component is N/A (excluded), the remaining weights are normalised
so they still sum to 1.0:

```python
active_weights = {k: v for k, v in WEIGHTS.items() if components[k] is not None}
total = sum(active_weights.values())
normalised = {k: v / total for k, v in active_weights.items()}
score_raw = sum(components[k] * normalised[k] for k in active_weights)
score = score_raw * 100
```

### Hard cap

```python
if evidence_coverage < LOW_COVERAGE_THRESHOLD:   # 0.50
    score = min(score, LOW_COVERAGE_CAP)          # 40
```

This prevents the system from reporting a high-confidence verdict when it
only has price data (e.g. free-tier rate-limit hit, non-US ticker with no
news or filings). A score of ≤40 is a signal to the user that the evidence
was insufficient.

### Partial debate penalty

```python
score -= PARTIAL_DEBATE_PENALTY * len(failed_agents)  # 10 pts per failed agent
score = max(0, score)
```

Each agent that failed during the run (recorded in `state.failed_agents`)
subtracts 10 points. This prevents a confident-looking verdict when most of
the pipeline fell back to defaults.

### Why not a calibrated probability?

Calibrating a probability requires a large held-out test set with known
outcomes. With n=20 tickers in our backtest, any calibration attempt would
overfit to noise. The heuristic formula is explicit about what it measures
(data quality, not predictive accuracy) and is therefore more honest than
a "75% chance of going up" claim that we have no basis to make.

---

## 5. LLM Client — Rate Limiting and Caching

File: [`app/llm.py`](app/llm.py)

### Rate limiter

A token-bucket rate limiter enforces `LLM_RPM` (default 40) requests/minute:

```python
class _TokenBucket:
    def __init__(self, rate_per_minute: int):
        self._rate = rate_per_minute / 60.0   # tokens/sec
        self._tokens = rate_per_minute
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 60.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= 1:
                    self._tokens -= 1
                    return
            wait = min(1.0 / max(self._rate, 1e-6), deadline - time.monotonic())
            if wait <= 0:
                raise TimeoutError("LLM rate limit: could not acquire token")
            time.sleep(wait)
```

### Concurrency semaphore

A `threading.Semaphore(LLM_CONCURRENCY)` (default 4) limits concurrent
in-flight HTTP calls. This prevents thundering-herd on startup when multiple
agent threads start simultaneously.

### Disk cache (stdlib sqlite3)

LLM responses are cached by `(model, messages_hash)` for `LLM_CACHE_TTL_SEC`
seconds (default 3600). The cache uses Python's stdlib `sqlite3` — no
external dependencies.

```
Key:   SHA-256 of (model_name + JSON(messages))
Value: JSON response string
TTL:   stored as `expires_at` integer (Unix timestamp)
```

The cache is **disabled during tests** via a pytest fixture that sets
`LLM_CACHE_TTL_SEC=0`.

### Retry on 429

The client implements exponential backoff on HTTP 429:

```python
for attempt in range(MAX_ATTEMPTS):   # MAX_ATTEMPTS = 3
    try:
        response = client.chat.completions.create(...)
        return response
    except openai.RateLimitError:
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(RETRY_BACKOFF * (2 ** attempt))   # 2s, 4s
        else:
            raise
```

---

## 6. SSE Streaming Architecture

File: [`app/api.py`](app/api.py)

### Problem: LangGraph is synchronous

LangGraph's `StateGraph.invoke()` is a blocking synchronous call that can
take 30–90 seconds. FastAPI's event loop cannot block during this time.

### Solution: ThreadPoolExecutor + asyncio.Queue

```
FastAPI event loop
    │
    │  POST /analyze
    ├──► create asyncio.Queue for run_id
    └──► submit _run_debate() to ThreadPoolExecutor
              │
              │  runs in worker thread (blocking)
              │  calls graph.stream() (LangGraph streaming mode)
              │  for each node update:
              └──► loop.call_soon_threadsafe(queue.put_nowait, sse_msg)

GET /stream/{run_id}
    │
    └──► async generator reads from queue
              yields SSE lines to the HTTP response
              terminates on "done" event or queue timeout
```

### SSE event format

```
event: trace_entry
data: {"agent":"Researcher","timestamp":"2024-09-30T12:00:00Z","input_summary":"AAPL","output_summary":"35 evidence items collected","retry_number":0,"fact_check_failures":[]}

event: evidence
data: [{"id":"E1","type":"price","source":"yfinance","date":"2024-09-30",...}]

event: verdict
data: {"verdict":"BUY","reasoning":"...","bull_points":[...],...}

event: done
data: {}
```

### Reconnect handling

The SSE endpoint does not currently implement `Last-Event-ID` resumption.
If the client disconnects mid-stream, it must start a new `/analyze` request.
This is a known limitation flagged in [Future Work](README.md#future-work).

---

## 7. Auth Layer

File: [`app/auth.py`](app/auth.py)

### JWT structure

```json
{
  "sub":   "user@example.com",
  "name":  "Alice",
  "exp":   1704067200
}
```

Signed with `HS256` using `JWT_SECRET`. Token lifetime is `JWT_EXPIRE_MINUTES`
(default 1440 = 24 hours).

### SQLite user store

A single `users` table in `users.db` (created on startup via `init_db()`):

```sql
CREATE TABLE users (
    email    TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    pw_hash  TEXT NOT NULL,
    created  TEXT DEFAULT (datetime('now'))
);
```

Passwords are hashed with `bcrypt` (via `passlib`). The database is local
to the server — not suitable for multi-process deployments without shared
storage.

### Google SSO flow

```
Browser                      Server
  │                             │
  │  Google Sign-In button      │
  ├─────── id_token ───────────►│
  │                             │  google.oauth2.id_token.verify_oauth2_token(
  │                             │    id_token, Request(), GOOGLE_CLIENT_ID)
  │                             │  → {sub, email, name, ...}
  │◄──────── JWT ──────────────-│  issue our own JWT
  │                             │
```

If `GOOGLE_CLIENT_ID` is not set, the `/auth/google` endpoint returns 503.

### Traces persistence

Completed runs are saved to a `traces` table in `users.db`:

```sql
CREATE TABLE traces (
    run_id   TEXT PRIMARY KEY,
    email    TEXT NOT NULL,
    ticker   TEXT NOT NULL,
    created  TEXT DEFAULT (datetime('now')),
    state    TEXT NOT NULL   -- JSON-serialised GraphState
);
```

`GET /trace/{run_id}` loads from SQLite and validates that `email` matches
the authenticated user (no cross-user access).

---

*See [README.md](README.md) for the high-level overview and quick start.*
