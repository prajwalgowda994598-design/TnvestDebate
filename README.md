# InvestDebate

> **⚠ Educational software only. This is NOT financial advice.**
> All verdicts, scores, and analysis are produced by language models and heuristics.
> The confidence score is a **heuristic formula, not a calibrated probability**.
> Do not make investment decisions based on this tool.

A multi-agent AI system that researches a public company, runs an
**Optimist vs Skeptic debate**, fact-checks every numeric claim against
collected evidence, and delivers a **Buy / Hold / Avoid** verdict with a
transparent confidence breakdown.

Built as a college portfolio project demonstrating:
LangGraph multi-agent orchestration · Pydantic v2 structured outputs ·
deterministic fact-checking · FastAPI + SSE streaming · technical indicators
in pure Python · honest evaluation methodology.

---

## Architecture

```
 Browser (frontend/index.html)       Browser (frontend/dashboard.html)
        │  POST /analyze  ·  GET /stream/{run_id} (SSE)    │  GET /market/today
        │                                                   │  GET /market/listings
        │                                                   │  GET /investors
        ▼                                                   ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  FastAPI  (app/api.py)                                       │  JWT + Google SSO auth
 │  BackgroundTasks + SSE                                       │
 └──────────────────────────────┬───────────────────────────────┘
                │  run_workflow(ticker)
                ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │                    LangGraph Workflow                           │
 │                                                                 │
 │  ┌─────────────┐                                                │
 │  │  Researcher │  yfinance · SEC EDGAR · Google News RSS        │
 │  │  (tools)    │  → Evidence Pack (E1, E2, … EN)                │
 │  └──────┬──────┘                                                │
 │         │  sequential chain (one after another)                  │
 │  ┌──────▼────────────┐                                          │
 │  │ FundamentalsAnalst│  price + fundamental evidence → brief    │
 │  └──────┬────────────┘                                          │
 │  ┌──────▼────────────┐                                          │
 │  │   NewsAnalyst     │  news + filing evidence → brief          │
 │  └──────┬────────────┘                                          │
 │  ┌──────▼────────────┐                                          │
 │  │ SentimentAnalyst  │  headlines only → brief + data_note      │
 │  └──────┬────────────┘                                          │
 │  ┌──────▼────────────┐                                          │
 │  │   ChartReader     │  pure-Python indicators → LLM interprets │
 │  └──────┬────────────┘                                          │
 │         │                                                        │
 │  ┌──────▼──────┐                                                │
 │  │   Analyst   │  merges 4 briefs → AnalystBrief (cites IDs)   │
 │  │  (merge)    │  falls back to raw evidence if all fail        │
 │  └──────┬──────┘                                                │
 │         │                                                        │
 │  ┌──────▼──────┐     ┌─────────────┐                            │
 │  │  Optimist   │────►│   Skeptic   │   first pass: claims       │
 │  └──────┬──────┘     └──────┬──────┘                            │
 │         │                   │                                    │
 │  ┌──────▼──────┐     ┌──────▼──────┐                            │
 │  │  Optimist   │────►│   Skeptic   │   second pass: rebuttals   │
 │  │  (rebuttal) │     │  (rebuttal) │                            │
 │  └──────┬──────┘     └──────┬──────┘                            │
 │         └─────────┬──────────┘                                   │
 │                   │                                              │
 │            ┌──────▼──────┐                                      │
 │            │    Judge    │  BUY / HOLD / AVOID + sub-scores     │
 │            └──────┬──────┘                                      │
 │                   │                                              │
 │       ┌───────────▼────────────┐                                │
 │       │   Fact-Check Gate      │  deterministic Python — no LLM │
 │       │  (verify/fact_check.py)│  checks every cited E-ID exists│
 │       └───────────┬────────────┘  and quoted numbers match ±2%  │
 │                   │                                              │
 │           ┌───────┴───────┐                                     │
 │      failures?            pass / max retries                    │
 │      retry_count < 2      reached                               │
 │           │                    │                                 │
 │   ┌───────▼──────┐     ┌───────▼──────┐                        │
 │   │    Retry     │────►│  Confidence  │  heuristic 0-100 score  │
 │   │ Coordinator  │Judge│  (Phase 3)   │  → GraphState.confidence│
 │   └──────────────┘     └──────┬───────┘                        │
 │                               │                                  │
 │                              END                                 │
 └─────────────────────────────────────────────────────────────────┘
                │  SSE events streamed back
                ▼
 ┌──────────────────────────────────────────────────┐
 │  APScheduler (scheduler.py)                      │
 │  Mon–Fri at 16:00 IST (after NSE close)          │
 │  → fetches yfinance watchlist (20 tickers)       │
 │  → writes data/market_snapshot.json              │
 │  (data/listings.json and data/investors.json are │
 │   hand-maintained; the scheduler never touches   │
 │   them)                                          │
 └──────────────────────────────────────────────────┘
```

### Anti-hallucination mechanism
Every agent may **only cite facts by Evidence ID** (`E1`, `E12`, …).
The Fact-Check Gate verifies every cited ID exists in the evidence pack and
every quoted number matches the evidence value within ±2% tolerance.
**It does NOT verify whether the cited evidence actually supports the claim
semantically** — only that the ID exists and the number matches. On failure the
Judge is sent back with the specific failures listed, up to 2 retries. After
that, unverifiable claims are stripped and recorded in `fetch_errors`, and the
confidence score is penalised.

---

## Status

| Feature | Status |
|---|---|
| Evidence Pack schema + GraphState (Pydantic v2) | ✅ Done |
| Researcher: price history (yfinance) | ✅ Done |
| Researcher: fundamentals (yfinance, 22 keys) | ✅ Done |
| Researcher: news headlines (RSS + Python dedup + optional LLM cleanup) | ✅ Done |
| Researcher: EDGAR 10-K/10-Q excerpts (US only) | ✅ Done |
| LLM client (OpenRouter, structured JSON, max-2 Pydantic retry) | ✅ Done |
| Analyst agent (cites evidence IDs) | ✅ Done |
| Optimist agent (bull case + rebuttal) | ✅ Done |
| Skeptic agent (bear case + rebuttal) | ✅ Done |
| Judge agent (BUY/HOLD/AVOID + sub-scores) | ✅ Done |
| LangGraph workflow (10 nodes, conditional retry edge) | ✅ Done |
| Fact-Check Gate (deterministic Python, ID + numeric check) | ✅ Done |
| Retry loop (max 2, failures injected into Judge prompt) | ✅ Done |
| Confidence score (5-component heuristic, 0-100) | ✅ Done |
| Chart Reader — SMA 50/200, RSI, MACD, Bollinger, vol, drawdown | ✅ Done |
| FastAPI backend (POST /analyze, GET /trace, GET /stream SSE) | ✅ Done |
| JWT auth (register / login / `/auth/me`) | ✅ Done |
| Google SSO (`/auth/google`, `GOOGLE_CLIENT_ID` env var) | ✅ Done |
| Frontend landing section + `?ticker=` query-param prefill | ✅ Done |
| Frontend (single-page, no build step) | ✅ Done |
| Dashboard (`frontend/dashboard.html`) — market overview, listings, investor holdings | ✅ Done |
| APScheduler — Mon–Fri market snapshot to `data/market_snapshot.json` | ✅ Done |
| `scripts/check_data.py` — listings + investors JSON validation | ✅ Done |
| `data/listings.json` — hand-maintained, ships empty (populate manually) | ❌ Not populated |
| `data/investors.json` — hand-maintained, ships empty (populate manually) | ❌ Not populated |
| Backtest-lite evaluation (20 tickers, cutoff simulation) | ✅ Done |
| Phase 1: FundamentalsAnalyst, NewsAnalyst, SentimentAnalyst agents | ✅ Done |
| Phase 1: Analyst merge node (synthesis + fallback paths) | ✅ Done |
| Phase 1: Sequential specialist chain in workflow (Fundamentals→News→Sentiment→Chart→Merge) | ✅ Done |
| Phase 1: LLM rate limiter (token bucket, LLM_RPM=40) + 429 backoff | ✅ Done |
| Phase 1: SQLite disk cache (stdlib, Python 3.14 compatible, TTL configurable) | ✅ Done |
| Unit tests — 218 passing | ✅ Done |
| NSE/BSE filings | ❌ Not done |

---

## Quick start

### Prerequisites

- Python 3.11 or 3.14 (tested on both)
- A free [OpenRouter](https://openrouter.ai) API key

### Install

```powershell
# 1. Navigate to the project
cd "C:\Users\M M PRAJWAL\Desktop\financial Adviser\investdebate"

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Configure secrets
Copy-Item .env.example .env
notepad .env
```

### Required secrets in `.env`

| Variable | How to get it |
|---|---|
| `OPENROUTER_API_KEY` | Sign up free at [openrouter.ai](https://openrouter.ai) → Keys |
| `EDGAR_USER_AGENT` | Any string: `InvestDebate/1.0 yourname@email.com` |
| `JWT_SECRET` | Generate with: `python -c "import secrets; print(secrets.token_hex(32))"` |
| `GOOGLE_CLIENT_ID` | Optional — see Google SSO setup below |

#### Generating `JWT_SECRET`

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
# Copy the printed hex string into .env as JWT_SECRET=<value>
```

#### Setting up Google SSO (optional)

1. Go to [Google Cloud Console](https://console.cloud.google.com/) → **APIs & Services** → **Credentials**.
2. Click **Create Credentials** → **OAuth 2.0 Client ID** → Application type: **Web application**.
3. Add `http://localhost:8000` under **Authorised JavaScript origins** and `http://localhost:8000/auth/google` under **Authorised redirect URIs**.
4. Copy the **Client ID** and set it in `.env`:
   ```
   GOOGLE_CLIENT_ID=123456789-xxxx.apps.googleusercontent.com
   ```
5. Restart the server. The Google SSO button on the login page will activate automatically.

> If `GOOGLE_CLIENT_ID` is not set, the Google button remains visible but shows an error message when clicked — email/password auth still works.

### Run the full app

```powershell
# Terminal 1 — API server
python run_server.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)

# Then open frontend\index.html in your browser
# Enter a ticker (e.g. AAPL, MSFT, RELIANCE.NS) and click Analyse

# Tip: deep-link directly to a pre-filled ticker:
# frontend/index.html?ticker=AAPL
```

### Run tests

```powershell
pytest tests/ -v
```

### Run the Phase 1 data demo (no API key needed)

```powershell
python demo_phase1.py AAPL RELIANCE.NS
```

### Run the Phase 2 full debate demo (requires API key)

```powershell
python demo_phase2.py AAPL
```

### Run the backtest evaluation (requires API key, ~40 min for 20 tickers)

```powershell
# Quick smoke test — 2 tickers, ~3 min
python evals/backtest_lite.py --tickers AAPL TSLA --cutoff 2024-09-30

# Full 20-ticker run
python evals/backtest_lite.py
```

---

## Project structure

```
investdebate/
├── app/
│   ├── agents/
│   │   ├── researcher.py       Fetches → Evidence Pack
│   │   ├── fundamentals.py     Phase 1: price + fundamental evidence → brief
│   │   ├── news_analyst.py     Phase 1: news + filing evidence → brief
│   │   ├── sentiment.py        Phase 1: headlines → brief + data_note
│   │   ├── analyst.py          Merge node: synthesis of specialist briefs
│   │   ├── chart_reader.py     Indicators in code → LLM interprets
│   │   ├── optimist.py         Bull case + rebuttal
│   │   ├── skeptic.py          Bear case + rebuttal
│   │   └── judge.py            BUY/HOLD/AVOID + sub-scores
│   ├── graph/
│   │   ├── state.py            All Pydantic v2 models (GraphState, Evidence, …)
│   │   └── workflow.py         LangGraph graph: 13 nodes, conditional retry
│   ├── tools/
│   │   ├── market_data.py      yfinance: prices + fundamentals
│   │   ├── edgar.py            SEC EDGAR 10-K/10-Q (US only)
│   │   ├── news.py             Google News RSS + Python dedup
│   │   ├── listings.py         Reads data/listings.json and data/investors.json
│   │   ├── market.py           yfinance watchlist snapshot
│   │   └── indicators.py       Pure-Python: SMA, EMA, RSI, MACD, BB, vol, drawdown
│   ├── verify/
│   │   ├── fact_check.py       Deterministic ID + numeric checker
│   │   └── confidence.py       Heuristic 0-100 score
│   ├── llm.py                  Provider-agnostic LLM client; rate limiter + disk cache
│   ├── api.py                  FastAPI: POST /analyze, GET /stream, /market/*, /auth/*
│   ├── auth.py                 JWT creation/verification + Google ID-token validation
│   └── scheduler.py            APScheduler: Mon–Fri 16:00 IST market snapshot
├── frontend/
│   ├── index.html              SPA — landing section + auth + debate UI + ticker prefill
│   └── dashboard.html          Market overview dashboard (listings + investor holdings)
├── data/
│   ├── listings.json           IPO listings (populate manually — see below)
│   └── investors.json          Investor holdings (populate manually — see below)
├── scripts/
│   └── check_data.py           Validates listings.json and investors.json
├── tests/                      218 unit tests, all network calls mocked
│   ├── conftest.py             autouse: no_real_env, disable_llm_cache, block_network
│   ├── test_agents.py
│   ├── test_api.py
│   ├── test_auth.py
│   ├── test_backtest.py
│   ├── test_chart_reader.py
│   ├── test_edgar.py
│   ├── test_fact_check.py
│   ├── test_indicators.py
│   ├── test_llm.py
│   ├── test_market.py
│   ├── test_market_data.py
│   ├── test_news.py
│   └── test_phase1_agents.py   Phase 1: 30 tests for specialist agents
├── evals/
│   ├── backtest_lite.py        Evaluation script
│   └── results/                Generated JSON results (not committed)
├── demo_phase1.py              Data layer demo (no API key needed)
├── demo_phase2.py              Full debate demo
├── run_server.py               uvicorn entry point
├── .env.example                Secret template
├── requirements.txt
└── README.md
```

---

## Updating the data files

Both `data/listings.json` and `data/investors.json` must be filled in **manually** from publicly disclosed sources. Never invent entries.

### listings.json — IPO listings

**When to update:** after each new IPO opens or lists (weekly during active season).

**Sources:**
- NSE: <https://www.nseindia.com/market-data/all-upcoming-ipos>
- BSE: <https://www.bseindia.com/markets/PublicIssues/IPOOpenIssues_ipos.aspx>
- US: <https://stockanalysis.com/ipos/>

**Required fields per entry:**

| Field | Type | Notes |
|---|---|---|
| `name` | string | Company name |
| `exchange` | string | `"NSE"`, `"BSE"`, or `"NASDAQ"` etc. |
| `ipo_date` | string | `"YYYY-MM-DD"` or `"YYYY-MM-DD – YYYY-MM-DD"` for subscription window |
| `source_url` | string | Exact page URL where this data was sourced |
| `ticker` | string or null | Leave null if not yet listed |
| `issue_price` | number or null | Per-share price in local currency |
| `issue_size_cr` | number or null | Issue size in crore INR (India) |
| `issue_size_usd` | number or null | Issue size in USD (US) |
| `status` | string | `"upcoming"`, `"open"`, `"listed"`, or `"withdrawn"` |

Remove the `_instructions` key before running `check_data.py`.

### investors.json — Investor/fund holdings

**When to update:** quarterly, after each fund factsheet or 13-F filing is published.

**Sources:**
- Indian mutual fund factsheets: <https://www.valueresearchonline.com/funds/selector/>
- Promoter/FII holdings: <https://www.screener.in> → company page → Shareholding → Quarters
- US 13-F filings: <https://efts.sec.gov/LATEST/search-index?q=%22form+type%22%3A%2213F%22>
- WhaleWisdom: <https://whalewisdom.com/>

**Required fields per investor entry:**

| Field | Type | Notes |
|---|---|---|
| `name` | string | Investor or fund name |
| `slug` | string | URL-safe identifier, e.g. `"rakesh-jhunjhunwala-estate"` |
| `quarter` | string | e.g. `"Q3 FY2024-25 (Dec 2024)"` |
| `source_url` | string | Exact filing or factsheet URL |
| `holdings` | array | List of holding objects (see below) |

**Required fields per holding:**

| Field | Type | Notes |
|---|---|---|
| `ticker` | string | Exchange ticker |
| `company` | string | Company name |
| `pct_of_portfolio` | number | Percentage of total portfolio |
| `shares` | number or null | Share count if disclosed |
| `note` | string | Must state: `"Disclosed holding as of <quarter>. Not a current recommendation."` |

### Validating the data files

```powershell
python scripts/check_data.py
# Exits 0 if all checks pass; exits 1 with a list of errors otherwise.
```

The script checks that:
- Neither file has the `_instructions` key remaining
- Every entry has `source_url` and `ipo_date` (listings) or `quarter` (investors)
- No required field is null or empty

---

## Running the full app (Phase 4+)

```bash
# Terminal 1 — start the API server
python run_server.py
# → http://localhost:8000

# Terminal 2 — open the frontend
start frontend\index.html     # Windows
# or: open frontend/index.html  (macOS/Linux)

# Deep-link with pre-filled ticker:
# frontend/index.html?ticker=AAPL
```

The frontend connects to `http://localhost:8000`. Enter any ticker
(e.g. `AAPL`, `RELIANCE.NS`) and click **Analyse**. Results stream in
as the debate runs (30–90 s depending on the LLM).

---

## Evaluation (Backtest-lite)

### What is measured

| Metric | Description |
|---|---|
| `overall_hit_rate` | BUY/AVOID correct + all HOLDs counted as hits (conservative) |
| `directional_hit_rate` | BUY/AVOID only — HOLD excluded (harder, more meaningful) |
| `fact_check_fire_rate` | % of runs where the gate caught at least one bad citation |
| `retry_fire_rate` | % of runs where the Judge was retried |
| `mean_confidence_hits/misses` | Mean confidence score for hits vs misses |

### Honest limitations

1. **Sample size** — 20 tickers produces no statistical significance. Results are illustrative only.
2. **HOLD inflation** — `overall_hit_rate` is inflated because HOLD always counts as a hit. Use `directional_hit_rate`.
3. **LLM data leakage** — The model's training data likely includes post-cutoff information about these large companies. This is not a true out-of-sample test.
4. **Non-determinism** — Running the backtest twice gives different numbers. Results vary by LLM model chosen.
5. **Expected outcome** — Directional hit rate will likely be close to 50% (coin-flip). **This is expected and honest.** The system is a research and learning tool, not a validated trading signal.
6. **Cutoff approximation** — yfinance timezone handling means the cutoff simulation is approximate (±1 trading day).

---

## Confidence score

The confidence score (0–100) is computed by [`app/verify/confidence.py`](app/verify/confidence.py) as a weighted average:

| Component | Weight | What it measures |
|---|---|---|
| Evidence coverage | 30% | Fraction of expected data categories fetched |
| Data recency | 20% | Fraction of evidence dated within last 30 days |
| Fact-check pass rate | 25% | % of cited IDs that passed the gate (reduced by retries) |
| Argument gap | 15% | How decisively the Judge scored one side |
| Signal agreement | 10% | Fundamentals and sentiment pointing same direction |

**This is a heuristic formula, not a calibrated probability.**
A score of 72 does not mean there is a 72% chance the verdict is correct.

---

## Data limits disclaimer

The following limitations apply to data fetched by the system:

- **yfinance** — Data is sourced from Yahoo Finance and is subject to their terms of service. Fundamental data availability varies by ticker; smaller or foreign companies may have incomplete or missing fields. Price data is adjusted for splits and dividends but may lag by one trading day.
- **SEC EDGAR** — Only US-listed companies file with the SEC. Indian tickers (`*.NS`, `*.BO`) receive price, fundamentals, and news only — no filings.
- **Google News RSS** — News coverage and recency vary by ticker. The RSS feed provides headlines and links only; full article text is not fetched. Deduplication is best-effort.
- **listings.json / investors.json** — These files must be populated manually from publicly disclosed sources. The system ships with empty arrays and will not produce listings or investor data until you add real entries. See [Updating the data files](#updating-the-data-files) above.
- **LLM outputs** — Language model responses are non-deterministic. The fact-check gate mitigates hallucinations but cannot eliminate them entirely. Free-tier models produce lower-quality structured outputs and trigger more retries.
- **Rate limits** — All data sources enforce rate limits. Running many analyses in quick succession may result in temporary fetch failures, recorded in `fetch_errors`.

---

## Limitations

- **Not financial advice.** See disclaimer at top.
- Confidence score is a heuristic formula, not a calibrated probability.
- yfinance data quality varies; some fundamentals unavailable for smaller / foreign tickers.
- SEC EDGAR filings are US-only. Indian tickers get price + fundamentals + news only.
- News sourced from Google News RSS; coverage and recency vary by ticker.
- LLM outputs are non-deterministic; the fact-check gate mitigates but cannot eliminate hallucinations.
- Free-tier LLMs produce lower-quality structured outputs than paid models; more retries expected.
- Backtest directional hit rate is expected to be near chance; see evaluation section.

---

## Switching LLM providers

`app/llm.py` is provider-agnostic. Any OpenAI-compatible endpoint works. Set
these variables in `.env` (they take priority over the legacy `OPENROUTER_*`
vars):

| Variable | Purpose |
|---|---|
| `LLM_BASE_URL` | API base URL — the part before `/chat/completions` |
| `LLM_API_KEY` | API key for the chosen provider |
| `LLM_MODEL_FAST` | Model for lightweight tasks (news cleanup, dedup) |
| `LLM_MODEL_REASONING` | Model for structured-argument agents |

### OpenRouter (default)

```env
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-your-key-here
LLM_MODEL_FAST=deepseek/deepseek-chat:free
LLM_MODEL_REASONING=deepseek/deepseek-chat:free
```

Get a free key at <https://openrouter.ai> → Keys → Create key.
Browse available models at <https://openrouter.ai/models?q=free>.

### NVIDIA NIM

```env
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=nvapi-your-key-here
LLM_MODEL_FAST=nvidia/llama-3.1-nemotron-nano-8b-instruct
LLM_MODEL_REASONING=nvidia/llama-3.1-nemotron-70b-instruct
```

Get a free key at <https://build.nvidia.com> → Get API Key.
Browse available models at <https://build.nvidia.com/explore/discover>.

### Any other OpenAI-compatible proxy

Set `LLM_BASE_URL` to the root of the API (e.g. `http://localhost:11434/v1`
for Ollama) and `LLM_API_KEY` to whatever the server expects (or any
non-empty string if the server has no auth).

> **Backwards compatibility** — if you only have `OPENROUTER_API_KEY` and
> `OPENROUTER_MODEL_*` set (from before this change), those values are still
> used as fallbacks. You do not need to change your existing `.env`.

---

## Disclaimer

This software is provided for **educational purposes only**. The output is
produced by automated language models and heuristics and should **never** be
used as the sole or primary basis for any investment decision. Past analysis
does not predict future results. Always consult a qualified financial adviser
before making investment decisions.
