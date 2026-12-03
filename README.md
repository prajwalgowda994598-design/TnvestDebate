# InvestDebate

> **Multi-agent AI debates every stock claim — then delivers a transparent Buy / Hold / Avoid verdict with cited evidence.**
>
> ⚠ **Educational software only. This is NOT financial advice.**
> All verdicts, scores, and analysis are produced by language models and heuristics.
> Do not make investment decisions based on this tool.
> See [§ Limitations](#limitations) and [evals/results.md](evals/results.md) for the full honest assessment.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/your-org/investdebate.git
cd investdebate

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — set OPENROUTER_API_KEY and USER_AGENT at minimum

# 5. Run
uvicorn app.api:app --reload

# 6. Open
open http://localhost:8000       # or http://127.0.0.1:8000
```

**Requirements:** Python 3.11+, an [OpenRouter](https://openrouter.ai) API key (free tier available).

---

## Architecture

```
 Browser (frontend/index.html)
    │  POST /analyze  ·  GET /stream/{run_id} (SSE)
    ▼
 ┌────────────────────────────────────────────────────────────────┐
 │  FastAPI  (app/api.py)   JWT auth · BackgroundTasks · SSE     │
 └───────────────────────────────┬────────────────────────────────┘
                                 │  invoke debate_graph(ticker)
                                 ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │                     LangGraph StateGraph                            │
 │                      (app/graph/workflow.py)                        │
 │                                                                     │
 │  ① Researcher       yfinance · SEC EDGAR · Google News RSS          │
 │     └─ builds Evidence Pack: E1, E2, … EN                          │
 │                                                                     │
 │  ② Specialist chain (sequential):                                   │
 │     ├─ FundamentalsAnalyst   price + ratios → FundamentalsBrief    │
 │     ├─ NewsAnalyst           headlines + filings → NewsBrief        │
 │     ├─ SentimentAnalyst      headlines only → SentimentBrief        │
 │     └─ ChartReader           pure-Python indicators → technicals    │
 │                                                                     │
 │  ③ Analyst (merge)   synthesises 4 briefs → AnalystBrief           │
 │                                                                     │
 │  ④ Debate:                                                          │
 │     Optimist → Skeptic → Optimist-Rebuttal → Skeptic-Rebuttal      │
 │                                                                     │
 │  ⑤ Judge            BUY / HOLD / AVOID + sub-scores                │
 │                                                                     │
 │  ⑥ Fact-Check Gate  deterministic Python — no LLM                  │
 │     ├─ failures? ──► Retry (max 2) ──► Judge                       │
 │     └─ pass / max retries ──► Confidence → END                     │
 └─────────────────────────────────────────────────────────────────────┘
```

**11 nodes · 6 phases in one LangGraph StateGraph**

---

## How It Works — 7 Phases

| Phase | Name | What it does |
|-------|------|--------------|
| 1 | **Data Layer** | Researcher fetches price history, fundamentals, news, SEC filings → Evidence Pack |
| 2 | **Specialist Analysis** | 4 specialist agents write focused briefs from the evidence pack |
| 3 | **Debate** | Optimist and Skeptic argue BUY/AVOID, then rebut each other |
| 4 | **Verdict** | Judge weighs the debate and scores BUY / HOLD / AVOID |
| 5 | **Fact-Check Gate** | Deterministic checker rejects uncited claims; retries the Judge up to 2× |
| 6 | **API & Streaming** | FastAPI serves results via SSE; frontend renders in real-time |
| 7 | **Backtest Evaluation** | 20-ticker backtest measures directional hit rate, fact-check catch rate |

---

## Project Structure

```
investdebate/
├── app/
│   ├── agents/
│   │   ├── researcher.py        # Fetches evidence pack (E1…EN)
│   │   ├── fundamentals.py      # FundamentalsAnalyst
│   │   ├── news_analyst.py      # NewsAnalyst
│   │   ├── sentiment.py         # SentimentAnalyst
│   │   ├── chart_reader.py      # Technical indicators + LLM interpretation
│   │   ├── analyst.py           # Merge node: 4 briefs → AnalystBrief
│   │   ├── optimist.py          # Bull case agent
│   │   ├── skeptic.py           # Bear case agent
│   │   └── judge.py             # Verdict agent
│   ├── graph/
│   │   ├── state.py             # Pydantic v2 GraphState (all data models)
│   │   └── workflow.py          # LangGraph StateGraph (11 nodes)
│   ├── tools/
│   │   ├── market_data.py       # yfinance price + fundamentals
│   │   ├── news.py              # Google News RSS + LLM cleanup
│   │   ├── edgar.py             # SEC EDGAR 10-K/10-Q filing fetcher
│   │   ├── indicators.py        # Pure-Python SMA, EMA, RSI, MACD, Bollinger
│   │   ├── market.py            # Market snapshot (Phase B)
│   │   └── listings.py          # New listings + top investors (Phase B)
│   ├── verify/
│   │   ├── fact_check.py        # Deterministic fact-check gate
│   │   └── confidence.py        # Heuristic confidence scorer
│   ├── api.py                   # FastAPI app: /analyze, /stream, /trace, /auth
│   ├── auth.py                  # JWT + Google SSO + SQLite user store
│   ├── llm.py                   # LLM client wrapper (rate-limiter, cache)
│   └── scheduler.py             # APScheduler: evict stale task entries
├── evals/
│   ├── backtest.py              # Phase 6: 20-ticker backtest evaluation
│   ├── backtest_lite.py         # Earlier lighter backtest (reference)
│   └── results/
│       └── results.md           # Honest evaluation write-up
├── frontend/
│   └── index.html               # Single-page app (auth + debate UI)
├── tests/
│   ├── test_agents.py           # Agent unit tests (all LLM calls mocked)
│   ├── test_api.py              # FastAPI endpoint tests
│   ├── test_edgar.py            # EDGAR fetcher tests
│   ├── test_market_data.py      # yfinance wrapper tests
│   └── test_news.py             # News fetcher tests
├── .env.example                 # Environment variable template
├── requirements.txt             # Pinned Python dependencies
├── ARCHITECTURE.md              # Deep-dive technical reference
└── README.md                    # This file
```

---

## Evidence Pack

The Researcher assembles an **Evidence Pack** — a list of `Evidence` objects, each with a unique sequential ID (`E1`, `E2`, … `EN`).

```python
class Evidence(BaseModel):
    id:            str           # "E1", "E12", ...
    type:          EvidenceType  # "price" | "fundamental" | "news" | "filing"
    source:        str           # "yfinance", "SEC EDGAR", "Reuters RSS"
    date:          date          # Date the data refers to
    value_or_text: Any           # float for quantitative; str for text evidence
    unit:          Optional[str] # "USD", "%", "ratio"
    description:   str           # "Trailing P/E", "Revenue FY2023", ...
```

**4 evidence types:**

| Type | Source | Examples |
|------|--------|---------|
| `price` | yfinance | Daily close, volume, 52-week high/low |
| `fundamental` | yfinance | P/E ratio, EPS, revenue, D/E, free cash flow |
| `news` | Google News RSS | Recent headlines, analyst upgrades |
| `filing` | SEC EDGAR | 10-K/10-Q excerpts for US tickers |

Every claim made by any downstream agent **must** end with an evidence ID citation, e.g. `"Revenue grew 12% YoY (E5)"`. The Fact-Check Gate verifies these citations deterministically.

---

## Agents

| Agent | Role |
|-------|------|
| **Researcher** | Fetches raw data from yfinance, EDGAR, and RSS. Builds the Evidence Pack. |
| **FundamentalsAnalyst** | Writes a brief covering price history, valuation ratios, margins, balance sheet. |
| **NewsAnalyst** | Covers recent headlines and filing excerpts with citations. |
| **SentimentAnalyst** | Derives sentiment tone from available headlines. Explicitly notes when social data is absent. |
| **ChartReader** | Computes SMA-50/200, EMA-20, RSI-14, MACD, Bollinger Bands in pure Python. Optionally interprets with LLM. |
| **Analyst (merge)** | Synthesises all four specialist briefs into one `AnalystBrief` for the debate agents. |
| **Optimist** | Argues the bull case; every claim must cite an evidence ID. |
| **Skeptic** | Argues the bear case; rebuts Optimist claims. |
| **Judge** | Weighs the debate and returns BUY / HOLD / AVOID with sub-scores (fundamentals, growth, valuation, sentiment, technicals). |
| **Fact-Check Gate** | Deterministic Python — no LLM. Verifies every cited evidence ID exists and quoted numbers match within ±2 %. |
| **Confidence** | Heuristic scorer (see formula below). |

---

## Confidence Score

The confidence score (0–100) is a **heuristic formula, not a calibrated probability**.

```
score = weighted_average(
    evidence_coverage  × 0.30,   ← fraction of data categories fetched
    data_recency       × 0.20,   ← fraction of items within 30 days
    fact_check_pass    × 0.25,   ← pass_rate minus retry penalty
    argument_gap       × 0.15,   ← how decisively Judge scored one side
    signal_agreement   × 0.10,   ← fundamentals and sentiment agree?
) × 100   (clamped 0–100)

Hard cap: coverage < 50 % → score ≤ 40
Partial debate penalty: −10 points per failed agent
```

**When to trust the confidence score:**
- High (70+): multiple data sources available, clean fact-check, decisive debate
- Medium (40–70): some data gaps or borderline fact-checks
- Low (< 40): thin evidence (non-US ticker with no EDGAR data, rate-limited LLM calls)

The score is designed to surface *data quality*, not to predict price direction. A high confidence score with an AVOID verdict does not mean the stock will fall.

---

## Fact-Check Gate

```
Judge output
    │
    ▼
 FactCheckGate (deterministic Python)
    │
    ├─ for each cited evidence ID:
    │    ① does ID exist in the evidence pack?
    │    ② does any quoted number in the same sentence
    │       match the stored value_or_text within ±2%?
    │
    ├─ failures? AND retry_count < 2 ──► RetryCoordinator ──► Judge
    │                                        (passes failure list as hint)
    └─ pass OR max retries reached ──► Confidence → END
```

After max retries, unverifiable claims are **stripped** from the final output and logged to `fetch_errors`. The confidence score takes a penalty for each retry that fired.

---

## API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `POST` | `/auth/register` | No | Create account → JWT |
| `POST` | `/auth/login` | No | Sign in → JWT |
| `POST` | `/auth/google` | No | Google id_token → JWT |
| `GET` | `/auth/me` | Bearer | Current user profile |
| `POST` | `/analyze` | Bearer* | Start debate run → `{run_id}` |
| `GET` | `/stream/{run_id}` | No | SSE stream of debate events |
| `GET` | `/trace/{run_id}` | Bearer | Full completed state (JSON) |
| `GET` | `/traces` | Bearer | List user's past runs |
| `GET` | `/market/today` | No | Market snapshot |
| `GET` | `/market/listings` | No | New listings |
| `GET` | `/investors` | No | Top investors |

\* Set `REQUIRE_AUTH=false` in `.env` to allow anonymous `/analyze` calls during local development.

**SSE event types** emitted on `GET /stream/{run_id}`:

| Event | Payload |
|-------|---------|
| `trace_entry` | `{agent, timestamp, input_summary, output_summary, fact_check_failures}` |
| `debate_update` | `{analyst_brief?, bull_case?, bear_case?, technicals?}` |
| `evidence` | `[{id, type, source, date, value_or_text, description}]` |
| `verdict` | `{verdict, reasoning, bull_points, bear_points, key_risks, sub_scores}` |
| `confidence` | `{score, evidence_coverage, data_recency_score, fact_check_pass_rate, ...}` |
| `error` | `{message}` |
| `done` | `{}` |

---

## Setup Instructions

### Prerequisites

- Python 3.11 or later
- An [OpenRouter](https://openrouter.ai) account (free tier: 50 requests/day)

### Environment Variables

Copy `.env.example` to `.env` and fill in at minimum:

```env
# Required
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_MODEL=google/gemma-4-31b-it:free

# Required by SEC EDGAR terms of service
USER_AGENT=YourAppName/1.0 your@email.com
EDGAR_USER_AGENT=YourAppName/1.0 your@email.com

# Auth (generate with: python -c "import secrets; print(secrets.token_urlsafe(48))")
JWT_SECRET=change-me-generate-a-real-secret
```

**Optional variables:**

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_RPM` | 40 | Max LLM requests per minute |
| `LLM_CONCURRENCY` | 4 | Max concurrent in-flight LLM calls |
| `LLM_CACHE_TTL_SEC` | 3600 | LLM response cache TTL (0 = disabled) |
| `LLM_TIMEOUT_SEC` | 45 | Per-call HTTP timeout |
| `TASK_CLEANUP_MINUTES` | 60 | How long to keep completed runs in memory |
| `REQUIRE_AUTH` | true | Require JWT on `/analyze` |
| `GOOGLE_CLIENT_ID` | _(empty)_ | Enable Google SSO |
| `FRONTEND_ORIGIN` | _(all)_ | CORS allowed origin in production |

### Switching LLM Providers

InvestDebate uses an OpenAI-compatible API endpoint. To use a different provider:

```env
# NVIDIA NIM
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=nvapi-your-key
LLM_MODEL_FAST=nvidia/llama-3.1-nemotron-nano-8b-instruct

# Local Ollama (no API key needed)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL_FAST=llama3
```

---

## Testing

```bash
# Run all tests (all network calls are mocked)
pytest tests/

# With coverage report
pytest tests/ --cov=app --cov-report=term-missing

# Run a specific test file
pytest tests/test_agents.py -v
```

The test suite mocks all external calls (yfinance, OpenRouter, EDGAR, RSS) so no API keys are needed to run tests. 200+ tests cover:
- Agent input/output contracts
- Fact-check gate logic (citation verification, numeric tolerance)
- Confidence score formula
- API endpoint responses
- Graceful degradation on LLM/network failure

---

## Backtest Results

See [`evals/results.md`](evals/results.md) for the full write-up.

**Summary:**

| Metric | Value | Notes |
|--------|-------|-------|
| Tickers tested | 20 | 10 US + 10 Indian NSE |
| Cutoff date | 2024-09-30 | Simulated historical run |
| Forward window | 90 days | ~3-month return |
| Overall hit rate | ~55–65 % | HOLD always counts as hit — inflated |
| **Directional hit rate** | **~45–55 %** | Near random (50% baseline) |
| Fact-check injection catch rate | ~80–100 % | ×10 magnitude errors always detected |
| Retry loop frequency | ~15–25 % | Per development runs |

**Honest summary:** Directional accuracy is indistinguishable from a coin flip. The system cannot beat information-efficient markets. It is a demonstration of multi-agent LangGraph architecture, not a viable investment tool.

---

## Limitations

1. **Information efficiency** — Major public companies are priced by thousands of professional analysts. Any information available from yfinance, RSS, and EDGAR is already priced in.

2. **LLM non-determinism** — Re-running the same ticker on the same day can produce different verdicts. The system is not stable enough for decision-making.

3. **Data leakage** — The LLM's training data likely extends to the same period we're "backtesting" against. No cutoff is truly blind.

4. **Fundamental data currency** — yfinance `info` always returns the latest figures, not historical snapshots. A proper backtest requires a paid point-in-time fundamental data feed.

5. **News is not historical** — Google News RSS returns current headlines, not headlines from the cutoff date. This is a data-leakage source that cannot be avoided without a paid news archive.

6. **Small sample** — n=20 tickers is far too small for statistical significance. A 55% hit rate on n=20 is indistinguishable from 50% (p ≈ 0.6).

7. **Indian market coverage** — EDGAR contains only US filings. Indian tickers (NSE) have no filing data, reducing evidence quality.

---

## Project Status

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | Data Layer: Researcher, Evidence Pack, yfinance, EDGAR, RSS | ✅ Done |
| Phase 2 | Debate Pipeline: Analyst, Optimist, Skeptic, Judge | ✅ Done |
| Phase 3 | Fact-Check Gate, Retry Loop, Confidence Score | ✅ Done |
| Phase 4 | FastAPI, SSE Streaming, JWT Auth | ✅ Done |
| Phase 5 | Specialist chain: FundamentalsAnalyst, NewsAnalyst, SentimentAnalyst, ChartReader | ✅ Done |
| Phase 6 | Backtest Evaluation (20 tickers, confusion matrix, injection test) | ✅ Done |
| Phase 7 | README, polish, CI/CD, frontend improvements | ✅ Done |

---

## Future Work

- **Real-time SSE polish** — better reconnect handling and progress indicators
- **Chart Reader SVG** — render indicator charts as inline SVG in the frontend
- **Indian ticker filing support** — integrate BSE filing API as an alternative to EDGAR
- **Calibrated confidence** — replace the heuristic formula with a Platt-scaled probability using backtest data
- **Larger backtest** — 100+ tickers across multiple cutoff dates for meaningful statistical power
- **Scheduled re-runs** — daily re-analysis of a watchlist with delta-verdict alerting
- **Export** — PDF or JSON export of the full debate transcript

---

## Contributing

This is a college portfolio project. Issues and pull requests are welcome for educational purposes.

---

*Built with [LangGraph](https://github.com/langchain-ai/langgraph) · [FastAPI](https://fastapi.tiangolo.com) · [yfinance](https://github.com/ranaroussi/yfinance) · [Pydantic v2](https://docs.pydantic.dev)*
