/* app.js: UI wiring. Modes (set window.INVEST_CONFIG.mode before this script):
   'demo' = simulated agent run with SAMPLE text (clearly labelled in the UI).
   'live' = POST /analyze, then read the SSE stream. Edit EVENT_MAP below to match your backend event names. */
(function () {
  const D = window.InvestData, F = D.fmt, CFG = window.INVEST_CONFIG;
  const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const setAnalyzeDisabled = disabled => {
    $$('#topForm button[type="submit"], #heroForm button[type="submit"]').forEach(button => {
      button.disabled = disabled;
    });
  };

  const STEPS = ['Researcher', 'Fundamentals', 'News', 'Sentiment', 'Chart', 'Analyst', 'Optimist', 'Skeptic', 'Citation Check', 'Judge', 'FactCheck', 'Confidence'];
  // Retry is not a fixed step: it is listed (before Confidence) only if the backend actually retries.
  const visibleSteps = () => S.steps.Retry ? [...STEPS.slice(0, -1), 'Retry', 'Confidence'] : STEPS;
  const STEP_BY_AGENT = {
    Researcher: 'Researcher',
    FundamentalsAnalyst: 'Fundamentals',
    NewsAnalyst: 'News',
    SentimentAnalyst: 'Sentiment',
    ChartReader: 'Chart',
    Analyst: 'Analyst',
    Optimist: 'Optimist',
    'Optimist-Rebuttal': 'Optimist',
    Skeptic: 'Skeptic',
    'Skeptic-Rebuttal': 'Skeptic',
    CitationValidator: 'Citation Check',
    Judge: 'Judge',
    FactCheckGate: 'FactCheck',
    RetryCoordinator: 'Retry',
    Confidence: 'Confidence'
  };
  const EVENT_MAP = {
    trace_entry: d => {
      if (d && d.agent) {
        const step = STEP_BY_AGENT[d.agent];
        const failed = d.output_summary && d.output_summary.startsWith('FAILED:');
        if (step) {
          setStep(step, failed ? 'failed' : 'done', d.timestamp ? new Date(d.timestamp).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '');
        }
        switch (d.agent) {
          case 'Researcher':
            setRunning(['Fundamentals', 'News', 'Sentiment', 'Chart']);
            break;
          case 'FundamentalsAnalyst':
          case 'NewsAnalyst':
          case 'SentimentAnalyst':
          case 'ChartReader': {
            const specialists = ['Fundamentals', 'News', 'Sentiment', 'Chart'];
            if (specialists.every(name => S.steps[name] && ['done', 'failed'].includes(S.steps[name].state))) {
              setStep('Analyst', 'running');
            }
            break;
          }
          case 'Analyst':
            setStep('Optimist', 'running');
            break;
          case 'Optimist':
            setStep('Skeptic', 'running');
            break;
          case 'Skeptic':
            setStep('Optimist', 'running');
            break;
          case 'Optimist-Rebuttal':
            setStep('Skeptic', 'running');
            break;
          case 'Skeptic-Rebuttal':
            setStep('Citation Check', 'running');
            break;
          case 'CitationValidator':
            setStep('Judge', 'running');
            break;
          case 'Judge':
            setStep('FactCheck', 'running');
            break;
          case 'FactCheckGate':
            // Do not guess whether a retry follows: the backend's retry limit is
            // FACTCHECK_MAX_RETRIES (default 0), not a fixed number. Go to
            // Confidence now; a RetryCoordinator event (below) moves the run
            // back to Judge if the backend really does retry.
            setStep('Confidence', 'running');
            break;
          case 'RetryCoordinator':
            setStep('Confidence', 'waiting');
            setStep('Judge', 'running');
            break;
        }
        if (d.output_summary) addLog(d.agent, d.output_summary);
      }
    },
    evidence: d => {
      const items = Array.isArray(d) ? d : (d && Array.isArray(d.items) ? d.items : []);
      items.forEach(ev => {
        S.evidence.push([ev.id || 'E?', ev.type || 'other', ev.source || '', ev.description || '', String(ev.value_or_text ?? '')]);
      });
      if (items.length) renderTab();
    },
    debate_update: d => {
      if (!d) return;
      if (d.indicators_snapshot) S.tech = d.indicators_snapshot;
      if (Array.isArray(d.sparkline_prices) && d.sparkline_prices.length) S.spark = d.sparkline_prices;
      if (d.indicators_snapshot || d.sparkline_prices) renderSignal();
      if (d.bull_case && Array.isArray(d.bull_case.claims)) {
        S.bull = d.bull_case.claims;
      }
      if (d.bear_case && Array.isArray(d.bear_case.claims)) {
        S.bear = d.bear_case.claims;
      }
      if (S.tab === 'debate') renderTab();
    },
    verdict: d => {
      if (!d) return;
      const label = d.verdict || d.label || 'HOLD';
      const conf = (d.confidence && typeof d.confidence.score === 'number') ? d.confidence.score : (d.confidence || 0);
      setVerdict({ label, confidence: Math.round(conf), sample: false });
      renderSignal();
      renderTab();
    },
    confidence: d => {
      setStep('Confidence', 'done');
      if (d && typeof d.score === 'number' && S.verdict) {
        S.verdict.confidence = Math.round(d.score);
        renderVerdict(); renderSignal(); renderTab();
      }
    },
    done: () => {
      Object.entries(S.steps).forEach(([name, step]) => {
        if (step.state === 'running') setStep(name, 'skipped');
      });
    },
    run_failed: d => {
      const reasons = d && Array.isArray(d.reasons) ? d.reasons : [];
      const msg = reasons.length ? reasons.join('; ') : 'Analysis failed before producing a verdict.';
      $('#stepsCard').insertAdjacentHTML('beforeend', `<p class="dn small">${esc(msg)}</p>`);
    },
    error: d => {
      const msg = Array.isArray(d) ? d.join('; ') : ((d && (d.detail || d.message)) || 'Analysis error');
      $('#stepsCard').insertAdjacentHTML('beforeend', `<p class="dn small">${esc(msg)}</p>`);
    }
  };

  const S = { ticker: null, range: '3M', type: 'candles', ind: { volume: true, sma20: false, sma50: false }, chart: null, candles: [], tab: 'overview', run: null,
    steps: {}, verdict: null, evidence: [], log: [], tech: null, spark: null, risk: null, runId: null, audit: null, room: null };
  let analysisActive = false;
  const theme = () => document.documentElement.dataset.theme;
  function setRunning(names) {
    names.forEach(name => {
      if (!S.steps[name] || S.steps[name].state === 'waiting') setStep(name, 'running');
    });
  }

  /* ---------- sample content for demo mode (labelled in the UI) ---------- */
  const SAMPLE_EVIDENCE = [
    ['E1', 'price', 'yfinance', 'Last close', 'See chart'], ['E7', 'price', 'yfinance', '3M return', '+8.4%'],
    ['E12', 'fundamental', 'yfinance', 'Operating margin', '14.2%'], ['E13', 'fundamental', 'yfinance', 'Debt to equity', '0.38'],
    ['E18', 'fundamental', 'yfinance', 'P/E (TTM)', '28.4'], ['E24', 'news', 'Google News', 'Headline', 'Sample headline about quarterly results'],
    ['E31', 'fundamental', 'yfinance', 'P/E vs sector', 'Above sector median'], ['E38', 'technical', 'computed', 'RSI (14)', '58.2']
  ];
  const SAMPLE_DEBATE = {
    bull: ['Margins hold steady at 14.2% <span class="ev" data-e="E12">[E12]</span>', 'Low leverage with debt to equity of 0.38 <span class="ev" data-e="E13">[E13]</span>', 'Positive 3M trend <span class="ev" data-e="E7">[E7]</span>'],
    bear: ['Valuation looks stretched against peers <span class="ev" data-e="E31">[E31]</span>', 'P/E of 28.4 leaves little room for error <span class="ev" data-e="E18">[E18]</span>', 'Momentum is neutral, not strong <span class="ev" data-e="E38">[E38]</span>']
  };
  const SAMPLE_FACTORS = [['Fundamentals', 62], ['Growth', 55], ['Valuation', 40], ['Sentiment', 50], ['Technical', 66]];
  const WATCH = [['RELIANCE', 1284.50, 0.84], ['TCS', 4112.20, 1.15], ['INFY', 1892.40, -0.45], ['HDFCBANK', 1745.10, 0.62], ['ICICIBANK', 1310.75, 0.91], ['SBIN', 812.30, -0.28], ['LT', 3640.00, 0.54], ['ITC', 478.65, -0.19]];

  /* ---------- theme ---------- */
  function setTheme(t) {
    document.documentElement.dataset.theme = t; $('#themeBtn').textContent = t === 'dark' ? 'Light' : 'Dark';
    try { localStorage.setItem('theme', t); } catch (e) { }
    if (S.chart) S.chart.setTheme(t);
    if (S.tab === 'tv') renderTab();
  }
  $('#themeBtn').onclick = () => setTheme(theme() === 'dark' ? 'light' : 'dark');
  try { const t = localStorage.getItem('theme'); if (t) document.documentElement.dataset.theme = t; } catch (e) { }
  $('#themeBtn').textContent = theme() === 'dark' ? 'Light' : 'Dark';

  /* ---------- insight panel ---------- */
  function renderVerdict() {
    const v = S.verdict, c = v ? v.confidence : 0, R = 40, C = 2 * Math.PI * R;
    const col = !v ? 'var(--line)' : v.label === 'BUY' ? 'var(--up)' : v.label === 'AVOID' ? 'var(--down)' : 'var(--amber)';
    $('#verdictCard').innerHTML = `<h3>Verdict ${v && v.sample ? '<span class="tag sample">Sample</span>' : ''}</h3>
      <div class="verdict"><svg class="ring" viewBox="0 0 100 100" role="img" aria-label="Confidence ${c} out of 100">
        <circle cx="50" cy="50" r="${R}" fill="none" stroke="var(--chip)" stroke-width="9"/>
        <circle cx="50" cy="50" r="${R}" fill="none" stroke="${col}" stroke-width="9" stroke-linecap="round" stroke-dasharray="${C}" stroke-dashoffset="${C * (1 - c / 100)}" transform="rotate(-90 50 50)" style="transition:stroke-dashoffset .8s"/>
        <text x="50" y="55" text-anchor="middle" font-family="var(--mono)" font-size="22" font-weight="700" fill="var(--text)">${v ? c : '—'}</text></svg>
        <div><span class="badge ${v ? v.label : 'none'}">${v ? v.label : 'NO RUN'}</span>
        <div class="muted small" style="margin-top:6px">${v ? 'Heuristic confidence, not a probability.' : 'Click Analyze to run the agents.'}</div></div></div>
      ${v ? SAMPLE_FACTORS.map(([n, x]) => `<div class="factor"><span>${n}</span><div class="bar"><i style="width:${x}%"></i></div><span class="mono">${x}</span></div>`).join('') : ''}`;
  }
  /* Technical signal card. Everything shown is computed in Python (app/tools/indicators.py);
     nothing is recalculated here. No entry/target/stop prices: this app gives research, not trade advice. */
  function renderSignal() {
    const card = $('#signalCard'), t = S.tech, v = S.verdict;
    const head = '<h3>Technical signal</h3>';
    if (!t && !v) { card.innerHTML = head + '<p class="muted small">Appears after a live analysis. Demo mode has no indicator data.</p>'; return; }
    const num = (x, d = 2) => typeof x === 'number' ? x.toFixed(d) : '—';
    const sig = t && ['bullish', 'neutral', 'bearish'].includes(t.signal) ? t.signal : null;
    let spark = '';
    if (S.spark && S.spark.length > 1) {
      const p = S.spark, lo = Math.min(...p), hi = Math.max(...p), span = (hi - lo) || 1;
      const pts = p.map((y, i) => `${(i / (p.length - 1) * 200).toFixed(1)},${(44 - (y - lo) / span * 40).toFixed(1)}`).join(' ');
      const col = p[p.length - 1] >= p[0] ? 'var(--up)' : 'var(--down)';
      spark = `<svg class="spark" viewBox="0 0 200 48" preserveAspectRatio="none" role="img" aria-label="Last ${p.length} closes"><polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`;
    }
    const rows = [];
    if (t) {
      const rsi = t.rsi_14;
      rows.push(['RSI (14)', typeof rsi === 'number' ? `${num(rsi, 1)} ${rsi > 70 ? '(overbought)' : rsi < 30 ? '(oversold)' : ''}` : '—']);
      rows.push(['MACD histogram', typeof t.macd_histogram === 'number' ? `${num(t.macd_histogram, 2)} (${t.macd_histogram > 0 ? 'positive' : t.macd_histogram < 0 ? 'negative' : 'flat'})` : '—']);
      rows.push(['SMA 50 / 200', `${num(t.sma_50)} / ${num(t.sma_200)}`]);
      rows.push(['Bollinger low–high', `${num(t.bb_lower)} – ${num(t.bb_upper)}`]);
      rows.push(['Volatility (annual)', typeof t.volatility_pct === 'number' ? num(t.volatility_pct, 1) + '%' : '—']);
      rows.push(['Max drawdown (1y)', typeof t.max_drawdown_pct === 'number' ? num(t.max_drawdown_pct, 1) + '%' : '—']);
      rows.push(['Trend regime', esc(t.trend_regime || '—')]);
    }
    let agree = '';
    const want = v ? { BUY: 'bullish', HOLD: 'neutral', AVOID: 'bearish' }[v.label] : null;
    if (sig && want) {
      agree = sig === want
        ? `Judge (${esc(v.label)}) and chart signal (${sig}) agree.`
        : `Judge (${esc(v.label)}) and chart signal (${sig}) disagree. Check the Debate tab for why.`;
    }
    card.innerHTML = head +
      `<div class="sig-head"><span class="sig-pill ${sig || 'neutral'}">${sig || 'no signal'}</span>${v ? `<span class="muted small">Judge: <b>${esc(v.label)}</b> · confidence ${v.confidence}/100</span>` : ''}</div>` +
      spark +
      rows.map(([k, x]) => `<div class="sig-row"><span>${k}</span><span class="mono">${x}</span></div>`).join('') +
      (agree ? `<div class="sig-agree">${agree}</div>` : '') +
      '<p class="muted small" style="margin:8px 0 0">Educational only, not investment advice. The chart signal is a simple rule on trend, RSI and MACD, and the confidence score is a heuristic, not a probability.</p>';
  }
  function renderSteps() {
    const done = Object.values(S.steps).filter(s => s.state === 'done').length;
    $('#stepsCard').innerHTML = `<h3>Agent progress <span class="muted" style="float:right;text-transform:none;letter-spacing:0">${done} done</span></h3>
      ${CFG.mode === 'demo' && S.run ? '<div class="small muted" style="margin-bottom:6px">Demo run: simulated agents</div>' : ''}
      <ol class="steps">${visibleSteps().map(n => { const s = S.steps[n] || { state: 'waiting' }; const txt = { waiting: 'Waiting', running: 'Running', done: 'Done', failed: 'Failed', skipped: 'Skipped', ratelimited: 'Rate-limited' }[s.state];
        return `<li class="s-${s.state}"><span class="dot"></span><span>${n}</span><span class="st">${txt}${s.time ? ' · ' + s.time : ''}</span></li>`; }).join('')}</ol>`;
  }
  function renderWatch() {
    $('#watchCard').innerHTML = `<h3>Watchlist (NSE)</h3><table class="w"><tbody>${WATCH.map(([s, p, c]) =>
      `<tr data-t="${s}"><td><b>${s}</b></td><td class="r mono">${F.price(p).slice(1)}</td><td class="r mono ${c >= 0 ? 'up' : 'dn'}">${F.pct(c)}</td></tr>`).join('')}</tbody></table>`;
    $$('#watchCard tr').forEach(tr => tr.onclick = () => openStock(tr.dataset.t));
  }

  /* ---------- step and log helpers ---------- */
  const nowT = () => new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  function setStep(name, state, time) { S.steps[name] = { state, time: state === 'done' ? (time || nowT()) : '' }; renderSteps(); }
  function addLog(agent, text) { S.log.push({ agent, text }); if (S.tab === 'debate') renderTab(); }
  function setVerdict(v) { S.verdict = v; renderVerdict(); if (S.chart && S.candles.length) S.chart.setMarkers([{ time: S.candles[S.candles.length - 1].time, text: v.label, color: v.label === 'BUY' ? '#0A9F78' : v.label === 'AVOID' ? '#E5484D' : '#D9771E' }]); }

  /* ---------- tabs ---------- */
  function renderTab() {
    const b = $('#tabBody'); const t = S.tab; const demo = CFG.mode === 'demo';
    $$('#tabs button').forEach(x => x.classList.toggle('on', x.dataset.tab === t));
    const note = demo ? '<div class="notice">Sample content for the demo. Connect live mode to show real agent output.</div>' : '';
    if (t === 'overview') {
      b.innerHTML = note + `<h4>Summary</h4><p class="muted">${S.verdict ? `Judge verdict: <b>${S.verdict.label}</b> with heuristic confidence ${S.verdict.confidence}/100. Open the Debate tab for both sides and the Evidence tab for every cited number.` : 'Run an analysis to see the verdict, debate and evidence.'}</p>
        <h4>Relative performance vs Nifty 50 <span class="tag sample">Sample, in progress</span></h4>
        <div class="tablewrap"><table class="t"><thead><tr><th>Period</th><th class="r">Stock</th><th class="r">Nifty 50</th><th class="r">Alpha</th></tr></thead><tbody>
        <tr><td>1M</td><td class="r mono">+2.1%</td><td class="r mono">+1.2%</td><td class="r mono up">+0.9%</td></tr>
        <tr><td>3M</td><td class="r mono">+8.4%</td><td class="r mono">+4.6%</td><td class="r mono up">+3.8%</td></tr>
        <tr><td>1Y</td><td class="r mono">+11.0%</td><td class="r mono">+13.5%</td><td class="r mono dn">-2.5%</td></tr></tbody></table></div>
        <h4>Data gaps</h4><ul class="muted"><li>NSE/BSE corporate announcements: not available</li></ul>`;
    } else if (t === 'debate') {
      const bullList = (demo ? SAMPLE_DEBATE.bull : (S.bull || []).map(esc));
      const bearList = (demo ? SAMPLE_DEBATE.bear : (S.bear || []).map(esc));
      b.innerHTML = note + (S.run || S.verdict ? `<div class="debate"><div class="side bull"><h4>Optimist (Bull)</h4><ul>${bullList.map(x => `<li>${x}</li>`).join('') || '<li class="muted">Waiting for Optimist…</li>'}</ul></div>
        <div class="side bear"><h4>Skeptic (Bear)</h4><ul>${bearList.map(x => `<li>${x}</li>`).join('') || '<li class="muted">Waiting for Skeptic…</li>'}</ul></div></div>
        <div class="log">${S.log.map(l => `<p><b>${esc(l.agent)}</b> ${esc(l.text)}</p>`).join('')}</div>` : '<p class="muted">No debate yet. Click Analyze.</p>');
    } else if (t === 'room') {
      b.innerHTML = roomHTML();
      if (S.runId && !S.run && !S.room) loadRoom();
    } else if (t === 'evidence') {
      b.innerHTML = note + `<div class="tablewrap"><table class="t"><thead><tr><th>ID</th><th>Type</th><th>Source</th><th>Item</th><th class="r">Value</th></tr></thead><tbody>${S.evidence.map(e =>
        `<tr id="ev-${e[0]}"><td class="mono">${e[0]}</td><td>${e[1]}</td><td>${e[2]}</td><td>${e[3]}</td><td class="r mono">${esc(e[4])}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Run an analysis to collect evidence.</td></tr>'}</tbody></table></div>`;
    } else if (t === 'fundamentals') {
      b.innerHTML = note + `<div class="tablewrap"><table class="t"><tbody>${S.evidence.filter(e => e[1] === 'fundamental').map(e => `<tr><td>${e[3]}</td><td class="r mono">${esc(e[4])}</td><td class="r"><span class="ev" data-e="${e[0]}">[${e[0]}]</span></td></tr>`).join('') || '<tr><td class="muted">Fundamentals appear after the Researcher finishes.</td></tr>'}</tbody></table></div>`;
    } else if (t === 'news') {
      b.innerHTML = note + `<ul class="news muted">${S.evidence.filter(e => e[1] === 'news').map(e => `<li>${esc(e[4])} <span class="tag">${e[2]}</span></li>`).join('') || '<li>Headlines appear after the Researcher finishes.</li>'}</ul>`;
    } else if (t === 'sources') {
      b.innerHTML = sourcesHTML();
      if (S.runId && !S.run && !S.audit) loadAudit();
    } else if (t === 'risk') {
      b.innerHTML = riskHTML();
      if (!S.risk) loadRisk();
    } else if (t === 'tv') {
      b.innerHTML = `<div class="notice">TradingView's own widget and data. It cannot show this app's Evidence Pack. Data may be delayed.</div><div id="tvWidget"></div>
        <p class="small muted"><a href="https://www.tradingview.com/chart/?symbol=${encodeURIComponent(D.tvSymbol(S.ticker))}" target="_blank" rel="noopener">Open ${esc(D.tvSymbol(S.ticker))} on tradingview.com</a></p>`;
      loadTVWidget();
    }
    $('#evCount').textContent = S.evidence.length;
    $$('#tabBody .ev').forEach(x => x.onclick = () => { S.tab = 'evidence'; renderTab(); const r = document.getElementById('ev-' + x.dataset.e); if (r) { r.classList.add('hl'); r.scrollIntoView({ block: 'center' }); } });
  }
  /* Debate Room tab: GET /api/debate/{run_id} (app/debate_replay.py). A replay of the saved output of
     each agent pass, in graph order. The app stores no per-argument confidence, so no round is scored. */
  function roomHTML() {
    if (!S.runId) return '<p class="muted">Run a live analysis to replay its debate.</p>';
    if (S.run) return '<p class="muted">The replay is available when the run finishes.</p>';
    const a = S.room;
    if (!a || a.state === 'loading') return '<p class="muted">Loading debate replay…</p>';
    if (a.state === 'error') return `<p class="dn">${esc(a.msg)}</p>`;
    const d = a.data, ts = x => x ? new Date(x).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '';
    const cites = list => list.map(c => c.found
      ? `<span class="ev" data-e="${esc(c.id)}" title="${esc(c.description || '')}">[${esc(c.id)}]</span>`
      : `<span class="ev bad" title="This ID is not in the evidence pack">[${esc(c.id)}?]</span>`).join(' ');
    const item = it => `<li>${esc(it.text)} ${cites(it.citations)}</li>`;
    const side = (cls, title, s) => `<div class="side ${cls}"><h4>${title}${s && s.timestamp ? ` <span class="muted small">${ts(s.timestamp)}</span>` : ''}</h4>
      ${s ? `<ul>${s.items.map(item).join('')}</ul>` : '<p class="muted small">Not produced in this run.</p>'}</div>`;
    const rounds = d.rounds.map(r => `<h4>Round ${r.round}: ${esc(r.title)}</h4>
      <div class="debate">${side('bull', 'Optimist (Bull)', r.bull)}${side('bear', 'Skeptic (Bear)', r.bear)}</div>`).join('');
    const j = d.judge, pts = (h, l, cls) => l.length ? `<div class="side ${cls}"><h4>${h}</h4><ul>${l.map(item).join('')}</ul></div>` : '';
    const sub = j ? Object.entries(j.sub_scores).filter(([, v]) => typeof v === 'number')
      .map(([k, v]) => `<div class="factor"><span>${esc(k)}</span><div class="bar"><i style="width:${Math.max(0, Math.min(10, v)) * 10}%"></i></div><span class="mono">${v}</span></div>`).join('') : '';
    const judge = j ? `<h4>Judge ${j.timestamp ? `<span class="muted small">${ts(j.timestamp)}</span>` : ''}</h4>
      <div class="sig-head"><span class="badge ${esc(j.verdict)}">${esc(j.verdict)}</span>
        <span class="muted small">${typeof j.confidence === 'number' ? `Heuristic confidence ${j.confidence}/100` : 'Confidence not computed'}</span></div>
      <p>${esc(j.reasoning.text)} ${cites(j.reasoning.citations)}</p>
      <div class="debate">${pts('Bull points kept', j.bull_points, 'bull')}${pts('Bear points kept', j.bear_points, 'bear')}</div>
      ${j.key_risks.length ? `<h4>Key risks</h4><ul>${j.key_risks.map(item).join('')}</ul>` : ''}
      ${sub ? `<h4>Judge sub-scores (0-10)</h4>${sub}` : ''}` : '<p class="muted">The Judge produced no verdict.</p>';
    return `${d.run_failed ? `<div class="notice">Run failed: ${esc((d.run_failure_reasons || []).join('; ') || 'no reason recorded')}</div>` : ''}
      ${d.notes.length ? `<ul class="muted">${d.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>` : ''}
      ${rounds || '<p class="muted">No debate arguments were stored for this run.</p>'}${judge}
      <p class="muted small">${esc(d.limits)} Educational only, not investment advice.</p>`;
  }
  async function loadRoom() {
    const id = S.runId; S.room = { state: 'loading' };
    try {
      const h = {}; const t = CFG.token(); if (t) h.Authorization = 'Bearer ' + t;
      const r = await fetch('/api/debate/' + encodeURIComponent(id), { headers: h });
      if (r.status === 401) throw new Error('Sign in to load the debate replay.');
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || ('Replay request failed (HTTP ' + r.status + ')'));
      if (S.runId === id) S.room = { state: 'ok', data: j };
    } catch (e) { if (S.runId === id) S.room = { state: 'error', msg: e.message }; }
    if (S.runId === id && S.tab === 'room') renderTab();
  }
  /* Sources tab: GET /verification/{run_id} (app/verify/source_audit.py). Shows who supplied each
     evidence item and how old it is. It does not rate whether any article is true. */
  function sourcesHTML() {
    if (!S.runId) return '<p class="muted">Run a live analysis to audit its sources.</p>';
    if (S.run) return '<p class="muted">Source audit is available when the run finishes.</p>';
    const a = S.audit;
    if (!a || a.state === 'loading') return '<p class="muted">Loading source audit…</p>';
    if (a.state === 'error') return `<p class="dn">${esc(a.msg)}</p>`;
    const d = a.data, s = d.summary;
    const TIER = { recognised: 'Recognised outlet', unrated: 'Unrated', data_feed: 'Data feed' };
    const stat = (k, v) => `<div class="stat"><span>${k}</span><b class="mono">${v}</b></div>`;
    return `<div class="risk-grid">
        ${stat('Evidence items', d.total_items)}${stat('Recent', s.recent || 0)}${stat('Aging', s.aging || 0)}
        ${stat('Stale', s.stale || 0)}${stat('Age not checkable', s.as_of_unknown || 0)}
      </div>
      ${d.notes.length ? `<ul class="muted">${d.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>` : ''}
      <h4>By source</h4>
      <div class="tablewrap"><table class="t"><thead><tr><th>Source</th><th>Kind</th><th class="r">Items</th><th>Newest</th><th>Oldest</th></tr></thead><tbody>
        ${d.sources.map(x => `<tr><td>${esc(x.name)}</td><td>${esc(TIER[x.tier] || x.tier)} · ${x.types.map(esc).join(', ')}</td><td class="r mono">${x.items}</td><td class="mono">${esc(x.newest)}</td><td class="mono">${esc(x.oldest)}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">No evidence.</td></tr>'}
      </tbody></table></div>
      ${d.stale_items.length ? `<h4>Stale items</h4><div class="tablewrap"><table class="t"><thead><tr><th>ID</th><th>Item</th><th>Source</th><th class="r">Age (days)</th></tr></thead><tbody>
        ${d.stale_items.map(i => `<tr><td class="mono">${esc(i.id)}</td><td>${esc(i.description)}</td><td>${esc(i.source)}</td><td class="r mono">${i.age_days}</td></tr>`).join('')}</tbody></table></div>` : ''}
      <p class="muted small">${esc(d.limits)} As of ${esc(d.as_of)}. Educational only, not investment advice.</p>`;
  }
  async function loadAudit() {
    const id = S.runId; S.audit = { state: 'loading' };
    try {
      const h = {}; const t = CFG.token(); if (t) h.Authorization = 'Bearer ' + t;
      const r = await fetch('/verification/' + encodeURIComponent(id), { headers: h });
      if (r.status === 401) throw new Error('Sign in to load the source audit.');
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || ('Audit request failed (HTTP ' + r.status + ')'));
      if (S.runId === id) S.audit = { state: 'ok', data: j };
    } catch (e) { if (S.runId === id) S.audit = { state: 'error', msg: e.message }; }
    if (S.runId === id && S.tab === 'sources') renderTab();
  }
  /* Risk tab: every number comes from GET /api/risk/{ticker} (app/tools/risk_analyzer.py). */
  function riskHTML() {
    const r = S.risk;
    if (!r || r.state === 'loading') return '<p class="muted">Loading risk metrics…</p>';
    if (r.state === 'error') return `<p class="dn">${esc(r.msg)}</p>`;
    const d = r.data, n = (x, dp = 2, suf = '') => typeof x === 'number' ? x.toFixed(dp) + suf : '—';
    const level = { low: 'Low', moderate: 'Moderate', high: 'High', very_high: 'Very high' }[d.risk_level] || d.risk_level;
    const cell = (k, v, hint) => `<div class="stat"><span>${k}</span><b class="mono">${v}</b>${hint ? `<span>${hint}</span>` : ''}</div>`;
    return `<div class="sig-head"><span class="sig-pill ${esc(d.risk_level)}">${esc(level)} risk</span><span class="muted small">Score <b>${n(d.risk_score, 1)}</b>/100 · higher is riskier</span></div>
      <div class="bar"><i style="width:${Math.max(0, Math.min(100, d.risk_score || 0))}%"></i></div>
      <div class="risk-grid">
        ${cell('Annual volatility', n(d.volatility_pct, 1, '%'), 'Spread of daily moves')}
        ${cell('Max drawdown (1y)', n(d.max_drawdown_pct, 1, '%'), 'Worst peak to trough')}
        ${cell('Sharpe ratio', n(d.sharpe_ratio), `vs ${d.risk_free_rate_pct}% risk-free`)}
        ${cell('Sortino ratio', n(d.sortino_ratio), 'Penalises downside only')}
        ${cell('1-day VaR (95%)', n(d.var_95_pct, 2, '%'), 'Loss exceeded on ~1 day in 20')}
        ${cell('Financial health', typeof d.financial_health_score === 'number' ? n(d.financial_health_score, 0) + '/100' : '—', 'From leverage and liquidity')}
        ${cell('Debt / equity', n(d.debt_to_equity), '')}
        ${cell('Current ratio', n(d.current_ratio), '')}
      </div>
      ${d.missing && d.missing.length ? `<p class="muted small">Not available: ${d.missing.map(esc).join(', ')}. Missing inputs are left out of the score, not guessed.</p>` : ''}
      <p class="muted small">Based on ${d.observations} daily returns. Historical figures do not predict future losses. Debt/equity and current ratio are not meaningful for banks and NBFCs. The risk-free rate is a fixed approximation. Educational only, not investment advice.</p>`;
  }
  async function loadRisk() {
    const tk = S.ticker; S.risk = { state: 'loading' };
    try {
      const h = {}; const t = CFG.token(); if (t) h.Authorization = 'Bearer ' + t;
      const r = await fetch('/api/risk/' + encodeURIComponent(tk), { headers: h });
      if (r.status === 401) throw new Error('Sign in to load risk metrics.');
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || ('Risk request failed (HTTP ' + r.status + ')'));
      if (S.ticker === tk) S.risk = { state: 'ok', data: j };
    } catch (e) { if (S.ticker === tk) S.risk = { state: 'error', msg: e.message }; }
    if (S.ticker === tk && S.tab === 'risk') renderTab();
  }
  function loadTVWidget() {
    const host = $('#tvWidget'); if (!host) return;
    try {
      const s = document.createElement('script'); s.async = true; s.src = 'https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js';
      s.innerHTML = JSON.stringify({ autosize: true, symbol: D.tvSymbol(S.ticker), interval: 'D', timezone: 'Asia/Kolkata', theme: theme(), style: '1', locale: 'en', allow_symbol_change: true, support_host: 'https://www.tradingview.com' });
      s.onerror = () => { host.innerHTML = '<p class="muted">TradingView widget could not load (blocked or offline). Use the link below.</p>'; };
      host.appendChild(s);
    } catch (e) { host.innerHTML = '<p class="muted">TradingView widget unavailable.</p>'; }
  }
  $('#tabs').onclick = e => { const b = e.target.closest('button'); if (b) { S.tab = b.dataset.tab; renderTab(); } };

  /* ---------- chart ---------- */
  function buildRangePills() {
    $('#rangePills').innerHTML = Object.keys(D.RANGES).map(r => `<button data-r="${r}" class="${r === S.range ? 'on' : ''}">${r}</button>`).join('');
  }
  $('#rangePills').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.range = b.dataset.r; buildRangePills(); loadChart(); };
  $('#typePills').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.type = b.dataset.type; $$('#typePills button').forEach(x => x.classList.toggle('on', x === b)); S.chart.setType(S.type); };
  $('#indPills').onclick = e => { const b = e.target.closest('button'); if (!b) return; const k = b.dataset.ind; S.ind[k] = !S.ind[k]; b.classList.toggle('on', S.ind[k]); S.chart.setIndicator(k, S.ind[k]); };
  $('#resetBtn').onclick = () => S.chart && S.chart.resetView();
  $('#fsBtn').onclick = () => { const c = $('#chartCard'); document.fullscreenElement ? document.exitFullscreen() : c.requestFullscreen && c.requestFullscreen(); };

  function showLegend(bar) {
    const c = S.candles; const b = bar || c[c.length - 1]; if (!b) return;
    const up = b.close >= b.open, cl = up ? 'up' : 'dn';
    $('#legend').innerHTML = `<span><b>${esc(D.baseSymbol(S.ticker))}</b></span><span>O <b class="${cl}">${b.open.toFixed(2)}</b></span><span>H <b class="${cl}">${b.high.toFixed(2)}</b></span><span>L <b class="${cl}">${b.low.toFixed(2)}</b></span><span>C <b class="${cl}">${b.close.toFixed(2)}</b></span><span>Vol <b>${F.volume(b.volume)}</b></span>`;
  }
  async function loadChart() {
    const res = await D.getChart(S.ticker, S.range); S.candles = res.candles;
    if (!S.chart) {
      S.chart = createPriceChart($('#chartEl'), { theme: theme() }); S.chart.onLegend(showLegend);
    }
    S.chart.setType(S.type); S.chart.setData(res.candles);
    Object.keys(S.ind).forEach(k => S.chart.setIndicator(k, S.ind[k]));
    $('#chartNote').textContent = S.chart.engine.startsWith('Built-in') ? 'Fallback chart' : '';
    $('#dataBadge').textContent = res.note; showLegend(null); renderHeader(res); renderStats(res);
  }
  function renderHeader() {
    const c = S.candles, last = c[c.length - 1], prev = c.length > 1 ? c[c.length - 2] : last;
    const chg = (last.close / prev.close - 1) * 100;
    $('#symPrice').textContent = F.price(last.close);
    const el = $('#symChg'); el.textContent = `${(last.close - prev.close >= 0 ? '+' : '') + (last.close - prev.close).toFixed(2)} (${F.pct(chg)})`; el.className = 'mono ' + (chg >= 0 ? 'up' : 'dn');
  }
  function renderStats(res) {
    const c = S.candles, last = c[c.length - 1], hi = Math.max(...c.map(x => x.high)), lo = Math.min(...c.map(x => x.low));
    const avg = c.reduce((a, x) => a + x.volume, 0) / c.length, sample = res.source === 'sample';
    const cells = [['Open', F.price(last.open)], ['High', F.price(last.high)], ['Low', F.price(last.low)], ['Range (' + S.range + ')', F.price(lo) + ' – ' + F.price(hi)], ['Volume', F.volume(last.volume)], ['Avg volume', F.volume(avg)], ['P/E (TTM)', sample ? '28.4 (sample)' : '—'], ['Market cap', sample ? '₹17.6 lakh crore (sample)' : '—']];
    $('#stats').innerHTML = cells.map(([k, v]) => `<div class="stat"><span>${k}</span><b class="mono">${v}</b></div>`).join('');
  }

  /* ---------- navigation ---------- */
  function openStock(raw) {
    const n = D.normalizeTicker(raw); if (n.error) { $('#heroStatus').textContent = n.error; return false; }
    S.ticker = n.ticker; S.steps = {}; S.verdict = null; S.evidence = []; S.log = []; S.run = null; S.tech = null; S.spark = null; S.risk = null; S.runId = null; S.audit = null; S.room = null;
    $('#landing').hidden = true; $('#stock').hidden = false;
    $('#symName').textContent = D.baseSymbol(S.ticker); $('#symExch').textContent = D.exchange(S.ticker); $('#topTicker').value = S.ticker;
    S.tab = 'overview'; buildRangePills(); renderVerdict(); renderSignal(); renderSteps(); renderTab(); loadChart(); return true;
  }
  async function analyze(raw) {
    if (analysisActive) return;
    if (!openStock(raw)) return;
    analysisActive = true;
    S.run = true;
    setAnalyzeDisabled(true);
    setStep('Researcher', 'running');
    if (CFG.mode === 'live') return runLive(); else return runDemo();
  }
  async function runDemo() {
    const wait = ms => new Promise(r => setTimeout(r, ms));
    const talk = { Researcher: 'Evidence pack ready. Sample counts shown in the Evidence tab.', Fundamentals: 'Margins and leverage summarised.', News: 'Headlines scanned.', Sentiment: 'Sentiment is mixed.', Chart: 'Indicators computed in code, LLM only interprets them.', Analyst: 'Brief written with evidence IDs.', Optimist: 'Bull case drafted.', Skeptic: 'Bear case drafted.', Judge: 'Verdict reached.', FactCheck: 'All cited IDs exist and numbers match within 2%.' };
    for (const n of STEPS) {
      setStep(n, 'running'); await wait(450 + Math.random() * 450);
      if (n === 'Researcher') { S.evidence = SAMPLE_EVIDENCE; }
      setStep(n, 'done'); if (talk[n]) addLog(n, talk[n]);
      if (n === 'Researcher') renderTab();
    }
    setVerdict({ label: 'HOLD', confidence: 54, sample: true }); renderTab();
    analysisActive = false; S.run = false; setAnalyzeDisabled(false);
  }
  async function runLive() {
    // Adapter: edit paths and EVENT_MAP to match your FastAPI app. Uses fetch streaming so the Authorization header works.
    const h = { 'Content-Type': 'application/json' }; const tk = CFG.token(); if (tk) h.Authorization = 'Bearer ' + tk;
    try {
      const r = await fetch(CFG.api.analyze, { method: 'POST', headers: h, body: JSON.stringify({ ticker: S.ticker }) });
      if (r.status === 401) throw new Error('Please sign in first (or set REQUIRE_AUTH=false in .env)');
      if (!r.ok) throw new Error('analyze HTTP ' + r.status); const j = await r.json();
      const runId = j.run_id || j.id || j.trace_id; S.runId = runId; S.audit = null; S.room = null;
      const sres = await fetch(CFG.api.stream.replace('{id}', runId), { headers: h });
      const rd = sres.body.getReader(), dec = new TextDecoder(); let buf = '';
      for (;;) {
        const { value, done } = await rd.read(); if (done) break; buf += dec.decode(value, { stream: true });
        let i; while ((i = buf.indexOf('\n\n')) >= 0) {
          const blk = buf.slice(0, i); buf = buf.slice(i + 2); let ev = 'message', data = '';
          blk.split('\n').forEach(l => { if (l.startsWith('event:')) ev = l.slice(6).trim(); else if (l.startsWith('data:')) data += l.slice(5).trim(); });
          try { const fn = EVENT_MAP[ev]; if (fn && data) fn(JSON.parse(data)); } catch (e) { console.warn('bad event', ev, e); }
        }
      }
    } catch (e) { $('#stepsCard').insertAdjacentHTML('beforeend', `<p class="dn small">Live run failed: ${esc(e.message)}</p>`); }
    finally { analysisActive = false; S.run = false; setAnalyzeDisabled(false); if (S.tab === 'sources' || S.tab === 'room') renderTab(); }
  }

  /* ---------- wiring ---------- */
  $('#heroForm').onsubmit = e => { e.preventDefault(); analyze($('#heroTicker').value); };
  $('#topForm').onsubmit = e => { e.preventDefault(); analyze($('#topTicker').value); };
  $$('.chip').forEach(c => c.onclick = () => analyze(c.dataset.t));
  $$('.qa').forEach(q => q.onclick = () => { const a = q.dataset.action; if (a === 'analyze') analyze('RELIANCE'); else if (a === 'compare') { openStock('RELIANCE'); } else { analyze('RELIANCE'); S.tab = 'debate'; renderTab(); } });
  $$('.railbtn').forEach(b => b.onclick = () => { $$('.railbtn').forEach(x => x.classList.toggle('active', x === b)); if (b.dataset.go === 'home') { $('#stock').hidden = true; $('#landing').hidden = false; } });
  const accountButton = $('#signOut');
  function setAccountState(name, authenticated) {
    $('#userName').textContent = name || (authenticated ? 'Signed in' : 'Guest');
    accountButton.textContent = authenticated ? 'Sign out' : 'Sign in';
    accountButton.setAttribute('aria-label', authenticated ? 'Sign out' : 'Sign in');
  }
  accountButton.onclick = () => {
    let authenticated = false;
    try {
      authenticated = Boolean(localStorage.getItem('access_token'));
      if (authenticated) {
        localStorage.removeItem('access_token');
        localStorage.removeItem('id_name');
      }
    } catch (e) {
      console.warn('Unable to access saved sign-in state', e);
    }
    location.href = 'login.html';
  };
  setAccountState('', false);
  try {
    const token = localStorage.getItem('access_token');
    if (token) {
      setAccountState(localStorage.getItem('id_name'), true);
      fetch('/auth/me', { headers: { Authorization: 'Bearer ' + token } })
        .then(response => {
          if (!response.ok) {
            localStorage.removeItem('access_token');
            localStorage.removeItem('id_name');
            setAccountState('', false);
            return;
          }
          return response.json().then(user => {
            localStorage.setItem('id_name', user.name);
            setAccountState(user.name, true);
          });
        })
        .catch(error => console.warn('Unable to verify sign-in state', error));
    }
  } catch (e) {
    console.warn('Unable to access saved sign-in state', e);
  }
  window.addEventListener('resize', () => { if (S.chart && S.chart.draw) S.chart.draw(); });

  renderVerdict(); renderSignal(); renderSteps(); renderWatch();
  const q = new URLSearchParams(location.search).get('t'); if (q) openStock(q);
})();
