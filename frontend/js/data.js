/* data.js: formatting, ticker rules, TradingView symbol mapping, chart data adapter and SAMPLE data.
   Chart data contract (backend GET /api/chart/{ticker}?range=3M&interval=1d):
   { ticker, currency:"INR", delayed:true, fetched_at, interval,
     candles:[{time, open, high, low, close, volume}] }
   time = "YYYY-MM-DD" for daily bars, UTC epoch SECONDS for intraday bars. */
(function (g) {
  const IN2 = new Intl.NumberFormat('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const IN0 = new Intl.NumberFormat('en-IN');
  const IST = 19800; // seconds. We shift intraday times so the chart axis shows IST.

  const fmt = {
    price: v => '₹' + IN2.format(v),
    num: v => IN0.format(Math.round(v)),
    volume: v => v >= 1e7 ? (v / 1e7).toFixed(2) + ' crore' : v >= 1e5 ? (v / 1e5).toFixed(2) + ' lakh' : IN0.format(Math.round(v)),
    bigInr: v => v >= 1e12 ? '₹' + (v / 1e12).toFixed(2) + ' lakh crore' : v >= 1e7 ? '₹' + IN2.format(v / 1e7) + ' crore' : '₹' + IN2.format(v),
    pct: v => (v >= 0 ? '+' : '') + v.toFixed(2) + '%'
  };

  // Accept RELIANCE, RELIANCE.NS, RELIANCE.BO. Anything else is rejected with a clear message.
  function normalizeTicker(raw) {
    const t = String(raw || '').trim().toUpperCase();
    if (!t) return { error: 'Enter an NSE/BSE ticker, for example RELIANCE or TCS.' };
    if (/^[A-Z0-9&-]{1,20}\.(NS|BO)$/.test(t)) return { ticker: t };
    if (/^[A-Z0-9&-]{1,20}$/.test(t)) return { ticker: t + '.NS' };
    return { error: 'Only Indian tickers are supported: use RELIANCE, RELIANCE.NS or RELIANCE.BO.' };
  }
  const baseSymbol = t => t.replace(/\.(NS|BO)$/, '');
  const exchange = t => t.endsWith('.BO') ? 'BSE' : 'NSE';
  // Verify each symbol in TradingView's search: some names differ (for example M&M).
  function tvSymbol(t) {
    if (t === '^NSEI') return 'NSE:NIFTY';
    if (t === '^BSESN') return 'BSE:SENSEX';
    return exchange(t) + ':' + baseSymbol(t);
  }

  // Seeded RNG so the same ticker always draws the same sample chart.
  function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function hash(str) { let h = 2166136261; for (const c of str) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; }
  const gauss = r => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r());
  const pad = n => String(n).padStart(2, '0');

  // Sample charts end near the watchlist sample prices so the demo looks consistent.
  const ANCHOR = { RELIANCE: 1284.5, TCS: 4112.2, INFY: 1892.4, HDFCBANK: 1745.1, ICICIBANK: 1310.75, SBIN: 812.3, LT: 3640, ITC: 478.65, MARUTI: 11420, SUNPHARMA: 1825.9 };
  function sampleDaily(ticker, bars) {
    const r = rng(hash(ticker)); let price = 200 + r() * 2800; const out = [];
    const d = new Date(); d.setUTCHours(0, 0, 0, 0); const days = [];
    while (days.length < bars) { if (d.getUTCDay() % 6 !== 0) days.unshift(new Date(d)); d.setUTCDate(d.getUTCDate() - 1); }
    for (const day of days) {
      const open = price * (1 + gauss(r) * 0.004), close = open * (1 + gauss(r) * 0.014 + 0.0004);
      const high = Math.max(open, close) * (1 + r() * 0.009), low = Math.min(open, close) * (1 - r() * 0.009);
      const vol = (2e5 + r() * 2e6) * (1 + Math.abs(close - open) / open * 40);
      out.push({ time: day.getUTCFullYear() + '-' + pad(day.getUTCMonth() + 1) + '-' + pad(day.getUTCDate()), open, high, low, close, volume: vol });
      price = close;
    }
    const a = ANCHOR[baseSymbol(ticker)];
    if (a) { const k = a / out[out.length - 1].close; out.forEach(c => { c.open *= k; c.high *= k; c.low *= k; c.close *= k; }); }
    return out;
  }
  function sampleIntraday(ticker, sessions, stepMin, endClose) {
    const r = rng(hash(ticker + 'i')); const per = Math.floor(375 / stepMin); const out = [];
    const d = new Date(); d.setUTCHours(0, 0, 0, 0); const days = [];
    while (days.length < sessions) { if (d.getUTCDay() % 6 !== 0) days.unshift(new Date(d)); d.setUTCDate(d.getUTCDate() - 1); }
    let price = endClose * (1 - 0.01 * sessions * 0.3);
    for (const day of days) for (let i = 0; i < per; i++) {
      const t0 = day.getTime() / 1000 + (9 * 60 + 15 + i * stepMin) * 60; // IST wall clock shown as UTC
      const open = price, close = open * (1 + gauss(r) * 0.0025);
      out.push({ time: Math.round(t0), open, high: Math.max(open, close) * (1 + r() * 0.002), low: Math.min(open, close) * (1 - r() * 0.002), close, volume: 2e4 + r() * 2e5 });
      price = close;
    }
    return out;
  }

  const RANGES = {
    '1D': { label: '1D', interval: '5m', intraday: true, sessions: 1, step: 5 },
    '1W': { label: '1W', interval: '30m', intraday: true, sessions: 5, step: 30 },
    '1M': { label: '1M', interval: '1d', bars: 22 }, '3M': { label: '3M', interval: '1d', bars: 66 },
    '6M': { label: '6M', interval: '1d', bars: 130 }, '1Y': { label: '1Y', interval: '1d', bars: 252 },
    '2Y': { label: '2Y', interval: '1d', bars: 504 }
  };

  const CONFIG = g.INVEST_CONFIG = Object.assign({
    mode: 'live', // 'live' = talk to FastAPI backend; 'demo' = simulated agents.
    api: { chart: '/api/chart/{ticker}', analyze: '/analyze', stream: '/stream/{id}', trace: '/trace/{id}' },
    token: () => { try { return localStorage.getItem('access_token'); } catch (e) { return null; } }
  }, g.INVEST_CONFIG || {});

  // Returns { candles, source:'live'|'sample', delayed, note }
  async function getChart(ticker, range) {
    const cfg = RANGES[range];
    try {
      const url = CONFIG.api.chart.replace('{ticker}', encodeURIComponent(ticker)) + '?range=' + range + '&interval=' + cfg.interval;
      const h = {}; const tk = CONFIG.token(); if (tk) h.Authorization = 'Bearer ' + tk;
      const res = await fetch(url, { headers: h });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const j = await res.json();
      const rows = j.data || j.candles; // app.api returns "data"; the old chart_api router returned "candles"
      if (!rows || !rows.length) throw new Error('empty');
      const c = rows.map(x => cfg.intraday ? Object.assign({}, x, { time: x.time + IST }) : x);
      return { candles: c, source: 'live', delayed: j.delayed !== false, note: j.delayed !== false ? 'Delayed data' : 'Live' };
    } catch (e) {
      const daily = sampleDaily(ticker, 504); const last = daily[daily.length - 1].close;
      const candles = cfg.intraday ? sampleIntraday(ticker, cfg.sessions, cfg.step, last) : daily.slice(-cfg.bars);
      return { candles, source: 'sample', delayed: true, note: 'Sample data (chart endpoint not connected)' };
    }
  }

  g.InvestData = { fmt, normalizeTicker, baseSymbol, exchange, tvSymbol, getChart, RANGES, IST };
})(window);
