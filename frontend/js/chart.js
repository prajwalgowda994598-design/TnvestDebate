/* chart.js: TradingView-style price chart.
   Primary engine: TradingView Lightweight Charts (window.LightweightCharts, v5 API with v4 fallback).
   Fallback engine: small built-in canvas chart, used only if the library fails to load.
   Both expose the same methods:
   setData(candles) setType('candles'|'area'|'line') setIndicator('volume'|'sma20'|'sma50', on)
   setTheme('light'|'dark') setMarkers([{time,text,color}]) resetView() onLegend(cb) destroy() */
(function (g) {
  const PAL = {
    light: { bg: '#FFFFFF', text: '#5F6F68', grid: '#EEF3F0', border: '#DDE7E3', up: '#0A9F78', down: '#E5484D', cross: '#8A98A8', sma20: '#2F6DB5', sma50: '#D9771E' },
    dark: { bg: '#121B29', text: '#9AA8B6', grid: '#1B2736', border: '#1E2A38', up: '#00B386', down: '#F0585C', cross: '#6B7C8F', sma20: '#5B9BEA', sma50: '#F5A524' }
  };
  const alpha = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
  const keyOf = t => (t && typeof t === 'object') ? t.year + '-' + String(t.month).padStart(2, '0') + '-' + String(t.day).padStart(2, '0') : t;
  function sma(c, n) { const o = []; let s = 0; for (let i = 0; i < c.length; i++) { s += c[i].close; if (i >= n) s -= c[i - n].close; if (i >= n - 1) o.push({ time: c[i].time, value: s / n }); } return o; }

  /* ---------- Engine 1: TradingView Lightweight Charts ---------- */
  class TVChart {
    constructor(el, o) {
      const LW = g.LightweightCharts; this.LW = LW; this.el = el; this.theme = o.theme || 'light'; this.type = 'candles';
      this.ind = { volume: true, sma20: false, sma50: false }; this.engine = 'TradingView Lightweight Charts';
      const p = PAL[this.theme];
      this.chart = LW.createChart(el, {
        autoSize: true,
        layout: { background: { type: LW.ColorType.Solid, color: p.bg }, textColor: p.text, fontFamily: 'Inter, Segoe UI, Arial, sans-serif', fontSize: 12 },
        grid: { vertLines: { color: p.grid }, horzLines: { color: p.grid } },
        crosshair: { mode: LW.CrosshairMode.Normal },
        rightPriceScale: { borderColor: p.border }, timeScale: { borderColor: p.border, timeVisible: true, secondsVisible: false }
      });
      this.chart.subscribeCrosshairMove(param => {
        if (!this.legendCb) return;
        const k = keyOf(param && param.time); this.legendCb(k !== undefined && param.point ? this.byTime.get(k) || null : null);
      });
      this.byTime = new Map(); this.candles = []; this.main = null; this.vol = null; this.s20 = null; this.s50 = null; this.markers = [];
    }
    add(defName, legacyName, opts) { const LW = this.LW; return this.chart.addSeries ? this.chart.addSeries(LW[defName], opts) : this.chart['add' + legacyName + 'Series'](opts); }
    build() {
      const p = PAL[this.theme], c = this.candles; if (!c.length) return;
      if (this.main) { this.chart.removeSeries(this.main); this.main = null; this.mk = null; }
      const rising = c[c.length - 1].close >= c[0].close, col = rising ? p.up : p.down;
      if (this.type === 'candles') {
        this.main = this.add('CandlestickSeries', 'Candlestick', { upColor: p.up, downColor: p.down, borderVisible: false, wickUpColor: p.up, wickDownColor: p.down });
        this.main.setData(c);
      } else if (this.type === 'area') {
        this.main = this.add('AreaSeries', 'Area', { lineColor: col, topColor: alpha(col, 0.38), bottomColor: alpha(col, 0.02), lineWidth: 2 });
        this.main.setData(c.map(x => ({ time: x.time, value: x.close })));
      } else {
        this.main = this.add('LineSeries', 'Line', { color: col, lineWidth: 2 });
        this.main.setData(c.map(x => ({ time: x.time, value: x.close })));
      }
      this.applyMarkers();
    }
    ensureOverlays() {
      const p = PAL[this.theme], c = this.candles;
      if (this.ind.volume && !this.vol) {
        this.vol = this.add('HistogramSeries', 'Histogram', { priceFormat: { type: 'volume' }, priceScaleId: '' });
        this.vol.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });
      }
      if (this.vol) { this.vol.applyOptions({ visible: this.ind.volume }); this.vol.setData(c.map(x => ({ time: x.time, value: x.volume, color: alpha(x.close >= x.open ? p.up : p.down, 0.45) }))); }
      for (const [k, n, col] of [['s20', 20, p.sma20], ['s50', 50, p.sma50]]) {
        const on = this.ind['sma' + n];
        if (on && !this[k]) this[k] = this.add('LineSeries', 'Line', { color: col, lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
        if (this[k]) { this[k].applyOptions({ visible: on, color: col }); this[k].setData(sma(c, n)); }
      }
    }
    setData(candles) {
      this.candles = candles; this.byTime = new Map(candles.map(x => [x.time, x]));
      this.build(); this.ensureOverlays(); this.chart.timeScale().fitContent();
    }
    setType(t) { this.type = t; this.build(); }
    setIndicator(name, on) { this.ind[name] = on; this.ensureOverlays(); }
    setTheme(t) {
      this.theme = t; const p = PAL[t];
      this.chart.applyOptions({ layout: { background: { type: this.LW.ColorType.Solid, color: p.bg }, textColor: p.text }, grid: { vertLines: { color: p.grid }, horzLines: { color: p.grid } }, rightPriceScale: { borderColor: p.border }, timeScale: { borderColor: p.border } });
      this.build(); this.ensureOverlays();
    }
    setMarkers(list) { this.markers = list; this.applyMarkers(); }
    applyMarkers() {
      if (!this.main) return;
      const m = this.markers.map(x => ({ time: x.time, position: 'aboveBar', color: x.color, shape: 'arrowDown', text: x.text })).sort((a, b) => (a.time > b.time ? 1 : -1));
      if (this.LW.createSeriesMarkers) { this.mk = this.LW.createSeriesMarkers(this.main, m); } else if (this.main.setMarkers) { this.main.setMarkers(m); }
    }
    resetView() { this.chart.timeScale().fitContent(); }
    onLegend(cb) { this.legendCb = cb; }
    destroy() { this.chart.remove(); }
  }

  /* ---------- Engine 2: built-in canvas fallback ---------- */
  class CanvasChart {
    constructor(el, o) {
      this.el = el; this.theme = o.theme || 'light'; this.type = 'candles'; this.ind = { volume: true, sma20: false, sma50: false };
      this.engine = 'Built-in canvas chart (TradingView library not loaded)'; this.candles = []; this.n = 90; this.off = 0; this.markers = []; this.cross = null;
      this.cv = document.createElement('canvas'); el.appendChild(this.cv); this.ctx = this.cv.getContext('2d');
      this.ro = new ResizeObserver(() => this.draw()); this.ro.observe(el);
      this.cv.addEventListener('mousemove', e => { const r = this.cv.getBoundingClientRect(); this.cross = { x: e.clientX - r.left, y: e.clientY - r.top }; this.draw(); });
      this.cv.addEventListener('mouseleave', () => { this.cross = null; this.draw(); if (this.legendCb) this.legendCb(null); });
      this.cv.addEventListener('wheel', e => { e.preventDefault(); this.n = Math.max(20, Math.min(this.candles.length, Math.round(this.n * (e.deltaY > 0 ? 1.1 : 0.9)))); this.draw(); }, { passive: false });
      let drag = null;
      this.cv.addEventListener('mousedown', e => { drag = { x: e.clientX, off: this.off }; });
      window.addEventListener('mouseup', () => { drag = null; });
      this.cv.addEventListener('mousemove', e => { if (drag) { const bw = (this.W - 64) / this.n; this.off = Math.max(0, Math.min(this.candles.length - this.n, Math.round(drag.off + (e.clientX - drag.x) / bw))); this.draw(); } });
    }
    setData(c) { this.candles = c; this.n = Math.min(c.length, 120); this.off = 0; this.draw(); }
    setType(t) { this.type = t; this.draw(); }
    setIndicator(k, on) { this.ind[k] = on; this.draw(); }
    setTheme(t) { this.theme = t; this.draw(); }
    setMarkers(m) { this.markers = m; this.draw(); }
    resetView() { this.n = Math.min(this.candles.length, 120); this.off = 0; this.draw(); }
    onLegend(cb) { this.legendCb = cb; }
    destroy() { this.ro.disconnect(); this.cv.remove(); }
    label(t) {
      if (typeof t === 'number') { const d = new Date(t * 1000); return String(d.getUTCHours()).padStart(2, '0') + ':' + String(d.getUTCMinutes()).padStart(2, '0'); }
      const d = new Date(t + 'T00:00:00Z'); return d.getUTCDate() + ' ' + d.toLocaleString('en', { month: 'short', timeZone: 'UTC' });
    }
    draw() {
      const el = this.el, dpr = window.devicePixelRatio || 1, W = el.clientWidth, H = el.clientHeight; if (!W || !H) return;
      this.W = W; this.cv.width = W * dpr; this.cv.height = H * dpr; this.cv.style.width = W + 'px'; this.cv.style.height = H + 'px';
      const x = this.ctx; x.setTransform(dpr, 0, 0, dpr, 0, 0); const p = PAL[this.theme];
      x.fillStyle = p.bg; x.fillRect(0, 0, W, H); const all = this.candles; if (!all.length) return;
      const end = all.length - this.off, start = Math.max(0, end - this.n), vis = all.slice(start, end);
      const L = 6, R = 64, T = 8, B = 24, pw = W - L - R, ph = H - T - B, volH = this.ind.volume ? ph * 0.2 : 0, priceH = ph - volH;
      let lo = Math.min(...vis.map(c => c.low)), hi = Math.max(...vis.map(c => c.high)); const padv = (hi - lo) * 0.06; lo -= padv; hi += padv;
      const Y = v => T + (hi - v) / (hi - lo) * priceH, bw = pw / vis.length, X = i => L + (i + 0.5) * bw;
      x.font = '11px Inter, Arial, sans-serif'; x.textBaseline = 'middle';
      for (let i = 0; i <= 5; i++) { const v = lo + (hi - lo) * i / 5, y = Y(v); x.strokeStyle = p.grid; x.beginPath(); x.moveTo(L, y); x.lineTo(W - R, y); x.stroke(); x.fillStyle = p.text; x.textAlign = 'left'; x.fillText(v.toFixed(2), W - R + 6, y); }
      x.textAlign = 'center'; x.textBaseline = 'top';
      for (let i = 0; i < 5; i++) { const k = Math.floor((vis.length - 1) * i / 4); x.fillStyle = p.text; x.fillText(this.label(vis[k].time), X(k), H - B + 6); }
      if (this.ind.volume) { const vm = Math.max(...vis.map(c => c.volume)); vis.forEach((c, i) => { x.fillStyle = alpha(c.close >= c.open ? p.up : p.down, 0.45); const h = c.volume / vm * volH; x.fillRect(X(i) - bw * 0.35, T + ph - h, bw * 0.7, h); }); }
      const rising = vis[vis.length - 1].close >= vis[0].close, col = rising ? p.up : p.down;
      if (this.type === 'candles') {
        vis.forEach((c, i) => { const up = c.close >= c.open, cc = up ? p.up : p.down; x.strokeStyle = cc; x.fillStyle = cc; x.beginPath(); x.moveTo(X(i), Y(c.high)); x.lineTo(X(i), Y(c.low)); x.stroke(); const t = Y(Math.max(c.open, c.close)), h = Math.max(1, Math.abs(Y(c.open) - Y(c.close))); x.fillRect(X(i) - bw * 0.35, t, bw * 0.7, h); });
      } else {
        x.beginPath(); vis.forEach((c, i) => { const y = Y(c.close); i ? x.lineTo(X(i), y) : x.moveTo(X(i), y); }); x.strokeStyle = col; x.lineWidth = 2; x.stroke(); x.lineWidth = 1;
        if (this.type === 'area') { x.lineTo(X(vis.length - 1), T + priceH); x.lineTo(X(0), T + priceH); x.closePath(); const gr = x.createLinearGradient(0, T, 0, T + priceH); gr.addColorStop(0, alpha(col, 0.38)); gr.addColorStop(1, alpha(col, 0.02)); x.fillStyle = gr; x.fill(); }
      }
      for (const [n, c2] of [[20, p.sma20], [50, p.sma50]]) if (this.ind['sma' + n]) {
        const s = sma(all, n), m = new Map(s.map(a => [a.time, a.value])); x.beginPath(); let go = false; x.strokeStyle = c2; x.lineWidth = 1.5;
        vis.forEach((c, i) => { const v = m.get(c.time); if (v === undefined) return; go ? x.lineTo(X(i), Y(v)) : x.moveTo(X(i), Y(v)); go = true; }); x.stroke(); x.lineWidth = 1;
      }
      const last = vis[vis.length - 1], ly = Y(last.close); x.setLineDash([3, 3]); x.strokeStyle = col; x.beginPath(); x.moveTo(L, ly); x.lineTo(W - R, ly); x.stroke(); x.setLineDash([]);
      x.fillStyle = col; x.fillRect(W - R, ly - 9, R, 18); x.fillStyle = '#fff'; x.textAlign = 'left'; x.textBaseline = 'middle'; x.fillText(last.close.toFixed(2), W - R + 6, ly);
      for (const m of this.markers) { const i = vis.findIndex(c => c.time === m.time); if (i < 0) continue; const yy = Y(vis[i].high) - 12; x.fillStyle = m.color; x.beginPath(); x.moveTo(X(i), yy + 8); x.lineTo(X(i) - 5, yy); x.lineTo(X(i) + 5, yy); x.closePath(); x.fill(); x.font = 'bold 11px Inter, Arial'; x.textAlign = 'center'; x.fillText(m.text, X(i), yy - 8); x.font = '11px Inter, Arial'; }
      if (this.cross && this.cross.x > L && this.cross.x < W - R && this.cross.y > T && this.cross.y < T + ph) {
        const i = Math.max(0, Math.min(vis.length - 1, Math.floor((this.cross.x - L) / bw)));
        x.setLineDash([4, 4]); x.strokeStyle = p.cross; x.beginPath(); x.moveTo(X(i), T); x.lineTo(X(i), T + ph); x.moveTo(L, this.cross.y); x.lineTo(W - R, this.cross.y); x.stroke(); x.setLineDash([]);
        const pv = hi - (this.cross.y - T) / priceH * (hi - lo); x.fillStyle = p.cross; x.fillRect(W - R, this.cross.y - 9, R, 18); x.fillStyle = '#fff'; x.textAlign = 'left'; x.fillText(pv.toFixed(2), W - R + 6, this.cross.y);
        if (this.legendCb) this.legendCb(vis[i]);
      }
    }
  }

  g.createPriceChart = (el, o) => (g.LightweightCharts && !g.__lwFailed) ? new TVChart(el, o) : new CanvasChart(el, o);
})(window);
