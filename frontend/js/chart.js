/* =====================================================
   chart.js — SVG sparkline + technical indicator bars
   No external dependencies — pure vanilla JS + SVG.
   ===================================================== */

'use strict';

/* ─── Sparkline renderer ──────────────────────────── */
function renderSparkline(prices) {
    const canvas = document.getElementById('priceChart');
    if (!canvas) return;

    if (!prices || prices.length < 2) {
        canvas.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:40px 0;font-size:13px;">No price data available</p>';
        return;
    }

    const W = canvas.clientWidth  || 350;
    const H = canvas.clientHeight || 220;
    const PAD = { top: 20, right: 16, bottom: 32, left: 48 };

    const vals   = prices.map(Number).filter(isFinite);
    const minVal = Math.min(...vals);
    const maxVal = Math.max(...vals);
    const range  = maxVal - minVal || 1;

    const xScale = i  => PAD.left + (i / (vals.length - 1)) * (W - PAD.left - PAD.right);
    const yScale = v  => PAD.top  + (1 - (v - minVal) / range) * (H - PAD.top - PAD.bottom);

    /* build path */
    const pts = vals.map((v, i) => `${xScale(i).toFixed(1)},${yScale(v).toFixed(1)}`);
    const linePath  = `M${pts.join('L')}`;

    /* gradient fill path */
    const fillPath  = `${linePath}L${xScale(vals.length - 1).toFixed(1)},${(H - PAD.bottom).toFixed(1)}L${PAD.left.toFixed(1)},${(H - PAD.bottom).toFixed(1)}Z`;

    /* direction color */
    const up     = vals[vals.length - 1] >= vals[0];
    const color  = up ? 'var(--accent-green)' : 'var(--accent-red)';
    const fillId = 'sparkGrad_' + Math.random().toString(36).slice(2, 7);

    /* Y-axis labels */
    const steps  = 4;
    const yLabels = Array.from({ length: steps + 1 }, (_, i) => {
        const v   = minVal + (range * i / steps);
        const y   = yScale(v);
        const lbl = v >= 1000 ? (v / 1000).toFixed(1) + 'k' : v.toFixed(2);
        return `<text x="${PAD.left - 6}" y="${y.toFixed(1)}" text-anchor="end" font-size="9" fill="#6B7280" dominant-baseline="middle">${lbl}</text>
                <line x1="${PAD.left}" y1="${y.toFixed(1)}" x2="${W - PAD.right}" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,0.04)" stroke-width="1"/>`;
    }).join('');

    /* X-axis labels: show first, mid, last */
    const xTicks = [0, Math.floor(vals.length / 2), vals.length - 1];
    const xLabels = xTicks.map(i => {
        const x = xScale(i);
        const y = H - PAD.bottom + 14;
        return `<text x="${x.toFixed(1)}" y="${y}" text-anchor="middle" font-size="9" fill="#6B7280">${i + 1}</text>`;
    }).join('');

    /* current price dot */
    const lastX = xScale(vals.length - 1);
    const lastY = yScale(vals[vals.length - 1]);

    /* % change label */
    const pct = ((vals[vals.length - 1] - vals[0]) / vals[0] * 100).toFixed(2);
    const pctLabel = `${up ? '▲' : '▼'} ${Math.abs(pct)}%`;

    canvas.innerHTML = `
    <svg width="100%" height="100%" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <defs>
        <linearGradient id="${fillId}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%"   stop-color="${color}" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="${color}" stop-opacity="0.02"/>
        </linearGradient>
      </defs>

      <!-- grid -->
      ${yLabels}
      ${xLabels}

      <!-- fill -->
      <path d="${fillPath}" fill="url(#${fillId})"/>

      <!-- line -->
      <path d="${linePath}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>

      <!-- current price dot -->
      <circle cx="${lastX.toFixed(1)}" cy="${lastY.toFixed(1)}" r="4" fill="${color}" stroke="var(--bg-primary)" stroke-width="2"/>
      <circle cx="${lastX.toFixed(1)}" cy="${lastY.toFixed(1)}" r="8" fill="${color}" opacity="0.15">
        <animate attributeName="r" values="4;10;4" dur="2s" repeatCount="indefinite"/>
        <animate attributeName="opacity" values="0.15;0;0.15" dur="2s" repeatCount="indefinite"/>
      </circle>

      <!-- pct change badge -->
      <rect x="${W - PAD.right - 60}" y="${PAD.top - 2}" width="58" height="16" rx="3"
            fill="${up ? 'rgba(16,185,129,0.15)' : 'rgba(239,68,68,0.15)'}"/>
      <text x="${W - PAD.right - 31}" y="${PAD.top + 8.5}" text-anchor="middle"
            font-size="9.5" font-weight="700" fill="${color}">${esc(pctLabel)}</text>
    </svg>`;
}

/* ─── Technical indicator mini-gauges ─────────────── */
function renderIndicators(snapshot) {
    const container = document.getElementById('indicatorsPanel');
    if (!container || !snapshot) return;

    const rsi    = snapshot.rsi_14;
    const signal = snapshot.signal || 'neutral';
    const sma50  = snapshot.sma_50;
    const sma200 = snapshot.sma_200;
    const price  = snapshot.last_close;

    const rsiColor = rsi == null ? 'var(--text-muted)'
        : rsi > 70 ? 'var(--accent-red)'
        : rsi < 30 ? 'var(--accent-green)'
        : 'var(--accent-yellow)';

    const rsiLabel = rsi == null ? 'N/A'
        : rsi > 70 ? 'Overbought'
        : rsi < 30 ? 'Oversold'
        : 'Neutral';

    const sigColor = signal === 'bullish' ? 'var(--accent-green)'
        : signal === 'bearish' ? 'var(--accent-red)'
        : 'var(--accent-yellow)';

    const maStatus = (price != null && sma50 != null)
        ? (price > sma50 ? '↑ Above SMA50' : '↓ Below SMA50')
        : 'N/A';

    const trendColor = (price != null && sma200 != null)
        ? (price > sma200 ? 'var(--accent-green)' : 'var(--accent-red)')
        : 'var(--text-muted)';

    container.innerHTML = `
      <div class="indicator-row">
        <div class="indicator-item">
          <span class="ind-label">RSI (14)</span>
          <span class="ind-value" style="color:${rsiColor}">${rsi != null ? rsi.toFixed(1) : 'N/A'}</span>
          <span class="ind-sub" style="color:${rsiColor}">${rsiLabel}</span>
          ${rsi != null ? `<div class="rsi-track"><div class="rsi-fill" style="width:${rsi}%;background:${rsiColor}"></div></div>` : ''}
        </div>
        <div class="indicator-item">
          <span class="ind-label">Signal</span>
          <span class="ind-value" style="color:${sigColor}">${signal.toUpperCase()}</span>
          <span class="ind-sub" style="color:${sigColor}">${signal === 'bullish' ? '▲' : signal === 'bearish' ? '▼' : '→'}</span>
        </div>
        <div class="indicator-item">
          <span class="ind-label">vs SMA50</span>
          <span class="ind-value" style="color:${trendColor}">${maStatus}</span>
          <span class="ind-sub" style="color:var(--text-muted)">${sma50 != null ? sma50.toFixed(2) : '—'}</span>
        </div>
        <div class="indicator-item">
          <span class="ind-label">SMA200</span>
          <span class="ind-value" style="color:${trendColor}">${sma200 != null ? sma200.toFixed(2) : '—'}</span>
          <span class="ind-sub" style="color:var(--text-muted)">Long trend</span>
        </div>
      </div>`;
}

window.renderSparkline   = renderSparkline;
window.renderIndicators  = renderIndicators;
