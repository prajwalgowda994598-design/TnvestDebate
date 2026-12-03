/* =====================================================
   verdict.js — verdict card, confidence ring, agent cards
   ===================================================== */

'use strict';

/* Agent meta: icon + color */
const AGENT_META = {
    Researcher:          { color: '#34d399', icon: '🔍' },
    FundamentalsAnalyst: { color: '#60A5FA', icon: '📊' },
    NewsAnalyst:         { color: '#FBBF24', icon: '📰' },
    SentimentAnalyst:    { color: '#fb923c', icon: '🧠' },
    ChartReader:         { color: '#00D9FF', icon: '📈' },
    Analyst:             { color: '#60A5FA', icon: '🧩' },
    Optimist:            { color: '#10B981', icon: '🐂' },
    Skeptic:             { color: '#EF4444', icon: '🐻' },
    Judge:               { color: '#9D4EDD', icon: '⚖️'  },
    FactCheckGate:       { color: '#FBBF24', icon: '✔️'  },
    RetryCoordinator:    { color: '#fb923c', icon: '🔄' },
    Confidence:          { color: '#00D9FF', icon: '📉' },
};

const AGENT_ORDER = [
    'Researcher','FundamentalsAnalyst','NewsAnalyst','SentimentAnalyst',
    'ChartReader','Analyst','Optimist','Skeptic','Judge',
    'FactCheckGate','RetryCoordinator','Confidence',
];

/* ─── Render verdict card ──────────────────────────── */
function renderVerdict(v) {
    const name = (v.verdict || '').trim();
    const lc   = name.toLowerCase();

    // show dashboard
    document.getElementById('heroSection').style.display      = 'none';
    document.getElementById('dashboardSection').style.display = 'block';

    // ticker header
    const sym = document.getElementById('tickerDisplay');
    if (sym) sym.textContent = window._currentTicker || v.ticker || '';

    // verdict word
    const vt = document.getElementById('verdictText');
    if (vt) {
        vt.textContent  = name;
        vt.className    = 'verdict-text ' + lc;
    }

    // description
    const vd = document.getElementById('verdictDescription');
    if (vd) {
        vd.innerHTML = linkify(v.reasoning || '');
        attachChips(vd);
    }

    // confidence badge
    const cb = document.getElementById('confidenceBadge');
    if (cb) { cb.textContent = name; cb.className = 'confidence-badge badge-' + lc; }

    // sub-scores as pills
    const ss = v.sub_scores;
    if (ss) {
        const pills = [
            ['Fundamentals', ss.fundamentals],
            ['Growth',       ss.growth      ],
            ['Valuation',    ss.valuation   ],
            ['Sentiment',    ss.sentiment   ],
            ['Technicals',   ss.technicals  ],
        ].map(([l, val]) =>
            `<span class="ss-pill">${esc(l)}: ${val == null ? 'N/A' : Number(val).toFixed(1) + '/10'}</span>`
        ).join('');

        const container = document.getElementById('subScoresPills');
        if (container) { container.innerHTML = pills; container.style.display = 'flex'; }
    }

    // bull / bear / risks
    const bulls = Array.isArray(v.bull_points) ? v.bull_points : [];
    const bears = Array.isArray(v.bear_points) ? v.bear_points : [];
    const risks = Array.isArray(v.key_risks)   ? v.key_risks   : [];

    const debateEl = document.getElementById('debatePoints');
    if (debateEl) {
        let html = '';
        if (bulls.length || bears.length) {
            html += `<div class="debate-cols">
              <div>
                <div class="col-head bull-head">▲ Bull Case</div>
                <ul class="pts bull-pts">${bulls.map(p => `<li>${linkify(p)}</li>`).join('')}</ul>
              </div>
              <div>
                <div class="col-head bear-head">▼ Bear Case</div>
                <ul class="pts bear-pts">${bears.map(p => `<li>${linkify(p)}</li>`).join('')}</ul>
              </div>
            </div>`;
        }
        if (risks.length) {
            html += `<div class="risks-head">⚠ Key Risks</div>
                     <ul class="risks-list">${risks.map(r => `<li>${linkify(r)}</li>`).join('')}</ul>`;
        }
        debateEl.innerHTML = html;
        attachChips(debateEl);
        const ds = document.getElementById('debateSection');
        if (ds) ds.style.display = html ? 'block' : 'none';
    }
}

/* ─── Confidence ring ─────────────────────────────── */
function renderConfidence(c) {
    const score = c.score || 0;

    // ring animation (SVG circle, r=90, circumference ≈565)
    const ring = document.getElementById('confidenceRing');
    if (ring) {
        const circ   = 2 * Math.PI * 90; // ≈ 565.5
        const offset = circ - (score / 100) * circ;
        ring.style.strokeDashoffset = offset;
        ring.style.stroke = score >= 70 ? 'var(--accent-green)'
            : score >= 40 ? 'var(--accent-yellow)'
            : 'var(--accent-red)';
    }

    // number
    const pct = document.getElementById('confidencePercent');
    if (pct) {
        pct.textContent = score + '%';
        pct.style.color = score >= 70 ? 'var(--accent-green)'
            : score >= 40 ? 'var(--accent-yellow)'
            : 'var(--accent-red)';
    }

    // breakdown bars
    const rows = [
        ['fundamentalsBar',  'fundamentalsValue',  c.evidence_coverage   ],
        ['growthBar',        'growthValue',        c.data_recency_score  ],
        ['valuationBar',     'valuationValue',     c.fact_check_pass_rate],
        ['sentimentBar',     'sentimentValue',     c.argument_gap        ],
        ['technicalBar',     'technicalValue',     c.signal_agreement    ],
    ];
    rows.forEach(([barId, valId, raw]) => {
        const bar = document.getElementById(barId);
        const val = document.getElementById(valId);
        const pct = raw == null ? 0 : Math.round(raw * 100);
        if (bar) bar.style.width = pct + '%';
        if (val) val.textContent = raw == null ? 'N/A' : pct + '%';
    });

    // explanation
    const expl = document.getElementById('confidenceExplain');
    if (expl) expl.textContent = c.explanation || '';

    const sec = document.getElementById('confidenceSection');
    if (sec) sec.style.display = 'block';
}

/* ─── Agent output cards ──────────────────────────── */
function rebuildAgentCards() {
    const grid = document.getElementById('agentCardsGrid');
    if (!grid) return;
    grid.innerHTML = '';

    const toShow = [...new Set([...AGENT_ORDER, ...Object.keys(window._agentData || {})])]
        .filter(n => window._agentData?.[n]);

    if (!toShow.length) return;

    const section = document.getElementById('agentCardsSection');
    if (section) section.style.display = 'block';

    const count = document.getElementById('agentsDoneCount');
    if (count) count.textContent = toShow.length + ' done';

    toShow.forEach(name => {
        const d    = window._agentData[name];
        const meta = AGENT_META[name] || { color: '#888', icon: '🤖' };
        const hasFC = d.failures?.length > 0;

        const card = document.createElement('div');
        card.className = 'agent-card';
        card.id        = 'acard-' + name;
        card.innerHTML = `
          <div class="agent-card-head">
            <span class="ac-icon" style="color:${meta.color}">${meta.icon}</span>
            <span class="ac-name" style="color:${meta.color}">${esc(name.replace(/([A-Z])/g, ' $1').trim())}</span>
            <span class="ac-badge ${hasFC ? 'badge-fail' : 'badge-done'}">${hasFC ? 'FC Fail' : 'Done'}</span>
            <svg class="ac-chevron" viewBox="0 0 24 24" stroke-width="2.5" fill="none" stroke="currentColor"><polyline points="6 9 12 15 18 9"/></svg>
          </div>
          <div class="ac-body">
            <div class="ac-output">${linkify(d.output || d.summary || 'No output.')}</div>
            ${hasFC ? `<div class="ac-fc-fail"><strong>Fact-check failures:</strong><br>${esc(d.failures.join(' | '))}</div>` : ''}
          </div>`;
        card.querySelector('.agent-card-head').addEventListener('click', () => card.classList.toggle('open'));
        attachChips(card);
        grid.appendChild(card);
    });
}

/* ─── Partial / failed banners ───────────────────── */
function showPartialBanner(failedAgents) {
    const b = document.getElementById('partialBanner');
    if (!b) return;
    b.textContent = '⚠ Partial analysis: ' + (failedAgents || []).join(', ') + ' failed.';
    b.style.display = 'block';
}

function showFailedBanner(reasons) {
    const sec   = document.getElementById('failedSection');
    const ul    = document.getElementById('failedList');
    if (!sec || !ul) return;
    ul.innerHTML = '';

    // Detect whether this is a rate-limit partial run vs full failure
    const isRateLimit = (reasons || []).some(r =>
        r.includes('429') || r.toLowerCase().includes('rate') || r.toLowerCase().includes('quota')
    );
    const verdictEl  = document.getElementById('verdictText');
    const hasVerdict = verdictEl && verdictEl.textContent.trim() &&
                       verdictEl.textContent.trim() !== 'ANALYZING';
    const isPartial  = isRateLimit && hasVerdict;

    const title = sec.querySelector('.failed-title');
    if (title) {
        title.textContent = isPartial
            ? '⚠ Partial Analysis — Rate Limited'
            : '✗ Analysis Failed';
        title.style.color = isPartial ? 'var(--accent-yellow)' : 'var(--accent-red)';
    }
    const desc = sec.querySelector('.failed-desc');
    if (desc) {
        desc.textContent = isPartial
            ? 'The debate agents ran but the Judge was rate-limited (HTTP 429). ' +
              'A fallback HOLD is shown. Rerun when your API quota resets for a real verdict.'
            : 'All LLM calls failed — check API key in .env';
    }
    sec.style.borderColor = isPartial ? 'rgba(251,191,36,.3)' : 'rgba(239,68,68,.3)';
    sec.style.background  = isPartial ? 'rgba(251,191,36,.05)' : 'rgba(239,68,68,.08)';

    // Collapse verbose 429 JSON blobs to a single readable line
    (reasons || ['Unknown failure.']).forEach(r => {
        const li = document.createElement('li');
        li.textContent = r
            .replace(/^[A-Za-z\s]+:\s*FAILED:\s*/i, '')
            .replace(/Error code: 429.*$/s, 'HTTP 429 — provider rate-limited (free tier).');
        ul.appendChild(li);
    });
    sec.style.display = 'block';
}

function showWarnings(errs) {
    if (!errs?.length) return;
    const fundRe = /^fundamental '([^']+)' not available for (.+)$/;
    const groups = {}, other = [];
    errs.forEach(e => {
        // Collapse verbose 429 JSON to a one-liner
        const cleaned = e.replace(/Error code: 429.*$/s, 'HTTP 429 — provider rate-limited (free tier).');
        const m = cleaned.match(fundRe);
        m ? groups[m[2]] = (groups[m[2]] || 0) + 1 : other.push(cleaned);
    });
    const collapsed = [...other, ...Object.entries(groups).map(([t, n]) =>
        `${n} fundamental field${n > 1 ? 's' : ''} unavailable for ${t}`)];
    const ul = document.getElementById('warningsList');
    if (!ul) return;
    collapsed.forEach(e => { const li = document.createElement('li'); li.textContent = e; ul.appendChild(li); });
    const sec = document.getElementById('warningsSection');
    if (sec) sec.style.display = 'block';
}

/* ─── Reset everything ───────────────────────────── */
function resetDashboard() {
    window._agentData = {};
    window._evById    = {};

    // hide dashboard, show hero
    document.getElementById('heroSection').style.display      = 'flex';
    document.getElementById('dashboardSection').style.display = 'none';

    // clear all dynamic content
    ['agentCardsGrid', 'transcriptContainer', 'evidenceList', 'failedList', 'warningsList',
     'debatePoints', 'subScoresPills'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.innerHTML = '';
    });

    ['agentCardsSection','debateSection','confidenceSection','failedSection','warningsSection',
     'transcriptSection','partialBanner'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.style.display = 'none';
    });

    // reset verdict
    const vt = document.getElementById('verdictText');
    if (vt) { vt.textContent = 'ANALYZING'; vt.className = 'verdict-text'; }
    const vd = document.getElementById('verdictDescription');
    if (vd) vd.textContent = 'Processing data...';

    // reset confidence ring
    const ring = document.getElementById('confidenceRing');
    if (ring) { ring.style.strokeDashoffset = '565'; ring.style.stroke = 'rgba(16,185,129,0.2)'; }
    const pct = document.getElementById('confidencePercent');
    if (pct) { pct.textContent = '0%'; pct.style.color = ''; }

    // reset bars
    ['fundamentalsBar','growthBar','valuationBar','sentimentBar','technicalBar'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.style.width = '0%';
    });

    // reset sparkline
    const chart = document.getElementById('priceChart');
    if (chart) chart.innerHTML = '';

    resetTimeline?.();
}

window._agentData       = {};
window.renderVerdict    = renderVerdict;
window.renderConfidence = renderConfidence;
window.rebuildAgentCards = rebuildAgentCards;
window.showPartialBanner = showPartialBanner;
window.showFailedBanner  = showFailedBanner;
window.showWarnings      = showWarnings;
window.resetDashboard    = resetDashboard;
