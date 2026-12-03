/* =====================================================
   transcript.js — live debate transcript rendering
   ===================================================== */

'use strict';

/* Agent → CSS color class mapping */
const AGENT_COLORS = {
    Researcher:          'color-researcher',
    FundamentalsAnalyst: 'color-analyst',
    NewsAnalyst:         'color-analyst',
    SentimentAnalyst:    'color-analyst',
    ChartReader:         'color-chart',
    Analyst:             'color-analyst',
    Optimist:            'color-bull',
    'Optimist-Rebuttal': 'color-bull',
    Skeptic:             'color-bear',
    'Skeptic-Rebuttal':  'color-bear',
    Judge:               'color-judge',
    FactCheckGate:       'color-fact',
    RetryCoordinator:    'color-retry',
    Confidence:          'color-conf',
};

function _clean429(text) {
    return (text || '').replace(/Error code: 429.*$/s, 'HTTP 429 — rate-limited (free tier).');
}

function appendTranscript(agentName, bodyHtml, failures = []) {
    const container = document.getElementById('transcriptContainer');
    if (!container) return;

    // Collapse verbose 429 JSON in transcript body
    const cleanBody = _clean429(bodyHtml);

    const colorClass = AGENT_COLORS[agentName] || 'color-analyst';
    const cleanFailures = failures.map(_clean429);
    const fcHtml = cleanFailures.length
        ? `<div class="transcript-failure">⚠ ${esc(cleanFailures.join(' | '))}</div>`
        : '';

    const msg = document.createElement('div');
    msg.className = 'transcript-message';
    msg.innerHTML = `
      <div class="transcript-agent ${colorClass}">
        ${esc(agentName.replace(/([A-Z])/g, ' $1').trim())}
      </div>
      <div class="transcript-content">${cleanBody}${fcHtml}</div>`;

    attachChips(msg);
    container.appendChild(msg);
    container.scrollTop = container.scrollHeight;

    // show transcript section
    const section = document.getElementById('transcriptSection');
    if (section) section.style.display = 'block';
}

function clearTranscript() {
    const c = document.getElementById('transcriptContainer');
    if (c) c.innerHTML = '';
    const s = document.getElementById('transcriptSection');
    if (s) s.style.display = 'none';
}

/* Handle debate_update SSE event */
function handleDebateUpdate(data) {
    if (data.analyst_brief) {
        const ab = data.analyst_brief;
        const parts = [
            ab.positives?.length    ? '✓ ' + ab.positives.join('\n✓ ')          : '',
            ab.risks?.length        ? '✗ ' + ab.risks.join('\n✗ ')              : '',
            ab.notable_numbers?.length ? '# ' + ab.notable_numbers.join('\n# ') : '',
        ].filter(Boolean).join('\n\n');

        window._agentData['Analyst'] = {
            summary: 'Brief ready', output: parts, failures: [], ts: ''
        };
        appendTranscript('Analyst', linkify(parts).replace(/\n/g, '<br>'));
        window.rebuildAgentCards?.();
    }

    if (data.technicals) {
        window._agentData['ChartReader'] = {
            summary: 'Indicators computed', output: data.technicals, failures: [], ts: ''
        };
        appendTranscript('ChartReader', linkify(data.technicals));
        window.rebuildAgentCards?.();
    }

    if (data.indicators_snapshot) {
        renderIndicators?.(data.indicators_snapshot);
    }

    if (data.sparkline_prices?.length) {
        renderSparkline?.(data.sparkline_prices);
    }

    if (data.bull_case?.claims) {
        const bc  = data.bull_case;
        const lbl = bc.rebuttal ? 'Optimist-Rebuttal' : 'Optimist';
        const html = bc.rebuttal
            ? `<strong>Rebuttal:</strong> ${linkify(bc.rebuttal)}`
            : bc.claims.map(c => `▲ ${linkify(c)}`).join('<br>');
        if (!window._agentData['Optimist'])
            window._agentData['Optimist'] = { summary: '', output: bc.claims.join('\n'), failures: [], ts: '' };
        else if (bc.claims)
            window._agentData['Optimist'].output = bc.claims.join('\n') + (bc.rebuttal ? '\nRebuttal: ' + bc.rebuttal : '');
        appendTranscript(lbl, html);
        window.rebuildAgentCards?.();
    }

    if (data.bear_case?.claims) {
        const sc  = data.bear_case;
        const lbl = sc.rebuttal ? 'Skeptic-Rebuttal' : 'Skeptic';
        const html = sc.rebuttal
            ? `<strong>Rebuttal:</strong> ${linkify(sc.rebuttal)}`
            : sc.claims.map(c => `▼ ${linkify(c)}`).join('<br>');
        if (!window._agentData['Skeptic'])
            window._agentData['Skeptic'] = { summary: '', output: sc.claims.join('\n'), failures: [], ts: '' };
        else if (sc.claims)
            window._agentData['Skeptic'].output = sc.claims.join('\n') + (sc.rebuttal ? '\nRebuttal: ' + sc.rebuttal : '');
        appendTranscript(lbl, html);
        window.rebuildAgentCards?.();
    }
}

window.appendTranscript  = appendTranscript;
window.clearTranscript   = clearTranscript;
window.handleDebateUpdate = handleDebateUpdate;
