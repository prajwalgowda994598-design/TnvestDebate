/* =====================================================
   timeline.js — horizontal agent execution timeline
   ===================================================== */

'use strict';

const TIMELINE_AGENTS = [
    { key: 'Researcher',          icon: '🔍', label: 'Researcher',    desc: 'Evidence pack' },
    { key: 'FundamentalsAnalyst', icon: '📊', label: 'Fundamentals',  desc: 'P/E, margins' },
    { key: 'NewsAnalyst',         icon: '📰', label: 'News',          desc: 'Headlines' },
    { key: 'SentimentAnalyst',    icon: '🧠', label: 'Sentiment',     desc: 'Tone analysis' },
    { key: 'ChartReader',         icon: '📈', label: 'Chart',         desc: 'RSI, MACD' },
    { key: 'Analyst',             icon: '🧩', label: 'Analyst',       desc: 'Merge brief' },
    { key: 'Optimist',            icon: '🐂', label: 'Optimist',      desc: 'Bull case' },
    { key: 'Skeptic',             icon: '🐻', label: 'Skeptic',       desc: 'Bear case' },
    { key: 'Judge',               icon: '⚖️',  label: 'Judge',         desc: 'Verdict' },
    { key: 'FactCheckGate',       icon: '✔️',  label: 'FactCheck',     desc: '±2% gate' },
    { key: 'RetryCoordinator',    icon: '🔄', label: 'Retry',         desc: 'Max 2×' },
    { key: 'Confidence',          icon: '📉', label: 'Confidence',    desc: 'Score 0–100' },
];

/* Build the timeline DOM once */
function initTimeline() {
    const container = document.getElementById('agentTimeline');
    if (!container) return;
    container.innerHTML = '';

    TIMELINE_AGENTS.forEach((agent, idx) => {
        /* connector line */
        if (idx > 0) {
            const conn = document.createElement('div');
            conn.className  = 'timeline-connector';
            conn.id         = `conn-${agent.key}`;
            container.appendChild(conn);
        }

        /* node */
        const node = document.createElement('div');
        node.className = 'timeline-node';
        node.id        = `tnode-${agent.key}`;
        node.title     = agent.desc;
        node.innerHTML = `
          <div class="node-icon">${agent.icon}</div>
          <div class="node-name">${esc(agent.label)}</div>
          <div class="node-status" id="ns-${agent.key}">Waiting</div>
          <div class="node-time"   id="nt-${agent.key}"></div>`;
        container.appendChild(node);
    });
}

/* Update a node's visual state */
function setTimelineNode(key, state, timeLabel = '') {
    const node = document.getElementById('tnode-' + key);
    const stat = document.getElementById('ns-'    + key);
    const time = document.getElementById('nt-'    + key);
    if (!node) return;

    // remove all state classes
    node.classList.remove('active', 'completed', 'failed');

    if (state === 'running') {
        node.classList.add('active');
        if (stat) { stat.textContent = '⚡ Running'; stat.style.color = 'var(--accent-cyan)'; }
        node.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
    } else if (state === 'done') {
        node.classList.add('completed');
        if (stat) { stat.textContent = '✅ Done'; stat.style.color = 'var(--accent-green)'; }
        // fill connector before this node
        const conn = document.getElementById('conn-' + key);
        if (conn) conn.classList.add('filled');
    } else if (state === 'error') {
        node.classList.add('failed');
        if (stat) { stat.textContent = '❌ Failed'; stat.style.color = 'var(--accent-red)'; }
    } else {
        // idle / waiting
        if (stat) { stat.textContent = 'Waiting'; stat.style.color = 'var(--text-muted)'; }
    }

    if (time && timeLabel) time.textContent = timeLabel;
}

function resetTimeline() {
    TIMELINE_AGENTS.forEach(a => setTimelineNode(a.key, 'idle'));
    document.querySelectorAll('.timeline-connector').forEach(c => c.classList.remove('filled'));
}

window.TIMELINE_AGENTS   = TIMELINE_AGENTS;
window.initTimeline      = initTimeline;
window.setTimelineNode   = setTimelineNode;
window.resetTimeline     = resetTimeline;
