/* =====================================================
   app.js — main application orchestrator
   Auth, analysis submission, SSE event wiring, keyboard shortcuts
   ===================================================== */

'use strict';

/* ═══════════════════════════════════════════════════
   STATE
══════════════════════════════════════════════════════ */
let _sse         = null;
let _submitting  = false;
let _done        = false;
window._currentTicker = '';

/* ═══════════════════════════════════════════════════
   AUTH BOOTSTRAP
══════════════════════════════════════════════════════ */
async function bootApp() {
    const token = getJwt();
    if (!token) { showLoginOverlay(); return; }

    try {
        const r = await fetch(API_BASE + '/auth/me', {
            headers: { 'Authorization': 'Bearer ' + token }
        });
        if (!r.ok) { clearJwt(); showLoginOverlay(); return; }
        const u = await r.json();
        onLoggedIn(u.name || u.email);
    } catch (_) {
        // offline / server down — allow offline mode if name is cached
        const name = getName();
        if (name) onLoggedIn(name);
        else showLoginOverlay();
    }
}

function onLoggedIn(name) {
    const lo = document.getElementById('loginOverlay');
    if (lo) lo.style.display = 'none';

    const un = document.getElementById('userName');
    if (un) un.textContent = name;

    initTimeline?.();
    initEvidence?.();
}

function showLoginOverlay() {
    const lo = document.getElementById('loginOverlay');
    if (lo) lo.style.display = 'flex';
}

/* ── Sign in form ─────────────────────────────────── */
document.getElementById('loginForm')?.addEventListener('submit', async e => {
    e.preventDefault();
    const btn = e.target.querySelector('button[type=submit]');
    const msg = document.getElementById('loginMsg');
    if (btn) btn.disabled = true;
    if (msg) { msg.textContent = 'Signing in…'; msg.className = 'login-msg'; }

    try {
        const d = await apiPost('/auth/login', {
            email:    document.getElementById('loginEmail').value.trim().toLowerCase(),
            password: document.getElementById('loginPassword').value,
        });
        saveJwt(d.access_token, d.name || d.email);
        onLoggedIn(d.name || d.email);
    } catch (err) {
        if (msg) { msg.textContent = err.message; msg.className = 'login-msg error'; }
    } finally {
        if (btn) btn.disabled = false;
    }
});

/* ── Sign up form ─────────────────────────────────── */
document.getElementById('signupForm')?.addEventListener('submit', async e => {
    e.preventDefault();
    const btn = e.target.querySelector('button[type=submit]');
    const msg = document.getElementById('signupMsg');
    const pass = document.getElementById('signupPassword')?.value;
    const conf = document.getElementById('signupConfirm')?.value;

    if (pass !== conf) {
        if (msg) { msg.textContent = 'Passwords do not match'; msg.className = 'login-msg error'; }
        return;
    }

    if (btn) btn.disabled = true;
    if (msg) { msg.textContent = 'Creating account…'; msg.className = 'login-msg'; }

    try {
        const d = await apiPost('/auth/register', {
            email:    document.getElementById('signupEmail').value.trim().toLowerCase(),
            name:     document.getElementById('signupName').value.trim(),
            password: pass,
        });
        saveJwt(d.access_token, d.name);
        onLoggedIn(d.name);
    } catch (err) {
        if (msg) { msg.textContent = err.message; msg.className = 'login-msg error'; }
    } finally {
        if (btn) btn.disabled = false;
    }
});

/* ── Auth tab switching ───────────────────────────── */
document.getElementById('tabSignIn')?.addEventListener('click', () => {
    document.getElementById('loginForm').style.display  = 'flex';
    document.getElementById('signupForm').style.display = 'none';
    document.getElementById('tabSignIn').classList.add('active');
    document.getElementById('tabSignUp').classList.remove('active');
});
document.getElementById('tabSignUp')?.addEventListener('click', () => {
    document.getElementById('loginForm').style.display  = 'none';
    document.getElementById('signupForm').style.display = 'flex';
    document.getElementById('tabSignUp').classList.add('active');
    document.getElementById('tabSignIn').classList.remove('active');
});

/* ── Google SSO ───────────────────────────────────── */
async function initGoogle() {
    let cid = '';
    try {
        const r = await fetch(API_BASE + '/auth/config');
        if (r.ok) cid = (await r.json()).google_client_id || '';
    } catch (_) {}

    const btn = document.getElementById('googleSignInBtn');
    if (!btn) return;

    if (!cid) {
        btn.addEventListener('click', () => {
            const m = document.getElementById('loginMsg');
            if (m) { m.textContent = 'Google Sign-In not configured'; m.className = 'login-msg error'; }
        });
        return;
    }

    const s = document.createElement('script');
    s.src = 'https://accounts.google.com/gsi/client';
    s.async = true;
    s.onload = () => {
        window.google?.accounts.id.initialize({
            client_id: cid,
            callback: async resp => {
                try {
                    const d = await apiPost('/auth/google', { id_token: resp.credential });
                    saveJwt(d.access_token, d.name || d.email);
                    onLoggedIn(d.name || d.email);
                } catch (err) {
                    const m = document.getElementById('loginMsg');
                    if (m) { m.textContent = err.message; m.className = 'login-msg error'; }
                }
            }
        });
        window.google?.accounts.id.renderButton(btn, {
            type: 'standard', shape: 'pill', theme: 'outline',
            text: 'continue_with', size: 'large', width: 320,
        });
    };
    document.head.appendChild(s);
}

/* ── Sign out ─────────────────────────────────────── */
document.getElementById('signoutBtn')?.addEventListener('click', () => {
    if (_sse) { _sse.close(); _sse = null; }
    clearJwt();
    resetDashboard?.();
    showLoginOverlay();
});

/* ═══════════════════════════════════════════════════
   ANALYSIS — SUBMIT
══════════════════════════════════════════════════════ */
function setStatus(state, label) {
    const dot   = document.getElementById('statusDot');
    const badge = document.querySelector('.live-badge');
    const text  = document.getElementById('statusText');

    if (dot) dot.className = 'status-dot status-' + state;
    if (badge) {
        badge.textContent = label || state.toUpperCase();
        badge.className   = 'market-status live-badge badge-' + state;
    }
    if (text) text.textContent = label || '';
}

async function startAnalysis() {
    if (_submitting) return;

    const raw = document.getElementById('tickerInput')?.value.trim().toUpperCase();
    if (!raw) return;

    window._currentTicker = raw;
    _submitting = true;
    _done       = false;

    // UI lockout
    const btn   = document.getElementById('analyzeBtn');
    const input = document.getElementById('tickerInput');
    if (btn)   btn.disabled   = true;
    if (input) input.disabled = true;

    // reset & show dashboard
    resetDashboard?.();

    // show ticker in header
    const sym = document.getElementById('tickerDisplay');
    if (sym) sym.textContent = raw;

    // switch to dashboard immediately
    document.getElementById('heroSection').style.display      = 'none';
    document.getElementById('dashboardSection').style.display = 'block';

    setStatus('analyzing', 'Analyzing ' + raw + '…');
    setTimelineNode?.('Researcher', 'running');

    // show loading overlay
    const overlay = document.getElementById('loadingOverlay');
    const lticker = document.getElementById('loadingTicker');
    if (overlay) overlay.style.display = 'flex';
    if (lticker) lticker.textContent   = raw;

    // POST /analyze
    let runId;
    try {
        const token = getJwt();
        const h = { 'Content-Type': 'application/json' };
        if (token) h['Authorization'] = 'Bearer ' + token;

        const r = await fetch(API_BASE + '/analyze', {
            method: 'POST', headers: h,
            body: JSON.stringify({ ticker: raw }),
        });
        if (!r.ok) {
            const d = await r.json().catch(() => ({}));
            throw new Error(d.detail || r.statusText);
        }
        runId = (await r.json()).run_id;
        const la = document.getElementById('loadingAgent');
        if (la) la.textContent = 'Researcher running…';
    } catch (err) {
        _onAnalysisError(err.message);
        return;
    }

    // Open SSE stream
    _sse = new EventSource(API_BASE + '/stream/' + runId);

    _sse.addEventListener('evidence', e => {
        try { renderEvidence?.(JSON.parse(e.data)); } catch (_) {}
    });

    _sse.addEventListener('debate_update', e => {
        try { handleDebateUpdate?.(JSON.parse(e.data)); } catch (_) {}
    });

    _sse.addEventListener('trace_entry', e => {
        try {
            const d = JSON.parse(e.data);
            _handleTraceEntry(d);
        } catch (_) {}
    });

    _sse.addEventListener('verdict', e => {
        try { renderVerdict?.(JSON.parse(e.data)); } catch (_) {}
    });

    _sse.addEventListener('confidence', e => {
        try { renderConfidence?.(JSON.parse(e.data)); } catch (_) {}
    });

    _sse.addEventListener('partial_debate', e => {
        try {
            const d = JSON.parse(e.data);
            showPartialBanner?.(d.failed_agents || []);
        } catch (_) {}
    });

    _sse.addEventListener('run_failed', e => {
        try {
            const d = JSON.parse(e.data);
            showFailedBanner?.(d.reasons || []);
        } catch (_) {}
    });

    _sse.addEventListener('error', e => {
        try {
            const d = JSON.parse(e.data);
            showWarnings?.(Array.isArray(d) ? d : [String(d)]);
        } catch (_) {}
    });

    _sse.addEventListener('done', () => {
        _done = true;
        _onAnalysisDone();
    });

    _sse.onerror = () => {
        if (_done) return;
        if (_sse?.readyState === EventSource.CONNECTING) return;
        _onAnalysisDone();
        setStatus('error', 'Disconnected');
    };
}

function _handleTraceEntry(e) {
    const name     = e.agent;
    const failures = e.fact_check_failures || [];
    const ts       = new Date().toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });

    setTimelineNode?.(name, 'done', ts);

    // find next agent and set running
    const idx = TIMELINE_AGENTS?.findIndex(a => a.key === name);
    if (idx != null && idx >= 0 && idx + 1 < (TIMELINE_AGENTS?.length || 0)) {
        setTimelineNode?.(TIMELINE_AGENTS[idx + 1].key, 'running');
    }

    // update loading overlay agent text
    const la = document.getElementById('loadingAgent');
    if (la) la.textContent = name.replace(/([A-Z])/g, ' $1').trim() + ' completed';

    // store agent data
    if (!window._agentData) window._agentData = {};
    if (!window._agentData[name]) {
        window._agentData[name] = {
            summary: e.output_summary || '',
            output:  e.output || e.output_summary || '',
            failures,
            ts,
        };
    } else {
        window._agentData[name].summary  = e.output_summary || window._agentData[name].summary;
        window._agentData[name].ts       = ts;
        if (failures.length)
            window._agentData[name].failures = [...(window._agentData[name].failures || []), ...failures];
    }

    appendTranscript?.(name, esc(e.output_summary || ''), failures);
    rebuildAgentCards?.();
}

function _onAnalysisDone() {
    if (_sse) { _sse.close(); _sse = null; }
    _submitting = false;

    const btn   = document.getElementById('analyzeBtn');
    const input = document.getElementById('tickerInput');
    if (btn)   btn.disabled   = false;
    if (input) input.disabled = false;

    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.style.display = 'none';

    // mark remaining nodes as done if agentData populated
    Object.keys(window._agentData || {}).forEach(n => setTimelineNode?.(n, 'done'));
    setStatus('complete', 'Complete');
}

function _onAnalysisError(msg) {
    _submitting = false;
    _sse = null;

    const btn   = document.getElementById('analyzeBtn');
    const input = document.getElementById('tickerInput');
    if (btn)   btn.disabled   = false;
    if (input) input.disabled = false;

    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.style.display = 'none';

    // show error modal
    const em  = document.getElementById('errorModal');
    const etx = document.getElementById('errorMessage');
    if (em)  em.style.display  = 'flex';
    if (etx) etx.textContent   = msg;

    setStatus('error', 'Error');
}

/* ═══════════════════════════════════════════════════
   FORM WIRING
══════════════════════════════════════════════════════ */

/* hero + nav search */
['heroSearchForm', 'navSearchForm'].forEach(id => {
    document.getElementById(id)?.addEventListener('submit', e => {
        e.preventDefault();
        const inp = e.target.querySelector('input');
        if (inp) {
            // sync both inputs
            document.getElementById('tickerInput').value = inp.value;
            document.getElementById('navTickerInput').value = inp.value;
        }
        startAnalysis();
    });
});

/* analyze button in hero */
document.getElementById('analyzeBtn')?.addEventListener('click', () => {
    // sync hero input → nav input
    const heroVal = document.getElementById('tickerInput')?.value.trim();
    if (heroVal) {
        const nav = document.getElementById('navTickerInput');
        if (nav) nav.value = heroVal;
    }
    startAnalysis();
});

/* loading overlay dismiss */
document.getElementById('dismissLoadingBtn')?.addEventListener('click', () => {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.style.display = 'none';
});

/* error modal close */
['closeErrorBtn', 'closeErrorModalBtn'].forEach(id => {
    document.getElementById(id)?.addEventListener('click', () => {
        const em = document.getElementById('errorModal');
        if (em) em.style.display = 'none';
    });
});

document.getElementById('retryBtn')?.addEventListener('click', () => {
    const em = document.getElementById('errorModal');
    if (em) em.style.display = 'none';
    startAnalysis();
});

/* export button */
document.getElementById('exportBtn')?.addEventListener('click', () => {
    alert('Export is not yet implemented.\n\nFull debate transcript is visible in the Agent Outputs section above.');
});

/* share button */
document.getElementById('shareBtn')?.addEventListener('click', () => {
    const url = location.href + '?ticker=' + encodeURIComponent(window._currentTicker || '');
    navigator.clipboard?.writeText(url).then(() => alert('Link copied to clipboard!'))
        .catch(() => alert('Share URL: ' + url));
});

/* ═══════════════════════════════════════════════════
   KEYBOARD SHORTCUTS
══════════════════════════════════════════════════════ */
document.addEventListener('keydown', e => {
    // Cmd/Ctrl+K → focus search
    if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        const input = document.getElementById('tickerInput') || document.getElementById('navTickerInput');
        input?.focus();
        input?.select();
    }
    // Escape → close modals
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal, #loadingOverlay').forEach(m => {
            if (m.style.display !== 'none') m.style.display = 'none';
        });
    }
});

/* ═══════════════════════════════════════════════════
   BOOT
══════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
    bootApp();
    initGoogle();
});
