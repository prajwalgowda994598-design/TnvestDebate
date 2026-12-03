/* =====================================================
   utils.js — shared helpers used by all other modules
   ===================================================== */

'use strict';

/* ── API base ─────────────────────────────────────── */
const API_BASE = location.protocol === 'file:'
    ? 'http://localhost:8000'
    : location.origin;

/* ── JWT store ───────────────────────────────────── */
const JWT_KEY  = 'id_jwt';
const NAME_KEY = 'id_name';

const getJwt   = ()      => localStorage.getItem(JWT_KEY);
const saveJwt  = (t, n)  => { localStorage.setItem(JWT_KEY, t); localStorage.setItem(NAME_KEY, n); };
const clearJwt = ()      => { localStorage.removeItem(JWT_KEY); localStorage.removeItem(NAME_KEY); };
const getName  = ()      => localStorage.getItem(NAME_KEY) || '';

/* ── DOM shorthand ───────────────────────────────── */
const $  = id  => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

/* ── HTML escape ─────────────────────────────────── */
function esc(t) {
    const d = document.createElement('div');
    d.textContent = t == null ? '' : String(t);
    return d.innerHTML;
}

/* ── Fetch wrapper ───────────────────────────────── */
async function apiPost(path, body, token) {
    const h = { 'Content-Type': 'application/json' };
    if (token) h['Authorization'] = 'Bearer ' + token;
    const r = await fetch(API_BASE + path, {
        method: 'POST', headers: h, body: JSON.stringify(body)
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    return d;
}

/* ── Evidence chip linkifier ─────────────────────── */
function linkify(raw) {
    let h = esc(raw || '');
    h = h
        .replace(/\$[\d,.]+[BMK]?/g,                  m => `<strong>${m}</strong>`)
        .replace(/₹[\d,.]+(?:\s*(?:lakh|crore|cr))?/gi, m => `<strong>${m}</strong>`)
        .replace(/\d+(?:\.\d+)?%/g,                   m => `<strong>${m}</strong>`)
        .replace(/\bE(\d+)\b/g, (_, id) =>
            `<span class="ev-chip" data-eid="${id}">[E${id}]</span>`);
    return h;
}

/* ── Evidence chip click handler ─────────────────── */
function attachChips(el) {
    el.querySelectorAll('.ev-chip').forEach(c => {
        c.addEventListener('click', () => toggleChipPopup(c, c.dataset.eid));
    });
}

function toggleChipPopup(chip, eid) {
    const key  = 'E' + eid;
    const next = chip.nextElementSibling;
    if (next && next.classList.contains('ev-chip-popup') && next.dataset.eid === eid) {
        next.remove();
        return;
    }
    // remove any other open popup in same container
    chip.closest('.transcript-content, .ac-output, .verdict-description, .tr-body')
        ?.querySelectorAll('.ev-chip-popup').forEach(p => p.remove());

    const ev = window._evById?.[key];
    const d  = document.createElement('div');
    d.className  = 'ev-chip-popup open';
    d.dataset.eid = eid;
    if (ev) {
        const v = typeof ev.value_or_text === 'string'
            ? ev.value_or_text
            : JSON.stringify(ev.value_or_text);
        d.innerHTML =
            `<strong style="color:var(--accent-cyan)">[${esc(ev.id)}]</strong> ` +
            `<span style="color:var(--text-muted)">${esc(ev.type)} · ${esc(ev.source)} · ${esc(String(ev.date))}</span><br>` +
            `<span style="color:var(--text-primary)">${esc(ev.description)}</span> — ` +
            `${esc(v)}${ev.unit ? ' ' + esc(ev.unit) : ''}`;
    } else {
        d.innerHTML = `<span style="color:var(--text-muted)">[${esc(key)}] not yet loaded</span>`;
    }
    chip.insertAdjacentElement('afterend', d);

    // highlight in evidence panel
    const evEl = document.querySelector(`.evidence-item[data-eid="${esc(key)}"]`);
    if (evEl) {
        evEl.classList.add('highlighted');
        evEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        setTimeout(() => evEl.classList.remove('highlighted'), 2500);
    }
}

/* ── Global evidence store (populated by evidence.js) */
window._evById = {};

/* ── Export globals ──────────────────────────────── */
window.API_BASE  = API_BASE;
window.getJwt    = getJwt;
window.saveJwt   = saveJwt;
window.clearJwt  = clearJwt;
window.getName   = getName;
window.$         = $;
window.$$        = $$;
window.esc       = esc;
window.apiPost   = apiPost;
window.linkify   = linkify;
window.attachChips = attachChips;
