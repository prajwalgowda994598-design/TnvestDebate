/* =====================================================
   evidence.js — evidence viewer, tabs, search
   ===================================================== */

'use strict';

/* Current filter tab */
let _activeTab = 'all';

/* ─── Build a single evidence card ───────────────── */
function buildEvidenceCard(ev) {
    const v = typeof ev.value_or_text === 'string'
        ? ev.value_or_text
        : JSON.stringify(ev.value_or_text);

    const item = document.createElement('div');
    item.className  = 'evidence-item';
    item.dataset.eid  = ev.id || '';
    item.dataset.type = (ev.type || '').toLowerCase();
    item.dataset.desc = (ev.description || '').toLowerCase();

    item.innerHTML = `
      <div class="ev-badges">
        <span class="evidence-id">${esc(ev.id)}</span>
        <span class="evidence-type ev-type-${esc(ev.type || '')}">${esc(ev.type || '')}</span>
      </div>
      <div class="evidence-title">${esc(ev.description || '')}</div>
      <div class="evidence-value">${esc(v)}${ev.unit ? ' ' + esc(ev.unit) : ''}</div>
      <div class="evidence-date">${esc(ev.source || '')} · ${esc(String(ev.date || ''))}</div>
      <div class="ev-expanded-detail" style="display:none">
        <strong>${esc(ev.id)}</strong> · ${esc(ev.type)} · ${esc(ev.source)}<br>
        <span style="color:var(--text-primary)">${esc(ev.description)}</span><br>
        <span style="color:var(--accent-cyan);font-family:var(--font-mono)">${esc(v)}${ev.unit ? ' ' + esc(ev.unit) : ''}</span>
      </div>`;

    item.addEventListener('click', () => {
        const detail = item.querySelector('.ev-expanded-detail');
        if (detail) detail.style.display = detail.style.display === 'none' ? 'block' : 'none';
        item.classList.toggle('open');
    });
    return item;
}

/* ─── Render / update evidence list ──────────────── */
function renderEvidence(items) {
    if (!Array.isArray(items) || !items.length) return;

    items.forEach(ev => { if (ev?.id) window._evById[ev.id] = ev; });

    const all  = Object.values(window._evById);
    const list = document.getElementById('evidenceList');
    if (!list) return;

    // update count badge
    const count = document.getElementById('evidenceCount');
    if (count) count.textContent = all.length + ' items';

    // rebuild the list respecting active tab + search
    _rebuildEvidenceList();
}

function _rebuildEvidenceList() {
    const list = document.getElementById('evidenceList');
    if (!list) return;

    const query = (document.getElementById('evidenceSearch')?.value || '').toLowerCase().trim();
    const all   = Object.values(window._evById);

    const filtered = all.filter(ev => {
        const typeMatch = _activeTab === 'all' || (ev.type || '').toLowerCase() === _activeTab;
        const qMatch    = !query
            || (ev.id || '').toLowerCase().includes(query)
            || (ev.type || '').toLowerCase().includes(query)
            || (ev.description || '').toLowerCase().includes(query)
            || String(ev.value_or_text || '').toLowerCase().includes(query);
        return typeMatch && qMatch;
    });

    list.innerHTML = '';
    filtered.forEach(ev => list.appendChild(buildEvidenceCard(ev)));

    if (!filtered.length) {
        list.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:20px;font-size:13px;">No evidence items match</p>';
    }
}

/* ─── Tab switching ───────────────────────────────── */
function initEvidenceTabs() {
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            _activeTab = btn.dataset.tab || 'all';
            _rebuildEvidenceList();
        });
    });
}

/* ─── Search ──────────────────────────────────────── */
function initEvidenceSearch() {
    const input = document.getElementById('evidenceSearch');
    if (!input) return;
    input.addEventListener('input', _rebuildEvidenceList);
}

/* ─── Init ────────────────────────────────────────── */
function initEvidence() {
    initEvidenceTabs();
    initEvidenceSearch();
}

window.renderEvidence = renderEvidence;
window.initEvidence   = initEvidence;
