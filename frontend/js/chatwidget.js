/* Project assistant widget for index.html — talks to POST /api/chat. */
(function () {
  'use strict';

  const API = location.protocol === 'file:' ? 'http://localhost:8000' : location.origin;
  const el = id => document.getElementById(id);
  const toggle = el('cbToggle'), panel = el('cbPanel'), msgs = el('cbMsgs');
  const form = el('cbForm'), input = el('cbInput'), send = el('cbSend');
  if (!toggle || !panel) return;

  let busy = false;

  function token() {
    try { return localStorage.getItem('access_token'); } catch (e) { return null; }
  }

  function open(on) {
    panel.hidden = !on;
    toggle.hidden = on;
    toggle.setAttribute('aria-expanded', String(on));
    if (on) input.focus(); else toggle.focus();
  }

  function add(role, text, sources) {
    const div = document.createElement('div');
    div.className = 'cb-msg ' + (role === 'user' ? 'cb-user' : 'cb-bot');
    const p = document.createElement('p');
    p.textContent = text;                       // plain text, never HTML
    div.appendChild(p);
    if (sources && sources.length) {
      const box = document.createElement('div');
      box.className = 'cb-src';
      const label = document.createElement('b');
      label.textContent = 'Sources';
      box.appendChild(label);
      sources.forEach(s => {
        const c = document.createElement('code');
        c.textContent = s;
        box.appendChild(c);
      });
      div.appendChild(box);
    }
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
    return div;
  }

  function signInPrompt() {
    const div = add('bot', 'Please sign in to use the project assistant.');
    const a = document.createElement('a');
    a.href = 'login.html';
    a.textContent = 'Go to sign in';
    div.appendChild(a);
  }

  async function post(body) {
    const res = await fetch(API + '/api/chat', {
      method: 'POST',
      headers: { 'Authorization': 'Bearer ' + token(), 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (res.status === 401) { const e = new Error('auth'); e.auth = true; throw e; }
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return res.json();
  }

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const question = input.value.trim();
    if (!question || busy) return;
    add('user', question);
    input.value = '';
    if (!token()) { signInPrompt(); return; }
    busy = true; send.disabled = true; input.disabled = true;
    const pending = add('bot', 'Thinking…');
    try {
      const data = await post({ question });
      pending.remove();
      add('bot', data.answer, data.sources);
    } catch (err) {
      pending.remove();
      if (err.auth) signInPrompt(); else add('bot', 'Error: ' + err.message);
    } finally {
      busy = false; send.disabled = false; input.disabled = false; input.focus();
    }
  });

  el('cbClear').addEventListener('click', async () => {
    msgs.replaceChildren(el('cbWelcome'));
    if (!token()) return;
    try { await post({ clear_history: true }); } catch (e) { /* history clears on next sign-in anyway */ }
  });

  toggle.addEventListener('click', () => open(true));
  el('cbClose').addEventListener('click', () => open(false));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !panel.hidden) open(false); });
})();
