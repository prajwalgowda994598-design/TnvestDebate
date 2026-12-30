'use strict';

const API_BASE = location.protocol === 'file:' ? 'http://localhost:8000' : location.origin;
const messagesContainer = document.getElementById('messages-container');
const questionInput = document.getElementById('question-input');
const sendBtn = document.getElementById('send-btn');
const clearBtn = document.getElementById('clear-btn');

let isLoading = false;

function token() {
  try { return localStorage.getItem('access_token'); } catch (e) { return null; }
}

if (!token()) {
  location.href = 'login.html';
}

function setLoading(on) {
  isLoading = on;
  sendBtn.disabled = on;
  questionInput.disabled = on;
  if (!on) questionInput.focus();
}

async function postChat(body) {
  const res = await fetch(API_BASE + '/api/chat', {
    method: 'POST',
    headers: {
      'Authorization': 'Bearer ' + token(),
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  });
  if (res.status === 401) {
    location.href = 'login.html';
    throw new Error('Session expired');
  }
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return res.json();
}

function addMessage(role, content, sources, confidence) {
  const div = document.createElement('div');
  div.className = 'message ' + role + '-message';

  const body = document.createElement('div');
  body.className = 'message-content';
  body.textContent = content;          // plain text — never inject model output as HTML
  div.appendChild(body);

  if (role === 'assistant' && sources && sources.length) {
    const box = document.createElement('div');
    box.className = 'message-sources';
    const title = document.createElement('strong');
    title.textContent = 'Sources:';
    const list = document.createElement('ul');
    sources.forEach((src) => {
      const li = document.createElement('li');
      const code = document.createElement('code');
      code.textContent = src;
      li.appendChild(code);
      list.appendChild(li);
    });
    box.append(title, list);
    div.appendChild(box);
  }

  if (role === 'assistant' && confidence > 0) {
    const conf = document.createElement('div');
    conf.className = 'message-confidence';
    conf.textContent = 'Retrieval confidence: ' + Math.round(confidence * 100) + '%';
    div.appendChild(conf);
  }

  messagesContainer.appendChild(div);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
  return div;
}

async function sendMessage() {
  const question = questionInput.value.trim();
  if (!question || isLoading) return;

  setLoading(true);
  addMessage('user', question);
  questionInput.value = '';
  const pending = addMessage('assistant', 'Thinking…');

  try {
    const data = await postChat({ question });
    pending.remove();
    addMessage('assistant', data.answer, data.sources, data.confidence);
  } catch (err) {
    pending.remove();
    addMessage('assistant', 'Error: ' + err.message);
  } finally {
    setLoading(false);
  }
}

async function clearHistory() {
  if (!confirm('Clear conversation history?')) return;
  try {
    await postChat({ clear_history: true });
    const welcome = document.getElementById('welcome');
    messagesContainer.replaceChildren(welcome);
  } catch (err) {
    alert('Error: ' + err.message);
  }
}

sendBtn.addEventListener('click', sendMessage);
questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !isLoading) sendMessage();
});
clearBtn.addEventListener('click', clearHistory);
