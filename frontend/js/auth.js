'use strict';

(() => {
  const form = document.getElementById('authForm');
  const nameField = document.getElementById('nameField');
  const nameInput = document.getElementById('authName');
  const emailInput = document.getElementById('authEmail');
  const passwordInput = document.getElementById('authPassword');
  const message = document.getElementById('authMessage');
  const submitButton = document.getElementById('submitButton');
  const submitCopy = submitButton.querySelector('.kx-button-copy span');
  const loginMode = document.getElementById('loginMode');
  const registerMode = document.getElementById('registerMode');
  const passwordToggle = document.getElementById('passwordToggle');
  let mode = 'login';

  function showMessage(text, isError) {
    message.textContent = text;
    message.classList.toggle('error', isError);
  }

  function setMode(nextMode) {
    mode = nextMode;
    const registering = mode === 'register';
    nameField.hidden = !registering;
    nameInput.required = registering;
    passwordInput.autocomplete = registering ? 'new-password' : 'current-password';
    document.getElementById('authTitle').textContent = registering ? 'Create your account' : 'Welcome back';
    document.getElementById('authSubtitle').textContent = registering
      ? 'Join InvestDebate to save your research'
      : 'Sign in to continue to InvestDebate';
    submitCopy.textContent = registering ? 'Create account' : 'Sign in';
    loginMode.classList.toggle('active', !registering);
    registerMode.classList.toggle('active', registering);
    loginMode.setAttribute('aria-pressed', String(!registering));
    registerMode.setAttribute('aria-pressed', String(registering));
    showMessage('', false);
  }

  loginMode.addEventListener('click', () => setMode('login'));
  registerMode.addEventListener('click', () => setMode('register'));

  passwordToggle.addEventListener('click', () => {
    const reveal = passwordInput.type === 'password';
    passwordInput.type = reveal ? 'text' : 'password';
    passwordToggle.textContent = reveal ? 'Hide' : 'Show';
    passwordToggle.setAttribute('aria-label', reveal ? 'Hide password' : 'Show password');
    passwordToggle.setAttribute('aria-pressed', String(reveal));
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    showMessage('', false);
    submitButton.disabled = true;
    submitButton.classList.add('is-loading');

    const payload = {
      email: emailInput.value.trim(),
      password: passwordInput.value
    };
    if (mode === 'register') payload.name = nameInput.value.trim();

    try {
      const response = await fetch('/auth/' + (mode === 'register' ? 'register' : 'login'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = result.detail;
        throw new Error(Array.isArray(detail)
          ? detail.map(item => item.msg).join(', ')
          : (detail || 'Authentication failed. Please try again.'));
      }

      localStorage.setItem('access_token', result.access_token);
      localStorage.setItem('id_name', result.name);
      window.location.replace('index.html');
    } catch (error) {
      showMessage(error.message || 'Unable to reach the server. Please try again.', true);
    } finally {
      submitButton.disabled = false;
      submitButton.classList.remove('is-loading');
    }
  });

  const token = localStorage.getItem('access_token');
  if (token) {
    fetch('/auth/me', { headers: { Authorization: 'Bearer ' + token } })
      .then(response => {
        if (response.ok) window.location.replace('index.html');
        else {
          localStorage.removeItem('access_token');
          localStorage.removeItem('id_name');
        }
      })
      .catch(() => {});
  }
})();
