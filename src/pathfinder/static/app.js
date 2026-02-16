const chat = document.getElementById('chat');
const form = document.getElementById('form');
const input = document.getElementById('input');
const statusEl = document.getElementById('status');
const sourcesEl = document.getElementById('sources');
const toolEl = document.getElementById('tool');
const intentEl = document.getElementById('intent');

const history = [];

function addMessage(role, text) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const label = document.createElement('div');
  label.className = 'role';
  label.textContent = role === 'user' ? 'You' : 'PathFinderAI';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  wrap.appendChild(label);
  wrap.appendChild(bubble);
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
}

function setTrace(payload) {
  intentEl.textContent = `intent: ${payload.intent || 'unknown'}`;
  const citations = payload.citations || [];
  sourcesEl.textContent = citations.length ? citations.join('\n') : 'No sources returned.';
  const tool = payload.tool_result && Object.keys(payload.tool_result).length ? payload.tool_result : { note: 'No tool call for this query.' };
  toolEl.textContent = JSON.stringify(tool, null, 2);
}

async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    statusEl.textContent = data.chunks > 0 ? `Index ready (${data.chunks} chunks)` : 'Index empty. Run ingest.';
  } catch (err) {
    statusEl.textContent = 'API not connected';
  }
}

async function ask(question) {
  const q = question.trim();
  if (!q) return;
  addMessage('user', q);
  input.value = '';
  const button = form.querySelector('button');
  button.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, history })
    });
    const data = await res.json();
    addMessage('assistant', data.answer || 'No answer returned.');
    setTrace(data);
    history.push({ role: 'user', content: q });
    history.push({ role: 'assistant', content: data.answer || '' });
  } catch (err) {
    addMessage('assistant', 'Could not reach the API. Start the server and try again.');
  } finally {
    button.disabled = false;
    input.focus();
  }
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  ask(input.value);
});

document.querySelectorAll('.prompt').forEach((btn) => {
  btn.addEventListener('click', () => {
    ask(btn.dataset.q || '');
  });
});

checkHealth();
