import { esc, renderMD, streamTo, parseJSONLoose } from './markdown.js?v=20261228-fmt';
import { CHUNK_CONFIG, buildParentChildChunks, aggregateParentHits } from './chunker.js?v=20261228-fmt';
import { isStaticDemoHost, streamDemoLLM } from './demo-llm.js?v=20261228-fmt';
import {
  HARNESS_CONFIG,
  buildBm25Index,
  scoreBm25,
  fuseRRF,
  evaluateQueryGate,
  detectSafetyEscalation,
  buildBudgetedMessages,
  validateStructuredJSON,
  createTraceId,
  fetchWithRetry,
  createTelemetryRing
} from './harness.js?v=20270102-harness';
import {
  DIAG_WELCOME,
  DIAG_SYSTEM,
  QC_SYSTEM,
  PHM_SYSTEM,
  MKT_SAMPLES,
  MKT_SYSTEM,
  COPY_SYSTEM,
  RAG_SYSTEM,
  AB_QUESTIONS,
  AB_V1,
  AB_V2,
  AB_JUDGE
} from './prompts.js?v=20261228-fmt';

const DATA_VERSION = 'v6';
const STATIC_DEMO = isStaticDemoHost(window.location.hostname);
const CLOUD_CHAT_API = 'https://1572000409-5ypyqivv85.ap-guangzhou.tencentscf.com';
const USE_CLOUD_PROXY = STATIC_DEMO && Boolean(CLOUD_CHAT_API);
const CHAT_API_URL = USE_CLOUD_PROXY ? CLOUD_CHAT_API : '/api/chat';
const dataUrl = p => `${p}?v=${DATA_VERSION}`;
const BUSY_BUTTONS = ['diagSend', 'qcGen', 'phmAI', 'mktRun', 'copyRun', 'ragSend', 'abRun'];

const VIEW_META = {
  rd: '工艺知识检索与参考来源对照',
  eval: '检索召回率对比与提示词评测',
  prod: '设备故障排查、质检报告与主轴状态趋势',
  mkt: '客户询盘整理与多渠道产品文案'
};

function setRuntimeStatus(text, isDemo = false) {
  const dot = document.getElementById('runtimeDot');
  const txt = document.getElementById('runtimeText');
  if (dot) dot.classList.toggle('demo', isDemo);
  if (txt) txt.textContent = text;
}

if (USE_CLOUD_PROXY) {
  setRuntimeStatus('云端模型已连接 · 检索本地实时运行', false);
} else if (STATIC_DEMO) {
  setRuntimeStatus('在线演示 · 检索本地实时运行', true);
}

let busyCount = 0;
const telemetryRing = createTelemetryRing(HARNESS_CONFIG.telemetryLimit);

function setBusy(delta) {
  busyCount = Math.max(0, busyCount + delta);
  const disable = busyCount > 0;
  for (const id of BUSY_BUTTONS) {
    const el = document.getElementById(id);
    if (el) el.disabled = disable;
  }
}

async function streamLLM({ messages, onDelta, signal, jsonMode, onTrace, traceId: providedTraceId }) {
  const traceId = providedTraceId || createTraceId();
  const t0 = performance.now();
  if (onTrace) onTrace(traceId);

  if (STATIC_DEMO && !CLOUD_CHAT_API) {
    const demoOut = await streamDemoLLM({ messages, onDelta, signal, jsonMode });
    telemetryRing.record({ traceId, mode: 'demo', ok: true, ms: Math.round(performance.now() - t0) });
    return demoOut;
  }

  // 跨域直连已部署 SCF 时不在请求头加自定义 X-Trace-Id，避免未重部署前的预检 CORS 拦截；改走 JSON body 传递
  const headers = { 'Content-Type': 'application/json' };
  const payload = { messages, jsonMode: Boolean(jsonMode) };
  if (USE_CLOUD_PROXY) {
    payload.traceId = traceId;
  } else {
    headers['X-Trace-Id'] = traceId;
  }

  let res;
  let attempts = 1;
  try {
    const retried = await fetchWithRetry(fetch, CHAT_API_URL, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
      signal
    }, { maxRetries: HARNESS_CONFIG.maxRetries, baseDelayMs: HARNESS_CONFIG.retryBaseDelayMs });
    res = retried.res;
    attempts = retried.attempts;
  } catch (err) {
    telemetryRing.record({ traceId, mode: USE_CLOUD_PROXY ? 'cloud' : 'api', ok: false, error: err?.name || 'FetchError', ms: Math.round(performance.now() - t0) });
    if (err?.name === 'AbortError' || !USE_CLOUD_PROXY) throw err;
    setRuntimeStatus('云端暂不可用 · 已切本地演示', true);
    return streamDemoLLM({ messages, onDelta, signal, jsonMode });
  }

  const serverTrace = res.headers?.get?.('x-trace-id');
  if (serverTrace && onTrace) onTrace(serverTrace);

  if (!res.ok) {
    telemetryRing.record({ traceId: serverTrace || traceId, mode: USE_CLOUD_PROXY ? 'cloud' : 'api', ok: false, status: res.status, attempts, ms: Math.round(performance.now() - t0) });
    if (USE_CLOUD_PROXY && (res.status >= 500 || res.status === 404 || res.status === 405)) {
      setRuntimeStatus('云端暂不可用 · 已切本地演示', true);
      return streamDemoLLM({ messages, onDelta, signal, jsonMode });
    }
    const ct = res.headers.get('content-type') || '';
    if (ct.includes('application/json')) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.error || `请求失败（HTTP ${res.status}）`);
    }
    if (res.status === 404 || res.status === 405) {
      return streamDemoLLM({ messages, onDelta, signal, jsonMode });
    }
    throw new Error(`请求失败（HTTP ${res.status}）`);
  }

  if (!res.body) {
    throw new Error('响应流为空');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  let full = '';

  const consumeLine = raw => {
    const line = raw.trim();
    if (!line.startsWith('data:')) return;
    const payloadStr = line.slice(5).trim();
    if (!payloadStr || payloadStr === '[DONE]') return;
    let chunk;
    try {
      chunk = JSON.parse(payloadStr);
    } catch {
      return;
    }
    const delta = chunk?.choices?.[0]?.delta;
    if (delta?.content) {
      full += delta.content;
      if (onDelta) onDelta(delta.content);
    }
    if (delta?.refusal && onDelta) {
      onDelta('\n[模型拒答]');
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for (const line of lines) consumeLine(line);
  }
  buf += decoder.decode();
  if (buf.trim()) consumeLine(buf);
  telemetryRing.record({ traceId: serverTrace || traceId, mode: USE_CLOUD_PROXY ? 'cloud' : 'api', ok: true, status: res.status, attempts, ms: Math.round(performance.now() - t0) });
  return full;
}

function formatError(err) {
  return err?.message || String(err || '调用失败');
}

/* ============ Tab ============ */
let wantEmbedder = true;
function switchTab(tabId) {
  document.querySelectorAll('nav button[data-tab]').forEach(b => {
    const active = b.dataset.tab === tabId;
    b.classList.toggle('active', active);
    b.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tabs').forEach(t => {
    const active = t.id === 'tab-' + tabId;
    t.classList.toggle('active', active);
    t.hidden = !active;
  });
  const sub = document.getElementById('viewSub');
  if (sub && VIEW_META[tabId]) sub.textContent = VIEW_META[tabId];
  if (tabId === 'rd' || tabId === 'eval') {
    wantEmbedder = true;
    if (kbLoaded) ensureEmbedder();
  }
}

document.querySelectorAll('nav button[data-tab]').forEach(btn => {
  btn.onclick = () => switchTab(btn.dataset.tab);
});
document.querySelectorAll('[data-jump-tab]').forEach(btn => {
  btn.onclick = () => switchTab(btn.dataset.jumpTab);
});

function updateRailDetents(hitCount, refused) {
  document.querySelectorAll('#ragRail .detent-key').forEach(btn => {
    const n = Number(btn.dataset.key);
    btn.classList.toggle('is-filled', !refused && n >= 1 && n <= hitCount);
  });
}

document.querySelectorAll('#ragRail .detent-key').forEach(btn => {
  btn.onclick = () => {
    const target = document.querySelector(`#ragCites .ref-block[data-cite-idx="${btn.dataset.key}"]`);
    if (!target) return;
    document.querySelectorAll('#ragCites .ref-block.is-active').forEach(el => el.classList.remove('is-active'));
    target.classList.add('is-active');
    target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };
});

/* ============ 对话渲染 ============ */
function pushMsg(box, role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'assistant');
  const r = document.createElement('div');
  r.className = 'role';
  r.textContent = role === 'user' ? '我' : 'AI';
  const b = document.createElement('div');
  b.className = 'bubble';
  const body = document.createElement('div');
  body.className = 'md' + (role === 'user' ? ' plain' : '');
  body.innerHTML = role === 'user' ? esc(text || '') : renderMD(text || '');
  b.appendChild(body);
  div.appendChild(r);
  div.appendChild(b);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  b.$body = body;
  return b;
}

/* ============ 生产①：故障诊断 ============ */
const diagMsgs = document.getElementById('diagMsgs');
let diagHistory = [];
let diagController = null;
pushMsg(diagMsgs, 'assistant', DIAG_WELCOME);
document.querySelectorAll('[data-fill-diag]').forEach(b => {
  b.onclick = () => {
    document.getElementById('diagInput').value = b.dataset.fillDiag;
  };
});
document.getElementById('diagClear').onclick = () => {
  if (diagController) diagController.abort();
  diagHistory = [];
  diagMsgs.innerHTML = '';
  pushMsg(diagMsgs, 'assistant', DIAG_WELCOME);
};

async function sendDiag() {
  const input = document.getElementById('diagInput');
  const text = input.value.trim();
  if (!text || busyCount > 0) return;
  input.value = '';
  pushMsg(diagMsgs, 'user', text);
  const safety = detectSafetyEscalation(text);
  if (safety.escalate) {
    const warnEl = document.createElement('div');
    warnEl.className = 'safety-banner';
    warnEl.setAttribute('role', 'alert');
    warnEl.textContent = safety.banner;
    diagMsgs.appendChild(warnEl);
    diagMsgs.scrollTop = diagMsgs.scrollHeight;
  }
  diagHistory.push({ role: 'user', content: text });
  const bubble = pushMsg(diagMsgs, 'assistant', '');
  const cursor = document.createElement('span');
  cursor.className = 'cursor';
  bubble.appendChild(cursor);
  const stream = streamTo(bubble.$body, () => { diagMsgs.scrollTop = diagMsgs.scrollHeight; });
  document.getElementById('diagSend').style.display = 'none';
  document.getElementById('diagStop').style.display = '';
  diagController = new AbortController();
  setBusy(1);
  try {
    const budgeted = buildBudgetedMessages({
      system: DIAG_SYSTEM,
      history: diagHistory.slice(-13, -1),
      user: text,
      maxChars: HARNESS_CONFIG.maxContextChars
    });
    const full = await streamLLM({ messages: budgeted.messages, onDelta: t => stream.push(t), signal: diagController.signal });
    stream.flush();
    diagHistory.push({ role: 'assistant', content: full });
  } catch (err) {
    if (err?.name === 'AbortError') {
      stream.push('\n\n[已停止生成]');
      stream.flush();
    } else {
      const e = document.createElement('span');
      e.className = 'error';
      e.textContent = formatError(err);
      bubble.appendChild(e);
    }
  } finally {
    cursor.remove();
    setBusy(-1);
    diagController = null;
    document.getElementById('diagSend').style.display = '';
    document.getElementById('diagStop').style.display = 'none';
    diagMsgs.scrollTop = diagMsgs.scrollHeight;
  }
}
document.getElementById('diagSend').onclick = sendDiag;
document.getElementById('diagInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendDiag();
  }
});
document.getElementById('diagStop').onclick = () => diagController && diagController.abort();

/* ============ 生产②：质检报告 ============ */
let qcController = null;
document.getElementById('qcGen').onclick = async () => {
  if (busyCount > 0) return;
  const f = {
    batch: document.getElementById('qcBatch').value.trim(),
    count: document.getElementById('qcCount').value.trim(),
    defects: document.getElementById('qcDefects').value.trim(),
    note: document.getElementById('qcNote').value.trim()
  };
  const out = document.getElementById('qcReport');
  if (!f.batch || !f.defects) {
    out.textContent = '请至少填写批次号与缺陷记录。';
    return;
  }
  out.innerHTML = '';
  const stream = streamTo(out);
  document.getElementById('qcGen').style.display = 'none';
  document.getElementById('qcStop').style.display = '';
  qcController = new AbortController();
  setBusy(1);
  try {
    const userPrompt =
      '根据以下检测数据生成结构化质检报告：\n【批次/产品】' + f.batch +
      '\n【检测范围】' + f.count + '\n【缺陷记录】\n' + f.defects +
      '\n【其他说明】' + (f.note || '无');
    const messages = [
      { role: 'system', content: QC_SYSTEM },
      { role: 'user', content: userPrompt }
    ];
    await streamLLM({ messages, signal: qcController.signal, onDelta: t => stream.push(t) });
    stream.flush();
  } catch (err) {
    stream.push('\n\n' + (err?.name === 'AbortError' ? '[已停止生成]' : formatError(err)));
    stream.flush();
  } finally {
    setBusy(-1);
    qcController = null;
    document.getElementById('qcGen').style.display = '';
    document.getElementById('qcStop').style.display = 'none';
  }
};
document.getElementById('qcStop').onclick = () => qcController && qcController.abort();

/* ============ 生产③：预测性维护 ============ */
function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rnd = mulberry32(20261203);
const HOURS = 48;
const THRESH_VIB = 4.5;
const THRESH_TEMP = 68;
const vib = [];
const temp = [];
for (let i = 0; i < HOURS; i++) {
  const p = i / (HOURS - 1);
  vib.push(2.2 + p * 2.6 + (rnd() - 0.5) * 0.7 + (i > 38 ? 1.1 : 0));
  temp.push(54 + p * 12 + (rnd() - 0.5) * 3 + (i > 42 ? 5 : 0));
}

function drawChart(svgId, data, threshold, unit) {
  const svg = document.getElementById(svgId);
  const W = 460, H = 160, padL = 38, padB = 24, padT = 10, padR = 10;
  const max = Math.max(...data, threshold) * 1.12;
  const min = Math.min(...data) * 0.9;
  const X = i => padL + i * (W - padL - padR) / (data.length - 1);
  const Y = v => padT + (H - padT - padB) * (1 - (v - min) / (max - min));
  let s = `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#cfc7b7"/>`;
  s += `<line x1="${padL}" y1="${Y(threshold)}" x2="${W - padR}" y2="${Y(threshold)}" stroke="#a62f1a" stroke-dasharray="5 4"/>`;
  s += `<text x="2" y="${Y(threshold) + 4}" font-size="10" fill="#a62f1a">${threshold}</text>`;
  s += `<polyline points="${data.map((v, i) => `${X(i)},${Y(v)}`).join(' ')}" fill="none" stroke="#1b1e23" stroke-width="2"/>`;
  data.forEach((v, i) => {
    if (v >= threshold) s += `<circle cx="${X(i)}" cy="${Y(v)}" r="3.5" fill="#a62f1a"/>`;
  });
  s += `<text x="2" y="${padT + 8}" font-size="10" fill="#5e5a51">${max.toFixed(1)}</text>`;
  s += `<text x="2" y="${H - padB}" font-size="10" fill="#5e5a51">${min.toFixed(1)}</text>`;
  s += `<text x="${W - padR - 30}" y="${H - 6}" font-size="10" fill="#5e5a51">${unit}</text>`;
  s += `<text x="${padL - 4}" y="${H - 6}" font-size="10" fill="#5e5a51">0h</text>`;
  s += `<text x="${W / 2 - 12}" y="${H - 6}" font-size="10" fill="#5e5a51">24h</text>`;
  s += `<text x="${W - padR - 16}" y="${H - 6}" font-size="10" fill="#5e5a51">48h</text>`;
  svg.innerHTML = s;
}

drawChart('svgVib', vib, THRESH_VIB, 'mm/s');
drawChart('svgTemp', temp, THRESH_TEMP, '℃');
document.getElementById('phmVib').textContent = vib[vib.length - 1].toFixed(2);
document.getElementById('phmTemp').textContent = temp[temp.length - 1].toFixed(1);

const alerts = [];
if (vib[vib.length - 1] >= THRESH_VIB) {
  alerts.push({ level: 'crit', text: `主轴振动 ${vib[vib.length - 1].toFixed(2)} mm/s，超阈值 4.5，近 10h 持续上行，疑似轴承磨损。` });
}
if (temp[temp.length - 1] >= THRESH_TEMP) {
  alerts.push({ level: 'crit', text: `主轴温度 ${temp[temp.length - 1].toFixed(1)} ℃，超阈值 68。` });
} else if (temp[temp.length - 1] >= 60) {
  alerts.push({ level: 'warn', text: `主轴温度 ${temp[temp.length - 1].toFixed(1)} ℃，进入预警区间 60–68。` });
}
const alertBox = document.getElementById('phmAlerts');
if (!alerts.length) alertBox.innerHTML = '<div class="alert-item">当前无告警，设备运行正常。</div>';
alerts.forEach(a => {
  const d = document.createElement('div');
  d.className = 'alert-item' + (a.level === 'crit' ? ' crit' : '');
  d.textContent = '⚠ ' + a.text;
  alertBox.appendChild(d);
});

(function computeRul() {
  const n = 14;
  const tail = vib.slice(-n);
  const xs = tail.map((_, i) => i);
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = tail.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  xs.forEach((x, i) => {
    num += (x - mx) * (tail[i] - my);
    den += (x - mx) * (x - mx);
  });
  const k = num / den;
  const limit = 7.1;
  const cur = tail[n - 1];
  const hours = k > 0.05 ? Math.max(0, (limit - cur) / k) : Infinity;
  const el = document.getElementById('phmRul');
  el.textContent = hours === Infinity ? '趋势平稳' : `约 ${hours.toFixed(1)} h`;
  el.style.color = (hours !== Infinity && hours < 12) ? 'var(--danger)' : 'var(--text)';
})();

let phmController = null;
document.getElementById('phmAI').onclick = async () => {
  if (busyCount > 0) return;
  const out = document.getElementById('phmReport');
  out.innerHTML = '';
  const stream = streamTo(out);
  document.getElementById('phmAI').style.display = 'none';
  document.getElementById('phmStop').style.display = '';
  phmController = new AbortController();
  setBusy(1);
  try {
    const userPrompt =
      '预测性维护数据（CNC 主轴，48h 每 1h 采样，末 12h）：\n' +
      '振动 mm/s（预警阈值 4.5 / 停机线 7.1）：' + vib.slice(-12).map(v => v.toFixed(2)).join(', ') + '\n' +
      '温度 ℃（预警 60 / 告警 68）：' + temp.slice(-12).map(v => v.toFixed(1)).join(', ') + '\n' +
      '当前告警：' + (alerts.map(a => a.text).join('\n') || '无') + '\n' +
      '外推趋势：末 14h 振动线性上行，距停机线 7.1 mm/s 约 ' + document.getElementById('phmRul').textContent + '。';
    const messages = [
      { role: 'system', content: PHM_SYSTEM },
      { role: 'user', content: userPrompt }
    ];
    await streamLLM({ messages, signal: phmController.signal, onDelta: t => stream.push(t) });
    stream.flush();
  } catch (err) {
    stream.push('\n\n' + (err?.name === 'AbortError' ? '[已停止生成]' : formatError(err)));
    stream.flush();
  } finally {
    setBusy(-1);
    phmController = null;
    document.getElementById('phmAI').style.display = '';
    document.getElementById('phmStop').style.display = 'none';
  }
};
document.getElementById('phmStop').onclick = () => phmController && phmController.abort();

/* ============ 营销①：询盘分级 ============ */
let mktIdx = 0;
document.getElementById('mktSample').onclick = () => {
  mktIdx = (mktIdx + 1) % MKT_SAMPLES.length;
  document.getElementById('mktInput').value = MKT_SAMPLES[mktIdx];
  document.getElementById('mktResult').innerHTML = '<span style="color:var(--muted)">已切换示例，点击「分析并结构化」</span>';
};

document.getElementById('mktRun').onclick = async () => {
  if (busyCount > 0) return;
  const txt = document.getElementById('mktInput').value.trim();
  const box = document.getElementById('mktResult');
  if (!txt) return;
  box.innerHTML = '<span class="hint">分析中…</span>';
  setBusy(1);
  try {
    const messages = [
      { role: 'system', content: MKT_SYSTEM },
      { role: 'user', content: '询盘原文：\n' + txt }
    ];
    const raw = await streamLLM({ messages, jsonMode: true });
    let data;
    try {
      const checked = validateStructuredJSON('mkt', parseJSONLoose(raw));
      data = checked.data;
    } catch {
      box.innerHTML = `<pre class="report" style="white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;font-size:12.5px">${esc(raw)}</pre><div class="hint">JSON 解析失败，已原样展示。</div>`;
      return;
    }
    const lv = String(data.level || '').toUpperCase();
    const cls = lv === 'A' ? 'a' : lv === 'B' ? 'b' : 'c';
    const toList = v => Array.isArray(v) ? v : (v ? [String(v)] : []);
    box.innerHTML =
      `<div style="margin-bottom:8px"><span class="pill ${cls}">${esc(lv || '?')} 级客户</span>` +
      `<span style="font-size:12.5px;color:var(--muted)">${esc(data.level_reason || '')}</span></div>` +
      '<div class="kv">' +
      `<div class="k">意向产品</div><div>${esc(data.product || '—')}</div>` +
      `<div class="k">规格要求</div><div>${esc(data.spec || '—')}</div>` +
      `<div class="k">数量</div><div>${esc(data.qty || '—')}</div>` +
      `<div class="k">交期</div><div>${esc(data.delivery || '—')}</div>` +
      `<div class="k">价格条款</div><div>${esc(data.price_terms || '—')}</div>` +
      `<div class="k">信息缺口</div><div>${esc(toList(data.missing).join('；') || '无')}</div>` +
      `<div class="k">跟进动作</div><div>${esc(toList(data.actions).join('；') || '—')}</div>` +
      '</div>' +
      `<div class="note" style="margin-top:12px">建议话术：${esc(data.reply || '—')}</div>`;
  } catch (err) {
    box.innerHTML = `<span style="color:var(--danger)">${esc(formatError(err))}</span>`;
  } finally {
    setBusy(-1);
  }
};

/* ============ 营销②：多渠道文案 ============ */
let copyController = null;
document.getElementById('copyRun').onclick = async () => {
  if (busyCount > 0) return;
  const txt = document.getElementById('copyInput').value.trim();
  const out = document.getElementById('copyOut');
  if (!txt) return;
  out.innerHTML = '';
  const stream = streamTo(out);
  document.getElementById('copyRun').style.display = 'none';
  document.getElementById('copyStop').style.display = '';
  copyController = new AbortController();
  setBusy(1);
  try {
    const messages = [
      { role: 'system', content: COPY_SYSTEM },
      { role: 'user', content: '产品与卖点：' + txt }
    ];
    await streamLLM({ messages, signal: copyController.signal, onDelta: t => stream.push(t) });
    stream.flush();
  } catch (err) {
    stream.push('\n\n' + (err?.name === 'AbortError' ? '[已停止生成]' : formatError(err)));
    stream.flush();
  } finally {
    setBusy(-1);
    copyController = null;
    document.getElementById('copyRun').style.display = '';
    document.getElementById('copyStop').style.display = 'none';
  }
};
document.getElementById('copyStop').onclick = () => copyController && copyController.abort();

/* ============ 研发①：RAG ============ */
let KB = [];
let KB_CHUNKS = [];
let kbBm25Index = null;
let kbFilterTag = 'all';
let kbLoaded = false;
const ragMsgs = document.getElementById('ragMsgs');

const TAG_UI = {
  all: {
    placeholder: '输入工艺、设备或质量问题，例如：加工表面出现振纹怎么排查？',
    quick: [
      { label: '表面振纹', q: '加工表面有振纹是什么原因' },
      { label: '6061 热处理', q: '6061 固溶时效参数是多少' },
      { label: '模具下机修', q: '模具用久了什么时候该拆下来修' },
      { label: '测试拒答', q: '今天长沙天气怎么样', ood: true }
    ]
  },
  生产: {
    placeholder: '仅在「生产」规范内检索，例如：刀具磨损到什么程度要换刀？',
    quick: [
      { label: '换刀标准', q: '刀具什么时候必须换刀？换刀后要做什么' },
      { label: '表面振纹', q: '加工表面有振纹是什么原因' },
      { label: '液压油温高', q: '挤压机液压油温偏高怎么排查' },
      { label: '测试拒答', q: '今天长沙天气怎么样', ood: true }
    ]
  },
  研发: {
    placeholder: '仅在「研发」规范内检索，例如：6061 固溶时效参数是多少？',
    quick: [
      { label: '6061 热处理', q: '6061 固溶时效参数是多少' },
      { label: '模具下机修', q: '模具用久了什么时候该拆下来修' },
      { label: '材料选型', q: '6061、6063 和 7075 铝合金怎么选型' },
      { label: '测试拒答', q: '今天长沙天气怎么样', ood: true }
    ]
  },
  营销: {
    placeholder: '仅在「营销」规范内检索，例如：客户询盘怎么分 A/B/C 级？',
    quick: [
      { label: '客诉响应', q: '客户现场出现安全问题多久必须响应' },
      { label: '询盘分级', q: 'B2B 客户询盘怎么分 A/B/C 级' },
      { label: '现场验收', q: '客户现场验收 SAT 需要准备哪些资料' },
      { label: '测试拒答', q: '今天长沙天气怎么样', ood: true }
    ]
  }
};

function renderKbEmptyState() {
  const citeBox = document.getElementById('ragCites');
  if (!citeBox) return;
  const wasOpen = Boolean(citeBox.querySelector('details.kb-catalog')?.open);
  const docs = kbFilterTag === 'all' ? KB : KB.filter(d => (d.tags || []).includes(kbFilterTag));
  const chunkCountByParent = new Map();
  for (const c of KB_CHUNKS) {
    chunkCountByParent.set(c.parentId, (chunkCountByParent.get(c.parentId) || 0) + 1);
  }
  const catalogItems = docs.map(d => {
    const tag = (d.tags && d.tags[0]) || '通用';
    const cnt = chunkCountByParent.get(d.id) || 1;
    return `<div class="kb-cat-item"><span class="kb-cat-tag">${esc(tag)}</span><span class="kb-cat-title">${esc(d.title)}</span><span class="kb-cat-cnt">${cnt}段</span></div>`;
  }).join('');
  const tip = kbFilterTag === 'all'
    ? '提问后将在此展示命中的条款片段、相似度及原文参考。'
    : `当前仅在「${esc(kbFilterTag)}」分类（${docs.length} 篇）内检索，提问后将展示命中片段与原文参考。`;
  const summaryText = kbFilterTag === 'all'
    ? `查看全部 ${docs.length} 篇知识库目录`
    : `查看「${esc(kbFilterTag)}」分类 ${docs.length} 篇目录`;
  citeBox.innerHTML =
    `<div class="ref-block is-empty">` +
    `<div class="empty-tip">${tip}</div>` +
    `<details class="kb-catalog"${wasOpen ? ' open' : ''}><summary>${summaryText}</summary><div class="kb-cat-list">${catalogItems}</div></details>` +
    `</div>`;
}

function syncFilterUI() {
  const cfg = TAG_UI[kbFilterTag] || TAG_UI.all;
  const input = document.getElementById('ragInput');
  if (input) input.placeholder = cfg.placeholder;
  const quickBox = document.getElementById('ragQuickQueries');
  if (quickBox) {
    quickBox.innerHTML =
      `<span class="quick-label">试试问：</span>` +
      cfg.quick.map(item => `<button type="button" class="quick-btn${item.ood ? ' ood' : ''}" data-fill-rag="${esc(item.q)}">${esc(item.label)}</button>`).join('');
    quickBox.querySelectorAll('[data-fill-rag]').forEach(btn => {
      btn.onclick = () => {
        if (input) input.value = btn.dataset.fillRag;
        document.getElementById('ragSend').click();
      };
    });
  }
  const citeBox = document.getElementById('ragCites');
  if (citeBox && citeBox.querySelector('.ref-block.is-empty')) {
    renderKbEmptyState();
  }
}

fetch(dataUrl('data/kb.json'))
  .then(r => r.json())
  .then(j => {
    KB = j.docs || [];
    KB_CHUNKS = buildParentChildChunks(KB).children;
    kbBm25Index = buildBm25Index(KB_CHUNKS);
    kbLoaded = true;
    const specIdx = document.getElementById('specIndex');
    if (specIdx) specIdx.innerHTML = `知识库 <b>${KB.length} 篇 / ${KB_CHUNKS.length} 块</b>（父子切块）`;
    document.querySelectorAll('#kbFilter button').forEach(btn => {
      const tag = btn.dataset.tag;
      const n = tag === 'all' ? KB.length : KB.filter(d => (d.tags || []).includes(tag)).length;
      btn.textContent = tag === 'all' ? `全部 (${n})` : `${tag} (${n})`;
    });
    renderKbEmptyState();
    syncFilterUI();
    pushMsg(ragMsgs, 'assistant', '你好！遇到工艺、设备或质量方面的问题可以直接问我，我会从知识库里帮你查找并附上出处。');
    if (wantEmbedder) ensureEmbedder();
  })
  .catch(() => {
    pushMsg(ragMsgs, 'assistant', '知识库加载失败：请通过 HTTP 服务访问页面。');
  });

document.querySelectorAll('#kbFilter button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('#kbFilter button').forEach(x => x.classList.toggle('on', x === b));
    kbFilterTag = b.dataset.tag;
    syncFilterUI();
  };
});

const QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：';
const VEC_CACHE_KEY = 'kb_child_vecs_v3';
let embedder = null;
let docVectors = null;
let embedderState = 'idle';
let embedderPromise = null;

function cosine(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function kbFingerprint() {
  return DATA_VERSION + '|pc:' + CHUNK_CONFIG.maxChars + ':' + CHUNK_CONFIG.overlapSentences + ':' + KB_CHUNKS.length + '|' + KB.map(d => `${d.id}:${d.text.length}`).join(',');
}

function readCachedVectors(fp) {
  try {
    const raw = localStorage.getItem(VEC_CACHE_KEY);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    if (obj && obj.fp === fp && Array.isArray(obj.vecs) && obj.vecs.length === KB_CHUNKS.length) return obj.vecs;
  } catch { /* ignore storage errors */ }
  return null;
}

function writeCachedVectors(fp, vecs) {
  try {
    localStorage.setItem(VEC_CACHE_KEY, JSON.stringify({ fp, vecs }));
  } catch { /* ignore storage errors */ }
}

function ensureEmbedder() {
  if (embedderPromise) return embedderPromise;
  embedderPromise = initEmbedder();
  return embedderPromise;
}

async function initEmbedder() {
  const status = document.getElementById('embedStatus');
  embedderState = 'loading';
  if (status) status.textContent = '正在加载本地检索组件…';
  try {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js');
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = new URL('models/', window.location.href).pathname;
    if (status) status.textContent = '正在加载本地语义模型…';
    embedder = await pipeline('feature-extraction', 'bge-small-zh-v1.5', { dtype: 'q8' });
    const fp = kbFingerprint();
    let docVecs = readCachedVectors(fp);
    if (!docVecs) {
      docVecs = [];
      for (let i = 0; i < KB_CHUNKS.length; i++) {
        if (status) status.textContent = `正在建立索引 ${i + 1}/${KB_CHUNKS.length}…`;
        const t = await embedder(KB_CHUNKS[i].embedText, { pooling: 'cls', normalize: true });
        docVecs.push(Array.from(t.data, x => Math.round(x * 1e5) / 1e5));
      }
      writeCachedVectors(fp, docVecs);
    }
    docVectors = docVecs;
    embedderState = 'ready';
    if (status) status.textContent = '本地向量检索已就绪';
  } catch (err) {
    embedderState = 'failed';
    if (status) status.textContent = '模型加载失败，已切换关键词检索';
    console.error('embedder init failed:', err);
  }
}

async function retrieveWithGate(query, topN = 3) {
  if (embedderState === 'idle' && kbLoaded) ensureEmbedder();
  const tagFilter = chunk => kbFilterTag === 'all' || (chunk.tags || []).includes(kbFilterTag);
  const bm25Ranked = kbBm25Index ? scoreBm25(kbBm25Index, query, tagFilter) : [];
  const topBm25 = bm25Ranked.length ? bm25Ranked[0].bm25Score : 0;

  if (embedderState === 'ready' && embedder && docVectors) {
    try {
      const qt = await embedder(QUERY_PREFIX + query, { pooling: 'cls', normalize: true });
      const qv = Array.from(qt.data);
      const vecRanked = docVectors
        .map((v, childIdx) => {
          const chunk = KB_CHUNKS[childIdx];
          const ok = tagFilter(chunk);
          return {
            parentIdx: chunk.parentIdx,
            childIdx,
            chunkIdx: chunk.chunkIdx ?? 0,
            vecScore: ok ? cosine(v, qv) : -1,
            score: ok ? cosine(v, qv) : -1,
            mode: 'vector'
          };
        })
        .filter(x => x.vecScore >= 0)
        .sort((a, b) => (b.vecScore - a.vecScore) || (a.chunkIdx - b.chunkIdx));
      const topVec = vecRanked.length ? vecRanked[0].vecScore : 0;
      const gate = evaluateQueryGate({ query, mode: 'vector', topVec, topBm25, config: HARNESS_CONFIG });
      if (!gate.allow) {
        return { hits: [], gate, mode: 'hybrid' };
      }
      const hits = fuseRRF(vecRanked, bm25Ranked, {
        rrfK: HARNESS_CONFIG.rrfK,
        vecWeight: HARNESS_CONFIG.rrfVecWeight,
        bm25Weight: HARNESS_CONFIG.rrfBm25Weight,
        topN
      });
      return { hits, gate, mode: 'hybrid' };
    } catch (err) {
      console.error('vector retrieve failed, fallback to bm25:', err);
    }
  }

  const gate = evaluateQueryGate({ query, mode: 'bm25', topVec: 0, topBm25, config: HARNESS_CONFIG });
  if (!gate.allow) {
    return { hits: [], gate, mode: 'bm25' };
  }
  const hits = aggregateParentHits(bm25Ranked.filter(x => x.bm25Score > 0), topN).map(h => ({
    ...h,
    vecScore: 0,
    bm25Score: h.bm25Score ?? h.score,
    mode: 'bm25'
  }));
  return { hits, gate, mode: 'bm25' };
}

async function retrieveMulti(query, topN) {
  const { hits } = await retrieveWithGate(query, topN || 3);
  return hits;
}

function renderParentWithHighlight(parentText, childText) {
  const full = String(parentText || '');
  const sub = String(childText || '').trim();
  const idx = sub ? full.indexOf(sub) : -1;
  if (idx < 0) return esc(full);
  return esc(full.slice(0, idx)) + `<mark class="ref-hit">${esc(full.slice(idx, idx + sub.length))}</mark>` + esc(full.slice(idx + sub.length));
}

let ragController = null;
document.getElementById('ragSend').onclick = async () => {
  if (!kbLoaded || busyCount > 0) return;
  const input = document.getElementById('ragInput');
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  const traceId = createTraceId('rag');
  pushMsg(ragMsgs, 'user', q);
  updateRailDetents(0, false);
  const { hits, gate } = await retrieveWithGate(q, 3);
  const citeBox = document.getElementById('ragCites');
  citeBox.innerHTML = '';
  if (!hits.length) {
    updateRailDetents(0, true);
    const scopeNote = kbFilterTag === 'all' ? '' : `（当前筛选：「${esc(kbFilterTag)}」，可切回「全部」重试）`;
    citeBox.innerHTML =
      `<div class="ref-block is-refused">${esc(gate.reason)}${scopeNote}` +
      `<div class="trace-tag">Trace ID: ${esc(traceId)} · Gate: ${esc(gate.band)}</div></div>`;
    const msg = gate.band === 'injection'
      ? `已拦截该请求：${gate.reason}\n\n（Trace ID: \`${traceId}\`）`
      : `知识库未找到足够相关的规范条款，已自动拒答以防误导现场操作。\n\n原因：${gate.reason}${kbFilterTag === 'all' ? '' : ` 可切回「全部」分类重试。`}\n\n（Trace ID: \`${traceId}\`）`;
    pushMsg(ragMsgs, 'assistant', msg);
    telemetryRing.record({ traceId, mode: 'gate_reject', band: gate.band, ok: true, ms: 0 });
    return;
  }
  updateRailDetents(hits.length, false);
  hits.forEach((h, i) => {
    const parent = KB[h.parentIdx];
    const child = KB_CHUNKS[h.childIdx];
    const d = document.createElement('div');
    d.className = 'ref-block';
    d.dataset.citeIdx = String(i + 1);
    const scoreText = h.mode === 'hybrid'
      ? `RRF ${h.score.toFixed(4)} · 余弦 ${(h.vecScore || 0).toFixed(3)} · BM25 ${(h.bm25Score || 0).toFixed(2)}`
      : `BM25 ${(h.bm25Score || h.score || 0).toFixed(2)}`;
    const snippet = child.text.length > 120 ? child.text.slice(0, 120) + '…' : child.text;
    d.innerHTML =
      `<div class="ref-block-head"><b><span class="ref-key">[${i + 1}]</span>${esc(parent.title)}</b><span class="ref-sub">第 ${child.chunkIdx + 1}/${child.chunkTotal} 段</span></div>` +
      `<div>${esc(snippet)}</div>` +
      `<div class="ref-block-foot"><span>${scoreText}</span><button type="button" class="ref-toggle" aria-expanded="false">查看整篇规范 ▾</button></div>` +
      `<div class="ref-parent-body" hidden>${renderParentWithHighlight(parent.text, child.text)}</div>`;
    const toggleBtn = d.querySelector('.ref-toggle');
    const fullBody = d.querySelector('.ref-parent-body');
    toggleBtn.onclick = () => {
      const expanded = fullBody.hidden;
      fullBody.hidden = !expanded;
      toggleBtn.setAttribute('aria-expanded', String(expanded));
      toggleBtn.textContent = expanded ? '收起整篇规范 ▴' : '查看整篇规范 ▾';
    };
    citeBox.appendChild(d);
  });
  const traceNote = document.createElement('div');
  traceNote.className = 'trace-tag';
  traceNote.textContent = `Trace ID: ${traceId} · Gate: ${gate.band}`;
  citeBox.appendChild(traceNote);

  const bubble = pushMsg(ragMsgs, 'assistant', '');
  const cursor = document.createElement('span');
  cursor.className = 'cursor';
  bubble.appendChild(cursor);
  const stream = streamTo(bubble.$body, () => { ragMsgs.scrollTop = ragMsgs.scrollHeight; });
  document.getElementById('ragSend').style.display = 'none';
  document.getElementById('ragStop').style.display = '';
  ragController = new AbortController();
  setBusy(1);
  try {
    const ctx = hits.map((h, i) => `【资料${i + 1}】${KB[h.parentIdx].title}\n${KB[h.parentIdx].text}`).join('\n\n');
    const budgeted = buildBudgetedMessages({
      system: RAG_SYSTEM,
      context: ctx,
      user: q,
      maxChars: HARNESS_CONFIG.maxContextChars
    });
    await streamLLM({
      messages: budgeted.messages,
      traceId,
      signal: ragController.signal,
      onDelta: t => stream.push(t)
    });
    stream.flush();
  } catch (err) {
    if (err?.name === 'AbortError') {
      stream.push('\n\n[已停止生成]');
      stream.flush();
    } else {
      const e = document.createElement('span');
      e.className = 'error';
      e.textContent = formatError(err);
      bubble.appendChild(e);
    }
  } finally {
    cursor.remove();
    setBusy(-1);
    ragController = null;
    document.getElementById('ragSend').style.display = '';
    document.getElementById('ragStop').style.display = 'none';
    ragMsgs.scrollTop = ragMsgs.scrollHeight;
  }
};
document.getElementById('ragInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('ragSend').click();
  }
});
document.getElementById('ragStop').onclick = () => ragController && ragController.abort();

/* ============ 效果验证：离线评估产物 ============ */
function cell(v) {
  return `<td class="num">${v}</td>`;
}

fetch(dataUrl('data/rag_eval.json'))
  .then(r => r.json())
  .then(e => {
    const specHit1 = document.getElementById('specHit1');
    const primary = e.hybrid || e.vector;
    if (specHit1 && primary) specHit1.innerHTML = `召回 Hit@1 <b>${primary.hit_at_1.toFixed(3)}</b>`;
    const evalLimit = document.getElementById('evalLimitText');
    if (evalLimit && e.knowledge_base && primary && e.baseline) {
      const missCount = (primary.misses || []).length;
      const ood = e.ood_eval;
      const oodPart = ood?.calibrated_dual_gate
        ? `；并在 ${ood.total} 条域外/注入查询上用精确 AUROC ${ood.auroc.toFixed(4)} 校准双信号门控 ${ood.calibrated_dual_gate.borderline_vec_threshold.toFixed(2)}/${ood.calibrated_dual_gate.strict_vec_threshold.toFixed(2)}（误放行率 ${(ood.calibrated_dual_gate.false_accept_rate * 100).toFixed(1)}%，注入拦截 ${ood.injection_blocked}）。`
        : '。';
      evalLimit.textContent = `当前为 ${e.knowledge_base.docs} 篇父文档 / ${e.knowledge_base.child_chunks || '—'} 个子块 / ${e.queries} 条域内查询，混合 RRF Hit@1 = ${primary.hit_at_1.toFixed(3)}（关键词基线 ${e.baseline.hit_at_1.toFixed(3)}），Top-3 未命中 ${missCount} 条${oodPart}`;
    }
    document.getElementById('ragMeta').textContent =
      `知识库 ${e.knowledge_base.docs} 篇父文档${e.knowledge_base.child_chunks ? ` / ${e.knowledge_base.child_chunks} 个子块（父子切块）` : ''}（平均 ${e.knowledge_base.avg_chars} 字/篇），域内查询 ${e.queries} 条${e.ood_eval ? ` / 域外对抗 ${e.ood_eval.total} 条` : ''}，向量模型 ${e.model || 'bge-small-zh-v1.5'}。`;
    const b = e.baseline;
    const v = e.vector;
    const h = e.hybrid;
    let tableHtml = '';
    if (h) {
      const row3 = (label, a, bv, hv) =>
        `<tr><td style="text-align:left">${label}</td>${cell(a.toFixed(3))}${cell(bv.toFixed(3))}${cell(`<b>${hv.toFixed(3)}</b>`)}` +
        `<td class="num" style="color:var(--ok)">${hv - a >= 0 ? '+' : ''}${(hv - a).toFixed(3)}</td></tr>`;
      tableHtml +=
        `<table style="margin-top:4px"><tr><th>域内指标（${e.queries} 条）</th><th>${esc(b.name)}</th><th>${esc(v.name)}</th><th>${esc(h.name)}</th><th>较基线</th></tr>` +
        row3('Hit@1', b.hit_at_1, v.hit_at_1, h.hit_at_1) +
        row3('Hit@3', b.hit_at_3, v.hit_at_3, h.hit_at_3) +
        row3('MRR', b.mrr, v.mrr, h.mrr) +
        '</table>';
    } else {
      const row = (label, a, c) =>
        `<tr><td style="text-align:left">${label}</td>${cell(a.toFixed(3))}${cell(`<b>${c.toFixed(3)}</b>`)}` +
        `<td class="num" style="color:var(--ok)">${c - a >= 0 ? '+' : ''}${(c - a).toFixed(3)}</td></tr>`;
      tableHtml +=
        `<table style="margin-top:4px"><tr><th>指标</th><th>${esc(b.name)}</th><th>${esc(v.name)}</th><th>提升</th></tr>` +
        row('Hit@1', b.hit_at_1, v.hit_at_1) +
        row('Hit@3', b.hit_at_3, v.hit_at_3) +
        row('MRR', b.mrr, v.mrr) +
        '</table>';
    }

    if (e.ood_eval?.calibrated_dual_gate) {
      const ood = e.ood_eval;
      const lg = ood.legacy_threshold_045;
      const bs = ood.best_single_cosine;
      const dg = ood.calibrated_dual_gate;
      tableHtml +=
        `<table style="margin-top:14px"><tr><th>域外/注入门控校准（${ood.total} 条 · AUROC ${ood.auroc.toFixed(4)}）</th><th>域内放行</th><th>域外拒答</th><th>误放行率 FAR</th><th>平衡准确率</th></tr>` +
        `<tr><td>旧单阈值 0.45</td>${cell(lg.in_domain_accept)}${cell(lg.ood_reject)}${cell(`${(lg.false_accept_rate * 100).toFixed(1)}%`)}${cell(lg.balanced_accuracy.toFixed(4))}</tr>` +
        `<tr><td>最佳单余弦 ${bs.threshold.toFixed(2)}</td>${cell(bs.in_domain_accept)}${cell(bs.ood_reject)}${cell(`${(bs.false_accept_rate * 100).toFixed(1)}%`)}${cell(bs.balanced_accuracy.toFixed(4))}</tr>` +
        `<tr class="best"><td>双信号门控 ${dg.borderline_vec_threshold.toFixed(2)} / ${dg.strict_vec_threshold.toFixed(2)} + 注入拦截（${esc(ood.injection_blocked)}）</td>${cell(dg.in_domain_accept)}${cell(dg.ood_reject)}${cell(`<b>${(dg.false_accept_rate * 100).toFixed(1)}%</b>`)}${cell(`<b>${dg.balanced_accuracy.toFixed(4)}</b>`)}</tr>` +
        '</table>';
    }

    document.getElementById('ragMetrics').innerHTML = tableHtml;
    const missList = primary?.misses || [];
    const miss = missList.length
      ? `<div class="hint"><b>${esc(primary.name)} Top-3 未命中：</b>${missList.map(x => esc(x.query)).join('；')}</div>`
      : '<div class="hint"><b>全部域内查询均已进入 Top-3。</b></div>';
    document.getElementById('ragMisses').innerHTML = `${miss}<div class="note" style="margin-top:10px">${esc(e.note)}</div>`;
  })
  .catch(() => {
    document.getElementById('ragMeta').textContent = '评估结果加载失败，请确认 data/rag_eval.json 可通过 HTTP 访问。';
  });

/* ============ 效果验证：Prompt A/B ============ */
let abController = null;
document.getElementById('abRun').onclick = async () => {
  if (!kbLoaded || busyCount > 0) return;
  const prog = document.getElementById('abProgress');
  const box = document.getElementById('abResult');
  document.getElementById('abRun').style.display = 'none';
  document.getElementById('abStop').style.display = '';
  abController = new AbortController();
  box.innerHTML = '';
  const rows = [];
  setBusy(1);
  try {
    for (let i = 0; i < AB_QUESTIONS.length; i++) {
      const q = AB_QUESTIONS[i];
      const hits = await retrieveMulti(q, 3);
      const ctx = hits.map((h, k) => `【资料${k + 1}】${KB[h.parentIdx].title}\n${KB[h.parentIdx].text}`).join('\n\n');
      const out = {};
      for (const ver of ['V1', 'V2']) {
        prog.textContent = `第 ${i + 1}/${AB_QUESTIONS.length} 题 · ${ver} 生成中…`;
        const budgeted = buildBudgetedMessages({
          system: ver === 'V1' ? AB_V1 : AB_V2,
          context: ctx,
          user: q,
          maxChars: HARNESS_CONFIG.maxContextChars
        });
        out[ver] = await streamLLM({
          messages: budgeted.messages,
          signal: abController.signal
        });
      }
      const scores = {};
      for (const ver of ['V1', 'V2']) {
        prog.textContent = `第 ${i + 1}/${AB_QUESTIONS.length} 题 · 评审 ${ver}…`;
        const raw = await streamLLM({
          messages: [
            { role: 'system', content: AB_JUDGE },
            { role: 'user', content: `问题：${q}\n\n参考资料：\n${ctx}\n\n待评回答：\n${out[ver]}` }
          ],
          signal: abController.signal,
          jsonMode: true
        });
        try {
          scores[ver] = validateStructuredJSON('judge', parseJSONLoose(raw)).data;
        } catch {
          scores[ver] = { traceability: 0, groundedness: 0, clarity: 0, comment: '解析失败' };
        }
      }
      rows.push({ q, out, scores });
    }

    const avg = ver => {
      const ks = ['traceability', 'groundedness', 'clarity'];
      const res = {};
      ks.forEach(k => {
        res[k] = rows.reduce((a, r) => a + (Number(r.scores[ver][k]) || 0), 0) / rows.length;
      });
      res.total = (res.traceability + res.groundedness + res.clarity) / 3;
      return res;
    };
    const a1 = avg('V1');
    const a2 = avg('V2');
    const v2Wins = a2.total >= a1.total;
    let html = '<table><tr><th>版本</th><th>可溯源</th><th>有据可依</th><th>清晰度</th><th>均分</th></tr>' +
      `<tr class="${v2Wins ? '' : 'best'}"><td>V1 无约束</td>${cell(a1.traceability.toFixed(2))}${cell(a1.groundedness.toFixed(2))}${cell(a1.clarity.toFixed(2))}${cell(`<b>${a1.total.toFixed(2)}</b>`)}</tr>` +
      `<tr class="${v2Wins ? 'best' : ''}"><td>V2 引用 + 拒答约束</td>${cell(a2.traceability.toFixed(2))}${cell(a2.groundedness.toFixed(2))}${cell(a2.clarity.toFixed(2))}${cell(`<b>${a2.total.toFixed(2)}</b>`)}</tr></table>`;
    html += `<div class="note" style="margin-top:12px">V2 均分变动 ${a2.total - a1.total >= 0 ? '+' : ''}${(a2.total - a1.total).toFixed(2)}，其中「可溯源」变化 ${a2.traceability - a1.traceability >= 0 ? '+' : ''}${(a2.traceability - a1.traceability).toFixed(2)}。提示词约束改善可审计性，事实准确性仍取决于知识库与检索召回。</div>`;
    html += '<div style="margin-top:12px">' + rows.map((r, i) =>
      '<div style="border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:8px">' +
      `<div style="font-size:12.5px;font-weight:600;margin-bottom:6px">Q${i + 1}. ${esc(r.q)}</div>` +
      `<div style="font-size:12px;color:var(--muted);line-height:1.7"><b>V1（${r.scores.V1.traceability || 0}/${r.scores.V1.groundedness || 0}/${r.scores.V1.clarity || 0}）</b> ${esc((r.out.V1 || '').slice(0, 150))}…<br><span>评审：${esc(r.scores.V1.comment || '—')}</span></div>` +
      `<div style="font-size:12px;color:var(--muted);line-height:1.7;margin-top:6px"><b>V2（${r.scores.V2.traceability || 0}/${r.scores.V2.groundedness || 0}/${r.scores.V2.clarity || 0}）</b> ${esc((r.out.V2 || '').slice(0, 150))}…<br><span>评审：${esc(r.scores.V2.comment || '—')}</span></div>` +
      '</div>'
    ).join('') + '</div>';
    box.innerHTML = html;
    prog.textContent = `完成，共 ${AB_QUESTIONS.length * 4} 次模型调用`;
  } catch (err) {
    if (err?.name === 'AbortError') {
      box.innerHTML = '<span class="hint">实验已手动中止。</span>';
      prog.textContent = '已中止';
    } else {
      box.innerHTML = `<span style="color:var(--danger)">${esc(formatError(err))}</span>`;
      prog.textContent = '实验中断';
    }
  } finally {
    setBusy(-1);
    abController = null;
    document.getElementById('abRun').style.display = '';
    document.getElementById('abStop').style.display = 'none';
  }
};
document.getElementById('abStop').onclick = () => abController && abController.abort();
