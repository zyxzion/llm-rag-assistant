const DEFAULT_BASE_URL = 'https://open.bigmodel.cn/api/paas/v4';
const DEFAULT_MODEL = 'glm-4-flash';
const MAX_MESSAGES = 20;
const MAX_TOTAL_CHARS = 24000;
const MAX_TOKENS = 1200;
const RATE_LIMIT_MAX = 40;
const RATE_LIMIT_WINDOW_MS = 60_000;
const ALLOWED_ROLES = new Set(['system', 'user', 'assistant']);
const RETRY_STATUSES = new Set([502, 503, 504]);
const TRACE_ID_RE = /^[A-Za-z0-9._-]{4,64}$/;

// shortcut: 进程内限流仅对单实例有效，高并发时换 Redis / KV
const rateBuckets = new Map();

function resolveTraceId(request) {
  const incoming = request?.headers?.get?.('x-trace-id') || '';
  if (TRACE_ID_RE.test(incoming)) return incoming;
  return `tr-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function checkRateLimit(ip) {
  const now = Date.now();
  const bucket = rateBuckets.get(ip);
  if (!bucket || now - bucket.start >= RATE_LIMIT_WINDOW_MS) {
    if (rateBuckets.size > 2000) {
      for (const [k, v] of rateBuckets) {
        if (now - v.start >= RATE_LIMIT_WINDOW_MS) rateBuckets.delete(k);
      }
    }
    rateBuckets.set(ip, { start: now, count: 1 });
    return true;
  }
  if (bucket.count >= RATE_LIMIT_MAX) return false;
  bucket.count += 1;
  return true;
}

function getClientIp(request) {
  const eoIp = request.headers.get('eo-connecting-ip');
  if (eoIp) return eoIp.trim();
  const fwd = request.headers.get('x-forwarded-for');
  if (fwd) return fwd.split(',')[0].trim();
  return request.headers.get('x-real-ip') || 'local';
}

function isOriginAllowed(request) {
  const origin = request.headers.get('origin');
  if (!origin) return true;
  let originUrl;
  try {
    originUrl = new URL(origin);
  } catch {
    return false;
  }
  if (originUrl.hostname === 'localhost' || originUrl.hostname === '127.0.0.1') {
    return true;
  }
  const allowedHosts = new Set();
  const fwdHost = request.headers.get('x-forwarded-host');
  if (fwdHost) allowedHosts.add(fwdHost.split(',')[0].trim());
  const host = request.headers.get('host');
  if (host) allowedHosts.add(host.trim());
  try {
    const reqHost = new URL(request.url).host;
    if (reqHost) allowedHosts.add(reqHost);
  } catch {
    // 忽略异常 request.url
  }
  return allowedHosts.has(originUrl.host);
}

function jsonResp(data, status = 200, traceId = '') {
  const headers = { 'Content-Type': 'application/json; charset=utf-8' };
  if (traceId) headers['X-Trace-Id'] = traceId;
  return new Response(JSON.stringify(data), { status, headers });
}

function jsonError(status, message, traceId = '') {
  return jsonResp({ error: message }, status, traceId);
}

function validateMessages(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    return 'messages 必须是非空数组';
  }
  if (messages.length > MAX_MESSAGES) {
    return `messages 数量不能超过 ${MAX_MESSAGES}`;
  }
  let total = 0;
  for (const m of messages) {
    if (!m || typeof m !== 'object' || !ALLOWED_ROLES.has(m.role) || typeof m.content !== 'string') {
      return 'messages 格式不正确';
    }
    total += m.content.length;
    if (total > MAX_TOTAL_CHARS) {
      return `请求内容过长（上限 ${MAX_TOTAL_CHARS} 字符）`;
    }
  }
  return null;
}

export async function onRequestGet(context) {
  const env = context?.env || {};
  const traceId = resolveTraceId(context?.request);
  return jsonResp({
    ok: Boolean(env.LLM_API_KEY),
    model: env.LLM_MODEL || DEFAULT_MODEL
  }, 200, traceId);
}

export async function onRequestPost(context) {
  const request = context?.request;
  const env = context?.env || {};
  const traceId = resolveTraceId(request);

  if (!isOriginAllowed(request)) {
    return jsonError(403, 'Origin not allowed', traceId);
  }
  const apiKey = env.LLM_API_KEY;
  if (!apiKey) {
    return jsonError(503, '服务端未配置 LLM_API_KEY，请在环境变量中设置', traceId);
  }
  if (!checkRateLimit(getClientIp(request))) {
    return jsonError(429, '请求过于频繁，请稍后再试', traceId);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return jsonError(400, '请求体不是有效 JSON', traceId);
  }

  const invalid = validateMessages(body?.messages);
  if (invalid) return jsonError(400, invalid, traceId);

  const baseUrl = (env.LLM_BASE_URL || DEFAULT_BASE_URL).replace(/\/+$/, '');
  const model = env.LLM_MODEL || DEFAULT_MODEL;
  const payload = {
    model,
    messages: body.messages.map(({ role, content }) => ({ role, content })),
    stream: true,
    max_tokens: MAX_TOKENS
  };
  if (body.jsonMode === true) {
    payload.response_format = { type: 'json_object' };
  }

  const fetchInit = {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
      'X-Trace-Id': traceId
    },
    body: JSON.stringify(payload)
  };
  if (request.signal) {
    fetchInit.signal = request.signal;
  }

  try {
    let upstream = await fetch(`${baseUrl}/chat/completions`, fetchInit);
    if (RETRY_STATUSES.has(upstream.status) && !request.signal?.aborted) {
      upstream = await fetch(`${baseUrl}/chat/completions`, fetchInit);
    }

    if (!upstream.ok) {
      const snippet = (await upstream.text()).slice(0, 300);
      console.error('[api/chat] upstream error', traceId, upstream.status, snippet);
      const status = upstream.status >= 400 && upstream.status < 500 ? upstream.status : 502;
      return jsonError(status, `上游模型服务返回异常（HTTP ${upstream.status}）`, traceId);
    }

    return new Response(upstream.body, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        'X-Accel-Buffering': 'no',
        'X-Trace-Id': traceId
      }
    });
  } catch (err) {
    if (err?.name === 'AbortError') {
      return new Response(null, { status: 499, headers: { 'X-Trace-Id': traceId } });
    }
    console.error('[api/chat] error:', traceId, err?.message || err);
    return jsonError(502, '模型服务连接失败，请稍后重试', traceId);
  }
}
