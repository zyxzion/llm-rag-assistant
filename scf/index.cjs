'use strict';

const http = require('node:http');

const DEFAULT_BASE_URL = 'https://open.bigmodel.cn/api/paas/v4';
const DEFAULT_MODEL = 'glm-4-flash';
const DEFAULT_ALLOWED_ORIGINS = [
  'https://zyxzion.github.io',
  'http://localhost:3000',
  'http://127.0.0.1:3000'
];
const MAX_BODY_BYTES = 64 * 1024;
const MAX_MESSAGES = 20;
const MAX_TOTAL_CHARS = 24000;
const MAX_TOKENS = 1200;
const RATE_LIMIT_MAX = 30;
const RATE_LIMIT_WINDOW_MS = 60_000;
const ALLOWED_ROLES = new Set(['system', 'user', 'assistant']);
const ALLOWED_PATHS = new Set(['/', '/api/chat']);
const RETRY_STATUSES = new Set([502, 503, 504]);
const TRACE_ID_RE = /^[A-Za-z0-9._-]{4,64}$/;

// shortcut: 进程内限流仅对单实例有效，高并发时换 Redis / KV
const rateBuckets = new Map();

function resolveTraceId(headerVal, bodyVal) {
  const h = typeof headerVal === 'string' ? headerVal.trim() : '';
  if (TRACE_ID_RE.test(h)) return h;
  const b = typeof bodyVal === 'string' ? bodyVal.trim() : '';
  if (TRACE_ID_RE.test(b)) return b;
  return `tr-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function getAllowedOrigins(env) {
  const raw = String(env.ALLOWED_ORIGINS || '').trim();
  if (!raw) return new Set(DEFAULT_ALLOWED_ORIGINS);
  return new Set(
    raw
      .split(',')
      .map(s => s.trim().replace(/\/+$/, ''))
      .filter(Boolean)
  );
}

function isOriginAllowed(origin, env = process.env) {
  if (!origin) return true;
  const normalized = String(origin).trim().replace(/\/+$/, '');
  return getAllowedOrigins(env).has(normalized);
}

function applyCorsHeaders(res, origin) {
  if (!origin) return;
  res.setHeader('Access-Control-Allow-Origin', origin);
  res.setHeader('Vary', 'Origin');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-Trace-Id');
  res.setHeader('Access-Control-Expose-Headers', 'X-Trace-Id');
  res.setHeader('Access-Control-Max-Age', '3600');
}

function getClientIp(req) {
  const fwd = req.headers['x-forwarded-for'];
  if (typeof fwd === 'string' && fwd.trim()) return fwd.split(',')[0].trim();
  const realIp = req.headers['x-real-ip'];
  if (typeof realIp === 'string' && realIp.trim()) return realIp.trim();
  return req.socket?.remoteAddress || 'unknown';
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

function sendJson(res, status, data, origin, allowed, traceId = '') {
  if (origin && allowed) applyCorsHeaders(res, origin);
  if (traceId) res.setHeader('X-Trace-Id', traceId);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(data));
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', chunk => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error('BODY_TOO_LARGE'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const text = Buffer.concat(chunks).toString('utf8');
        resolve(JSON.parse(text));
      } catch {
        reject(new Error('INVALID_JSON'));
      }
    });
    req.on('error', reject);
  });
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

function normalizePath(urlStr) {
  try {
    const p = new URL(urlStr || '/', 'http://127.0.0.1').pathname;
    if (p === '/') return '/';
    return p.replace(/\/+$/, '') || '/';
  } catch {
    return '/';
  }
}

function createRequestListener(options = {}) {
  const getEnv = typeof options.getEnv === 'function'
    ? options.getEnv
    : () => options.env || process.env;

  return async function handleRequest(req, res) {
    const env = getEnv();
    const method = String(req.method || 'GET').toUpperCase();
    const pathname = normalizePath(req.url);
    const origin = typeof req.headers.origin === 'string' ? req.headers.origin.trim() : '';
    const originOk = isOriginAllowed(origin, env);
    let traceId = resolveTraceId(req.headers['x-trace-id']);

    if (!ALLOWED_PATHS.has(pathname)) {
      sendJson(res, 404, { error: 'Not Found' }, origin, originOk, traceId);
      return;
    }

    if (origin && !originOk) {
      sendJson(res, 403, { error: 'Origin not allowed' }, origin, false, traceId);
      return;
    }

    if (method === 'OPTIONS') {
      if (origin) applyCorsHeaders(res, origin);
      res.setHeader('X-Trace-Id', traceId);
      res.statusCode = 204;
      res.end();
      return;
    }

    if (method === 'GET') {
      sendJson(res, 200, {
        ok: Boolean(env.LLM_API_KEY),
        model: env.LLM_MODEL || DEFAULT_MODEL
      }, origin, true, traceId);
      return;
    }

    if (method !== 'POST') {
      sendJson(res, 405, { error: 'Method Not Allowed' }, origin, true, traceId);
      return;
    }

    const apiKey = env.LLM_API_KEY;
    if (!apiKey) {
      sendJson(res, 503, { error: '服务端未配置 LLM_API_KEY，请在环境变量中设置' }, origin, true, traceId);
      return;
    }

    if (!checkRateLimit(getClientIp(req))) {
      sendJson(res, 429, { error: '请求过于频繁，请稍后再试' }, origin, true, traceId);
      return;
    }

    let body;
    try {
      body = await readJsonBody(req);
    } catch (err) {
      if (err?.message === 'BODY_TOO_LARGE') {
        sendJson(res, 413, { error: '请求体过大' }, origin, true, traceId);
      } else {
        sendJson(res, 400, { error: '请求体不是有效 JSON' }, origin, true, traceId);
      }
      return;
    }

    // 兼容未传自定义 X-Trace-Id 请求头的跨域客户端（如 GitHub Pages → SCF）
    traceId = resolveTraceId(req.headers['x-trace-id'], body?.traceId);

    const invalid = validateMessages(body?.messages);
    if (invalid) {
      sendJson(res, 400, { error: invalid }, origin, true, traceId);
      return;
    }

    const baseUrl = String(env.LLM_BASE_URL || DEFAULT_BASE_URL).replace(/\/+$/, '');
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

    const abortController = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) abortController.abort();
    };
    res.on('close', onClose);

    const fetchInit = {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
        'X-Trace-Id': traceId
      },
      body: JSON.stringify(payload),
      signal: abortController.signal
    };

    try {
      let upstream = await fetch(`${baseUrl}/chat/completions`, fetchInit);
      if (RETRY_STATUSES.has(upstream.status) && !abortController.signal.aborted) {
        upstream = await fetch(`${baseUrl}/chat/completions`, fetchInit);
      }

      if (!upstream.ok) {
        const snippet = (await upstream.text()).slice(0, 300);
        console.error('[scf/chat] upstream error', traceId, upstream.status, snippet);
        const status = upstream.status >= 400 && upstream.status < 500 ? upstream.status : 502;
        sendJson(res, status, { error: `上游模型服务返回异常（HTTP ${upstream.status}）` }, origin, true, traceId);
        return;
      }

      if (!upstream.body) {
        sendJson(res, 502, { error: '上游响应流为空' }, origin, true, traceId);
        return;
      }

      if (origin) applyCorsHeaders(res, origin);
      res.setHeader('X-Trace-Id', traceId);
      res.statusCode = 200;
      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache, no-transform');
      res.setHeader('Connection', 'keep-alive');
      res.setHeader('X-Accel-Buffering', 'no');
      if (typeof res.flushHeaders === 'function') res.flushHeaders();

      for await (const chunk of upstream.body) {
        if (res.writableEnded || res.destroyed) break;
        res.write(Buffer.from(chunk));
      }
      if (!res.writableEnded) res.end();
    } catch (err) {
      if (err?.name === 'AbortError') {
        if (!res.writableEnded) {
          res.setHeader('X-Trace-Id', traceId);
          res.statusCode = 499;
          res.end();
        }
        return;
      }
      console.error('[scf/chat] error:', traceId, err?.message || err);
      if (!res.headersSent) {
        sendJson(res, 502, { error: '模型服务连接失败，请稍后重试' }, origin, true, traceId);
      } else if (!res.writableEnded) {
        res.end();
      }
    } finally {
      res.off('close', onClose);
    }
  };
}

if (require.main === module) {
  const port = Number(process.env.PORT) || 9000;
  const server = http.createServer(createRequestListener());
  server.listen(port, '0.0.0.0', () => {
    console.log(`SCF proxy listening on http://0.0.0.0:${port}`);
  });
}

module.exports = { createRequestListener, isOriginAllowed };
