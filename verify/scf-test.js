// 腾讯云 SCF Web 函数代理单元测试（零依赖，mock fetch）
// 运行：node verify/scf-test.js
import assert from 'node:assert/strict';
import http from 'node:http';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createRequestListener } = require('../scf/index.cjs');

let currentEnv = {};
let lastUpstreamCall = null;
const originalFetch = globalThis.fetch;

const server = http.createServer(createRequestListener({ getEnv: () => currentEnv }));
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const base = `http://127.0.0.1:${port}`;

function req(path, { method = 'GET', headers = {}, body } = {}) {
  return originalFetch(`${base}${path}`, { method, headers, body });
}

let passed = 0;
async function test(name, fn) {
  await fn();
  passed += 1;
  console.log(`  PASS ${name}`);
}

try {
  globalThis.fetch = async (url, init) => {
    lastUpstreamCall = { url, init };
    const sse = [
      'data: {"choices":[{"delta":{"content":"你好"}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"！"}}]}\n\n',
      'data: [DONE]\n\n'
    ].join('');
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(sse));
        controller.close();
      }
    });
    return new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
    });
  };

  await test('OPTIONS 合法 Origin 返回 204 与 CORS 头（含 X-Trace-Id）', async () => {
    const r = await req('/api/chat', {
      method: 'OPTIONS',
      headers: { Origin: 'https://zyxzion.github.io' }
    });
    assert.equal(r.status, 204);
    assert.equal(r.headers.get('access-control-allow-origin'), 'https://zyxzion.github.io');
    assert.match(r.headers.get('access-control-allow-headers') || '', /X-Trace-Id/);
    assert.match(r.headers.get('access-control-expose-headers') || '', /X-Trace-Id/);
    assert.ok(r.headers.get('x-trace-id'));
  });

  await test('OPTIONS 非法 Origin 返回 403 且无 CORS 头', async () => {
    const r = await req('/api/chat', {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example' }
    });
    assert.equal(r.status, 403);
    assert.equal(r.headers.get('access-control-allow-origin'), null);
  });

  await test('缺 Key 时 GET 返回 ok=false，POST 返回 503', async () => {
    currentEnv = {};
    const g = await req('/');
    assert.equal(g.status, 200);
    assert.deepEqual(await g.json(), { ok: false, model: 'glm-4-flash' });
    const p = await req('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] })
    });
    assert.equal(p.status, 503);
  });

  await test('配 Key 后 GET 返回 ok=true 且不泄露 Key', async () => {
    currentEnv = { LLM_API_KEY: 'secret-test-key-xyz' };
    const r = await req('/api/chat');
    const text = await r.text();
    assert.equal(r.status, 200);
    assert.equal(text.includes('secret-test-key-xyz'), false);
    assert.deepEqual(JSON.parse(text), { ok: true, model: 'glm-4-flash' });
  });

  await test('非法 Origin POST 返回 403', async () => {
    currentEnv = { LLM_API_KEY: 'secret-test-key-xyz' };
    const r = await req('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: 'https://evil.example' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] })
    });
    assert.equal(r.status, 403);
  });

  await test('非法 messages POST 返回 400', async () => {
    currentEnv = { LLM_API_KEY: 'secret-test-key-xyz' };
    const r = await req('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: 'https://zyxzion.github.io' },
      body: JSON.stringify({ messages: [] })
    });
    assert.equal(r.status, 400);
  });

  await test('合法 POST 透传 Bearer Key、jsonMode 与 SSE 流', async () => {
    currentEnv = { LLM_API_KEY: 'secret-test-key-xyz' };
    lastUpstreamCall = null;
    const r = await req('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: 'https://zyxzion.github.io' },
      body: JSON.stringify({ messages: [{ role: 'user', content: '你好' }], jsonMode: true })
    });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get('access-control-allow-origin'), 'https://zyxzion.github.io');
    assert.match(r.headers.get('content-type') || '', /text\/event-stream/);
    const bodyText = await r.text();
    assert.ok(bodyText.includes('你好') && bodyText.includes('[DONE]'));
    assert.equal(lastUpstreamCall.init.headers.Authorization, 'Bearer secret-test-key-xyz');
    const sent = JSON.parse(lastUpstreamCall.init.body);
    assert.equal(sent.stream, true);
    assert.deepEqual(sent.response_format, { type: 'json_object' });
    assert.ok(r.headers.get('x-trace-id'));
  });

  await test('JSON body traceId 兼容并在上游瞬时 503 时重试 1 次成功', async () => {
    currentEnv = { LLM_API_KEY: 'secret-test-key-xyz' };
    let calls = 0;
    const prev = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
      calls += 1;
      assert.equal(init.headers['X-Trace-Id'], 'tr-body-002');
      if (calls === 1) return new Response('busy', { status: 503 });
      return prev(url, init);
    };
    try {
      const r = await req('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Origin: 'https://zyxzion.github.io' },
        body: JSON.stringify({ messages: [{ role: 'user', content: '重试' }], traceId: 'tr-body-002' })
      });
      assert.equal(r.status, 200);
      assert.equal(r.headers.get('x-trace-id'), 'tr-body-002');
      assert.equal(calls, 2);
    } finally {
      globalThis.fetch = prev;
    }
  });

  console.log(`\n=== 结果: ${passed} 项全部通过 ===`);
} finally {
  globalThis.fetch = originalFetch;
  server.close();
}
