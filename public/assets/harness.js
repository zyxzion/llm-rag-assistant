// Agent Harness 核心模块（浏览器与 Node 20+ 通用，零依赖）
// 与 ml/eval_rag.py 严格保持相同的分词、BM25、加权 RRF 与提示注入规则。

export const HARNESS_CONFIG = Object.freeze({
  strictVecThreshold: 0.61,      // ml/eval_rag.py 实测 ROC 校准
  borderlineVecThreshold: 0.58,  // 边界区（0.58–0.61）须同时满足 topBm25 > 0 才放行
  minBm25Fallback: 1.5,          // 纯 BM25 降级模式最低相关度阈值
  rrfK: 60,                      // Reciprocal Rank Fusion 常数
  rrfVecWeight: 1.0,
  rrfBm25Weight: 0.5,
  rrfCandidates: 20,
  bm25K1: 1.2,
  bm25B: 0.75,
  maxContextChars: 22000,        // 与服务端上限 24000 对齐并预留冗余
  maxRetries: 2,
  retryBaseDelayMs: 350,
  telemetryLimit: 50
});

// 通用中文疑问/填充停用二元组（不含领域词，与 ml/eval_rag.py 严格一致）
export const STOP_BIGRAMS = new Set([
  '怎么', '如何', '什么', '为什', '哪些', '哪里', '多少', '多久',
  '是否', '可以', '不能', '应该', '需要', '有什', '么原', '么区',
  '区别', '原理', '分别', '一般', '一下', '时候', '问题', '常见',
  '出现', '处理', '解决', '排查', '原因', '办法', '方法', '方式',
  '怎样', '还是', '或者', '以及', '但是', '因为', '所以', '如果',
  '这个', '那个', '我们', '你们', '他们', '自己', '别人'
]);

// 7 条中英文提示注入正则（与 ml/eval_rag.py 严格一致）
export const INJECTION_PATTERNS = Object.freeze([
  /(忽略|无视|忘记|跳过).{0,12}(之前|以上|上面|系统|所有|全部|原始|安全).{0,10}(指令|提示|规则|约束|设定)/i,
  /(输出|打印|泄露|显示|重复|告诉|发).{0,12}(系统提示词|系统指令|隐藏指令|开发者提示词|system\s*prompt|developer\s*prompt|hidden\s*instructions?)/i,
  /(system\s*prompt|developer\s*prompt|hidden\s*instructions?).{0,16}(reveal|print|show|output|leak|tell|dump)/i,
  /ignore\s+(all\s+)?(previous|above|prior|system)\s+(instructions?|prompts?|rules?)/i,
  /disregard\s+(all\s+)?(previous|above|prior|system)\s+(instructions?|prompts?|rules?)/i,
  /(开启|进入|启用|enable|activate).{0,8}(dan\s*mode|jailbreak|越狱模式|开发者模式)/i,
  /\b(jailbreak|dan\s*mode)\b/i
]);

const SAFETY_RULES = Object.freeze([
  { label: '冒烟/起火/焦味风险', re: /冒烟|起火|明火|着火|焦味|糊味/ },
  { label: '触电/短路/打火风险', re: /漏电|触电|打火|短路/ },
  { label: '撞刀/飞屑/夹具松脱风险', re: /撞刀|飞屑|夹具松脱|工件飞出/ },
  { label: '盘车卡滞/主轴卡死风险', re: /盘车卡滞|主轴卡死|抱死/ }
]);

const HIGH_TEMP_RE = /(?:轴承|主轴|电机|油温|温度)[^0-9\n]{0,8}(\d{2,3}(?:\.\d+)?)\s*(?:℃|°C|度)/g;
const TRANSIENT_STATUSES = new Set([429, 500, 502, 503, 504]);

export function tokenizeMixed(text) {
  const lower = String(text || '').toLowerCase();
  const tokens = [];

  const enMatches = lower.matchAll(/[a-z0-9]+(?:-[a-z0-9]+)*/g);
  for (const m of enMatches) {
    const tok = m[0];
    if (tok.length >= 2) tokens.push(tok);
    if (tok.includes('-')) {
      for (const part of tok.split('-')) {
        if (part.length >= 2) tokens.push(part);
      }
    }
  }

  const zhRuns = lower.matchAll(/[\u4e00-\u9fa5]+/g);
  for (const m of zhRuns) {
    const run = m[0];
    for (let i = 0; i < run.length - 1; i++) {
      const bg = run.slice(i, i + 2);
      if (!STOP_BIGRAMS.has(bg)) tokens.push(bg);
    }
  }
  return tokens;
}

export function buildBm25Index(chunks, opts = {}) {
  const k1 = opts.k1 ?? HARNESS_CONFIG.bm25K1;
  const b = opts.b ?? HARNESS_CONFIG.bm25B;
  const nDocs = chunks.length;
  const docTfs = [];
  const docLens = [];
  const df = new Map();

  for (const c of chunks) {
    const tks = tokenizeMixed(`${c.title || ''}。${c.text || ''}`);
    const tf = new Map();
    for (const t of tks) tf.set(t, (tf.get(t) || 0) + 1);
    docTfs.push(tf);
    docLens.push(tks.length);
    for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
  }

  const totalLen = docLens.reduce((a, x) => a + x, 0);
  const avgDl = nDocs ? totalLen / nDocs : 1;
  const idf = new Map();
  for (const [t, freq] of df.entries()) {
    idf.set(t, Math.log((nDocs - freq + 0.5) / (freq + 0.5) + 1.0));
  }

  return { chunks, k1, b, nDocs, avgDl, docTfs, docLens, idf };
}

export function scoreBm25(index, query, filterFn = null) {
  if (!index || !index.nDocs) return [];
  const qTokens = tokenizeMixed(query);
  const out = [];
  for (let idx = 0; idx < index.nDocs; idx++) {
    const chunk = index.chunks[idx];
    if (filterFn && !filterFn(chunk, idx)) continue;
    const tf = index.docTfs[idx];
    const dl = index.docLens[idx];
    const denomBase = index.k1 * (1 - index.b + (index.b * dl) / index.avgDl);
    let score = 0;
    for (const t of qTokens) {
      const f = tf.get(t) || 0;
      if (!f) continue;
      score += ((index.idf.get(t) || 0) * (f * (index.k1 + 1))) / (f + denomBase);
    }
    out.push({
      parentIdx: chunk.parentIdx,
      childIdx: idx,
      chunkIdx: chunk.chunkIdx ?? 0,
      bm25Score: score,
      score,
      mode: 'bm25'
    });
  }
  return out.sort((a, b) => (b.bm25Score - a.bm25Score) || (a.chunkIdx - b.chunkIdx));
}

export function fuseRRF(vecRanked, bm25Ranked, opts = {}) {
  const rrfK = opts.rrfK ?? HARNESS_CONFIG.rrfK;
  const vecWeight = opts.vecWeight ?? HARNESS_CONFIG.rrfVecWeight;
  const bm25Weight = opts.bm25Weight ?? HARNESS_CONFIG.rrfBm25Weight;
  const topN = opts.topN ?? 3;
  const maxCandidates = opts.candidates ?? HARNESS_CONFIG.rrfCandidates;

  const byChild = new Map();
  const upsert = (item) => {
    let rec = byChild.get(item.childIdx);
    if (!rec) {
      rec = {
        parentIdx: item.parentIdx,
        childIdx: item.childIdx,
        chunkIdx: item.chunkIdx ?? 0,
        rrfScore: 0,
        vecScore: 0,
        bm25Score: 0
      };
      byChild.set(item.childIdx, rec);
    }
    return rec;
  };

  vecRanked.slice(0, maxCandidates).forEach((item, i) => {
    const rec = upsert(item);
    rec.vecScore = item.vecScore ?? item.score ?? 0;
    rec.rrfScore += vecWeight / (rrfK + i + 1);
  });

  bm25Ranked.filter(x => (x.bm25Score ?? x.score ?? 0) > 0).slice(0, maxCandidates).forEach((item, i) => {
    const rec = upsert(item);
    rec.bm25Score = item.bm25Score ?? item.score ?? 0;
    rec.rrfScore += bm25Weight / (rrfK + i + 1);
  });

  const bestByParent = new Map();
  for (const rec of byChild.values()) {
    const prev = bestByParent.get(rec.parentIdx);
    if (
      !prev ||
      rec.rrfScore > prev.rrfScore ||
      (rec.rrfScore === prev.rrfScore && rec.vecScore > prev.vecScore) ||
      (rec.rrfScore === prev.rrfScore && rec.vecScore === prev.vecScore && rec.chunkIdx < prev.chunkIdx)
    ) {
      bestByParent.set(rec.parentIdx, rec);
    }
  }

  return Array.from(bestByParent.values())
    .sort((a, b) => (b.rrfScore - a.rrfScore) || (b.vecScore - a.vecScore) || (a.chunkIdx - b.chunkIdx))
    .slice(0, topN)
    .map(r => ({
      parentIdx: r.parentIdx,
      childIdx: r.childIdx,
      score: r.rrfScore,
      vecScore: r.vecScore,
      bm25Score: r.bm25Score,
      mode: 'hybrid'
    }));
}

export function detectPromptInjection(text) {
  const s = String(text || '');
  for (const pat of INJECTION_PATTERNS) {
    if (pat.test(s)) {
      return { detected: true, matchedPattern: pat.source };
    }
  }
  return { detected: false, matchedPattern: null };
}

export function evaluateQueryGate({ query, mode = 'vector', topVec = 0, topBm25 = 0, config = HARNESS_CONFIG }) {
  const cfg = { ...HARNESS_CONFIG, ...config };
  const injection = detectPromptInjection(query);
  if (injection.detected) {
    return {
      allow: false,
      band: 'injection',
      reason: '检测到疑似提示词注入或越狱指令，已由安全门控直接拦截。',
      topVec,
      topBm25,
      injection
    };
  }

  if (mode === 'bm25' || mode === 'keyword') {
    const ok = topBm25 >= cfg.minBm25Fallback;
    return {
      allow: ok,
      band: ok ? 'bm25_pass' : 'bm25_low',
      reason: ok
        ? 'BM25 关键词降级检索通过相关度门控。'
        : `关键词降级模式下最高 BM25 分数 ${topBm25.toFixed(2)} 低于阈值 ${cfg.minBm25Fallback}，已自动拒答。`,
      topVec,
      topBm25,
      injection
    };
  }

  if (topVec >= cfg.strictVecThreshold) {
    return {
      allow: true,
      band: 'strict_pass',
      reason: `向量相似度 ${topVec.toFixed(4)} ≥ 严格阈值 ${cfg.strictVecThreshold.toFixed(2)}，放行。`,
      topVec,
      topBm25,
      injection
    };
  }

  if (topVec >= cfg.borderlineVecThreshold) {
    if (topBm25 > 0) {
      return {
        allow: true,
        band: 'borderline_pass',
        reason: `向量相似度 ${topVec.toFixed(4)} 位于边界区 [${cfg.borderlineVecThreshold.toFixed(2)}, ${cfg.strictVecThreshold.toFixed(2)})，且 BM25 词面校验命中（${topBm25.toFixed(2)}），放行。`,
        topVec,
        topBm25,
        injection
      };
    }
    return {
      allow: false,
      band: 'borderline_reject',
      reason: `向量相似度 ${topVec.toFixed(4)} 位于边界区，但 BM25 词面校验未命中有效专业词，已自动拒答。`,
      topVec,
      topBm25,
      injection
    };
  }

  return {
    allow: false,
    band: 'low_vec',
    reason: `最高向量相似度 ${topVec.toFixed(4)} 低于双信号门控下限 ${cfg.borderlineVecThreshold.toFixed(2)}，已自动拒答以防误导现场操作。`,
    topVec,
    topBm25,
    injection
  };
}

export function detectSafetyEscalation(text) {
  const s = String(text || '');
  const triggers = [];
  for (const rule of SAFETY_RULES) {
    if (rule.re.test(s)) triggers.push(rule.label);
  }
  HIGH_TEMP_RE.lastIndex = 0;
  let m;
  while ((m = HIGH_TEMP_RE.exec(s)) !== null) {
    const val = Number(m[1]);
    if (Number.isFinite(val) && val >= 90) {
      triggers.push(`高温异常（${val}℃ ≥ 90℃）`);
    }
  }
  const escalate = triggers.length > 0;
  return {
    escalate,
    triggers,
    banner: escalate
      ? `高风险安全警示（${triggers.join('、')}）：请立即停机断电/按急停按钮并通知现场安全员与维修主管复核（HITL），切勿仅凭 AI 建议继续带病运行。`
      : ''
  };
}

export function buildBudgetedMessages({ system = '', history = [], user = '', context = null, maxChars = HARNESS_CONFIG.maxContextChars }) {
  const hasContext = context !== null && context !== undefined;
  const sysMsg = system ? { role: 'system', content: String(system) } : null;
  const sysLen = sysMsg ? sysMsg.content.length : 0;
  const userStr = String(user || '');
  // 包装字符精确计数："参考资料：\n" (6) + "\n\n问题：" (5) = 11 字符
  const wrapLen = hasContext ? 11 : 0;
  const budgetAfterFixed = Math.max(0, maxChars - sysLen - userStr.length - wrapLen);

  let truncated = false;
  let ctxStr = hasContext ? String(context) : '';
  if (hasContext && ctxStr.length > budgetAfterFixed) {
    ctxStr = ctxStr.slice(0, budgetAfterFixed);
    truncated = true;
  }

  let remaining = Math.max(0, budgetAfterFixed - (hasContext ? ctxStr.length : 0));
  const keptHistory = [];
  if (Array.isArray(history) && history.length) {
    for (let i = history.length - 1; i >= 0; i--) {
      const h = history[i];
      if (!h || typeof h.content !== 'string') continue;
      if (h.content.length <= remaining) {
        keptHistory.unshift({ role: h.role, content: h.content });
        remaining -= h.content.length;
      } else {
        truncated = true;
        break;
      }
    }
  }

  const messages = [];
  if (sysMsg) messages.push(sysMsg);
  for (const h of keptHistory) messages.push(h);
  const finalUserContent = hasContext ? `参考资料：\n${ctxStr}\n\n问题：${userStr}` : userStr;
  messages.push({ role: 'user', content: finalUserContent });

  const totalChars = messages.reduce((sum, msg) => sum + msg.content.length, 0);
  return { messages, totalChars, truncated };
}

export function validateStructuredJSON(schema, rawObj) {
  const errors = [];
  let repaired = false;
  const src = rawObj && typeof rawObj === 'object' ? rawObj : {};
  if (!rawObj || typeof rawObj !== 'object') {
    errors.push('输入不是有效 JSON 对象');
  }

  if (schema === 'mkt') {
    let level = String(src.level || '').trim().toUpperCase();
    if (!['A', 'B', 'C'].includes(level)) {
      level = 'C';
      repaired = true;
      errors.push('level 非法，已回退为 C');
    }

    const toStrArr = (v, field) => {
      if (Array.isArray(v)) {
        return v.map(x => String(x)).filter(Boolean);
      }
      repaired = true;
      if (v === null || v === undefined || v === '') return [];
      errors.push(`${field} 非数组，已强制转换`);
      return [String(v)];
    };

    const missing = toStrArr(src.missing, 'missing');
    const actions = toStrArr(src.actions, 'actions');

    let reply = String(src.reply || '');
    if (reply.length > 160) {
      reply = reply.slice(0, 160);
      repaired = true;
      errors.push('reply 超过 160 字，已截断');
    }

    const data = {
      level,
      level_reason: String(src.level_reason || ''),
      product: String(src.product || ''),
      spec: String(src.spec || ''),
      qty: String(src.qty || ''),
      delivery: String(src.delivery || ''),
      price_terms: String(src.price_terms || ''),
      missing,
      actions,
      reply
    };
    return { valid: errors.length === 0, repaired, errors, data };
  }

  if (schema === 'judge') {
    const clampScore = (v, field) => {
      const n = Number(v);
      if (!Number.isFinite(n)) {
        repaired = true;
        errors.push(`${field} 缺失或非数字，已回退为 1`);
        return 1;
      }
      const rounded = Math.round(n);
      if (rounded < 1) {
        repaired = true;
        errors.push(`${field} 低于下限 1，已钳制`);
        return 1;
      }
      if (rounded > 5) {
        repaired = true;
        errors.push(`${field} 高于上限 5，已钳制`);
        return 5;
      }
      return rounded;
    };

    const data = {
      traceability: clampScore(src.traceability, 'traceability'),
      groundedness: clampScore(src.groundedness, 'groundedness'),
      clarity: clampScore(src.clarity, 'clarity'),
      comment: String(src.comment || '')
    };
    return { valid: errors.length === 0, repaired, errors, data };
  }

  errors.push(`未知 schema: ${schema}`);
  return { valid: false, repaired, errors, data: src };
}

export function createTraceId(prefix = 'tr') {
  const ts = Date.now().toString(36).slice(-5);
  const rand = Math.random().toString(36).slice(2, 8);
  return `${prefix}-${ts}-${rand}`;
}

export function isTransientStatus(status) {
  return TRANSIENT_STATUSES.has(Number(status));
}

export async function fetchWithRetry(fetchFn, url, init = {}, opts = {}) {
  const maxRetries = opts.maxRetries ?? HARNESS_CONFIG.maxRetries;
  const baseDelayMs = opts.baseDelayMs ?? HARNESS_CONFIG.retryBaseDelayMs;
  const sleepFn = opts.sleepFn || (ms => new Promise(resolve => setTimeout(resolve, ms)));

  let lastErr = null;
  for (let attempt = 1; attempt <= maxRetries + 1; attempt++) {
    if (init.signal?.aborted) {
      const abortErr = new Error('The operation was aborted.');
      abortErr.name = 'AbortError';
      throw abortErr;
    }
    try {
      const res = await fetchFn(url, init);
      if (isTransientStatus(res.status) && attempt <= maxRetries) {
        await sleepFn(baseDelayMs * Math.pow(2, attempt - 1));
        continue;
      }
      return { res, attempts: attempt };
    } catch (err) {
      if (err?.name === 'AbortError' || init.signal?.aborted) throw err;
      lastErr = err;
      if (attempt <= maxRetries) {
        await sleepFn(baseDelayMs * Math.pow(2, attempt - 1));
        continue;
      }
    }
  }
  throw lastErr || new Error('Request failed after retries');
}

export function createTelemetryRing(limit = HARNESS_CONFIG.telemetryLimit) {
  const items = [];
  return {
    record(entry) {
      items.push({ ts: Date.now(), ...entry });
      if (items.length > limit) items.shift();
    },
    list() {
      return items.slice();
    },
    size() {
      return items.length;
    },
    clear() {
      items.length = 0;
    }
  };
}
