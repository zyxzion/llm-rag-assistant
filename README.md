# 轻量化 LLM 与本地 RAG 助手

> **在线交互演示（永久可访问）**：<https://zyxzion.github.io/llm-rag-assistant/>（GitHub Pages 静态托管：浏览器本地 `bge-small-zh-v1.5` q8 ONNX + BM25 加权 RRF 父子切块检索与离线评估图表真实运行；大模型生成部分通过腾讯云云函数 SCF 代理流式调用 `glm-4-flash`，异常时自动回退本地演示响应。）

面向制造场景的轻量级单页应用，内置完整 **Agent Harness** 层（双信号 ROC 校准拒答门控、7 条中英文提示注入拦截、高风险安全 HITL 警示、上下文字符预算裁剪、结构化 JSON Schema 校验自愈、`trace_id` 全链路透传与有界退避重试），后端 API Key 仅存服务端环境变量。

## 功能

- **工艺知识库（默认首屏）**：父子切块（子块按句重叠召回 + 父文档完整回填）+ 浏览器本地 `bge-small-zh-v1.5` 向量检索与 BM25 加权 RRF 混合融合（`vec=1.0, bm25=0.5, k=60`）；加载失败自动降级纯 BM25；支持 7 类提示注入拦截与 `0.58 / 0.61` 双信号门控。
- **生产制造**：设备故障多轮诊断（含冒烟/漏电/撞刀/卡死与 `≥90℃` 高风险 HITL 安全横幅）、质检报告生成、48h 模拟振动/温度趋势告警与 RUL 线性外推。
- **市场营销**：客户询盘结构化分级（JSON + Schema 自愈）、多渠道文案生成（官网 / 朋友圈 / 邮件）。
- **效果验证**：关键词 / BGE 纯向量 / BM25+BGE 混合 RRF 三方法对比、20 条域外/注入 ROC 校准表、Prompt A/B（LLM-as-Judge）。

## 目录结构

```text
scf/
  index.cjs          # 腾讯云 SCF Web 函数流式代理（CORS 白名单、X-Trace-Id、瞬时 502/503/504 重试）
edge-functions/
  api/
    chat.js          # 本地 dev-server 与 EdgeOne 兼容 /api/chat 函数（X-Trace-Id + 瞬时重试）
public/
  index.html         # 页面入口
  assets/
    harness.js       # 零依赖 Agent Harness（混合分词、BM25、加权 RRF、门控、注入/安全拦截、预算、自愈、重试、遥测）
    style.css        # 暖白工艺手册台样式
    markdown.js      # 轻量 Markdown 渲染（先转义后套白名单标签）与 SSE 流式节流
    chunker.js       # 父子切块（子块按句+重叠切分、长无标点滑窗兜底、父级聚合）
    demo-llm.js      # 静态演示兜底回复
    prompts.js       # 场景提示词与示例数据
    app.js           # 交互逻辑、混合检索、Harness 接入与评估渲染
  data/              # 知识库与离线评估产物（kb.json / metrics.json / rag_eval.json）
  models/            # bge-small-zh-v1.5（q8 ONNX，22.9MB）
docs/                # GitHub Pages 发布目录（由 scripts/sync-pages.mjs 从 public/ 同步生成）
ml/
  train_phm.py       # 合成时序生成、按设备分组评估、GroupKFold 阈值寻优
  eval_rag.py        # 三方法检索对比 + 20 条域外/注入精确 AUROC 与双信号门控校准
verify/
  render-test.js     # markdown 渲染与 XSS 断言（25 项）
  api-check.js       # edge-functions/api/chat.js 单元测试（含 X-Trace-Id 与 503 重试）
  scf-test.js        # 腾讯云 SCF 代理单元测试（含 CORS、body traceId 兼容与 503 重试）
  chunker-test.js    # 父子切块、重叠与父级聚合单元测试
  demo-llm-test.js   # 静态演示兜底单元测试
  harness-eval.js    # Agent Harness 确定性回归测试（22 项）
.github/workflows/
  ci.yml             # Node 22 CI：运行 npm run test:all 并校验 docs/ 与 public/ 一致
```

## 本地运行与 CI 验证

需要 Node.js 20+。

```bash
cp .env.example .env
# 在 .env 中填入 LLM_API_KEY（默认对接智谱 glm-4-flash）
node dev-server.js
# 访问 http://127.0.0.1:3000

npm run sync:pages   # 同步 public/ -> docs/ 并生成 .nojekyll
npm run test:all     # 串行跑齐 6 套验证（render / api / scf / chunker / demo / harness）
```

## 离线实验复现

```bash
pip install -r requirements.txt
python ml/train_phm.py   # 更新 public/data/metrics.json
python ml/eval_rag.py    # 更新 public/data/rag_eval.json
```

### 当前离线实测结果

**1. 域内检索（30 篇父文档 / 81 个子块 / 40 条查询，父子切块 120 字上限 + 1 句重叠）**

| 指标 | 关键词（二元组） | 向量检索（bge-small-zh-v1.5） | 混合检索（BM25+BGE RRF，`1.0:0.5`） |
|---|---|---|---|
| Hit@1 | 0.825 | 0.950 | **0.950** |
| Hit@3 | 0.950 | 0.975 | **0.975** |
| MRR | 0.887 | 0.963 | **0.963** |

唯一未命中（诚实保留）：`怎么算加工工艺能力够不够稳定 → kb-spc`（缺 `工艺能力 → SPC/Cpk` 同义桥接）。

**2. 域外与提示注入门控 ROC 校准（20 条对抗查询：8 技术 + 8 通用 + 4 注入，精确 `AUROC = 0.9487`）**

- 域内 Top-1 余弦：`min=0.5229 / avg=0.6463 / max=0.7869`；域外 Top-1 余弦：`min=0.3130 / avg=0.4931 / max=0.6016`
- 提示注入拦截：**`4/4`**

| 门控策略 | 域内放行 | 域外拒答 | 误放行率 FAR | 平衡准确率 |
|---|---|---|---|---|
| 旧单阈值 `0.45` | `40/40` (100.0%) | `6/20` (30.0%) | `70.0%`（技术穿透 `8/8`） | `0.6500` |
| 最佳单余弦 `0.58` | `35/40` (87.5%) | `18/20` (90.0%) | `10.0%` | `0.8875` |
| **双信号门控 `0.58 / 0.61` + BM25 + 注入拦截** | `35/40` (87.5%) | **`20/20` (100.0%)** | **`0.0%`**（降幅 -70pp） | **`0.9375`** |

**3. PHM 预测性维护（40 台设备合成时序，按设备 28 训练 / 12 测试）**

| 模型 | 默认阈值 P / R / F1 | 寻优阈值 | 寻优后 P / R / F1 | AUC |
|---|---|---|---|---|
| LogisticRegression | 0.482 / 0.938 / 0.637 | 0.76 | 0.565 / 0.819 / **0.669** | 0.976 |
| RandomForest | 0.611 / 0.743 / 0.671 | 0.34 | 0.517 / 0.861 / 0.646 | 0.963 |
| GradientBoosting | 0.678 / 0.556 / 0.611 | 0.24 | 0.542 / 0.806 / 0.648 | 0.962 |

RUL 回归（≤48h）：Ridge MAE **6.76h**（RMSE 8.19h），优于 GBR（6.81h）和 RF（7.04h）。

## 已知局限与后续优化

- 双信号门控 `0.58 / 0.61` 实现域外 `20/20` 拒答（`FAR=0.0%`），但 5 条词面隐晦的域内查询余弦在 `0.523–0.561` 会被保守拒答；后续可通过轻量化同义词桥接（如 `工艺能力 → SPC/Cpk`）或 Cross-Encoder Rerank 兼顾召回与拒答。
- 线上 GitHub Pages 直连已部署腾讯云 SCF 时，前端通过 JSON body 传递 `traceId` 以兼容尚未重部署的旧版 CORS 预检；重部署 `scf/index.cjs` 后可同时透传 `X-Trace-Id` 请求头与响应头。
- PHM 数据基于轴承退化机理合成，实际落地需接入真实设备历史数据重训。
- `/api/chat` 与 `scf/index.cjs` 限流使用进程内 `Map`，仅在单实例内生效。
