# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary visitors are technical interviewers, delivery leads, and hiring managers opening the live demo link from the author's resume to evaluate practical AI delivery engineering. Secondary users are manufacturing process, maintenance, and sales-ops staff trialing lightweight diagnostic and knowledge tools.

## Product Purpose
Demonstrate an end-to-end industrial AI workbench that runs real browser-side hybrid RAG (Parent-Child chunking with `bge-small-zh-v1.5` q8 ONNX + BM25 weighted RRF), Agent Harness guardrails (ROC-calibrated dual-signal gate, prompt-injection defense, HITL safety escalation, context budgeting, JSON schema self-healing, `trace_id` + bounded retry), and quantitative offline evaluations without a heavy backend — paired with a Tencent Cloud SCF Web Function proxy (and EdgeOne `/api/chat` adapter) for live LLM streaming.

## Positioning
Unlike mock AI demos or bloated multi-service stacks, every retrieval score in the RAG workbench is computed live inside the visitor's browser over 30 manufacturing SOP parent docs split into 81 overlapping child chunks (120-char cap + 1-sentence overlap, full parent backfill, `0.58 / 0.61` ROC-calibrated dual-signal gate, BM25 fallback), backed by reproducible Python offline benchmarks (`ml/eval_rag.py`, `ml/train_phm.py`), 6 Node verification suites, and zero-build static deployment.

## Operating Context
Viewed primarily on desktop/laptop browsers (1280px–1920px, including 1366/1440px office screens) and occasionally mobile phones via QR/resume link. Dual-hosted: permanent GitHub Pages interactive demo (`https://zyxzion.github.io/llm-rag-assistant/`, real browser BGE+BM25 retrieval + Tencent Cloud SCF proxy for live `glm-4-flash` streaming with local demo fallback) and local `node dev-server.js` (same-origin `/api/chat` SSE proxy keeping `LLM_API_KEY` server-side).

## Capabilities and Constraints
- Must preserve all 4 functional domains and 7 working tools:
  1. 工艺知识库 (R&D / Lead focus): 本地 BGE+BM25 加权 RRF 父子切块 RAG（含标签筛选、命中子块与三项评分展示、完整父文档回填、ROC 校准双信号拒答门控、7 条中英文提示注入拦截与 BM25 降级）
  2. 生产制造 (Production): 设备故障多轮诊断（含 4 个典型故障预设 + 高风险安全 HITL 警示横幅）、质检报告生成、48h 主轴振动/温度预测性维护看板与 RUL 外推
  3. 市场营销 (Marketing): 客户询盘结构化分级（JSON + Schema 校验自愈 + 示例切换）、三渠道文案生成
  4. 效果验证 (Evaluation): RAG 三方法对比（关键词 / BGE 纯向量 / BM25+BGE 混合 RRF）、ROC 双信号门控校准表、Prompt A/B（LLM-as-Judge）、数据说明与局限
- Zero-build static architecture (`public/` synced to `docs/` via `npm run sync:pages`); no React/Vite/Tailwind build step; all 6 test suites (`npm run test:all`) must pass.
- Must feel like a rigorous industrial AI engineering workbench — never a flashy marketing landing page.

## Evidence on Hand
- Real browser-side `bge-small-zh-v1.5` q8 ONNX model (`22.9 MB`) at `public/models/bge-small-zh-v1.5/`
- 30 manufacturing SOP parent docs (`public/data/kb.json`, avg 201 chars) split into 81 overlapping child chunks (`public/assets/chunker.js`)
- Reproducible RAG + OOD eval (`public/data/rag_eval.json`):
  - 40 in-domain queries: keyword baseline `Hit@1 0.825 / Hit@3 0.950 / MRR 0.887`; BGE vector & weighted Hybrid RRF (`vec=1.0, bm25=0.5, k=60`) `Hit@1 0.950 / Hit@3 0.975 / MRR 0.963` (1 honest miss: `怎么算加工工艺能力够不够稳定 → kb-spc`)
  - 20 OOD/adversarial queries (8 tech + 8 general + 4 injection): exact `AUROC = 0.9487`, injection blocked `4/4`, legacy `0.45` `FAR = 70.0%` (`BalAcc 0.6500`), calibrated dual-signal gate `0.58 / 0.61` `in-domain 35/40`, `OOD reject 20/20`, `FAR = 0.0%`, `BalAcc = 0.9375`
- Synthetic 40-device PHM benchmark (`public/data/metrics.json`): GroupShuffle 28 train / 12 test, GroupKFold threshold tuning, Ridge RUL MAE `6.76h` (clearly labeled synthetic)
- Live GitHub Pages demo (`https://zyxzion.github.io/llm-rag-assistant/`) and open-source repo (`https://github.com/zyxzion/llm-rag-assistant`)

## Product Principles
- Show the real mechanism immediately: live hybrid retrieval, matched child chunks, scores, Trace IDs, and refusal boundaries speak louder than marketing claims.
- Engineering restraint over decoration: every visual element serves scanability, state clarity, or task execution.
- Honest boundaries everywhere: clearly distinguish real browser inference, synthetic PHM data, calibrated TPR/FAR trade-offs, and GitHub Pages fallback.
- Preserve every workflow and responsive ergonomics across 1366px laptops and mobile screens.

## Accessibility & Inclusion
Keyboard-navigable tabs and controls (`aria-selected`, `:focus-visible`), WCAG AA contrast (>=4.5:1 body text), tabular numerals for all metrics, and `prefers-reduced-motion` respect.
