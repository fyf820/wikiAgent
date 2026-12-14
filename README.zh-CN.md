# wikiAgent

[![ci](https://github.com/fyf820/wikiAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/fyf820/wikiAgent/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/tests-47%20passed-brightgreen)
![python](https://img.shields.io/badge/python-3.12-blue)

一个基于 LangGraph 的研究型 Agent，通过**思考 → 行动 → 观察（TAO）**循环编排
**wikiRag** 的 MCP Server（`search_docs`、`get_doc`、`list_collections`），
产出带引用、有依据的研究问题答案。

- **wikiRag**（仓库 `ragAgent`）—— 检索基础设施：索引文档、执行混合检索
  （dense + BM25 + RRF），并通过 MCP 暴露。
- **wikiAgent**（本仓库）—— 应用层：决定检索什么、验证证据、核验引用，并写出
  最终答案。

## 项目状态

已作为本地研究 agent demo 实现。`chat.py` 与 `src/agent/` 的 LangGraph 路径包含
TAO 循环、regex guardrails、逐节点 OTel span、47 个通过的单元/mock 测试和 CI。
活的 CLI（`chat_ollama.py`）使用另一套手写 JSON-RPC/MCP 循环连接 wikiRag 和 Ollama；
该 CLI 路径不发出 OTel span，也不调用输出 guardrails。长期记忆、轨迹评测产物、
promptfoo/garak 红队和外部评测尚未实现。

## 为什么做这个项目

光有检索层并不能回答问题 —— 总得有人决定检索什么、证据什么时候算够、不够的时候
怎么办。这个项目就是把这些决策显式化的应用层：

- **默认 grounded。** 只有当证据分数高于可配置基线**且**每一条引用文档都能通过
  `get_doc` 核验时，Agent 才作答；否则返回显式弃答，而不是猜测或返回 `null`。
- **两端护栏。** 输入侧做提示注入与长度检查；输出侧做 PII / 密钥泄露检测与
  OWASP LLM Top 10 检查。
- **每一步可观测。** 每个 LangGraph 节点都会发出 OpenTelemetry span（可导出到
  Langfuse），推理轨迹可以回放，而不是靠猜。
- **复用而非重复。** 检索留在 wikiRag 中，通过 MCP 消费，检索层的改进能直接惠及
  Agent。

## 核心特性

| 模块 | 实现内容 |
|---|---|
| 编排 | LangGraph 状态机：think → act → observe → verify → answer |
| 工具 | 基于 FastMCP 的客户端，调用 `search_docs` / `get_doc` / `list_collections` |
| 可信门禁 | 证据分数基线（默认 0.60）、引用核验、重复查询检测、10 轮迭代上限与显式弃答 |
| 安全 | 输入护栏（提示注入、长度）与输出护栏（PII / 密钥、OWASP 检查） |
| 可观测性 | 每节点 OpenTelemetry span，兼容 Langfuse 导出 |
| 测试 | 47 项通过：单元、集成、护栏、MCP 客户端、端到端 TAO、追踪 |

## 仓库结构

```text
wikiAgent/
├── chat_ollama.py          # 真实 CLI：Ollama + 在线 wikiRag MCP Server
├── chat.py                 # 仅使用 mock 的演示（无需在线服务）
├── docs/
│   ├── ARCHITECTURE.md     # TAO 循环、状态结构、传输配置
│   └── PROJECT_PLAN.md     # 目标、阶段、验收标准
├── .env.example            # 复制为 .env；切勿提交真实密钥
├── pyproject.toml          # 依赖与项目元数据
├── README.md               # 英文说明
├── README.zh-CN.md         # 本文件
├── src/
│   ├── agent/
│   │   ├── state.py        # AgentState TypedDict 结构
│   │   ├── graph.py        # LangGraph 状态机（TAO 循环）
│   │   ├── nodes.py        # think / act / observe / verify / answer 节点
│   │   └── tools.py        # wikiRag 的 FastMCP 客户端封装
│   ├── guardrails/
│   │   ├── input.py        # 提示注入 + 长度检查
│   │   └── output.py       # PII/密钥泄露 + OWASP 检查
│   └── tracing/
│       └── instrumentation.py  # OpenTelemetry span → Langfuse
└── tests/
    ├── test_agent_graph.py
    ├── test_e2e_tao_cycle.py
    ├── test_guardrails.py
    ├── test_guardrail_integration.py
    ├── test_mcp_client.py
    ├── test_tracing.py
    └── conftest.py
```

## 环境要求

| 要求 | 说明 |
|---|---|
| Python **3.12** | 使用 `py -3.12`。Python 3.13（32 位）没有 `torch`/`sentence-transformers` 轮子。 |
| **Ollama** | 在 `http://localhost:11434` 提供 `qwen2.5:7b`。 |
| **wikiRag 检出** | `ragAgent` 仓库，并带有 `data/indexes/` 下的索引。 |
| 向量模型 | `sentence-transformers/all-MiniLM-L6-v2`，缓存于 Hugging Face 缓存（约 90 MB）。 |
| 端口 | `8000`（MCP Server）、`11434`（Ollama）。 |

内置索引是 `ragAgent/data/indexes/test-baseline`，由
`neural-bridge/rag-dataset-12000` 的测试分割构建。该语料之外的问题会正确地触发
“信息不足”回复 —— 这是预期行为，不是 bug。

---

## 快速开始：同时运行 wikiRag 与 wikiAgent

需要**两个终端**：一个跑 wikiRag Server，一个跑 wikiAgent CLI。

每个 shell 设置一次（改成你自己的检出路径）：

```powershell
$RAG = "C:\path\to\ragAgent"
$WIKI = "C:\path\to\wikiAgent"
```

### 第 1 步 —— 安装依赖

```powershell
# wikiRag
cd $RAG
py -3.12 -m pip install -e .

# wikiAgent
cd $WIKI
py -3.12 -m pip install -e ".[dev]"
```

### 第 2 步 —— 启动 Ollama 并拉取模型

```powershell
ollama serve          # 若 Ollama 应用/服务已在运行可跳过
ollama pull qwen2.5:7b
```

确认已就绪：

```powershell
curl.exe -s http://localhost:11434/api/tags
```

### 第 3 步 —— 启动 wikiRag MCP Server（终端 1）

```powershell
cd $RAG
$env:PYTHONPATH = "$RAG\src"
$env:HF_HUB_OFFLINE = "1"     # 使用已缓存的向量模型
py -3.12 -m src.mcp_server.server --transport http --host 127.0.0.1 --port 8000
```

保持该终端运行，应看到 `Uvicorn running on http://127.0.0.1:8000`。

> **为什么 `PYTHONPATH` 重要：** `ragAgent` 使用顶层导入，例如
> `from tracing import get_langfuse`。如果另一个项目（`researchAgent`）也以可编辑
> 模式安装，它的 `tracing` 包可能遮蔽 wikiRag 的，导致 Server 崩溃并抛出
> `ImportError: cannot import name 'get_langfuse' from 'tracing'`。
> 把 `PYTHONPATH` 设为 `ragAgent\src`（并从仓库根目录运行）可保证正确的包生效。

**认证（可选）。** 默认不配置 token、所有工具开放，这正是简单 CLI 的需要。若要求
bearer token：

```powershell
$env:MCP_AUTH_TOKEN = "my-dev-token"
# 或允许匿名只读，同时锁定写工具：
$env:MCP_AUTH_ALLOW_ANON = "1"
# 或显式传入：
py -3.12 -m src.mcp_server.server --transport http --port 8000 --token my-dev-token
```

`chat_ollama.py` 不发送 `Authorization` 头，因此用它时请保持 `MCP_AUTH_TOKEN` 未设置
（或设 `MCP_AUTH_ALLOW_ANON=1`）。

### 第 4 步 —— 启动 wikiAgent（终端 2）

```powershell
cd $WIKI
$env:PYTHONPATH = "src"
py -3.12 chat_ollama.py
```

应看到：

```text
[Connected to wikiRag MCP server]
[Connected to Ollama qwen2.5:7b]
```

然后在 `>` 提示符后输入问题，输入 `quit` 或 `exit` 结束。

一次成功的端到端运行如下：

```text
> Who is the music director of the Quebec Symphony Orchestra?

============================================================
Question:  Who is the music director of the Quebec Symphony Orchestra?
Answer:    The music director of the Quebec Symphony Orchestra is Fabien Gabel. [test-0-0]
Complete:  True
Iterations: 1
Eval Score: 0.880
Eval Baseline: 0.6
Guardrail Blocks: 0

--- Thoughts ---
  1. Decided: search for 'Music director of Quebec Symphony Orchestra'.

--- Verified Citations ---
  [test-0-0] HOUSTON (Jan. 23, 2018) – Fabien Gabel, music director of the Quebec Symphony Orchestra...
  [test-1371-0] Symphony Orchestra, to celebrate the re-opening ... (verified)
============================================================
```

### 第 5 步 —— 用完停止 Server

```powershell
Get-Process -Id (Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess | Stop-Process -Force
```

---

## 读懂输出

| 字段 | 含义 |
|---|---|
| **Answer** | 最终答案，行内引用真实文档 ID。 |
| **Complete** | TAO 循环是否到达终止状态。 |
| **Iterations** | 执行了多少次 思考 → 行动 → 观察 循环。 |
| **Eval Score** | 启发式证据质量分（0–1）：问题关键词重合度 + 检索文本长度。 |
| **Eval Baseline** | 作答所需的最低分（`EVAL_BASELINE`，默认 `0.60`）。 |
| **Guardrail Blocks** | 被输入/输出护栏拦截的次数。 |
| **Thoughts** | 每次迭代中 LLM 做出的决策（检索还是作答）。 |
| **Verified Citations** | 经 `get_doc` 确认真实存在的文档 ID，附来源信息。 |

### 证据不足时会发生什么

只有当 `eval_score >= eval_baseline` **且**至少一条引用通过核验时，Agent 才作答。
如果它先停下来（重复查询、达到 10 轮上限、或没有可核验引用），它会返回显式弃答，
而不是 `None` 或猜测：

```text
> who is Gregory Johnson?

Answer: I don't have enough information to answer "who is Gregory Johnson?".
        The available evidence is insufficient (the retrieved evidence scored
        0.400, below the required baseline of 0.60), so I won't guess.
Iterations: 2
Eval Score: 0.400
Eval Baseline: 0.6
```

用 `$env:EVAL_BASELINE = "0.1"` 降低门槛以更早作答；提高它则 grounding 更严格。

## TAO 循环如何工作

```text
think ──► act (MCP tool call) ──► observe (score evidence)
  ▲                                      │
  │        score < baseline / no citations
  └──────────────────────────────────────┘
                                         │ score ≥ baseline AND citations exist
                                         ▼
                                  verify (get_doc) ──► answer ──► END

repeated query / max iterations ──► "not enough information" answer
```

1. **Think** —— LLM 选择 `SEARCH:<query>` 或 `ANSWER`（没有任何证据时不允许作答）。
2. **Act** —— 通过 MCP 调用 `search_docs` 并记录结果。
3. **Observe** —— 解析真实 `document_id` 成为引用，并对证据打分。
4. **Verify** —— 通过 `get_doc` 确认每条被引文档存在；MCP 的 `isError` 响应视为失败。
5. **Answer** —— LLM 仅基于已验证证据写出有依据的答案。

## 配置

`chat_ollama.py` 硬编码了本地 MCP URL（`http://localhost:8000/mcp`）与 Ollama 模型
（`qwen2.5:7b`）；它只读取一个环境变量 `EVAL_BASELINE`。LangGraph 路径（`src/agent`）
读取下列环境变量（同名项已列在 `.env.example`；请设置在 shell 中 —— 不会自动加载
`.env`）：

| 变量 | 默认值 | 用途 |
|---|---|---|
| `EVAL_BASELINE` | `0.60` | 作答所需的最低证据分。 |
| `MAX_ITERATIONS` | `10` | TAO 循环上限。 |
| `SEARCH_TOP_K` | `5` | 每次 `search_docs` 返回的块数。 |
| `MCP_TIMEOUT_S` | `30` | 单次 MCP 调用超时。 |
| `WIKIRAG_MCP_URL` | `http://localhost:8000/mcp` | MCP 端点（LangGraph 路径）。 |
| `WIKIRAG_MCP_TRANSPORT` | `stdio` | `stdio` 或 `streamable_http`（LangGraph 路径）。 |
| `LLM_PROVIDER` | `ollama` | `ollama`、`openai` 或 `anthropic`（LangGraph 路径）。 |
| `LLM_MODEL` | `qwen2.5:7b` | 对话模型（LangGraph 路径）。 |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama 端点（LangGraph 路径）。 |
| `USE_LLM` | `false` | `true` 启用 LLM 思考/作答，否则规则式（LangGraph 路径）。 |
| `MCP_AUTH_TOKEN` | *未设置* | 服务端 bearer token；设置后客户端必须认证。 |
| `MCP_AUTH_ALLOW_ANON` | `0` | `1` 允许未认证只读访问。 |
| `HF_HUB_OFFLINE` | *未设置* | `1` 表示从缓存加载向量模型、不联网。 |

## 故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `ImportError: cannot import name 'get_langfuse' from 'tracing'` | 错误的 `tracing` 包在 `sys.path` 上胜出（另一个可编辑安装）。 | 设 `PYTHONPATH="$RAG\src"`，`cd $RAG`，用 `-m src.mcp_server.server` 启动。 |
| `POST /mcp ... 404 Not Found` | Server 未运行、URL 错误，或 8000 端口上有旧实例。 | 检查 `Get-NetTCPConnection -LocalPort 8000 -State Listen`；重启 Server。 |
| `GET /mcp` 返回 `406` | 正常 —— 该端点通过 `POST` 讲 JSON-RPC。 | 无需处理。 |
| `GET /health` 返回 `404` | Server 没有 `/health` 路由。 | 无害。 |
| `[Errno 10048] address already in use` | 其他进程占用 8000 端口。 | `Get-Process -Id (Get-NetTCPConnection -LocalPort 8000 -State Listen).OwningProcess \| Stop-Process -Force` |
| `Eval Score: 0.000`、无引用 | Server 不可达或检索结果为空。 | 确认 Server 在监听且 `search_docs` 有返回。 |
| Hugging Face `WinError 10060` | 无法联网下载向量模型。 | 用 `HF_HUB_OFFLINE=1` 走缓存，或预先下载一次。 |
| `[WARNING] Could not connect to Ollama` | Ollama 未运行或缺模型。 | `ollama serve`，然后 `ollama pull qwen2.5:7b`。 |
| 首次检索慢 | 向量模型正在加载。 | 预期；后续调用更快。 |
| 问题返回 "not enough information" | 答案不在索引中（数据覆盖问题）。 | 尝试被覆盖的问题，或在 wikiRag 中摄取/索引更多文档。 |

## 测试

静态测试套件（使用 mock 的 MCP 客户端，无需 Server）：

```powershell
cd $WIKI
$env:PYTHONPATH = "src"
py -3.12 -m pytest -q
# 47 passed
```

在线冒烟测试（需要快速开始中的 wikiRag Server + Ollama）：

```powershell
py -3.12 chat_ollama.py
> Who is the music director of the Quebec Symphony Orchestra?
```

wikiRag 仓库有自己的测试套件；在 `$RAG` 下用 `$env:PYTHONPATH="$RAG\src"` 与
`py -3.12 -m pytest -q` 运行。

## 实施阶段

见 `docs/PROJECT_PLAN.md` 的六阶段计划：

1. **阶段 1** —— 脚手架与 MCP 客户端
2. **阶段 2** —— LangGraph TAO 循环
3. **阶段 3** —— 护栏集成
4. **阶段 4** —— 可观测性与追踪
5. **阶段 5** —— 测试与 CI
6. **阶段 6** —— 文档

详细架构与组件图见 `docs/ARCHITECTURE.md`。

## 与 wikiRag 的关系

- **wikiRag** = 检索基础设施（索引、混合检索、MCP Server 暴露）。
- **wikiAgent** = 应用层（多步推理、工具编排、答案合成）。
- wikiAgent **消费** wikiRag 的 MCP Server，不重复实现检索逻辑。

## 局限与下一步

坦白列出，因为这些才是评审者首先该检查的部分：

- **证据打分为启发式，不是语义级。** `eval_score` 是问题关键词重合度加上检索文本
  长度。它是一个透明的 grounding 门禁，不是答案正确性模型。
- **引用核验只查存在性，不查支撑性。** `get_doc` 只能确认被引文档 ID 真实存在，
  不能逐句证明该文档确实支持这句话。
- **本地模型、上下文有限。** 默认通过 Ollama 使用 `qwen2.5:7b`，长链路多跳推理与
  大规模证据集会很快让循环吃紧。
- **覆盖面受索引限制。** 内置索引来自 `neural-bridge/rag-dataset-12000` 的测试
  分割；语料外问题会正确地返回“信息不足”而不是给答案。
- **未部署。** CLI 是本地运行（两个终端、localhost MCP + Ollama）。没有托管服务、
  除开发用 token 外的认证流程，也没有外部数据集上的基准。
- **下一步：** 语义/支撑级的引用校验、trace 中的工具级延迟与 token 成本指标、
  一套通过在线 MCP 路径（而非 mock）打分的留出评估集。

## 许可

MIT —— 见 [LICENSE](LICENSE)。