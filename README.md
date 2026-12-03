# 工单补全 · 预填交接系统（FastAPI + 固定权重 NumPy 因果注意力）

长工单提示词交给**独立预填进程**分批计算并流式交付 KV；解码进程收齐完整状态后用
同一固定权重的小型因果注意力模型做贪心续写。**只有确认本次预填使用的权重与解码端
实际加载的权重一致（sha256 摘要核对通过），才会复用任何 KV/logits**。权重不符、或
接手时仍无法确认一致性时，解码端丢弃全部远端状态，用**自身权重从头预填**整个提示词，
续文与解码端单进程贪心生成逐 token 一致。等待预填超过上限、或传输断开时，解码进程
沿用已**核对一致**的连续前缀 KV，从**首个缺位**补算提示词，再继续贪心生成；接手后
迟到的预填结果一律不得改动当前上下文。接口如实返回**实际复用 / 补算的提示词
token 数**以及权重核对/回退原因。

## 权重版本交接保护（本次修复核心）

- 预填端在 NDJSON 流的**首帧 `meta`** 上报其进程启动时实际读入权重的 sha256，并在
  每个 `batch`/`done` 帧上重复同一摘要；摘要在**模型加载时冻结**，运行期间替换磁盘
  文件不会改变已加载实例的报告（`/healthz` 与 `/complete` 均如实返回实际读入摘要）。
- 解码端在应用任何 KV/logits 前先核对摘要：
  - **同版（摘要相等且为合法 64 位十六进制）**：收齐即全量复用（`handoff_complete`，
    复用 = 全部 prompt、补算 = 0）；等待超时或断流则沿用**已核对的连续前缀**，从首个
    缺位补算（`takeover_timeout` / `takeover_disconnect`）。
  - **错版（合法但不同的摘要，含流中途换权）**：立即停止复用，丢弃已收的全部远端
    KV/logits（含此前已入缓存的前缀），用解码端权重从头预填；
    `fallback_reason="weights_mismatch"`、`reused=0`、`recomputed=prompt`。
  - **无法确认（摘要缺失/非法，或 `done` 无法自证）**：不接受交接，从头预填；
    `fallback_reason="weights_unconfirmed"`。
- 续文恒等于用**解码端权重**做单进程贪心生成的结果（测试与端到端实测均逐 token 校验）。
- 请求体格式、三个 `status` 取值与预填等待上限（0..60000ms）均保持不变；新增的是
  响应字段（向后兼容的附加字段）。


## 架构

```
                         Docker Compose  两个端（同一镜像，两个命令）
 ┌───────────────────────────────┐        ┌───────────────────────────────┐
 │  decode 端  (FastAPI :8000)   │        │  prefill 端 (FastAPI :8001)   │
 │  POST /complete                │  NDJSON│  POST /prefill/stream         │
 │  - 校验 tokens/步数/等待上限   │ ─────► │  - 加载固定 weights.npz       │
 │  - 编排预填流 + 截止时间       │  KV 批 │  - 按 batch_size 分块 prefill │
 │  - 汇聚连续前缀 KV (PrefixSink)│ ◄───── │  - 每批 {layers:[K,V],        │
 │  - 超时/断连 → 接手补算        │  帧     │    tail_logits} + done       │
 │  - 共享 greedy_decode 续写     │        │  - 故障钩子: 延迟末段/断流    │
 └───────────────┬───────────────┘        └───────────────────────────────┘
                 │ 响应 JSON: status / reused_prompt_tokens /
                 │ recomputed_prompt_tokens / continuation_token_ids / text
                 ▼
        调用方（curl / examples/demo_client.py）
```

关键实现点：

- `app/model.py`：纯 NumPy float64、2 层 / 4 头 / d=64 / MLP=128、词表 490、
   tied LM head 的因果注意力模型。所有路径（预填分块、接手补算、每个解码步、
  单进程参考）都调用同一个 `CausalLM.prefill_chunk` 内核；KV 缓存按绝对位置
  预分配。
- KV / logits 用原始 float64 字节 + base64 封装（`app/kv_codec.py`），
  **无损、无 cast**，跨进程收到的前缀 KV 与预填进程缓存逐字节相同。
- `app/orchestrator.py`：状态机 + `PrefixSink` + **权重版本闸门**。只有摘要核对一致的
  批次才在 `start == cache.length`（连续）且会话处于 `streaming` 阶段时入缓存；摘要不符
  /无法确认时整段远端状态都不入缓存；超时/EOF/错误即关闭上游流并把 sink 置为
  `takeover`，此后任何迟到批次都被计数忽略（并有单测覆盖）。
- 接手补算按与预填相同的 `batch_size` 网格对 `tokens[k:]` 分块
  （`k` 为已收连续前缀长度 = 首个缺位），因此补算的后缀 KV/logits 与预填
  进程原计划的对应批次同形同核；权重无法确认或不符时 `k=0`，全量从头预填。
- `app/model.py`：权重 sha256 在 `CausalLM.load` 时计算并冻结，磁盘文件随后被替换也
  不影响已加载实例 `weights_sha256()` 的返回（始终是实际读入字节的摘要）。

## 目录

```
app/
  model.py             # 固定权重 NumPy 因果模型、KV 缓存、贪心解码（权重摘要加载即冻结）
  tokenizer.py          # 固定字符词表（490），text 便捷入参
  kv_codec.py           # ndarray <-> base64 帧（bit-exact）
  schemas.py            # /complete 与 /prefill/stream 的 pydantic 契约
  prefill_server.py     # 预填端 FastAPI：meta+NDJSON 分批 KV + 故障钩子
  prefill_client.py     # 解码端使用的 NDJSON 流式客户端
  orchestrator.py       # 权重版本闸门 + 交接/超时/断连接手状态机与计数
  api_server.py         # 解码端 FastAPI：POST /complete
  config.py             # 路径、PREFILL_BASE_URL、边界
  weights/model_weights.npz      # 提交的固定权重（种子 41，163,968 参数，v1）
  weights/model_weights_v2.npz   # 同形状/同 dtype 的第二版权重（种子 73），仅用于错版交接演示/测试
scripts/
  build_weights.py      # 由固定种子生成 weights.npz（--seed/--out 可造第二版）
  reference_greedy.py  # 同模型单进程贪心参考（CLI，一致性 oracle）
  run_local_stack.sh    # 无 Docker 时以两个本机 uvicorn 进程启动两端
examples/
  requests/*.json       # 已嵌入 token 序列的示例请求（含 mixed_version.json）
  curl_normal.sh        # 示例 1：正常交接
  curl_delayed_tail.sh  # 示例 2：延迟末段 → 超时接手
  curl_disconnect.sh    # 示例 3：同版断流 → 连续前缀接手
  curl_mixed_version.sh # 示例 4：错版交接 → 权重闸门拦截、全量从头预填
  demo_client.py        # 三场景端到端演示 + 与单进程参考逐 token 比对
  make_requests.py      # 重新生成 examples/requests
tests/                  # 63 个测试（内核一致性 / 编排单元 / 真实双 HTTP 集成 / 错版交接）
Dockerfile              # 同一镜像，compose 用不同 command 起两端
docker-compose.yml      # prefill + decode 两端（默认）；--profile mixed 起错版演示对
requirements.txt
DELIVERY.md             # 交付报告：做成了什么、实测结果、未完成项
```

## 快速开始（Docker Compose，推荐）

需要 Docker Engine + Compose v2。

```bash
cd /workspace
docker compose up --build -d
docker compose ps                      # 两端均应为 healthy
curl -sS http://127.0.0.1:8000/healthz | python3 -m json.tool
```

运行两个规定的 API 示例（另附断连、错版示例）：

```bash
bash examples/curl_normal.sh           # 正常交接：163/163 复用，0 补算
bash examples/curl_delayed_tail.sh     # 延迟末段：超时接手，40 复用 / 7 补算
bash examples/curl_disconnect.sh       # 同版断流：32 复用 / 15 补算

# 错版交接（需要额外的 mixed profile，见下节）：
docker compose --profile mixed up --build -d
bash examples/curl_mixed_version.sh    # 权重不符：0 复用 / 47 全量从头预填
```

或运行带自动一致性校验的演示客户端（在宿主机建任意 Python 3.11 环境并
`pip install httpx numpy`，或使用仓库 `.venv`）：

```bash
.venv/bin/python examples/demo_client.py
# 也可指定地址：BASE_URL=http://localhost:8000 .venv/bin/python examples/demo_client.py
```

停止：`docker compose down`。

### 无 Docker 的本机双进程自测

```bash
python3 -m venv .venv   # 若系统缺少 ensurepip，可用 get-pip.py 引导
.venv/bin/pip install -r requirements.txt pytest pyyaml
bash scripts/run_local_stack.sh        # 预填 :8001，解码 :8000（两个独立进程）
# 另一个终端：
.venv/bin/python examples/demo_client.py
```

## API 契约

### `POST /complete`（解码端，:8000）

请求体：

| 字段 | 类型 | 说明 |
|---|---|---|
| `tokens` | `int[]` | **提示词 token 序列（规范输入）**，id ∈ `[0,490)`，非空 |
| `text` | `string` | 可选；用固定字符分词器编码为 `tokens`（与 `tokens` 二选一） |
| `max_new_tokens` | int, 1..256 | **续写步数**，默认 32 |
| `prefill_wait_ms` | number, 0..60000 | **预填等待上限（毫秒）**，默认 1000 |
| `batch_size` | int, 1..128 | 预填 KV 批次大小，默认 8 |
| `eos_token_id` | int? | 可选停止 id；默认不提前停止，写满步数 |
| `request_id` | string? | 可选，缺省自动生成 |
| `prefill_options` | object? | 演示/故障钩子：`interval_ms`、`tail_delay_ms`、`disconnect_after_batches` |

响应（关键字段）：

```json
{
  "request_id": "example-delayed-tail",
  "status": "takeover_timeout",
  "status_message": "等待完整预填状态超过上限，已沿用已核对权重一致的连续前缀 KV，从首个缺位补算提示词后续写。",
  "prompt_tokens": 47,
  "reused_prompt_tokens": 40,
  "recomputed_prompt_tokens": 7,
  "batches_received": 5,
  "batches_expected": 6,
  "late_batches_ignored": 0,
  "unverified_batches_ignored": 0,
  "weights_verified": true,
  "weights_reused": true,
  "fallback_reason": "wait_timeout",
  "decode_weights_sha256": "5bea10fbc7a3b73b",
  "prefill_weights_sha256": "5bea10fbc7a3b73b",
  "prefill_wait_cap_ms": 600.0,
  "decision_elapsed_ms": 601.0,
  "total_elapsed_ms": 617.0,
  "max_new_tokens": 24,
  "continuation_token_ids": [335, 268, "..."],
  "continuation_text": "变%螺停项停项…",
  "prefill_error": null,
  "model": {"name": "tiny-causal-attn-numpy", "vocab_size": 490, "weights_sha256": "5bea10fbc7a3b73b…"}
}
```

权重版本相关字段（本次新增，均为附加字段，不改变请求格式与 `status` 取值）：

| 字段 | 说明 |
|---|---|
| `weights_verified` | 是否已确认预填流摘要与解码端实际加载权重一致 |
| `weights_reused` | 是否真正复用了远端 KV/logits（仅摘要核对通过才可能为 `true`） |
| `fallback_reason` | 回退原因：`weights_mismatch` / `weights_unconfirmed` / `wait_timeout` / `stream_disconnect`，完整交接时为 `null` |
| `decode_weights_sha256` | 解码端实际读入权重的 sha256 前 16 位（加载即冻结） |
| `prefill_weights_sha256` | 预填流自报权重摘要前 16 位（无法确认时为 `null`） |
| `unverified_batches_ignored` | 摘要确认前收到、从未入缓存的批次数 |

`status` 取值（保持不变）：

- `handoff_complete`：等待上限内收到 `done`、摘要一致且连续前缀覆盖全部 prompt
  → `reused_prompt_tokens == prompt_tokens`，`recomputed_prompt_tokens == 0`；
- `takeover_timeout`：到达等待上限仍未收齐 → 同版则复用已核对连续前缀 `k`、补算
  `T-k`；权重未确认/不符则 `k=0`、全量补算；
- `takeover_disconnect`：流 EOF / HTTP 错误 / 预填 error 信封 / **权重摘要不符或
  无法确认** → 同版按连续前缀接手，否则全量从头预填。

计数恒满足 `reused_prompt_tokens + recomputed_prompt_tokens == prompt_tokens`
（当全部批次到齐但 `done` 丢失时，可用末批 `tail_logits` 直接续写，此时
补算为 0；该路径同样要求摘要已核对一致）。

### `POST /prefill/stream`（预填端，:8001，内部协议）

请求：`{request_id, tokens, batch_size, interval_ms, tail_delay_ms,
disconnect_after_batches}`。响应为 `application/x-ndjson`，每行一个信封。
首帧为 `meta`，声明该预填进程**实际加载**的权重摘要；其后每个 `batch`/`done`
帧都重复同一 `weights_sha256`：

```json
{"type":"meta","request_id":"…","model_name":"tiny-causal-attn-numpy","weights_sha256":"<64 hex>"}
{"type":"batch","seq":0,"start":0,"end":8,"weights_sha256":"<64 hex>","layers":[{"layer":0,"k":{"shape":[8,4,16],"dtype":"float64","data":"<base64>"},"v":{…}},…],"tail_logits":{"shape":[490],"dtype":"float64","data":"…"}}
{"type":"done","prompt_len":163,"num_batches":21,"weights_sha256":"<64 hex>","last_logits":{…},"elapsed_ms":12.3}
```

## 一致性如何保证

1. 权重摘要在**加载时计算并冻结**：每个进程只信任自己 `CausalLM.load` 读入字节的
   sha256；磁盘文件运行期被替换，已加载实例仍报告原摘要（`/healthz`、`/complete`、
   预填流帧三处一致）。
2. 只有摘要**核对一致**的远端 KV/logits 才会入缓存；任何错版/无法确认的帧都被拦截，
   并改用解码端自身权重从头预填，因此续文只取决于解码端实际加载的权重。
3. 预填批次 KV 是 `prefill_chunk` 内核的直接产物，序列化 bit-exact；解码端
   把核对一致的 KV 原样写入同构 `KVCache`。
4. 正常交接使用预填 `done` 的末位 logits；接手补算严格沿用同一 `batch_size`
   网格与同一内核；续写循环是共享的 `greedy_decode`（每个新 token 也是一次
   单 token `prefill_chunk`）。
5. 自测覆盖：分块（batch 1/4/8/16）与一次性全前向在 8 种 prompt 长度上
   贪心 token 完全相同；真实 HTTP 三场景与单进程参考逐 token 相等；错版交接下
   续文等于解码端单进程贪心且不同于预填端权重的结果；独立 CLI 进程与 API 响应也
   逐 token 相等。

> 说明：该模型是**未训练的固定随机权重玩具模型**，作用是验证分布式预填/交接
> 机制与数值一致性；`continuation_text` 是确定性的随机字符流（偶有重复），
> 不代表真实工单语言质量。接入真实模型时只需替换 `app/model.py` 的权重与
> 内核、保持 KV 帧协议（含 `meta` 摘要）与编排状态机不变。

## 测试

```bash
.venv/bin/python -m pytest tests -v
```

63 个测试：模型内核与分块等价（32 项参数化）、编解码 bit-exact、编排状态机
（完整交接 / 超时 / 断连 / 预填不可达 / 迟到批次与缺口拒绝 / **权重错版与无法确认
的全量回退 / 流中途换权丢弃已收前缀 / 摘要加载即冻结**）、以及真实 uvicorn 上的
HTTP 集成（同版三场景计数 + 一致性 + 参数校验，和**错版两端真实 HTTP 全量回退**）。

重新生成固定权重（默认种子 41，与提交文件逐字节一致）：

```bash
.venv/bin/python scripts/build_weights.py
```

生成同形状/同 dtype 的第二版权重（用于错版交接演示与测试）：

```bash
.venv/bin/python scripts/build_weights.py --seed 73 --out app/weights/model_weights_v2.npz
```

## Docker Compose：同版与错版两套栈

默认 `docker compose up --build` 启动的 `preffill`(8001)/`decode`(8000) 两端加载同一
版权重。错版演示通过可选 profile 额外启动一对服务（不影响默认栈）：

```bash
# 1) 先准备第二版权重（compose 用只读卷把它挂进 prefill-v2 容器）
.venv/bin/python scripts/build_weights.py --seed 73 --out app/weights/model_weights_v2.npz

# 2) 启动错版演示对（prefill-v2:宿主 8002；decode-mixed:宿主 8003，自身仍是 v1）
docker compose --profile mixed up --build -d
docker compose ps

# 3) 观察两端摘要：decode-mixed=5bea10fb…，prefill-v2=b22e6cbc…
curl -s http://127.0.0.1:8003/healthz | python3 -m json.tool
curl -s http://127.0.0.1:8002/healthz | python3 -m json.tool

# 4) 错版交接：权重闸门拦截，0 复用、全量从头预填
bash examples/curl_mixed_version.sh

# 关闭错版演示对
docker compose --profile mixed down
```

无 Docker 时可用两个本机进程等价复现：

```bash
MODEL_WEIGHTS=$PWD/app/weights/model_weights_v2.npz \
  .venv/bin/python -m uvicorn app.prefill_server:app --port 8002 &
PREFILL_BASE_URL=http://127.0.0.1:8002 \
  .venv/bin/python -m uvicorn app.api_server:app --port 8003 &
bash examples/curl_mixed_version.sh http://127.0.0.1:8003
```

## 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `PREFILL_BASE_URL` | `http://prefill:8001`（容器）/ 本机脚本设为 `http://127.0.0.1:8001` | 解码端访问预填端 |
| `MODEL_WEIGHTS` | `app/weights/model_weights.npz` | 权重文件路径（`prefill-v2` 容器覆盖为挂载的 v2 文件） |
| `OMP/OPENBLAS/MKL_NUM_THREADS` | `1`（Dockerfile/启动脚本已设） | 确定性数值 |
