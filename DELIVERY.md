# 交付报告：工单补全长提示词的独立进程预填与 KV 交接

日期：2026-12-03　分支：`main`（工作区交付，未提交 commit——按约定仅在用户要求时提交）

## 1. 需求与交付对照

| 需求 | 交付 | 验证 |
|---|---|---|
| 长提示词先交给**独立进程**预填 | `app/prefill_server.py` 独立 FastAPI 服务，`POST /prefill/stream` 以 NDJSON 分批交付全部层 KV + 每批末位 logits + 终态 `done` | 本机以两个独立 uvicorn 进程运行（PID 分离、端口 8001/8000）；Compose 中为 `prefill` 与 `decode` 两个服务 |
| FastAPI + 固定权重 NumPy 小型因果注意力模型 | `app/api_server.py`、`app/prefill_server.py` 均为 FastAPI；`app/model.py` 纯 NumPy float64，2 层/4 头/d=64/MLP=128/词表 490，权重固化在 `app/weights/model_weights.npz`（种子 41，163,968 参数，sha256 `5bea10fb…0b940b`） | 权重加载/形状/哈希测试；两端与参考脚本共用同一 npz |
| 接收 token 序列、续写步数、预填等待上限 | `POST /complete` 入参 `tokens`、`max_new_tokens`(1..256)、`prefill_wait_ms`(0..60000)，另有 `text` 便捷入参、`batch_size` | pydantic 边界与 400/422 校验测试 |
| 预填分批交 KV，解码收到完整状态后生成 | 批次信封含 `layers[].k/v`（shape/dtype/base64）；`handoff_complete` 仅在收齐连续前缀且 `done` 校验通过后才进入 `greedy_decode` | 正常场景 21/21 批（163 token、bs=8） |
| 超时或传输断开：沿用连续前缀 KV，从首个缺位补算再续写 | `app/orchestrator.py` 截止时间 + 流 EOF/错误分支；`PrefixSink` 只接受 `start==cache.length` 的连续批；接手后用同一 batch 网格对 `tokens[k:]` 调 `prefill_chunks` | 超时场景 k=40 补算 7；断连场景 k=32 补算 15；单测覆盖 k=24 补算 16、k=0 全量补算 |
| 接手后迟到预填结果不能改动当前上下文 | 超时/断连即 `aclose()` 关闭上游流；sink 相位翻为 `takeover`，迟到/缺口批次一律拒绝并计数 `late_batches_ignored`；响应返回该计数 | `test_sink_rejects_late_batch_after_takeover`、`test_sink_rejects_gap_batch`；HTTP 延迟末段实测在 617ms 内返回（未等 1500ms 末批） |
| 返回实际复用/补算 token 数 | 响应字段 `reused_prompt_tokens`、`recomputed_prompt_tokens`（及 `prompt_tokens`、批次数、耗时），恒有 复用+补算=prompt | 全部场景与测试断言 |
| 续文与同模型单进程贪心一致 | 共享 `prefill_chunk`/`greedy_decode` 内核；KV 帧 bit-exact；参考 CLI `scripts/reference_greedy.py` | **52 个 pytest 全过**；HTTP 三场景与进程内参考逐 token 相等；独立 CLI 进程与 API 三场景逐 token 相等；32 组“分块 vs 一次性全前向”参数化比对全部相等 |
| Docker Compose 启动两端 + 正常交接/延迟末段 API 示例 | `Dockerfile`（同一镜像）、`docker-compose.yml`（prefill:8001 + decode:8000，健康检查 + `depends_on: service_healthy`）；`examples/curl_normal.sh`、`curl_delayed_tail.sh`（另附 `curl_disconnect.sh`）、`examples/requests/*.json`、`examples/demo_client.py` | Compose YAML 结构校验通过；三个 curl 脚本在本机双进程栈实测 exit 0 且响应正确；demo 客户端三场景 `MATCH` |
| 交付前核对改动并自测，写明成果/实测/未完成 | 本报告 + README；全套测试与端到端实测记录于下 | — |

## 2. 做成了什么

一个可运行的双端系统（约 2,500 行 Python/配置/测试）：

1. **固定权重 NumPy 因果模型**：token+位置嵌入、Pre-LN、多头因果注意力（含 KV 缓存）、tanh-GELU MLP、最终 LN、tied LM head；float64、单线程 BLAS、推理无随机数。
2. **预填端**：按 `batch_size` 分块预填，NDJSON 流式交付每批所有层 KV（原始 float64 字节 base64，bit-exact）与批末 logits，终态 `done` 带全序列末位 logits；内置三个演示/故障钩子：`interval_ms`（批间间隔）、`tail_delay_ms`（末段延迟）、`disconnect_after_batches`（发 N 批后静默断流）。
3. **解码/API 端**：`POST /complete` 接收规范 token 序列（也支持中文 `text` 经固定 490 字字符词表编码）；带总截止时间的流读取、连续前缀汇聚、三种终态（完整交接 / 超时接手 / 断连接手）、接手补算、共享贪心解码；返回复用/补算计数、批次数、忽略的迟到批数、分段耗时、续文 id 与文本、模型权重哈希。
4. **一致性工程**：分块预填与单 token 解码共用同一内核；序列化无损；接手补算对齐原批次网格；提供独立参考 CLI 与 52 项测试（含真实 HTTP 双服务集成）。
5. **交付与示例**：Dockerfile + docker-compose（两端、健康检查、端口绑定 `127.0.0.1`）、3 个 curl 脚本、3 份嵌入 token 的请求 JSON、一键 demo 客户端（自动比对参考）、本地双进程启动脚本、权重生成脚本、README。

## 3. 实测结果（本沙箱真实执行）

环境：Debian 12 (bookworm)、Python 3.11.2；无 Docker 二进制/守护进程、无 sudo；
在 `/workspace/.venv` 安装 numpy 2.2.6、fastapi 0.115.6、uvicorn[standard] 0.34.0、
httpx 0.28.1、pydantic 2.14.4、pytest 8.3.4、PyYAML 6.0.2（均为 wheels）。
数值线程固定为 1（`OMP/OPENBLAS/MKL_NUM_THREADS=1`）。

### 3.1 自动化测试

```
.venv/bin/python -m pytest tests -v
=> 52 passed, 2 warnings in ~3.4s
```

覆盖：

- 模型：权重与词表匹配、哈希；**8 种 prompt 长度 × 4 种 batch_size（1/4/8/16）
  共 32 组**分块贪心 vs 一次性全前向贪心 token 完全相同；163-token 工单 prompt
  同样相等；重复运行确定性；KV 形状/位置；codec bit-exact；越界 id 拒绝。
- 编排单元（脚本化假流 + 真实模型内核产信封）：完整交接精确匹配；
  3 批后第 4 批迟到 0.5s、等待上限 80ms → 超时接手 k=24/补算 16 且与参考一致；
  EOF 断连 k=32/补算 16；预填连接被拒 → k=0/全量补算；
  takeover 后迟到批次被拒且缓存不变；缺口批次被拒；响应计数字段完整。
- HTTP 集成（conftest 在守护线程中启动两个真实 uvicorn，随机端口，
  解码端经真实 HTTP/NDJSON 调预填端）：健康检查；163-token 正常交接与
  分块参考及一次性全前向参考均逐 token 相等；40-token 延迟末段
  （间隔 120ms、末批延迟 1500ms、上限 700ms）→ `takeover_timeout`，
  复用 32/补算 8/收到 4 批，总耗时 <1500ms，续文与参考相等；
  48-token 断连（发 4 批后断）→ `takeover_disconnect`，32/16，相等；
  `text` 入参路径；400/422 校验；上下文超长 400。

### 3.2 真实双进程端到端（`scripts/run_local_stack.sh`，:8001 预填 / :8000 解码）

`examples/demo_client.py` 三场景全部 `CONSISTENCY: MATCH ✅`（进程内同模型
参考逐 token 比对）：

| 场景 | status | 复用 | 补算 | 批次 | 决策耗时 | 总耗时 | 与单进程贪心 |
|---|---|---|---|---|---|---|---|
| 正常交接（163 token 长工单，24 步，等待上限 10000ms） | `handoff_complete` | 163 | 0 | 21/21 | 71 ms | 83 ms | 完全一致 |
| 延迟末段（47 token，间隔 100ms + 末批延迟 1500ms，上限 600ms） | `takeover_timeout` | 40 | 7 | 5/6 | 601 ms | 617 ms | 完全一致 |
| 传输断开（47 token，发 4 批后断流） | `takeover_disconnect` | 32 | 15 | 4/6 | 14 ms | 35 ms | 完全一致 |

三个交付的 curl 脚本（真实 `curl` + `python3 -m json.tool`）均 exit 0，
汇总响应同上表（curl 侧测得 total：75ms / 617ms / 39ms）；服务日志无
traceback/5xx（仅有预期的 simulated disconnect 警告与客户端断连取消日志）。

### 3.3 独立进程参考 CLI 交叉验证

```
scripts/reference_greedy.py --text "$(cat examples/workorder_prompt.txt)" \
    --steps 24 --batch-size 8 --json
```

CLI（独立 Python 进程）输出的 `continuation_token_ids` 与 `curl_normal.sh`
HTTP 响应**完全相等**，权重 sha 前缀同为 `5bea10fbc7a3b73b`；短提示的
延迟/断连两场景 CLI 参考与对应 API 响应也全部相等。

### 3.4 Docker 交付物校验

- `docker-compose.yml` 经 PyYAML 解析：含 `prefill`、`decode` 两服务，
  同一 build context/image，decode `depends_on prefill: service_healthy`，
  两端均有 Python urllib 健康检查与端口映射。
- `Dockerfile` 基于 `python:3.11-slim`，安装与自测一致的固定版本依赖，
  `COPY app`（含 `app/weights/model_weights.npz`），设 `PYTHONPATH=/app`
  与单线程 BLAS；compose 用不同 `command` 从同一镜像起两端。
- 全部 Python 文件 `compileall` 通过。

## 4. 未完成项 / 已知限制（如实说明）

1. **本沙箱没有 Docker**（无 `docker`/`docker compose` 二进制、无守护进程、
   无 sudo），因此**没有在本机实际执行 `docker compose up --build`**。
   Compose/Dockerfile 已按可运行标准编写并通过 YAML/静态校验，且容器内运行的
   uvicorn 命令与已实测通过的本机双进程方式完全相同（仅启动方式与网络名不同，
   代码通过 `PREFILL_BASE_URL` 适配）。在有 Docker 的环境执行
   `docker compose up --build` 即可复现；如构建期无法访问 PyPI 需配置内网镜像。
2. **模型是未训练的固定随机权重玩具模型**：续文是确定性的随机字符流
   （已选种子 41 避免单 token 死循环，但语义无意义、仍有局部重复）。
   本任务验证的是预填/交接机制与数值一致性，不是工单语言质量；替换真实模型时
   保持 KV 帧协议与 `orchestrator` 状态机即可。
3. **延迟末段示例是时间触发**：具体落在第几批取决于机器负载；示例参数留了
   较大余量（首批间隔 100ms、末批延迟 1500ms、上限 600ms），在本次环境稳定
   得到“前 5 批 40 token 到达、末批 7 token 补算”；测试中另用更保守的
   120ms/1500ms/700ms 参数断言了确定计数。任何环境下响应返回的
   `reused/recomputed` 都是实际值且二者之和恒等于 prompt 长度。
4. 服务为单 worker、无鉴权/TLS、无持久化（预填请求间无状态，KV 仅在单次
   请求生命周期内）；面向演示与自测，未做压测与多副本。
5. 未执行 git commit（用户未要求）；所有改动在工作区，`.venv/`、
   `.bootstrap/`、`__pycache__/`、`.pytest_cache/` 已由 `.gitignore` 忽略；
   自测产生的临时日志已在交付前清理（关键数字已固化在本报告）。

## 5. 复现实验命令

```bash
cd /workspace
# 方式 A：Docker（推荐，交付形态）
docker compose up --build -d
bash examples/curl_normal.sh
bash examples/curl_delayed_tail.sh
bash examples/curl_disconnect.sh

# 方式 B：本机双进程（本报告的实测方式）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest pyyaml
bash scripts/run_local_stack.sh &      # 或分两个终端运行
.venv/bin/python examples/demo_client.py
.venv/bin/python -m pytest tests -q

# 单进程参考
.venv/bin/python scripts/reference_greedy.py --steps 24
```
