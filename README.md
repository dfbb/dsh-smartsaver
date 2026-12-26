# dsh-smartsaver（DSH Adaptive Router）

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

`dsh-smartsaver` 是面向 **DeepSeek Harness (DSH)** 的本地单人自适应多模型路由系统。系统通过 **离线数据驱动特征发现与策略训练（Python）**、**本地低延迟控制面 Sidecar（FastAPI + SQLite WAL）** 以及 **零外部 DSH 依赖的独立 TypeScript 插件（`plugin/`）**，在严格守住任务成功率的前提下显著降低强模型推理成本，并内置 Prompt Cache 保护、Turn Pinning、跨模型家族上下文清洗与防小样本抖动的灰度熔断机制。

---

## 核心架构与实测指标

```text
DSH Host (TypeScript)
  └─ plugin/ (dsh-smartsaver 独立插件，仅依赖 yaml)
       ├─ Turn Gate / Packet Builder (≤4000 tok, 附件/超长 Fail-Closed)
       ├─ Turn Pinning & 跨家族推理块清洗 (Anthropic ↔ OpenAI/DeepSeek)
       ├─ SidecarClient (1500ms Fail-Safe -> 强锚点) ──▶ FastAPI Control Plane (127.0.0.1:18790)
       └─ TelemetryRingQueue (异步非阻塞回传)               ├─ Jev/Clef 单次在线分类 (≤1次/轮, Neon=0)
                                                            ├─ 缓存感知 PolicyEngine (纯本地 P95 < 1ms)
                                                            └─ SQLite WAL + RolloutController (20%→50%→100% / 熔断拉黑)
```

在 4 个公开基准融合数据集（**232 题 / 1,123 条规范样本**，四层分组防泄漏切分 `59 / 104 / 35 / 34`）上冻结的 `v1` 策略（`sparse_tree_1_2`，6 个冻结问题）：

| 评估维度 | 目标红线 | `v1` 实测结果 |
| :--- | :--- | :--- |
| 离线 Holdout 全量 (`n=34`) 成功率 / 降本 | 掉点 `<= 3.0 pp` / 降本 `>= 30%` | **`-1.76 pp`** / **`+53.1%`**（`$13.81` vs `$29.46`，含分类器） |
| 离线 Holdout 严格公共交集 (`n=21`) 成功率 / 降本 | 掉点 `<= 3.0 pp` / 降本 `>= 30%` | **`-2.86 pp`** / **`+84.3%`**（`$5.57` vs `$35.48`，含分类器） |
| 帕累托对比原版 `dsh-shift-router`（实跑 Judge） | 全面占优 | 全量 `+2.40 pp` / `+43.4%` 降本；交集 `+0.32 pp` / `+81.1%` 降本 |
| 控制面纯本地策略延迟 P95 | `<= 30 ms` | **`0.14–0.63 ms`** |
| 在线分类预算 | `Clef <= 1/turn`，`Neon = 0`，`<= 9` 问 | `Clef = 1/turn`，`Neon = 0`，`6` 问（均含 `"unclear"`） |
| `claude-opus-5-5` 思考开关缓存实测 | 保护 Prompt Cache | 保留签名块切换 `enabled -> disabled` 获 **`8159/8159`** 全额缓存命中 |

---

## 环境要求

- **Python:** `>= 3.14`（支持 `venv` 与 `pip`）
- **Node.js & 包管理器:** Node.js `>= 22.19.0`，`pnpm`（`plugin/pnpm-lock.yaml` 锁定依赖）
- **DSH 宿主版本（接入插件时）:** `>=0.2.0-rc.2 <0.2.2-alpha.2`
- **网络与 API 凭据:** 配置执行模型与 Cloudflare Clef 分类器对应的环境变量

---

## 安装步骤

### 1. 克隆仓库

```bash
git clone https://github.com/dfbb/dsh-smartsaver.git
cd dsh-smartsaver
```

### 2. 安装 Python 控制面与离线管线

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"
```

安装完成后，`.venv/bin/smartsaver-sidecar` 命令行入口即已就绪。

### 3. 安装并构建独立 TypeScript 插件 (`plugin/`)

```bash
pnpm --dir plugin install
pnpm --dir plugin run typecheck
pnpm --dir plugin run build
```

构建产物输出至 `plugin/dist/`（入口 `plugin/dist/index.js`，类型声明 `plugin/dist/index.d.ts`）。该插件不依赖任何外部 `dsh-shift-router` 或 `dsh-system1` 包，运行时仅依赖 `yaml`。

---

## 配置与环境变量

### 1. 模型配置文件 (`docs/config.yaml`)

Python 控制面与 TypeScript 插件同源读取 `docs/config.yaml`，自动解析 `${ENV_VAR}` 占位符，并将**决策分类模型 (`clef`)** 与**执行动作池**严格分离：

```yaml
# 可选字段 thinking: none（默认）或 max（仅 anthropic_message 生效）
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216

- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message

- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion

- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
```

### 2. 必需环境变量

运行前在 Shell 中导出以下 5 个环境变量（切勿将真实密钥写入仓库或提交至 Git）：

```bash
export DEEPSEEK_TOKEN="your-deepseek-token"
export CLAUDE_TOKEN="your-claude-gateway-token"
export GPT_TOKEN="your-gpt-gateway-token"
export CLOUDFLARE_AI_URL="https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/run"
export CLOUDFLARE_TOKEN="your-cloudflare-api-token"
```

### 3. 可选运行环境变量

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `DSH_SMARTSAVER_HOST` | `127.0.0.1` | Sidecar 监听地址 |
| `DSH_SMARTSAVER_PORT` | `18790` | Sidecar 监听端口 |
| `DSH_SMARTSAVER_CONFIG` | `docs/config.yaml` | 模型配置文件路径 |
| `DSH_SMARTSAVER_REGISTRY` | `data/registry` | 不可变策略包目录（至少包含一个如 `v1/` 的策略包） |
| `DSH_SMARTSAVER_DB` | `data/control_plane.sqlite` | SQLite WAL 状态与遥测数据库路径 |
| `DSH_SMARTSAVER_PRICING` | `data/pricing_table.json` | 模型单价表路径（USD / 1M tokens） |
| `DSH_SMARTSAVER_MAX_PACKET_TOKENS` | `4000` | 路由摘要包 Token 上限，超出则短路 Fail-Closed |
| `DSH_SMARTSAVER_THINKING_SWITCH_BREAKS_CACHE` | `false` | 控制 `thinking` 开关切换是否计为缓存击穿 |
| `DSH_SMARTSAVER_URL` | `http://127.0.0.1:18790` | TS 插件访问本地 Sidecar 的默认地址 |

---

## 快速使用

### 1. 启动本地控制面 Sidecar

> **注意：** `data/registry/` 与 `data/processed/` 已被 `.gitignore` 忽略。全新克隆仓库后，请先执行下方 [离线训练管线](#离线训练管线与-v10-验收p0--p5) 生成 `data/registry/v1/` 策略包（或放入已冻结的策略包目录），再启动 Sidecar。未提供 `active_state.json` 时，Sidecar 会自动以 `v1` 初始化 SQLite 状态表。

```bash
.venv/bin/smartsaver-sidecar \
  --host 127.0.0.1 \
  --port 18790 \
  --config docs/config.yaml \
  --registry data/registry \
  --db data/control_plane.sqlite
```

也可直接以模块方式启动：

```bash
.venv/bin/python -m control_plane.api.app --port 18790
```

#### 验证控制面接口

```bash
# 健康检查
curl -s http://127.0.0.1:18790/v1/health

# 查看当前灰度阶段、稳定/灰度版本与黑名单状态
curl -s http://127.0.0.1:18790/v1/status

# 测试单轮路由决策
curl -s -X POST http://127.0.0.1:18790/v1/route \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-session-1",
    "turn_id": "turn-1",
    "request_text": "Fix typo in README.md",
    "recent_visible_messages": [],
    "has_attachment": false
  }'
```

控制面提供 4 个 HTTP 接口（完整协议见 `data/schemas/control_plane_v1.schema.json`）：

- `POST /v1/route`：执行隐私脱敏、单次 Clef 分类、缓存感知策略推理与灰度分桶，返回选定动作与回退链
- `POST /v1/telemetry`：异步接收插件执行遥测并触发稳健熔断/灰度评估（返回 `202`）
- `GET /v1/health`：返回服务就绪状态、当前稳定版本与已加载策略包
- `GET /v1/status`：返回灰度阶段（`stable` / `canary_20` / `canary_50`）、黑名单版本及最近跃迁信息

### 2. 接入 DSH TypeScript 插件

构建 `plugin/` 后，可在 DSH 宿主中直接加载默认导出的 Cordis 插件（`name = "dsh-smartsaver"`），或通过工厂函数自定义选项：

```ts
import dshAdaptiveRouterPlugin, {
  createAdaptiveRouterPlugin,
} from "./plugin/dist/index.js";

// 方式 A：直接作为 DSH Cordis 插件模块注册
// 默认读取 <cwd>/docs/config.yaml 与 DSH_SMARTSAVER_URL (http://127.0.0.1:18790)
export default dshAdaptiveRouterPlugin;

// 方式 B：显式传入初始化参数
const plugin = createAdaptiveRouterPlugin({
  configPath: "/path/to/dsh-smartsaver/docs/config.yaml",
  sidecarUrl: "http://127.0.0.1:18790",
  sidecarTimeoutMs: 1500,          // 超时或控制面不可用自动 Fail-Safe 到强锚点
  maxPacketTokens: 4000,
  persistTurnPinsPath: "/tmp/dsh-smartsaver-pins.json", // 可选：跨重启持久化 Turn Pin
  thinkingSwitchBreaksCache: false,
  stripThinkingOnAnthropicDisable: false,
});
```

#### 会话内手动指定模型

插件在 DSH 中注册了 `/route-force` 命令，用于单会话手动锁定或恢复自动路由（手动锁定期间的遥测标记为 `manual_override`，不污染灰度质量与成本归因）：

```text
/route-force claude-opus-5-5:max     # 强制锁定强模型并开启 thinking
/route-force deepseek-flash          # 强制锁定轻量模型
/route-force anthropic/claude-sonnet-5-5
/route-force auto                    # 解除锁定，恢复自适应路由
```

---

## 离线训练管线与 v1.0 验收（P0 → P5）

如需从零复现完整数据抓取、问题发现、Clef 特征提取、策略训练与验收演练，请按以下顺序执行：

### P0：抓取 4 个基准并构建统一融合表与防泄漏切分

独立抓取/转换规范详见 [`benchmark-data/README.md`](benchmark-data/README.md)。一键抓取并融合（`--fetch-all` 默认每源硬上限 50 MiB，自动过滤镜像/沙盒/大语料）：

```bash
.venv/bin/python -m offline.ingest.pipeline \
  --fetch-all \
  --out-parquet data/processed/benchmark_results.parquet \
  --out-manifest data/dataset_split_manifest.json
```

### P1：生成发现集差异包与双强教师 + Clef 可靠性闸门

```bash
# 1. 仅从 discovery 切分提取强弱分歧样本包（严禁泄漏其他切分）
.venv/bin/python -m offline.discovery.packet \
  --parquet data/processed/benchmark_results.parquet \
  --manifest data/dataset_split_manifest.json \
  --out data/processed/p1_discovery_diff.json

# 2. 使用 offline/discovery/prompts/p1_neon_discovery.md 提示词模板通过 agy subagent (Neon)
#    基于 p1_discovery_diff.json 生成候选问并保存至 data/processed/raw_candidates.json

# 3. 执行双强教师 + Clef 标签可靠性闸门（仅在 discovery 抽样）
.venv/bin/python -m offline.discovery.reliability_gate \
  --candidates data/processed/raw_candidates.json \
  --parquet data/processed/benchmark_results.parquet \
  --manifest data/dataset_split_manifest.json \
  --config docs/config.yaml \
  --out data/processed/candidate_questions.json
```

### P2：批量提取 Clef 特征并冻结问题集 (`<= 9` 问)

```bash
.venv/bin/python -m offline.selection.selector \
  --results data/processed/benchmark_results.parquet \
  --manifest data/dataset_split_manifest.json \
  --candidates data/processed/candidate_questions.json \
  --config docs/config.yaml \
  --out-features data/processed/clef_features.parquet \
  --out-questions data/processed/questions.json \
  --max-questions 9
```

### P3：训练并冻结策略包 `v1` 与 Holdout 4 基线评估

```bash
# 1. 严格仅在 cv_train 上完成 4 策略族嵌套交叉验证并冻结不可变策略包
.venv/bin/python -m offline.policy.trainer \
  --freeze-bundle data/registry/v1 \
  --results data/processed/benchmark_results.parquet \
  --features data/processed/clef_features.parquet \
  --manifest data/dataset_split_manifest.json \
  --questions data/processed/questions.json

# 2. 在 frozen_milestone_holdout 上生成 4 基线对照报告（含 Bootstrap 95% CI）
.venv/bin/python -m offline.policy.baselines \
  --bundle data/registry/v1 \
  --split frozen_milestone_holdout \
  --out data/processed/p3_baseline_report.md
```

### P5：端到端验收演练与 3-Repeat 受控任务回放

`offline.replay.acceptance_runner` 串联 5 个阶段：正循环自动进化（`auto_gate_val` 门禁 + `20%→50%→100%` 灰度晋级）、故障注入熔断回滚与 SHA-256 拉黑、离线 Holdout 终测、24 题 3-Repeat 受控多轮回放以及工程红线核验。

```bash
# 模式 1：快速合成夹具干跑（零外部 API 调用，用于 CI / 本地冒烟）
.venv/bin/python -W error -m offline.replay.acceptance_runner \
  --dry-run-fixtures \
  --out data/processed/dry_run_acceptance.md

# 模式 2：真实工作区 Stage 1-3 + 离线模拟 Stage 4（零外部 API 费用；报告标注 [SIMULATED_MOCK_REPLAY] 且退出码为 1）
.venv/bin/python -W error -m offline.replay.acceptance_runner \
  --workspace . \
  --out data/processed/v1_acceptance_report.md \
  --mock-replay

# 模式 3：完整真实上线结项验收（默认启用 --live-replay，调用 docs/config.yaml 真实 API 跑满 24 题 × 3 repeats × 5 臂）
.venv/bin/python -W error -m offline.replay.acceptance_runner \
  --workspace . \
  --out data/processed/v1_acceptance_report.md
```

> **提示：** 线上长期运行后的误路由挖掘与自动进化门禁位于 `offline/evolution/misroute_miner.py`、`offline/evolution/gate.py` 与 `offline/evolution/prompts/p5_neon_evolution.md`。改写既有问题语义时请使用新的版本化问题 ID（如 `q_foo_v2`）或通过 `out_features_pq` 隔离特征文件，以防影响已冻结的 `frozen_milestone_holdout` 特征列。

---

## 运行测试

```bash
# Python 全量测试（严格零警告模式，当前 157 passed）
.venv/bin/pytest tests/ -W error -v

# TypeScript 类型检查、构建与全量单测（当前 5 files / 51 passed）
pnpm --dir plugin run typecheck
pnpm --dir plugin run build
pnpm --dir plugin test
```

---

## 目录结构

```text
dsh-smartsaver/
├── benchmark-data/                 # 4 个独立基准数据源抓取与标准化适配器
│   ├── terminal-bench-4.1/
│   ├── maxxbench/
│   ├── search-swe/
│   ├── terminal-tasks-open/
│   └── README.md
├── control_plane/                  # 本地 FastAPI 控制面 Sidecar
│   ├── api/                        # HTTP 路由 (/v1/route, /v1/telemetry, /v1/health, /v1/status) 与 CLI
│   ├── config_loader/              # docs/config.yaml 解析与环境变量展开
│   ├── jev_client/                 # Cloudflare Clef 单次分类客户端与问题定义
│   ├── policy_engine/              # 缓存感知策略推理与不可变策略包加载
│   ├── privacy/                    # 敏感凭证/密钥正则脱敏器
│   ├── rollout/                    # 单会话粘性分桶、灰度晋级与稳健熔断回滚
│   └── storage/                    # SQLite WAL 持久化与版本黑名单
├── offline/                        # 离线训练、自动进化与回放验收管线
│   ├── ingest/                     # P0 统一 Schema、下载护栏与四层切分融合
│   ├── discovery/                  # P1 差异包、Neon 模板与标签可靠性闸门
│   ├── selection/                  # P2 Clef 批量特征提取、共线性剪枝与问题冻结
│   ├── policy/                     # P3 多策略族嵌套 CV 训练与 4 基线评估
│   ├── evolution/                  # P5 误路由挖掘、防泄漏门禁与 Neon 进化模板
│   └── replay/                     # P5 多协议执行器、3-Repeat 回放与 v1.0 验收脚本
├── plugin/                         # 独立零外部依赖 DSH TypeScript 插件
│   ├── src/
│   │   ├── config/                 # 同构 config.yaml 加载器
│   │   ├── interceptor/            # Turn Gate、手动覆盖与摘要包黑名单
│   │   ├── router_client/          # 1500ms Fail-Safe Sidecar 客户端
│   │   ├── execution/              # Turn Pinning、前缀稳定性守卫、跨家族清洗与回退执行器
│   │   ├── telemetry/              # 非阻塞环形遥测队列
│   │   └── index.ts                # DSH Cordis 插件入口与 /route-force 命令
│   └── tests/                      # Vitest 单元测试与端到端测试
├── data/                           # 静态配置、Schema、切分清单与受控回放题集
│   ├── pricing_table.json
│   ├── model_mapping.json
│   ├── dataset_split_manifest.json
│   ├── replay_tasks/tasks.jsonl    # 24 道多轮可验证编码/终端任务
│   └── schemas/control_plane_v1.schema.json
├── docs/                           # 配置文件、设计规范与三阶段实现计划
│   ├── config.yaml
│   └── superpowers/
├── tests/                          # Python 单元测试与集成测试
└── pyproject.toml
```

---

## 参考文档

- 架构与设计规范：[`docs/superpowers/specs/2026-12-01-dsh-adaptive-router-design.md`](docs/superpowers/specs/2026-12-01-dsh-adaptive-router-design.md)
- 基准数据适配器说明：[`benchmark-data/README.md`](benchmark-data/README.md)
- 控制面 JSON Schema 契约：[`data/schemas/control_plane_v1.schema.json`](data/schemas/control_plane_v1.schema.json)
