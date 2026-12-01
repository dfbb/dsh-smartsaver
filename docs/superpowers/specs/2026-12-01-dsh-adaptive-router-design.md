# DSH Adaptive Router (`dsh-smartsaver`) 一页执行计划与完整技术设计

> 日期：2026-12-01（v2：已按 `docs/choose.pdf` Flexport 原文、`docs/config.yaml` 与 Prompt Cache 命中率控制完成全面核查修订）  
> 仓库地址：https://github.com/dfbb/dsh-smartsaver  
> 状态：已批准（2026-12-01）  
> 目标周期：6 周单期交付（W1–W6，完整覆盖 P0–P5）  
> 部署形态：本机单人 Sidecar（`127.0.0.1`）+ 完全独立重写的 DSH 插件（零外部插件依赖）

---

## 第一部分：升级版一页执行计划

### 1. 项目目标

以 `dsh-shift-router` 与 `dsh-system1` 为本地参考设计，借鉴 Flexport Forge 能力路由方法论（`docs/choose.pdf`），**完全独立重写**一套零外部插件依赖的 **DSH Adaptive Router（`dsh-smartsaver`）**：采用 **本机 Python FastAPI 控制面 + 极薄独立 DSH 插件** 架构，以多基准数据驱动、离线 `agy` subagent（Neon）发现能力问题、在线可配置 Jev 协议模型（缺省 Cloudflare Clef）单次分类，并结合 **Prompt Cache 命中率控制**，在 `docs/config.yaml` 定义的多模型与 `thinking` 档位池（当前含 `deepseek-flash` 及 `claude-opus-5-5` / `claude-fable-5-2` / `claude-sonnet-5-5` / `gpt-6.2-astra` / `gpt-6.2-sol`，并支持扩展 `Neon` / `Kimi 3.1` / `GLM 5.4`）间做成本敏感多维路由，在保持成功率与缓存命中率的前提下压降单成功任务总成本（含分类器开销），并建立全自动灰度与熔断回滚闭环。

### 2. 核心流程

**离线：数据融合、可靠性检验、问题筛选与策略冻结（Python Pipeline + `agy` subagent）**

```
第一批 4 大基准（仅下载任务描述 + 逐题评分文件，共 232 题）
    → 统一 Schema + 同源家族分组四层切分（discovery / cv_train / auto_gate_val / frozen_milestone_holdout）
    → 调用 agy subagent (Neon) 仅分析 discovery 集跨模型成败差异
    → 生成 30～60 个含 "unclear" 选项的 Jev/Clef 兼容候选问题
    → Label Reliability Gate（强模型标注一致率 + Clef 复现准确率先验校验，剔除噪声问题）
    → 默认 Clef 批量分类全部任务 → 共线性去重、消融与分组嵌套交叉验证
    → 筛选最优 ≤9 问（questions.json，在线必须原样全量发问）
    → 对比极简 1-2 问决策树 / 浅层树 / 跨源平滑 KNN / 逻辑回归 → 冻结策略（routing_policy.json + 确定性复现单测）
    → frozen_milestone_holdout 严格公共交集 + 全量四基线离线对照验真（含分类器成本与 Bootstrap 95% CI）
```

**在线：每轮路由、Fail-Closed 护栏、Prompt Cache 控制与自动进化（独立 DSH 插件 + 本机 Sidecar）**

```
DSH 用户轮次请求（仅含 Request Text + Last Two Visible Messages + Loaded Skill Prefix；严禁 Tool Output / Attachments / Hidden Messages / Reasoning）
    ├─ 用户 Manual Override → 直接遵循用户指定模型（会话内持久化）
    ├─ 含附件 / Packet 触发截断（Clipped Packet） → Fail-Closed 直接路由最强锚点（跳过分类器）
    └─ 独立重写 DSH 插件（每用户轮次触发 1 次，短超时 1500ms + 故障静默降级）
        → 本机 Python 控制面（127.0.0.1，POST /v1/route）
            ├─ 会话哈希分桶（Stable / Canary 20%→50%→100%，保护会话内策略一致）
            ├─ 单次调用配置 Jev 协议模型（缺省 Clef），原样回答全部 ≤9 问（含 unclear；缺问/非法格式 Fail-Closed 走强模型；在线 Neon = 0）
            └─ 结合冷/热 Cache 成本差、热缓存降级抑制（>16K tokens）与切换迟滞（Δ_switch）执行原生 sklearn 策略推理
               → 返回最优 (model, thinking) + 排序 Fallback Chain
        → 插件 Turn Pinning（executor 启动前持久化锁定当前轮次）+ 跨供应商私有 Reasoning 清洗（同供应商保持字节前缀不变）
        → 执行（多档 fallback / 指数退避 / 失败升级；工具与审批权限不随路由改变）
        → 异步上报隐式遥测（含 classifier_cost_usd、cache_hit_ratio、cache_break_count、e2e_latency_ms → SQLite WAL）
        → 实时稳健熔断回滚 + 定时触发 agy subagent (Neon) 误路由分析与自动回归晋级
```

### 3. 第一批 P0 离线数据集清单（硬约束：仅下载任务描述与逐题评分文件）

| Benchmark | 题目数量 | 优先级 | 来源 / 仓库 | 独立抓取与转换目录（`benchmark-data/`） | P0 下载边界 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| Terminal-Bench 4.1 | 66 | P0 | [Terminal-Bench](https://github.com/harbor-framework/terminal-bench) / [Harbor Hub](https://hub.harborframework.com/) | `benchmark-data/terminal-bench-4.1/{download.py, convert.py}` | 仅任务描述文本 + 逐模型逐题评分/token/耗时/失败类型记录 |
| MaxxBench | 89 | P0 | [MaxxBench](https://unlap.ai/maxxbench/) / [unlap-labs/maxxbench](https://github.com/unlap-labs/maxxbench) | `benchmark-data/maxxbench/{download.py, convert.py}` | 仅微调后任务描述 + 逐模型逐题评分/轨迹 token 统计 |
| Search-SWE | 47 | P0 | [VectorSpaceLab/Search-SWE](https://github.com/VectorSpaceLab/Search-SWE) | `benchmark-data/search-swe/{download.py, convert.py}` | 仅任务描述 + 逐题评分文件（**明确跳过**检索语料与 Docker 镜像） |
| Terminal Tasks Open | 30 | P0 | [Vetto / Harbor 生态](https://vetto.ai) | `benchmark-data/terminal-tasks-open/{download.py, convert.py}` | 仅任务描述 + 逐题评分记录 |
| **合计** | **232** | **P0** | — | **每数据源独立脚本，统一输出标准化 JSONL 至 `data/raw/normalized/`** | **严禁下载容器镜像、沙盒资产与大规模语料，P0 不重跑基准** |

### 4. 执行任务、开源参考与复用、排期及阶段门禁（合并视图）

> **负责人角色说明（`【设计拍板】` 暂按 4 个职责角色落位，本机单人开发模式下可由同一人兼任并按模块签收，团队扩展时可替换实名）：**  
> `项目 Owner`（总验收、红线与基线拍板）、`数据/评测 Owner`（基准导入、分组隔离集与对照评测）、`算法/路由 Owner`（`agy` subagent 发现、可靠性门禁、Jev/Clef 筛选、策略训练与控制面）、`DSH 插件 Owner`（参考代码研读、独立插件重写、缓存守卫、遥测与联调）。

| 阶段 | 时间节点 | 负责人 | 开源项目复用 / 参考方式 | 核心执行任务与交付物 | 进入条件（Entry） | 退出条件（Exit） |
| :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **P0** | **W1** (D1–D5) | `数据/评测 Owner` | **直接数据复用：**[Terminal-Bench](https://github.com/harbor-framework/terminal-bench)、[Harbor Hub](https://hub.harborframework.com/)、[MaxxBench](https://unlap.ai/maxxbench/)、[Search-SWE](https://github.com/VectorSpaceLab/Search-SWE)、Terminal Tasks Open；**本地参考下载：**[dsh-shift-router](https://github.com/green-dalii/dsh-shift-router)、[dsh-system1](https://github.com/exoticknight/dsh-system1)（仅放 `references/` 供设计参考） | 在 `benchmark-data/` 下为 4 个数据源分别编写独立的 `download.py`（仅下载任务描述与逐题评分）与 `convert.py`（转换为统一标准化 JSONL）；由 `offline/ingest/pipeline.py` 融合统一 `Model/Harness/thinking(effort)`、多 trial 通过率、失败类型（`value_correct`/`format_error`/`timeout`）、成本（缺失项由 token × 统一价目表补算并标明 `cost_source` 与 `cost_is_lower_bound`）及延迟；以 `docs/config.yaml` 为源建立目标模型与基准覆盖/代理映射矩阵；按 `(source_benchmark, task_family_or_repo)` 分组固化四层切分。交付：`benchmark-data/<source>/{download.py,convert.py}`、`benchmark_results.parquet`、`model_mapping.json`、`dataset_split_manifest.json`、覆盖率与公共交集报告 | 4 个数据源可访问；`docs/config.yaml` 与统一价目表确认；参考仓拉至本地 `references/` | 4 个数据源各自独立通过下载/转换契约测试；232 题任务描述完整率 100%；缺失单元显式置 `NaN`（0 处填 0）；锁定「全 Flash」(`deepseek-flash`) 与「全强模型」锚点及严格公共交集子集；按同源家族分组的四层切分校验和冻结写入 manifest |
| **P1** | **W2 上半** (D6–D8) | `算法/路由 Owner` | **方法复用：**Flexport 能力路由方法（`docs/choose.pdf`）；**协议参考：**[Cloudflare Clef](https://developers.cloudflare.com/workers-ai/models/clef/) & `references/dsh-system1` 的 Jev/Clef Schema | 离线脚本提取 `discovery` 切片中的模型成败差异包（重点覆盖 MaxxBench 指令微调分化与 `deepseek-flash` vs 强模型边界），交由 **`agy` subagent（Neon）** 归纳生成 30～60 个无预设偏见、**显式包含 `"unclear"` 选项**的 Jev/Clef 候选问题；执行 Schema 与歧义自检，并抽样运行 **Label Reliability Gate**（双强模型一致率 + Clef 复现一致标签准确率先验检验）。交付：`candidate_questions.json`、可靠性筛查报告、Neon 发现模板 | P0 退出且 `discovery` 与验证/评估集物理隔离断言通过；Jev/Clef Schema 校验器与抽样一致率脚本就绪 | 产出 30～60 个通过 Schema 校验且含 `"unclear"` 选项的候选问题；0 条 `auto_gate_val`/`frozen_milestone_holdout` 样本流入 subagent；剔除双教师一致率 <85% 或 Clef 复现教师一致标签 <80% 的低可靠问题 |
| **P2** | **W2 下半** (D9–D12) | `算法/路由 Owner` | **模型与协议：**[Cloudflare Clef](https://developers.cloudflare.com/workers-ai/models/clef/)（默认决策模型，兼容任意 Jev 端点），协议对齐 `references/dsh-system1` | 用 Jev 协议客户端（默认 Clef，同步对比 `clef-flash` 与 `clef` 区分度/延迟/费用）对 232 题全量分类；仅在 `cv_train` 上执行共线性去重、特征选择、消融与 **5 折分组嵌套交叉验证**，收敛至最优 ≤9 问；锁死 `questions.json` 问题集合与顺序（在线必须原样全量发问）。交付：`clef_features.parquet`、`questions.json`、消融与分组 CV 报告 | P1 退出；默认 Clef（或配置的 Jev 端点）凭据与配额就绪 | `questions.json` 问题数 ≤9（全部保留 `"unclear"`）；单次 Jev/Clef 请求稳定返回全部问题概率且重试后失败率 <0.5%；消融证实 ≤9 问相对全量候选无显著退化且优于随机/单维基线；确定在线默认 Clef 档位与单次调用费用 |
| **P3** | **W3** (D13–D18) | `算法/路由 Owner` + `数据/评测 Owner` | **方法复用：**Flexport 稀疏决策树与跨源先验平滑 KNN 思路（`docs/choose.pdf`）；**基线参考：**`references/dsh-shift-router` 固定 commit 默认 Judge 提示词 | 对比**极简 1–2 问稀疏决策树（允许自动弃用不稳模型）**、浅层树、跨源先验平滑 KNN、逻辑回归；基于含 `classifier_cost_usd`、冷/热 Cache 成本差、失败返工成本、代理不确定性惩罚与延迟的效用函数选优；实现本机 FastAPI 控制面 v1（含 `docs/config.yaml` 加载、Jev 客户端、缓存感知决策、版本注册表）；在 `frozen_milestone_holdout` 及严格公共交集子集上跑 4 基线对照（附 Bootstrap 95% CI）。交付：`routing_policy.json` + sklearn 产物、确定性复现单测、FastAPI 控制面 v1、离线四基线报告 | P2 退出；4 基线回放口径（含单跳与神谕升级上界双口径、计入 `classifier_cost_usd`）冻结 | 满足「从归档 Parquet 精确复现冻结策略」确定性单测；在 `frozen_milestone_holdout` 及公共交集上达标：成功率下降 ≤3pp，单成功任务总成本（含分类器）降 ≥30%，帕累托前沿优于原版 `dsh-shift-router`；控制面纯本地推理 P95 ≤30ms |
| **P4** | **W4** (D19–D24) | `DSH 插件 Owner` + `算法/路由 Owner` | **机制参考（完全重写，零运行期插件依赖）：**参考 `references/dsh-shift-router` 拦截/切换/缓存感知/退避/升级模式与 `docs/choose.pdf` 生产护栏 | 从零独立编写 `plugin/`（TypeScript DSH 插件，零外部插件依赖），接入 `docs/config.yaml` 多协议执行器（`anthropic_message` 含 `thinking: none|max`、`openai_completion`、`openai_response`）；实现：每用户轮次路由、Packet 黑名单 + 截断/附件 Fail-Closed 短路、Turn Pinning 轮内持久化、跨供应商私有 Reasoning 剥离（同供应商保字节前缀不动）、Manual Override 优先权、工具/审批权限不变性、热缓存降级抑制 + 迟滞防抖、1500ms 静默降级、异步全量遥测（含 9 问原样落库与缓存命中率）。交付：独立 DSH 插件、Sidecar 部署包、联调与故障注入报告 | P3 退出；FastAPI 控制面通过契约测试、Fail-Closed 测试与故障注入单测；本机 DSH 测试 profile 与 `docs/config.yaml` 环境变量就绪 | 零外部插件依赖独立运行；在线每次路由严格 1 次 Jev/Clef、0 次 Neon；截断/附件/缺问/`unclear`/控制面故障 100% Fail-Closed 安全执行不中断；跨供应商切换 0 协议报错；同供应商长会话缓存命中率保护生效；遥测落 SQLite 完整率 ≥99% |
| **P5** | **W5–W6** (D25–D30+) | `算法/路由 Owner` + `DSH 插件 Owner` + `项目 Owner` | **全链路自闭环：**复用 P0–P4 离线回归引擎、本机控制面灰度与稳健熔断引擎、`agy` subagent 进化模板 | 上线隐式成败归因与定时触发 **`agy` subagent（Neon）** 误路由分析（消费全量落库的 ≤9 问概率与缓存遥测）；实现「生成候选修订 → `auto_gate_val` + 本地回归集自动校验 → `20%→50%→100%` 自动灰度 → 稳健红线（含缓存命中率骤降协同检测）秒级原子回滚并拉黑」；在 **受控可验证真实编码/终端任务集（3 repeats）** 上执行真实插件+Sidecar 全链路 4 基线对照并出具最终验收报告。交付：自动进化与稳健熔断模块、3-repeat 4 基线对照报告、v1.0 验收结项报告 | P4 退出；本机积累初始真实 DSH 遥测（≥50 条有效路由记录）；单人灰度门槛与稳健熔断红线经 `项目 Owner` 确认 | 跑通 ≥1 次「真实误路由发现 → `auto_gate_val` 回归通过 → 自动发布灰度晋级」正循环 + ≥1 次故障注入触发的「稳健自动熔断回滚并拉黑」演练；离线 `frozen_milestone_holdout` 与 3-repeat 受控任务对照全面达标第 6 节初始目标 |

### 5. 路由及迭代原则

- **零预设能力维度 + 先验可靠性校验：** 不预设人工固定维度，由 `agy` subagent（Neon）仅基于 `discovery` 集跨模型成败差异自动生成候选问，且必须通过「强模型一致率 + Clef 复现准确率先验门禁」方进入消融。
- **单次全问分类与全面 Fail-Closed：** 在线每次用户轮次严格只调用 1 次配置 Jev 协议模型（缺省 Clef），且必须**原样发问全部 ≤9 问并全量落库**（即使冻结树仅用到其中 1–2 问）；遇到附件、Packet 截断、缺问/格式非法、`unclear` 占优或服务超时/报错，一律 Fail-Closed 走安全强模型；在线 Neon 调用严格为 0。
- **总成本与 Prompt Cache 命中率联合优化：** 路由效用函数同时计入**分类器费用**、冷/热 Prefill 与 Cache Write 成本差、失败返工成本与端到端延迟；通过热缓存降级抑制、切换迟滞与 Prefix 字节稳定护栏守住长会话缓存命中率。
- **轮内锁定、跨家清洗与权限不变：** 选定模型在 executor 启动前持久化锁定整轮（Turn Pinning）；跨供应商切轮时剥离原供应商私有 reasoning/thinking 块；工具、提案与审批权限绝不随模型切换而改变；用户 Manual Override 始终优先。
- **独立重写、配置驱动扩展：** 插件零外部插件依赖；`docs/config.yaml` 作为运行期路由池与多协议测试端点唯一配置源，新增模型仅加配置项、更新能力矩阵并重训策略，无需重写分类器。
- **分组四层隔离 + 稳健自动进化（模式 B）：** 按同源任务家族分组切分 `discovery` / `cv_train` / `auto_gate_val` / `frozen_milestone_holdout`；P5 自动进化仅查 `auto_gate_val` 并采用防小样本误触发的稳健熔断回滚机制。

### 6. 初始验收目标

| 指标 | 初始工程目标 |
| :--- | :--- |
| 任务成功率 | 相比最强强模型锚点下降 ≤3 个百分点（附 Bootstrap 95% CI；受控任务集按 3 repeats 统计并单列 3 次全过率） |
| 单个成功任务总成本 | 降低 ≥30%（口径：`（全部模型执行总成本 + 全部分类器成本）/ 成功题数`） |
| Prompt Cache 命中率控制 | 相比全强模型单模型基线，长会话 `cache_hit_ratio` 不发生破坏性塌缩（灰度较基线下降 ≤10pp 且不得因缓存击穿抵消降本） |
| 端到端轮次中位耗时 | 与全强模型基线基本持平或更优（同时控制面纯本地推理 P95 ≤30ms） |
| 在线分类开销 | 每次用户轮次路由严格调用 1 次 Jev/Clef（截断/附件短路为 0 次） |
| 在线 Neon 调用 | 0 |
| 问题数量 | ≤9（每问含 `"unclear"`，在线原样全量发问并全量落库） |
| 对照实验 | 全 Flash（`deepseek-flash`）、全强模型锚点、失败升级（单跳 + 神谕上界双口径）、原版 `dsh-shift-router` |
| 更新机制 | 确定性可复现训练、自动离线回归、不可变版本管理、`20%→50%→100%` 自动灰度、稳健自动熔断回滚与拉黑 |

---

## 第二部分：完整工程技术设计（供实施规划使用）

### 7. 意图、目标、非目标与反目标

#### 意图与动机
以 `dsh-shift-router` 和 `dsh-system1` 为本地参考、吸收 Flexport Forge 生产级能力路由的实战教训（`docs/choose.pdf`），为个人本机 DSH 环境完全独立重写一套零外部插件依赖、兼顾 **任务成功率、单成功任务总成本与长会话 Prompt Cache 命中率** 的自适应路由器，在 `docs/config.yaml` 维护的弱/强模型与 `thinking` 档位池中自动选择最优执行配置，并持续自我进化。

#### 目标（Goals）
1. 基于 4 大开源基准（232 题，仅拉取任务描述与逐题评分）建成按同源家族分组、四层防泄漏的离线发现与策略训练管线。
2. 以 `docs/config.yaml` 为统一模型与测试 API 配置源，构建轻量本机单人 Python FastAPI Sidecar 控制面（`127.0.0.1` + SQLite WAL），统一承载 Jev/Clef 决策调用、缓存感知成本效用推理、版本注册表、自动灰度与稳健熔断回滚。
3. 从零独立编写零依赖 TypeScript DSH 插件，落实 Turn Pinning、跨供应商私有 Reasoning 清洗、Prefix 字节稳定保护、Fail-Closed 护栏与非阻塞全量遥测。
4. 借助 `agy` subagent（Neon）打通 P1 问题发现与 P5 真实误路由自动进化闭环，在 6 周内完成离线（含严格公共交集）与 3-repeat 受控真实编码任务 4 基线验真。

#### 非目标（Non-Goals）
1. **不自建评测沙盒、不重跑 232 道公开基准**：P0 严格仅下载任务描述和逐题评分文件，明确跳过 Docker 镜像与 Search-SWE 大规模语料。
2. **不微调 Clef/Jev 模型权重**：首期只迭代 ≤9 问定义与路由策略，直接调用配置好的 Jev 协议决策模型（缺省 Clef）。
3. **不做多人共享分布式控制面**：本机单人 Sidecar 部署，不建设多租户鉴权、TLS 证书管理或 Postgres 集群。
4. **不依赖 `dsh-system1` 或 Fork 维护 `dsh-shift-router`**：两个开源仓仅下载至本地 `references/` 作只读参考，产物为完全独立的 `dsh-smartsaver`。

#### 反目标（Anti-Goals——出现即判定失败）
1. **数据泄漏与残缺矩阵错觉**：`frozen_milestone_holdout` 被自动循环反复查询、同源任务变体跨入训练与测试集，或因某模型缺席高难基准制造虚假省钱结论。
2. **Train-Serve Skew 与毁缓存反亏**：在路由包塞入轮次开始前不存在的工具输出/附件，或在长上下文热缓存会话中频繁跨供应商切换把缓存命中率打穿、让冷写 Prefill 成本吃光模型差价。
3. **跨家协议报错与轮内模型漂移**：切换供应商未清洗私有 thinking/reasoning 块导致 API 报错，或在审批暂停、重连、热回滚瞬间改变进行中 turn 的执行模型。
4. **小样本误熔断震荡或缺陷版本反复放量**：5 个样本偶然波动 1 次即触发回滚导致灰度瘫痪，或已回滚版本未被拉黑又被重新推上线。

---

### 8. 架构方案对比与选型记录

| 方案 | 核心形态 | 关键权衡 | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 1** | Python 离线管线 + 轻量 TS 插件 + 本地 JSON 策略包 | 无额外本机进程，但须在 TS 重写树/KNN/LR 推理器、缓存成本状态机与自动熔断器 | 未选用 |
| **方案 2（已选定）** | **本机独立 Python Router 控制面 Sidecar（FastAPI）+ 完全重写的极薄 DSH 插件** | 原生运行 sklearn 策略模型无需跨语言翻译；集中管理 `docs/config.yaml`、Jev/Clef 客户端、冷/热缓存效用计算、多版本问题与策略包、SQLite 遥测与自动灰度回滚；插件零外部插件依赖且极薄易维护；本机 1500ms 短超时 + Fail-Closed 降级彻底消除单点风险 | **用户选定** |
| **方案 3** | 全 TypeScript 单仓同构 | 零跨语言边界，但 TS 缺乏成熟 Parquet/分组嵌套 CV/消融生态，拖慢 P0–P3 实验 | 淘汰 |

---

### 9. 详细系统设计（选定方案 2 · 独立重写 · 本机单人）

> 标有 `【设计拍板】` 的条目为本设计补充的默认工程决策，详见第 11 节汇总供逐条核对。

#### 9.1 仓库结构（`https://github.com/dfbb/dsh-smartsaver`）

```
dsh-smartsaver/
├── docs/
│   ├── config.yaml              # 模型与测试 API 唯一权威配置源（环境变量注入鉴权，无明文密钥）
│   ├── choose.pdf               # Flexport Engineering 方法论参考原文
│   └── superpowers/specs/       # 本设计文档
├── references/                  # .gitignore 忽略；仅本地拉取 dsh-shift-router & dsh-system1 作只读参考
├── benchmark-data/              # Git 追踪：每个基准数据源独立的轻量下载与标准格式转换代码（扩展新基准即插即用）
│   ├── README.md                # 统一标准化输出 JSONL 契约说明（对齐 offline/ingest/schema.py）
│   ├── terminal-bench-4.1/      # Terminal-Bench 4.1 (66 题)：download.py + convert.py
│   ├── maxxbench/               # MaxxBench (89 题)：download.py + convert.py
│   ├── search-swe/              # Search-SWE (47 题)：download.py（跳语料/镜像）+ convert.py
│   └── terminal-tasks-open/     # Terminal Tasks Open (30 题)：download.py + convert.py
├── offline/                     # Python：P0-P3 离线数据、可靠性筛查、策略训练、4 基线回放 & P5 进化脚本
│   ├── ingest/                  # P0：共享 Schema（schema.py）+ 调度各数据源脚本融合、家族分组切分与代理映射（pipeline.py）
│   ├── discovery/               # P1：discovery 差异包 + agy subagent (Neon) 模板 + Label Reliability Gate
│   ├── selection/               # P2：Jev/Clef 批量分类、共线性去重、消融与 5 折分组嵌套 CV → questions.json
│   ├── policy/                  # P3：极简树 / 浅层树 / 跨源平滑 KNN / LR 训练、缓存感知效用、确定性复现单测与 4 基线回放
│   ├── replay/                  # P5：读取 docs/config.yaml（多协议客户端）执行 3-repeat 受控编码任务 4 基线对照
│   └── evolution/               # P5：抽取 SQLite 误路由遥测 → agy subagent (Neon) 修订 → auto_gate_val 校验 → 注册新版本
├── control_plane/               # Python (FastAPI, 127.0.0.1 Sidecar)
│   ├── api/                     # POST /v1/route, POST /v1/telemetry, GET /v1/health, GET /v1/status
│   ├── config_loader/           # 解析 docs/config.yaml（统一展开 llm_base_url/llm_auth_token 环境变量），分离决策模型与执行动作池
│   ├── jev_client/              # 统一 Jev 协议决策客户端（可配置任意 Jev 端点/模型，缺省 Cloudflare Clef）
│   ├── privacy/                 # 可选轻量本地 Secret/API Key 正则脱敏器（仅作用于出站云端 Routing Packet）
│   ├── policy_engine/           # 加载不可变策略包 + 冷/热 Cache 成本模型 + 降级抑制与迟滞守卫
│   ├── rollout/                 # 会话哈希分桶 + 单人自动灰度状态机(20%→50%→100%) + 稳健实时熔断回滚器
│   └── storage/                 # SQLite WAL（全量 9 问特征、缓存遥测、窗口指标、版本注册表与原子 active_state）
├── plugin/                      # TypeScript：从零完全重写的独立 DSH 插件（零其他插件依赖）
│   ├── interceptor/             # 每用户轮次拦截、Manual Override 检查、Routing Packet 黑名单过滤与 Fail-Closed 短路
│   ├── router_client/           # 短超时(1500ms) HTTP 客户端 + 故障静默降级
│   ├── execution/               # Turn Pinning 轮内持久化、多协议执行、跨家 Reasoning 剥离、多档 fallback、指数退避、失败升级
│   └── telemetry/               # 异步非阻塞遥测队列（含 cache_hit_ratio / classifier_cost_usd）+ 本地环形缓冲
└── data/                        # .gitignore 忽略大文件；保留 schema、pricing_table.json、model_mapping.json、split manifest
    ├── raw/                     # P0 各数据源原始下载文件（data/raw/<source>/）与统一转换输出（data/raw/normalized/<source>.jsonl）
    ├── processed/               # benchmark_results.parquet, clef_features.parquet
    └── registry/                # 不可变版本目录 v1/, v2/, ... + active_state.json
```

#### 9.2 `docs/config.yaml` 权威配置源、动作空间与残缺矩阵防偏差

1. **运行期执行模型、决策分类器与测试 API 唯一配置源（实测对齐 `docs/config.yaml`）**：
   - 系统启动、离线批量分类与受控测试回放统一读取 `docs/config.yaml`；`config_loader` 对 **`llm_base_url` 与 `llm_auth_token` 均执行 `${ENV_VAR}` 环境变量展开**，并将决策分类器条目（默认 `clef`）与执行候选模型池严格分离，防止分类器被误加入执行动作空间。当前已配置条目展开如下：

   | 配置组 | `llm_model` | `llm_base_url` | `llm_type` | `thinking` 档位（Effort 映射） | 特殊参数 / 环境变量 |
   | :--- | :--- | :--- | :--- | :--- | :--- |
   | 弱模型（全 Flash 锚点） | `deepseek-flash` | `https://api.deepseek.com/` | `openai_completion` | 单档（不生效） | `max_output_tokens: 393216` / `${DEEPSEEK_TOKEN}` |
   | 强模型（Claude 系列） | `claude-opus-5-5`, `claude-fable-5-2`, `claude-sonnet-5-5` | `https://sudocode.run` | `anthropic_message` | `none`（默认） / `max`（**仅 `anthropic_message` 生效**） | `${CLAUDE_TOKEN}` |
   | 强模型（GPT 系列） | `gpt-6.2-astra`, `gpt-6.2-sol` | `https://sudocode.run` | `openai_completion` | 单档（不生效） | `${GPT_TOKEN}` |
   | 决策分类器（非执行池） | `clef`（可配置其他 Jev 协议模型） | 从 `docs/config.yaml` 环境变量读取（如 `${CLOUDFLARE_AI_URL}`） | `openai_response`（Jev/Clef 结构化决策适配） | 不适用（仅分类，严禁进入执行动作池） | `${CLOUDFLARE_TOKEN}` |

   - 排除决策分类器条目后，当前 `docs/config.yaml` 自动展开为 **9 个 `(model, thinking)` 执行候选动作**（1 个 DeepSeek + 3×2 个 Claude + 2 个 GPT）。此前规划池中的 `Neon`、`Kimi 3.1`、`GLM 5.4` 后续只需追加到 `docs/config.yaml` 并补充能力矩阵即可接入，无需改代码。
   - **安全与环境变量规范**：`clef` 的 Cloudflare API URL 与 Token 均通过 `docs/config.yaml` 中定义的环境变量注入，严禁在代码、设计文档或公开 Git 历史中硬编码 Account ID 或 Token；提交公开仓库前须确保 `docs/config.yaml` 中 `clef` 的 `llm_base_url` 也使用环境变量占位符。
2. **跨基准残缺矩阵防选择偏差规则（吸收 Flexport 教训） `【设计拍板】`**：
   - P0 宽表除 `passed`（多 trial 合并为 `pass_rate` + `n_trials`）外，显式记录 `failure_type`（`value_correct` / `format_error` / `timeout` / `other`）、`cost_source`（`reported` / `derived_from_tokens` / `missing`）与 `cost_is_lower_bound`（标注因超时仅能获知成本下界的模型）。
   - 未在某基准出现的模型单元严守 **`NaN`** 绝不填 `0`；为避免 Flexport 曾踩过的「残缺矩阵制造虚假省钱」陷阱：
     - **严格交集对照**：P3 离线报告必须同时给出「全部 232 题掩码汇总」与「各对比模型共同覆盖的严格交集子集」两套指标；
     - **代理映射保守惩罚**：对于仅通过 `model_mapping.json` 同档代理映射、尚未获得本机真实遥测校准的新模型，在其效用函数中叠加显式保守不确定性惩罚 $\delta_{\text{proxy}}(m)$，防止策略盲目将流量押给未经充分验真的代理模型；
     - **运行时未知候选处理**：若 `POST /v1/route` 传入未在能力矩阵中的 `candidate_models`，先查别名表，仍未命中则只对已训练交集做决策，交集为空则 Fail-Closed 回退默认强模型。

#### 9.3 同源分组四层防泄漏、Neon `agy` subagent 与可靠性先验门禁（P0–P2）

1. **按同源任务家族分组的四层切分 `【设计拍板】`**：
   - 先为 232 题标注 `group_key = (source_benchmark, task_family_or_repo)`（例如 Search-SWE 同仓库任务、MaxxBench 同源变体归入同一组），再执行分组分层切分并冻结校验和至 `dataset_split_manifest.json`：
     - `discovery`（**~25%，~58 题**）：仅用于 P1 `agy` subagent（Neon）发现候选问题；
     - `cv_train`（**~45%，~104 题**）：仅用于 P2 特征选择消融与 P3 **5 折分组嵌套交叉验证**；
     - `auto_gate_val`（**~15%，~35 题**）：专供 P5 每日自动进化循环做回归准入门禁；
     - `frozen_milestone_holdout`（**~15%，~35 题**）：严格只读保险箱，严禁自动循环读取，仅在 P3 离线验真与 v1.0 里程碑人工解封评测；鉴于 ~35 题单题即占 ~2.86pp，所有留出集评测**必须强制报告 Bootstrap 95% 置信区间**。
2. **离线 `agy` subagent（Neon）发现 + Label Reliability Gate（吸收 Flexport §2 校验机制）**：
   - P1 与 P5 不手写外部 Neon SDK，而是由 Python 脚本构造紧凑结构化差异/误路由包（断言 0 条 `auto_gate_val` 与 `frozen_milestone_holdout` 样本进入上下文），交由 **`agy` subagent（Neon）** 生成 30～60 个含 **`"unclear"`** 选项的候选问题。
   - **新增 P1→P2 `Label Reliability Gate` `【设计拍板】`**：借鉴 Flexport 双教师一致率（92%）与 Clef 匹配教师一致标签（86%）的实践，候选问题进 P2 消融前先在 `discovery` 抽样集上检验：
     - 双强模型（例如 `claude-opus-5-5` 与 `gpt-6.2-sol`，通过 `docs/config.yaml` 调用或 `agy` subagent 复核）标注一致率须 **≥85%**（淘汰定义含糊的问题）；
     - 缺省决策模型（Clef）在双强一致标签上的复现准确率为 **≥80%**（淘汰小模型无法稳定判断的伪问题）。

#### 9.4 Routing Packet 护栏、Fail-Closed 策略与全问一致性（P2–P4）

1. **Routing Packet 白名单与严格排除黑名单（吸收 Flexport Figure 6）**：
   - **仅允许包含 3 项**：`Request Text`、`Last Two Visible Messages`、`Start of Loaded Skill Prefix`。
   - **明文禁止包含 4 项（黑名单）**：`tool output`、`attachments`、`hidden messages`、`private reasoning / thinking`。既消除离线-在线 Train-Serve Skew（轮次启动前尚无工具结果），又杜绝敏感代码/工具输出无意泄露给外部决策 API。
2. **全路径 Fail-Closed 短路到安全强模型 `【设计拍板】`**：
   - 借鉴 Flexport 生产实证，取消“超长强行截断继续分类”的做法，改为以下任一情况**直接 Fail-Closed 路由至安全强模型锚点**（且不耗费无意义分类调用）：
     - 请求带有 **`attachment`**（文件/图片/二进制附件）；
     - Routing Packet 超过预设 token 上限（默认 `4,000 tokens`，可配置）发生 **`clipped packet`**；
     - Jev/Clef 响应超时（插件 1500ms）、非 2xx、**缺问或 JSON/Schema 半残缺**；
     - 关键决定性问题中 **`"unclear"`** 选项占优（概率最高或超过不确定性阈值）。
3. **全问原样保留与落库一致性约束（吸收 Flexport p.8–9）**：
   - `questions.json` 一旦随版本 `vN` 冻结，即使冻结决策树在推理阶段只读取了其中 1–2 个问题（如 Flexport 仅用 `grouping`），**在线请求仍必须按原顺序、原措辞单次同时发问全部 ≤9 问**，并将全部 ≤9 问的概率向量完整写入 SQLite 遥测——既保证单问概率分布与训练期同批上下文严格一致，也为 P5 真实流量重训积累全量特征。
4. **可配置 Jev 协议与出站脱敏**：
   - 控制面 `jev_client/` 与 P2 离线批量分类器统一从 `docs/config.yaml` 读取配置决策模型（缺省 `clef`）的 `llm_base_url`、`llm_auth_token` 与 `llm_type`（并对两者执行 `${ENV_VAR}` 环境变量展开，不再维护独立凭据文件）；通过修改 `docs/config.yaml` 即可无缝切换 Cloudflare Clef、TypeSafe Jev 或本机自托管开源 Clef/Laya；发往云端前默认开启轻量本地 Secret/Token 正则脱敏开关（`privacy.redact_secrets: true`）。

#### 9.5 Prompt Cache 命中率控制专项设计（核心降本保障）

在长上下文编码 Agent 会话中，跨模型/跨供应商切换若击穿服务端 KV Cache，单次冷启动全量 Prefill（含 Anthropic 1.25x Cache Write）往往直接抹平弱模型单价优势。本设计将 **Prompt Cache 命中率控制** 深度嵌入控制面效用函数、插件守卫与熔断监控：

1. **显式冷/热缓存成本建模（替代模糊折扣） `【设计拍板】`**：
   - 插件在 `POST /v1/route` 中传入当前会话缓存态：`cache_sticky_model`、`cache_sticky_thinking`、`cache_provider`、`prefix_tokens`（估算历史前缀长度）、`expected_new_input_tokens`、`last_turn_timestamp`、`cache_ttl_sec`（例如 Anthropic 默认 300s / DeepSeek 自动前缀缓存窗口）。
   - 控制面按「是否仍处于同模型同供应商热缓存 TTL 内」精确计算本轮预期执行成本 $\hat{c}_m^{\text{eff}}$：
     $$\hat{c}_m^{\text{eff}}(x) = \begin{cases} c_{\text{cached\_read}}(m, T_{\text{prefix}}) + c_{\text{uncached}}(m, T_{\text{new}}) + c_{\text{out}}(m), & \text{CacheWarm}(m, \text{state}) = \text{True} \\ c_{\text{cold\_write}}(m, T_{\text{prefix}} + T_{\text{new}}) + c_{\text{out}}(m) + \mathbb{I}[\text{downgrade}] \cdot P_{\text{rebound}} \cdot c_{\text{cold\_write}}(m_{\text{sticky}}, T_{\text{prefix}}), & \text{Otherwise} \end{cases}$$
   - **同模型 `thinking` 切换缓存开关**：针对 `docs/config.yaml` 中 `anthropic_message` 模型切换 `thinking: none ↔ max`，P4 联调阶段实测上游 `sudocode.run` 是否保持前缀缓存命中，并将结论固化为配置项 `thinking_switch_breaks_cache: true | false` 控制 `CacheWarm` 判定。
2. **热缓存降级抑制（Warm-Cache Downgrade Suppression，借鉴 `pi-shift-router` / `dsh-shift-router`） `【设计拍板】`**：
   - 当会话已在强模型上建立热缓存且累计前缀 $T_{\text{prefix}}$ 超过阈值（默认 **`>16,000 tokens`**，可配置）且未过 TTL 时，**默认抑制临时降级到 `deepseek-flash` 等弱模型**——避免「本轮切去弱模型冷读全量前缀 + 下轮遇到难题切回强模型再次冷写全量前缀」造成一去一回双倍 Prefill 反亏。
   - 仅当满足以下任一条件时解除抑制：(a) 会话执行了 `/compact` 或新任务上下文重置（$T_{\text{prefix}}$ 跌回阈值下）；(b) 热缓存已过 TTL 变冷；(c) 精确成本公式算得「留热成本 > 切换冷写 + 未来回切期望惩罚」且超出迟滞边际。
3. **切换迟滞与同家族保护（Hysteresis Margin + `sameFamilyPenalty`） `【设计拍板】`**：
   - 引入切换迟滞门槛：只有当候选新模型 $m^*$ 的总期望损失比当前热模型 $m_{\text{sticky}}$ 低出至少 **相对边际 `≥15%` 且绝对节省 `≥$0.002`**（可配置）时，才允许触发切换，消除概率在边界微小抖动引发的乒乓效应。
   - 参考 `dsh-shift-router` 的 `sameFamilyPenalty`，对同供应商同协议切换（如 `sudocode.run` 下 `claude-sonnet-5-5` ↔ `claude-opus-5-5`）与跨端点跨协议切换（`sudocode.run` ↔ `api.deepseek.com`）配置差异化切换罚项。
4. **Prefix 字节级稳定护栏与跨家 Reasoning 清洗的协同边界**：
   - **同模型/同供应商续聊路径**：插件层严禁向发往上游 LLM 的系统提示词、Loaded Skill Prefix、工具列表顺序或历史消息中注入动态字段（如当前秒级时间戳、`trace_id`、随机排序），确保服务端 Prefix Hash 100% 稳定命中；Routing Packet 构造为只读旁路，绝不改写原消息流。
   - **跨供应商切换路径**：**仅在真正发生跨供应商切换时**，按 §9.6 剥离原供应商私有 reasoning/thinking 块（同供应商续聊绝不触碰已缓存前缀字节，避免误杀热缓存）。
5. **总期望损失函数与离线策略选型（P3）**：
   - 完整损失函数同时计入分类器费用、冷/热执行成本、失败返工、代理不确定性惩罚与端到端延迟：
     $$\text{Loss}(m \mid x) = c_{\text{clf}} + \hat{c}_m^{\text{eff}}(x) + (1 - \hat{s}_m(x)) \cdot \left(C_{\text{rework}}(x) + \lambda_{\text{fail}}\right) + \delta_{\text{proxy}}(m) + \lambda_{\text{lat}} \cdot \hat{l}_m(x)$$
   - P3 必选对比 4 类策略：**极简 1–2 问稀疏决策树（允许自动弃用不稳模型，如 Flexport 弃用 GLM 仅保留 1 问 2 模型）**、浅层树（depth ≤ 4）、**跨源 12 近邻 + 全局通过率先验平滑 KNN**、L2 逻辑回归；并将「从归档 Parquet 精确复现冻结策略的确定性 trainer 单测」列为 P3 硬退出门禁。
   - 离线 4 基线对照口径：单成功任务总成本 = $\frac{\sum (\text{exec\_cost}_i + \text{clf\_cost}_i)}{\sum \text{passed}_i}$；失败升级基线同时透明披露**单跳无重试**与**神谕升级上界**；原版 `dsh-shift-router` 基线提取 `references/dsh-shift-router` 锁定 commit 的默认 Judge 提示词在 `deepseek-flash` vs 最强锚点上回放。

#### 9.6 独立重写的极薄 DSH 插件硬契约（P4）

1. **零外部插件依赖与多协议执行**：从零编写 TypeScript 插件，不依赖 `dsh-system1` 或 `dsh-shift-router`，原生依据 `docs/config.yaml` 路由至 `anthropic_message`（含 `thinking: none | max`）、`openai_completion`、`openai_response` 三类接口。
2. **每轮用户发言触发 + Turn Pinning（吸收 Flexport p.9）**：
   - 仅在每个新用户轮次启动前触发 1 次 `POST /v1/route`，绝不在 Agent 内部工具循环步重复路由；
   - 选定 `(model, thinking)` 与 `policy_version` 在 executor 启动前**持久化绑定到当前 turn**，确保后续 tool calls、审批暂停、提问暂停、断线重连、僵尸会话恢复甚至控制面灰度热回滚瞬间，进行中的 turn 绝不中途切换模型。
3. **跨供应商上下文清洗（Cross-Provider Context Sanitization，吸收 Flexport p.9）**：
   - 当新用户轮次切换至不同供应商/协议时，消息适配层仅保留可移植文本、标准 tool calls 与 tool results，自动剥离上一供应商的私有 reasoning / thinking signature 块，彻底避免跨家切换（如 `claude-opus-5-5` 切 `gpt-6.2-sol` 或 `deepseek-flash`）的协议校验报错或格式污染。
4. **用户手动优先权、元数据透明与权限不变性（吸收 Flexport p.9–10）**：
   - **Manual Override**：用户显式手动指定模型时直接跳过路由器并在当前会话内持久化生效；
   - **权限不变性**：无论路由到 `deepseek-flash` 还是 `claude-opus-5-5`，暴露给模型的 tools、proposal 校验与审批门禁完全一致；
   - **透明归因与计费**：每条回复元数据记录实际执行 `(model, thinking)`、`policy_version`、`cache_hit_ratio` 与独立 `classifier_cost_usd` 行项。
5. **1500ms 短超时静默降级**：本机 Sidecar 未启动、超时、5xx 或 Jev/Clef 失败时，插件静默标记 `fallback_triggered=true` 并回退 `docs/config.yaml` 配置的安全强模型/备选链，保证对话零中断。

#### 9.7 模式 B：本机单人稳健自动灰度、熔断回滚与 3-Repeat 受控对照（P5）

1. **隐式成败信号与离线反事实策略**：
   - 遥测落本机 SQLite WAL（含全量 ≤9 问概率向量、`cache_hit_ratio`、`cache_break_count`、`cache_break_wasted_usd`、`classifier_cost_usd`、`e2e_latency_ms`），综合标记 `misroute_suspected=true`（触发失败升级 / 报错重试 ≥2 次 / 致命工具报错未恢复 / 紧随用户纠错或中止）。
   - 不向个人日常会话注入随机弱模型探索流量；线上遥测驱动 `agy` subagent（Neon）发现误路由、修订 ≤9 问并校准真实模型成本/失败率与缓存击穿代价；跨模型反事实比较依托离线 232 题矩阵 + 受控可验证任务集。
2. **修复小样本误触发的稳健自动灰度与秒级熔断 `【设计拍板】`**：
   - 状态机：`registered` → `canary_20`（20% 会话）→ `canary_50`（50% 会话）→ `stable`（100%）；熔断转 `rolled_back` 并写入 `blocked_versions` 黑名单禁止重复放量。
   - **单人晋级门槛（可在配置调节）**：`canary_20` 至少 **10 个独立会话**且观察 **≥12h**；`canary_50` 至少 **20 个独立会话**且观察 **≥24h**；全过程单会话哈希粘性不跨版本抖动。
   - **稳健自动熔断红线（修复小样本单次偶然波动误熔断缺陷，任一触发即原子指针秒级回滚）**：
     - **质量/误路由红线**：灰度桶样本 **≥10 会话** 且绝对异常次数 **≥3 次** 且误路由/升级率高于基线桶 **+5pp**（或样本 ≥30 时高于基线 **+3pp**）；
     - **成本与缓存协同红线**：灰度桶样本 ≥10 且单有效任务总成本（含分类器）高于基线桶 **+15%**，**或** `cache_hit_ratio` 较基线桶骤降超过 **-10pp** 且同步导致单任务成本高于基线桶；
     - **可用性与延迟红线**：样本 ≥10 且 Jev/Clef 失败率或控制面 5xx/超时率 **>2%**（至少 2 次故障），或路由控制面端到端 P95 **>1200ms**。
3. **本机单人「3-Repeat 受控可验证任务 4 基线对照」（吸收 Flexport 3-repeat 降方差经验）**：
   - 由 `offline/replay/` 读取 `docs/config.yaml`，驱动 20–30 个带本地确定性测试退出码的真实编码/终端任务，每个任务在真实独立插件 + 本机 Sidecar 链路上跑 **3 repeats**（60–90 attempts），完整输出全 Flash（`deepseek-flash`）、全强模型锚点、失败升级、原版 Judge 与新版 Adaptive Router 的 **总通过率、3 次全过率、单成功任务总成本（含分类器）、端到端中位耗时与 Prompt Cache 命中率**，联合 `frozen_milestone_holdout` 离线结果完成 v1.0 结项验收。

---

### 10. 留给实施者的工程细节（Left to the Builder）

以下实现细节交由实施计划与开发阶段自主决定：
- Python 工具链选型（推荐 `uv` + `pyproject.toml`）与 TypeScript 打包构建配置；
- FastAPI 内部模块细分、结构化日志格式及本机 Sidecar 启停守护方式；
- `benchmark-data/<source>/{download.py, convert.py}` 内部针对上游 API/GitHub 稀疏拉取的具体解析实现（严守每数据源独立目录隔离及「仅下载任务描述和逐题评分文件」红线）；
- SQLite 表结构迁移方式与 `pricing_table.json`（含冷写/热读单价）的维护脚本；
- `agy` subagent 调用包装脚本的具体触发与调度方式。

---

### 11. 设计阶段工程拍板汇总（审阅时请重点核对）

1. **负责人占位**：暂按 4 个职责角色填写，单人模式下视作个人按模块自签收，需要实名可随时替换。
2. **`docs/config.yaml` 动态动作空间与 `thinking` 映射**：以 `docs/config.yaml` 为唯一权威源，当前展开 9 个 `(model, thinking)` 动作（仅 `anthropic_message` 含 `none`/`max`）；严格交集对照 + 代理映射保守惩罚防范残缺矩阵偏差。
3. **同源家族分组四层切分 + Label Reliability Gate**：按 `(source_benchmark, task_family_or_repo)` 分组切分并附 Bootstrap 95% CI；P1→P2 新增双强一致率 ≥85% 与 Clef 复现 ≥80% 先验门禁，先踢噪声问再消融。
4. **Packet 黑名单 + Fail-Closed 短路 + 全问保留**：严禁工具输出/附件/隐藏消息/私有推理入路由包；附件、超 4K 截断、缺问、`unclear` 占优与超时一律 Fail-Closed 走强模型；冻结后在线必须原样全量发问 ≤9 问并全量落库。
5. **Prompt Cache 命中率专项控制**：精确建模冷写/热读 Prefill 成本、`thinking_switch_breaks_cache` 实测开关、>16K tokens 热缓存降级抑制、≥15% 相对迟滞与同家族切换权重；同供应商保字节前缀不动，仅跨供应商切换时剥离私有 reasoning 块。
6. **稳健单人灰度与 3-Repeat 对照**：修复 ≥5 样本误熔断风险（改为 ≥10 样本且 ≥3 次异常/置信门槛，并加缓存命中率骤降协同熔断）；受控可验证编码任务按 3 repeats 跑通 4 基线对照，总成本明确计入 `classifier_cost_usd` 并考核端到端中位耗时。

---

### 参考来源

- Flexport Engineering（Kristóf Vass, 2026-11-16）：*Choosing the right model for the right task*（本地全文：`docs/choose.pdf`）
- 本项目模型与测试 API 配置：`docs/config.yaml`
- [dsh-shift-router](https://github.com/green-dalii/dsh-shift-router)（仅本地参考）
- [dsh-system1](https://github.com/exoticknight/dsh-system1)（仅本地参考）
- [Terminal-Bench](https://github.com/harbor-framework/terminal-bench) / [Harbor Hub](https://hub.harborframework.com/)
- [MaxxBench](https://unlap.ai/maxxbench/) / [unlap-labs/maxxbench](https://github.com/unlap-labs/maxxbench)
- [VectorSpaceLab/Search-SWE](https://github.com/VectorSpaceLab/Search-SWE)
- [Vetto - Terminal Tasks Open](https://vetto.ai)
- [Cloudflare Clef](https://developers.cloudflare.com/workers-ai/models/clef/)
- [本项目仓库 dsh-smartsaver](https://github.com/dfbb/dsh-smartsaver)
