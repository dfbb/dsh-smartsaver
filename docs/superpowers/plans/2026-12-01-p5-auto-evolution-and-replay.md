# DSH Adaptive Router — Plan 3: P5 模式 B 自动进化、稳健熔断与 3-Repeat 4 基线回放 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成模式 B 闭环——实现本机单人自适应自动灰度状态机（`20%→50%→100%`）与防小样本误触发的稳健实时熔断回滚器（含缓存命中率骤降协同红线与缺陷版本拉黑）、基于 `agy` subagent（Neon）的真实误路由自动进化与 `auto_gate_val` 强制准入门禁，以及基于 `docs/config.yaml` 的 3-Repeat 受控可验证编码任务 4 基线对照验收脚手架。

**Architecture:** 复用 Plan 1 的 `control_plane/storage/`（SQLite WAL）、`control_plane/policy_engine/`、`offline/discovery/` 与 `offline/policy/`，在 `control_plane/rollout/` 新增状态机与监控器（原子切换 `active_state` 并写黑名单），在 `offline/evolution/` 构建定时误路由分析与 `auto_gate_val` 回归闸门（严禁触碰 `frozen_milestone_holdout`），并在 `offline/replay/` 构建读取 `docs/config.yaml` 的多协议 3-repeat 受控任务回放器，输出完整 v1.0 结项对照报告。

**Tech Stack:** Python 3.14, `httpx`, `sqlite3` (WAL), `pydantic>=2`, `pandas`, `scikit-learn`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-01-dsh-adaptive-router-design.md`

---

## Global Constraints

- **单人自适应灰度门槛（可配置）**：`registered` → `canary_20`（当前阶段内 `COUNT(DISTINCT session_id) >= 10` 且阶段驻留 `>=12h`）→ `canary_50`（当前阶段内 `COUNT(DISTINCT session_id) >= 20` 且阶段驻留 `>=24h`）→ `stable`（100%）；依赖 Plan 1 `session_assignments` 表实现严格单会话粘性绑定，严禁把单会话多轮消息误计为多个会话，且质量/成本归因必须过滤 `route_source IN ("manual_override", "sidecar_fallback")`（`sidecar_fallback` 单独计入可用性红线）。
- **稳健自动熔断红线（杜绝 5 样本单次波动误触发）**：
  - 质量/误路由红线：灰度样本 **≥10 会话** 且绝对异常 **≥3 次** 且误路由/升级率高于基线 **+5pp**（或样本 ≥30 时高于基线 **+3pp**）；
  - 成本与缓存协同红线：样本 ≥10 且单有效任务总成本（含 `classifier_cost_usd`）高于基线 **+15%**，**或** `cache_hit_ratio` 较基线骤降超过 **-10pp** 且同步推高单任务成本；
  - 可用性与延迟红线：样本 ≥10 且 Jev/Clef 失败率或控制面 5xx/超时率 **>2%**（至少 2 次故障），或路由控制面端到端 P95 **>1200ms**。
- **秒级原子回滚与拉黑**：触发熔断立刻原子切回上一 `stable_version`，将缺陷版本写入 `blocked_versions` 永久禁止自动重放。
- **防泄漏红线**：P5 自动进化与准入门禁**只能使用 `auto_gate_val` 与本地已标注真实回归集**，代码级硬断言严禁读取 `frozen_milestone_holdout`。
- **不向个人日常会话注入随机弱模型探索流量**：跨模型反事实对照通过离线 232 题矩阵 + 3-Repeat 受控可验证编码任务集完成。
- **受控任务 4 基线对照**：读取 `docs/config.yaml` 跑满 **3 repeats**，完整输出全 Flash（`deepseek-flash`）、全强锚点、失败升级、原版 `dsh-shift-router` Judge 与新版 Adaptive Router 的总通过率、3 次全过率、含分类器总成本、端到端中位耗时与 `cache_hit_ratio`。

## Review Focus

1. **小样本偶然 1 次误路由（`canary_sessions=5, misroutes=1` -> 20%）**：稳健熔断器必须保持 `hold` 绝不误触发回滚，避免单人低流量下灰度系统瘫痪。（验证归属：Task 1）
2. **已回滚并拉黑的 `v2` 再次被定时进化脚本尝试注册上线**：注册表必须拒绝已拉黑版本号或其完全相同的 `bundle_sha256`，防止缺陷策略死循环震荡。（验证归属：Task 1 & Task 2）
3. **灰度桶单价看似下降，但 `cache_hit_ratio` 比基线暴跌 `-14pp` 且单任务总成本高于基线**：缓存协同红线必须捕获并触发自动回滚。（验证归属：Task 1）
4. **P5 进化脚本误传 `frozen_milestone_holdout` 路径做自动门禁校验**：`evaluate_evolution_gate` 必须立即抛出 `ValueError("leakage")` 中止发布。（验证归属：Task 2）
5. **受控回放任务某次执行超单题超时上限**：回放器必须强杀子进程、记 `failure_type="timeout"`、`cost_is_lower_bound=True` 并继续剩余 repeats，不能挂死整批对照。（验证归属：Task 3）

---

## File Structure

- `control_plane/rollout/controller.py`: 自动灰度晋级状态机（按阶段内 `DISTINCT session_id` 计数与 `route_source` 归因过滤）、稳健熔断检测器、秒级原子回滚与 `blocked_versions` 黑名单校验。
- `offline/evolution/misroute_miner.py`, `offline/evolution/gate.py`, `offline/evolution/prompts/p5_neon_evolution.md`: 隐式成败归因聚合、`agy` subagent（Neon）修订包、**新增/改写候选问的增量 Clef 特征补算**、`auto_gate_val` 强制门禁与不可变版本注册。
- `data/replay_tasks/tasks.jsonl`, `offline/replay/multi_protocol_client.py`, `offline/replay/harness.py`: 20–30 道带确定性校验命令的可验证编码/终端任务集、读取 `docs/config.yaml` 的多协议多轮沙盒执行器（真实跑通多轮会话以实测 `cache_hit_ratio`）与 3-repeat 4 基线回放引擎。
- `offline/replay/acceptance_runner.py`: 端到端闭环验收与故障注入演练脚本（汇总离线 `frozen_milestone_holdout` 与 3-repeat 线上对照报告）。

---

### Task 1: 单人自适应自动灰度状态机与稳健实时熔断回滚器

**Files:**
- Create: `control_plane/rollout/controller.py`
- Modify: `control_plane/api/app.py`（接入后台周期/请求后评估钩子与 `GET /v1/status` 暴露灰度及黑名单状态）
- Test: `tests/control_plane/test_rollout_controller.py`

**Interfaces:**
- Consumes: `SQLiteStore` (Plan 1 Task 7)
- Produces:
  - `RolloutThresholds(canary20_min_sessions: int = 10, canary20_min_hours: float = 12.0, canary50_min_sessions: int = 20, canary50_min_hours: float = 24.0, cb_min_sessions: int = 10, cb_min_anomalies: int = 3, cb_misroute_delta_small: float = 0.05, cb_misroute_delta_30: float = 0.03, cb_cost_increase_ratio: float = 0.15, cb_cache_drop_pp: float = 0.10, cb_error_rate: float = 0.02, cb_p95_ms: float = 1200.0)`
  - `RolloutController(store: SQLiteStore, thresholds: RolloutThresholds = RolloutThresholds())`
  - `RolloutController.register_candidate(version: str, bundle_sha256: str) -> None`（拒绝黑名单版本或 SHA-256）
  - `RolloutController.evaluate_and_transition(now_ts: float) -> TransitionAction`（返回 `"hold" | "promote_to_50" | "promote_to_stable" | "rollback_and_block"` 及具体触发原因）

- [ ] **Step 1: Write the failing test**

```python
# tests/control_plane/test_rollout_controller.py
import pytest
from control_plane.rollout.controller import RolloutController, RolloutThresholds

def test_robust_circuit_breaker_ignores_5_sample_noise_and_trips_on_cache_or_quality_regression(tmp_path):
    store, ctrl = _make_rollout_env(tmp_path, stable="v1", canary="v2", ratio=0.20)
    # 5 样本里偶然 1 次误路由(20%) -> 不得误熔断
    _seed_bucket(store, "stable", n=20, misroutes=1, cost=0.05, cache_hit=0.80)
    _seed_bucket(store, "canary", n=5, misroutes=1, cost=0.05, cache_hit=0.80)
    assert ctrl.evaluate_and_transition(now_ts=1000.0).action == "hold"

    # 扩到 12 样本，cache_hit_ratio 跌 -14pp (0.66 vs 0.80) 且成本上升 (0.055 vs 0.05) -> 协同熔断回滚并拉黑 v2
    _seed_bucket(store, "canary", n=7, misroutes=0, cost=0.058, cache_hit=0.56)
    res = ctrl.evaluate_and_transition(now_ts=2000.0)
    assert res.action == "rollback_and_block"
    assert store.get_active_state().stable_version == "v1"
    assert store.get_active_state().canary_version is None
    with pytest.raises(ValueError, match="blocked"):
        ctrl.register_candidate("v2", bundle_sha256="sha-v2")

def test_staged_promotion_20_to_50_to_stable(tmp_path):
    store, ctrl = _make_rollout_env(tmp_path, stable="v1", canary="v3", ratio=0.20, started_at=0.0)
    _seed_bucket(store, "stable", n=30, misroutes=2, cost=0.06, cache_hit=0.80)
    _seed_bucket(store, "canary", n=12, misroutes=0, cost=0.04, cache_hit=0.82)
    assert ctrl.evaluate_and_transition(now_ts=13 * 3600).action == "promote_to_50"
    assert store.get_active_state().canary_ratio == 0.50
    _seed_bucket(store, "canary", n=20, misroutes=1, cost=0.04, cache_hit=0.81)
    assert ctrl.evaluate_and_transition(now_ts=(13 + 25) * 3600).action == "promote_to_stable"
    assert store.get_active_state().stable_version == "v3"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/control_plane/test_rollout_controller.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `control_plane/rollout/controller.py` and wire into `app.py`**

使用 SQLite 单事务原子更新 `rollout_state`（含 `stage_started_at`）与 `blocked_versions`（同时锁住 `version` 与 `bundle_sha256`）；所有晋级与熔断红线均基于 `ts >= stage_started_at` 窗口内的 `COUNT(DISTINCT session_id)`（绝不把 1 个会话的 15 轮对话当成 15 个会话）；计算策略误路由与成本时排除 `route_source IN ("manual_override", "sidecar_fallback")`，将 `sidecar_fallback`/5xx 计入 `>2%` 可用性熔断红线。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `.venv/bin/pytest tests/control_plane/test_rollout_controller.py -v`
Expected: PASS.
```bash
git add control_plane/rollout/controller.py control_plane/api/app.py tests/control_plane/test_rollout_controller.py
git commit -m "feat(p5): add single-user canary promoter and robust circuit-breaker rollback"
```

---

### Task 2: 隐式误路由归因、`agy` subagent 进化管线与 `auto_gate_val` 强制准入门禁

**Files:**
- Create: `offline/evolution/__init__.py`, `offline/evolution/misroute_miner.py`, `offline/evolution/gate.py`, `offline/evolution/prompts/p5_neon_evolution.md`
- Test: `tests/offline/test_evolution_gate.py`

**Interfaces:**
- Consumes: `SQLiteStore` (Plan 1 Task 7), `assert_no_split_leakage` (Plan 1 Task 2B), `batch_classify_tasks` (Plan 1 Task 5), `train_and_select_policy`, `evaluate_four_baselines` (Plan 1 Task 6), `RolloutController` (Task 1)
- Produces:
  - `mine_misroute_packet(db_path: Path, min_new_events: int = 50, out_packet: Path) -> MisroutePacketSummary`（提取 `route_source=="sidecar_routed"` 下 `escalated=True` / `retry_count>=2` / `tool_error_count>=2` / `user_correction_signal=True` 样本及全量 ≤9 问概率与 `cache_break_count`）
  - `async ensure_candidate_question_features(candidate_questions: list[QuestionSpec], results_pq: Path, manifest_path: Path, features_pq: Path, jev_client: JevDecisionClient) -> Path`（对 `candidate_questions` 中尚未存在于 `features_pq` 的新增/改写问题，仅在 `cv_train` + `auto_gate_val` 上增量调用 `batch_classify_tasks(..., merge_existing=True)`，硬断言 0 条 `frozen_milestone_holdout` 被分类或读取）
  - `evaluate_evolution_gate(candidate_bundle: Path, stable_bundle: Path, results_pq: Path, features_pq: Path, manifest_path: Path, eval_split: str = "auto_gate_val", min_utility_gain: float = 0.01) -> EvolutionGateDecision`（硬断言 `eval_split == "auto_gate_val"`，拒绝任何传入 `frozen_milestone_holdout` 的调用）
  - `promote_if_passed(gate: EvolutionGateDecision, controller: RolloutController, version: str, bundle_sha256: str) -> bool`

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_evolution_gate.py
import pytest
from offline.evolution.gate import evaluate_evolution_gate

def test_evolution_gate_hard_blocks_frozen_milestone_holdout(tmp_path):
    with pytest.raises(ValueError, match="leakage|frozen_milestone_holdout"):
        evaluate_evolution_gate(
            candidate_bundle=tmp_path / "v2", stable_bundle=tmp_path / "v1",
            results_pq=tmp_path / "r.parquet", features_pq=tmp_path / "f.parquet",
            manifest_path=tmp_path / "m.json", eval_split="frozen_milestone_holdout",
        )

def test_evolution_gate_rejects_accuracy_regression_and_accepts_pareto_improvement(tmp_path):
    cand_bad, cand_good, stable, res_pq, feat_pq, mf = _build_gate_fixtures(tmp_path)
    assert evaluate_evolution_gate(cand_bad, stable, res_pq, feat_pq, mf).approved is False
    assert evaluate_evolution_gate(cand_good, stable, res_pq, feat_pq, mf).approved is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_evolution_gate.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `misroute_miner.py`, `gate.py`, and `p5_neon_evolution.md`**

`gate.py` 强制校验候选 `questions.json` 问题数 ≤9 且每问含 `"unclear"`，并在 `auto_gate_val`（可选叠加本地已标注真实回归集）验证候选版相对当前 `stable` 成功率不劣化且综合效用（含 `classifier_cost_usd`）提升达到 `min_utility_gain`，达标后调 `controller.register_candidate` 自动进入 `canary_20`。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `.venv/bin/pytest tests/offline/test_evolution_gate.py -v`
Expected: PASS.
```bash
git add offline/evolution tests/offline/test_evolution_gate.py
git commit -m "feat(p5): add misroute miner, agy subagent evolution template, and auto_gate_val gate"
```

---

### Task 3: 基于 `docs/config.yaml` 的 3-Repeat 受控可验证任务 4 基线回放脚手架

**Files:**
- Create: `data/replay_tasks/tasks.jsonl`（20–30 道带初始夹具、多轮追问指令与确定性本地校验命令的真实编码/终端任务清单）
- Create: `offline/replay/__init__.py`, `offline/replay/multi_protocol_client.py`, `offline/replay/harness.py`
- Test: `tests/offline/test_replay_harness.py`

**Interfaces:**
- Consumes: `load_config`, `ExecutionAction` (Plan 1 Task 1), FastAPI Control Plane (`POST /v1/route`)
- Produces:
  - `ReplayTask(task_id: str, setup_files: dict[str, str], user_turns: list[str], verify_cmd: str, max_tool_steps_per_turn: int = 6, timeout_sec: int = 120)`
  - `MultiProtocolLLMClient(config: LoadedConfig)`（支持 `anthropic_message` 含 `thinking: none|max`、`openai_completion`、`openai_response`，解析返回 `cached_tokens` / `cache_read_input_tokens`）
  - `run_four_baseline_replay(tasks: list[ReplayTask], config: LoadedConfig, sidecar_url: str, repeats: int = 3, out_report: Path) -> ReplayReport`（每次 attempt 在独立临时沙盒目录运行多轮对话 + 受控文件/Shell 工具步，确保每用户轮次路由 1 次、工具循环沿用 Turn Pin 并真实触发多轮上下文前缀缓存；分别跑 `all_flash`, `all_strong`, `fail_escalate`, `shift_router_orig`, `adaptive_router`；统计总通过率、3 次全过率、含分类器总成本、端到端中位耗时与真实 `cache_hit_ratio`，超时强杀标 `failure_type="timeout"` 与 `cost_is_lower_bound=True`）

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_replay_harness.py
from offline.replay.harness import ReplayTask, run_four_baseline_replay

def test_replay_harness_runs_3_repeats_computes_all3_pass_and_handles_timeout(tmp_path):
    tasks = [
        ReplayTask(task_id="t_fast", setup_files={"app.py": "x=1\n"}, user_turns=["fix x to 2", "add docstring"], verify_cmd="exit 0", timeout_sec=5),
        ReplayTask(task_id="t_hang", setup_files={}, user_turns=["hang"], verify_cmd="sleep 10", timeout_sec=1),
    ]
    report = run_four_baseline_replay(tasks, mock_config, sidecar_url="http://mock", repeats=3, out_report=tmp_path / "rep.json", llm_client=mock_llm, route_client=mock_route)
    assert report.arms["adaptive_router"].attempts == 6
    assert report.arms["adaptive_router"].all_repeats_passed_tasks == 1
    assert any(r.failure_type == "timeout" and r.cost_is_lower_bound for r in report.attempts_log)
    assert "cache_hit_ratio" in report.arms["adaptive_router"].model_dump()
    assert "classifier_cost_usd" in report.arms["adaptive_router"].model_dump()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_replay_harness.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `multi_protocol_client.py` and `harness.py`**

使用 `subprocess.run(..., timeout=task.timeout_sec)` 执行确定性本地校验命令；超时捕获 `TimeoutExpired` 并记录下界成本标记；所有 5 个对照臂复用统一指标汇总与 JSON/Markdown 报告导出。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `.venv/bin/pytest tests/offline/test_replay_harness.py -v`
Expected: PASS.
```bash
git add offline/replay/multi_protocol_client.py offline/replay/harness.py tests/offline/test_replay_harness.py
git commit -m "feat(p5): add 3-repeat verifiable task 4-baseline replay harness over config.yaml"
```

---

### Task 4: 端到端自动进化正循环 + 故障注入熔断演练与 v1.0 结项验收脚本

**Files:**
- Create: `offline/replay/acceptance_runner.py`
- Test: `tests/offline/test_e2e_acceptance.py`

**Interfaces:**
- Consumes: `RolloutController` (Task 1), `evaluate_evolution_gate`, `promote_if_passed` (Task 2), `evaluate_four_baselines` (Plan 1 Task 6), `run_four_baseline_replay` (Task 3)
- Produces:
  - `run_v1_acceptance_drill(workspace_dir: Path, out_markdown: Path) -> AcceptanceSummary`（编排并验证：1 次正循环自动晋级 + 1 次故障注入熔断拉黑演练 + `frozen_milestone_holdout` 一次性终测 + 3-repeat 受控任务对照表，核验第 6 节全部工程红线）

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_e2e_acceptance.py
from offline.replay.acceptance_runner import run_v1_acceptance_drill

def test_v1_acceptance_drill_verifies_promotion_rollback_and_targets(tmp_path):
    summary = run_v1_acceptance_drill(tmp_path, out_markdown=tmp_path / "v1_acceptance.md", dry_run_fixtures=True)
    assert summary.positive_cycle_promoted is True
    assert summary.fault_injection_rolled_back is True
    assert summary.blocked_faulty_version is True
    assert summary.accuracy_drop_pp <= 3.0
    assert summary.cost_reduction_pct >= 30.0
    assert (tmp_path / "v1_acceptance.md").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_e2e_acceptance.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `offline/replay/acceptance_runner.py`**

集成验证并生成包含离线 232 题严格公共交集/全量结果（附 Bootstrap 95% CI）、3-repeat 受控任务 4 基线结果（含 `classifier_cost_usd`、中位耗时、`cache_hit_ratio`）及正循环/熔断演练证据的 Markdown 结项报告。

- [ ] **Step 4: Run complete Python + TypeScript test suites**

Run:
```bash
.venv/bin/pytest tests/ -v
pnpm --dir plugin test
```
Expected: Python 与 TypeScript 全部测试 PASS。

- [ ] **Step 5: Commit**

```bash
git add offline/replay/acceptance_runner.py tests/offline/test_e2e_acceptance.py
git commit -m "feat(p5): add end-to-end v1.0 acceptance drill and report generator"
```
