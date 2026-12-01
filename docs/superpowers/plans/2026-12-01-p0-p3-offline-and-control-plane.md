# DSH Adaptive Router — Plan 1: P0–P3 离线管线与本机控制面 v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建 `dsh-smartsaver` 仓库底座，完成 P0 四基准轻量数据融合（232 题）、P1 `agy` subagent（Neon）问题发现与可靠性门禁、P2 Jev/Clef 批量分类与 ≤9 问筛选、P3 缓存感知成本效用策略训练及确定性复现单测，并交付可独立运行的本机 Python FastAPI 控制面 v1（`127.0.0.1`）。

**Architecture:** Python 3.14 单体后端拆分为离线研发包 `offline/` 与本机常驻 Sidecar `control_plane/`。两者共享 `control_plane/config_loader/`（解析 `docs/config.yaml` 环境变量并分离分类器与执行池）、`control_plane/jev_client/`（统一 Jev/Clef 决策协议）及 `data/registry/vN/` 不可变版本包；在线路由控制面基于 FastAPI + SQLite WAL 提供会话级灰度分桶、Fail-Closed 护栏、冷/热 Prompt Cache 成本建模与原生 sklearn 推理。

**Tech Stack:** Python 3.14 (`venv`, `pip`), `pydantic>=2`, `pyyaml`, `httpx`, `pandas`, `pyarrow` (Parquet), `scikit-learn`, `scipy`, `fastapi`, `uvicorn`, `sqlite3` (WAL), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-01-dsh-adaptive-router-design.md`

---

## Global Constraints

- 仓库远端：`https://github.com/dfbb/dsh-smartsaver`，本地根目录 `/Sites/dsh-addoil/dsh-smartsaver`；运行时零外部 DSH 插件依赖。
- P0 第一批 4 基准共 **232 题**（`Terminal-Bench 4.1`: 66，`MaxxBench`: 89，`Search-SWE`: 47，`Terminal Tasks Open`: 30）；**每个数据源必须在 `benchmark-data/<source>/` 下编写独立的 `download.py` 与 `convert.py`**（Git 追踪代码，原始下载与标准化 JSONL 落入被 `.gitignore` 忽略的 `data/raw/`），**仅下载任务描述和逐题评分文件**，严禁下载 Docker 镜像、沙盒资产与 Search-SWE 检索语料，不在 P0 重跑基准。
- `docs/config.yaml` 为唯一权威配置源：`llm_base_url` 与 `llm_auth_token` 均须支持 `${ENV_VAR}` 展开；`thinking: none | max` **仅对 `anthropic_message` 生效**；`clef` 为决策分类器条目，**严禁进入执行动作池**；代码与公开 Git 历史禁止硬编码任何 Token 或 Cloudflare Account ID。
- 数据防泄漏：232 题按 `(source_benchmark, task_family_or_repo)` 分组切分为 `discovery` (~25%)、`cv_train` (~45%)、`auto_gate_val` (~15%)、`frozen_milestone_holdout` (~15%)，冻结 SHA-256 manifest；`frozen_milestone_holdout` 严禁进入 P1/P2/P3 调参或 P5 自动循环。
- 缺失模型单元严守 `NaN` 绝不填 `0`；P1→P2 设 `Label Reliability Gate`（双强一致率 ≥85%，Clef 复现教师一致标签 ≥80%）；在线问题数 **≤9**、每问必含 `"unclear"`、冻结后原样全量发问并全量落库；在线 Neon 调用 = **0**。
- 全面 Fail-Closed：含附件、Packet 超 `4,000 tokens` 截断、分类器缺问/残缺/超时、关键问 `"unclear"` 占优时一律直通安全强模型锚点。
- Prompt Cache 控制：显式冷/热 Prefill 成本建模、`thinking_switch_breaks_cache` 开关、强模型热缓存 `>16,000 tokens` 降级抑制、相对损失降幅 `≥15%` 且绝对节省 `≥$0.002` 迟滞边际。
- 验收门槛：相对最强锚点成功率下降 ≤3pp（附 Bootstrap 95% CI），单成功任务总成本（含 `classifier_cost_usd`）降 ≥30%，控制面纯本地推理 P95 ≤30ms，归档 Parquet 须通过确定性复现冻结策略单测。

## Review Focus

1. **`docs/config.yaml` 中 `${ENV_VAR}` 缺失或 `llm_base_url` 含未展开占位符**：启动即应抛出指明缺失变量名的 `ConfigError`，绝不把字面量 `${CLOUDFLARE_TOKEN}` 发给外部网络。（验证归属：Task 1）
2. **基准评分文件存在重复 `(task_id, model_id, trial_id)` 或超时导致的 `cost=0` 假零值**：各数据源 `convert.py` 与 P0 融合入库必须去重并标注 `cost_is_lower_bound=True` / `cost_source="missing"`，绝不把未测模型误填成 `passed=0`。（验证归属：Task 2A & Task 2B）
3. **Clef 响应只返回 9 问中的 7 问、概率之和偏离 1.0 或丢失 `"unclear"` 键**：`jev_client` 必须拒绝半残缺结果并触发整轮 Fail-Closed 走最强锚点，且不产生二次 Clef 重试。（验证归属：Task 3 & Task 7）
4. **Routing Packet 混入 `tool_output` / `attachments` 或超 4,000 tokens**：控制面必须在调 Clef 前短路返回 `selected_model=strong_anchor`、`clef_called=False`、`decision_reason="fail_closed_clipped_or_attachment"`。（验证归属：Task 7）
5. **强模型热缓存 `prefix_tokens=24000`、`last_turn_ts` 在 TTL 内、弱模型单轮价格略低 8%**：策略引擎必须触发热缓存降级抑制与迟滞守卫，保持 `selected_model == cache_sticky_model` 且 `cache_break=False`。（验证归属：Task 6）

---

## File Structure

- `pyproject.toml`, `.gitignore`: Python 3.14 依赖、`smartsaver-sidecar` CLI 入口与忽略规则（含 `.venv/`、`references/`、`data/raw/`、`data/processed/`、`data/registry/`、`*.sqlite*`、`*.joblib`、`node_modules/`、`plugin/dist/`、`.env*`、`.agy-memory/`、`docs/choose.pdf`）。
- `references/`（gitignored）: Plan 1 Task 1 即只读克隆 `green-dalii/dsh-shift-router` 与 `exoticknight/dsh-system1`，供 Task 3（Jev/Clef 协议）与 Task 6（原版 Judge 基线）直接对照。
- `control_plane/config_loader/loader.py`: 解析 `docs/config.yaml`，展开 `llm_base_url`/`llm_auth_token` 环境变量，分离 `DecisionModelConfig` 与 `ExecutionAction` 列表，显式锁定 `flash_anchor` / `strong_anchor` 二元组并区分 `model_family` 与 `endpoint_family`。
- `data/pricing_table.json`, `data/model_mapping.json`: 冷写/热读/输出单价表与基准模型名到 `docs/config.yaml` 动作池的映射表（含代理不确定性惩罚 $\delta_{\text{proxy}}(m)$）。
- `benchmark-data/`: Git 追踪的按数据源隔离目录（`README.md` 与 `terminal-bench-4.1/`、`maxxbench/`、`search-swe/`、`terminal-tasks-open/` 下各自的独立 `download.py` + `convert.py`，统一输出符合 `NormalizedBenchmarkRecord` 的 `data/raw/normalized/<source>.jsonl`）。
- `offline/ingest/schema.py`, `offline/ingest/pipeline.py`: 共享标准 Schema、编排调用 `benchmark-data/*/{download.py,convert.py}`、融合 4 份标准 JSONL 生成统一宽表 Parquet、`model_mapping.json` 对齐与同源分组四层切分 manifest。
- `control_plane/privacy/redactor.py`: 出站 Routing Packet 本地正则 Secret/Token 脱敏器。
- `control_plane/jev_client/client.py`: 对齐 `references/dsh-system1` 与 Cloudflare Workers AI / `openai_response` 的 Jev/Clef 单次分类客户端（含严格全问校验与 `classifier_cost_usd` 计费）。
- `offline/discovery/packet.py`, `offline/discovery/validator.py`, `offline/discovery/reliability_gate.py`: P1 差异包生成、`agy` subagent 提示词模板、Schema 校验与双强/Clef 可靠性门禁。
- `offline/selection/selector.py`: P2 批量分类（支持增量补跑新问并合并已有特征）、共线性去重、消融、5 折分组嵌套 CV 与冻结 `questions.json`。
- `control_plane/policy_engine/cache_cost.py`, `control_plane/policy_engine/engine.py`: 同 `model_id` 冷/热 Prefill 成本、热缓存降级抑制、迟滞守卫、关键问 `"unclear"` 短路与多模型推理器。
- `offline/policy/trainer.py`, `offline/policy/baselines.py`: P3 四类策略训练（叶节点统一输出平滑动作通过率后验与 `critical_question_ids`）、确定性复现检查、严格交集 + 4 基线离线回放与 Bootstrap 95% CI。
- `control_plane/storage/db.py`, `control_plane/rollout/bucketer.py`, `control_plane/api/app.py`, `data/schemas/control_plane_v1.schema.json`: SQLite WAL 持久化（含会话级粘性分桶绑定与多来源遥测兼容）、不可变策略注册表、FastAPI v1 接口（默认 `127.0.0.1:18790`，统一 `snake_case` JSON 契约）。

---

### Task 1: 仓库初始化与 `docs/config.yaml` 环境变量配置加载器

**Files:**
- Create: `.gitignore`, `pyproject.toml`
- Create: `control_plane/__init__.py`, `control_plane/config_loader/__init__.py`, `control_plane/config_loader/loader.py`
- Test: `tests/control_plane/test_config_loader.py`

**Interfaces:**
- Consumes: `docs/config.yaml`
- Produces:
  - `ActionKey = tuple[str, Literal["none", "max"] | None]`
  - `ExecutionAction(model_id: str, thinking: Literal["none", "max"] | None, base_url: str, auth_token: str, llm_type: Literal["anthropic_message", "openai_completion", "openai_response"], max_output_tokens: int | None, model_family: str, endpoint_family: str)`
  - `DecisionModelConfig(model_id: str, base_url: str, auth_token: str, llm_type: str)`
  - `LoadedConfig(decision_model: DecisionModelConfig, execution_actions: list[ExecutionAction], flash_anchor: ExecutionAction, strong_anchor: ExecutionAction, raw_entries_count: int)`
  - `load_config(config_path: Path, decision_model_name: str = "clef", flash_anchor_key: ActionKey = ("deepseek-flash", None), strong_anchor_key: ActionKey = ("claude-opus-5-5", "max"), env: Mapping[str, str] | None = None) -> LoadedConfig`
  - `ConfigError(ValueError)`

- [ ] **Step 1: 校验工作目录、初始化 Git 与虚拟环境，并提前拉取只读参考仓到 `references/`**

Run:
```bash
cd /Sites/dsh-addoil/dsh-smartsaver && pwd
git init -b main
git remote add origin https://github.com/dfbb/dsh-smartsaver.git
python3 -m venv .venv
mkdir -p references
git clone --depth 1 https://github.com/green-dalii/dsh-shift-router.git references/dsh-shift-router
git clone --depth 1 https://github.com/exoticknight/dsh-system1.git references/dsh-system1
```
创建 `.gitignore`（必须忽略 `.venv/`, `__pycache__/`, `.pytest_cache/`, `references/`, `data/raw/`, `data/processed/`, `data/registry/`, `*.sqlite*`, `*.joblib`, `node_modules/`, `plugin/dist/`, `*.tsbuildinfo`, `.env`, `.env.*`, `.agy-memory/`, `docs/choose.pdf`）与 `pyproject.toml`（声明依赖、注册 CLI 入口 `smartsaver-sidecar = "control_plane.api.app:main"`，共享默认地址 `http://127.0.0.1:18790`），执行 `.venv/bin/pip install -e ".[dev]"` 并核对 `git status --short` 不出现 `references/`、`.agy-memory/` 或 `docs/choose.pdf`。
Expected: `.venv/bin/pytest --version` 正常返回版本号，`references/` 与敏感目录均被 Git 忽略。

- [ ] **Step 2: Write the failing test**

```python
# tests/control_plane/test_config_loader.py
from pathlib import Path
import pytest
from control_plane.config_loader.loader import ConfigError, load_config

SAMPLE_YAML = """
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
"""

def test_load_config_expands_env_and_separates_clef(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    env = {
        "DEEPSEEK_TOKEN": "ds-1", "CLAUDE_TOKEN": "cl-1", "GPT_TOKEN": "gp-1",
        "CLOUDFLARE_TOKEN": "cf-1", "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
    }
    loaded = load_config(cfg, env=env)
    assert loaded.decision_model.model_id == "clef"
    assert loaded.decision_model.base_url == "https://cf.example/ai/run/"
    assert loaded.decision_model.auth_token == "cf-1"
    action_keys = [(a.model_id, a.thinking) for a in loaded.execution_actions]
    assert len(action_keys) == 9
    assert ("clef", None) not in action_keys
    assert ("claude-opus-5-5", "none") in action_keys
    assert ("claude-opus-5-5", "max") in action_keys
    assert ("deepseek-flash", None) in action_keys
    assert ("gpt-6.2-sol", None) in action_keys

def test_load_config_fails_fast_on_missing_env_var(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    with pytest.raises(ConfigError, match="CLOUDFLARE_TOKEN"):
        load_config(cfg, env={"DEEPSEEK_TOKEN": "x", "CLAUDE_TOKEN": "x", "GPT_TOKEN": "x", "CLOUDFLARE_AI_URL": "https://x"})

def test_repo_config_yaml_contains_no_hardcoded_account_id():
    import re
    raw = Path("docs/config.yaml").read_text(encoding="utf-8")
    assert "${CLOUDFLARE_AI_URL}" in raw and "${CLOUDFLARE_TOKEN}" in raw
    assert re.search(r"/accounts/[0-9a-fA-F]{32}/", raw) is None
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/pytest tests/control_plane/test_config_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'control_plane'`.

- [ ] **Step 4: Implement `load_config` in `control_plane/config_loader/loader.py`**

使用正则 `\$\{([A-Za-z_][A-Za-z0-9_]*)\}` 对每条记录的 `llm_base_url` 与 `llm_auth_token` 统一展开环境变量（缺任一变量或展开后仍残留 `${...}` 抛 `ConfigError`）；逗号拆分 `llm_model`；命中 `decision_model_name` 写入 `decision_model`，其余按规则展开（`llm_type == "anthropic_message"` 展开 `thinking="none"` 与 `"max"`，其余 `thinking=None`）；分别派生 `model_family`（按模型前缀 `claude`/`gpt`/`deepseek`/`kimi`/`glm`/`neon` 归类，避免 `sudocode.run` 多家族混淆）与 `endpoint_family`（`netloc + ":" + llm_type`），并解析校验 `flash_anchor` 与 `strong_anchor` 二元组。

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/bin/pytest tests/control_plane/test_config_loader.py -v`
Expected: PASS (2 passed).

- [ ] **Step 6: Commit**

```bash
git add .gitignore pyproject.toml control_plane/config_loader tests/control_plane/test_config_loader.py
git commit -m "feat(config): init repo and add env-aware config.yaml loader separating clef"
```

---

### Task 2A: P0 统一 Schema 与 `benchmark-data/` 四数据源独立下载/转换器

**Files:**
- Create: `offline/__init__.py`, `offline/ingest/__init__.py`, `offline/ingest/schema.py`
- Create: `benchmark-data/README.md`
- Create: `benchmark-data/terminal-bench-4.1/download.py`, `benchmark-data/terminal-bench-4.1/convert.py`
- Create: `benchmark-data/maxxbench/download.py`, `benchmark-data/maxxbench/convert.py`
- Create: `benchmark-data/search-swe/download.py`, `benchmark-data/search-swe/convert.py`
- Create: `benchmark-data/terminal-tasks-open/download.py`, `benchmark-data/terminal-tasks-open/convert.py`
- Test: `tests/offline/test_benchmark_data_converters.py`

**Interfaces:**
- Consumes: 4 个上游数据源的公开任务描述与逐题评分文件（仅元数据/评分，拒绝 Docker 镜像与语料）
- Produces:
  - `NormalizedBenchmarkRecord`（`offline/ingest/schema.py` Pydantic 模型：`task_id`, `source_benchmark`, `group_key`, `task_text`, `raw_model_id`, `harness`, `thinking`, `trial_id`, `passed`, `failure_type`, `input_tokens`, `output_tokens`, `cached_tokens`, `cost_usd`, `latency_sec`）
  - 4 套可独立执行的 CLI 脚本（因目录名 `benchmark-data` 含连字符，均以独立脚本运行并复用 `offline.ingest.schema` 校验）：
    - `python benchmark-data/<source>/download.py --out-dir data/raw/<source> [--max-bytes ...]`（硬校验下载白名单后缀与总体积上限，拒收容器镜像与检索语料）
    - `python benchmark-data/<source>/convert.py --raw-dir data/raw/<source> --out-jsonl data/raw/normalized/<source>.jsonl`（逐行输出通过 `NormalizedBenchmarkRecord` 校验的标准 JSONL）

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_benchmark_data_converters.py
import json, subprocess, sys
from pathlib import Path
import pytest
from offline.ingest.schema import NormalizedBenchmarkRecord

SOURCES = ["terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open"]

@pytest.mark.parametrize("source", SOURCES)
def test_each_benchmark_source_has_isolated_download_and_convert_scripts(source: str, tmp_path: Path):
    source_dir = Path("benchmark-data") / source
    assert (source_dir / "download.py").exists()
    assert (source_dir / "convert.py").exists()
    raw_dir = tmp_path / "raw" / source
    _write_source_specific_fixture(source, raw_dir)
    out_jsonl = tmp_path / "normalized" / f"{source}.jsonl"
    res = subprocess.run(
        [sys.executable, str(source_dir / "convert.py"), "--raw-dir", str(raw_dir), "--out-jsonl", str(out_jsonl)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    rows = [NormalizedBenchmarkRecord.model_validate_json(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 2
    assert all(r.source_benchmark == source and r.task_text.strip() for r in rows)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_benchmark_data_converters.py -v`
Expected: FAIL with `ModuleNotFoundError` / assertion error（目录与脚本尚不存在）。

- [ ] **Step 3: Implement `offline/ingest/schema.py` and the 4 per-source `benchmark-data/<source>/{download.py, convert.py}` adapters**

- `offline/ingest/schema.py` 定义 `NormalizedBenchmarkRecord`（单次 trial 标准化记录）与 `BenchmarkRow`（融合聚合后的宽表行模型）。
- `benchmark-data/terminal-bench-4.1/`、`maxxbench/`、`search-swe/`、`terminal-tasks-open/` 各自独立实现专属 `download.py`（针对对应仓库/API 仅拉取任务描述与逐题评分文件，内置禁止下载 Docker/大型语料的体积与扩展名护栏）与 `convert.py`（解析各数据源独有字段、`group_key` 家族/仓库归组、失败类型归一化并输出标准 JSONL）。
- `benchmark-data/README.md` 文档化统一输入/输出契约与新增数据源接入步骤。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/offline/test_benchmark_data_converters.py -v`
Expected: PASS (4 parametrized source tests + download guard tests passed).

- [ ] **Step 5: Commit**

```bash
git add offline/__init__.py offline/ingest/__init__.py offline/ingest/schema.py benchmark-data tests/offline/test_benchmark_data_converters.py
git commit -m "feat(p0): add per-source benchmark-data download and convert adapters with shared schema"
```

---

### Task 2B: P0 多源标准化融合、覆盖/代理矩阵与同源家族分组四层切分

**Files:**
- Create: `offline/ingest/pipeline.py`
- Create: `data/pricing_table.json`（含输入冷写、缓存热读、输出单价表）, `data/model_mapping.json`（基准原始 `(model, harness)` 到 `docs/config.yaml` `ActionKey` 的精确/代理映射及 `proxy_penalty_usd` $\delta_{\text{proxy}}(m)$）
- Test: `tests/offline/test_ingest_pipeline.py`

**Interfaces:**
- Consumes: `load_config` (Task 1), `NormalizedBenchmarkRecord`, `BenchmarkRow` (Task 2A), `benchmark-data/*/{download.py, convert.py}` (Task 2A), `data/pricing_table.json`, `data/model_mapping.json`
- Produces:
  - `run_all_benchmark_adapters(benchmark_data_dir: Path, raw_dir: Path, sources: list[str] | None = None) -> list[Path]`（顺序调用各数据源独立的 `download.py` 与 `convert.py`，返回标准化 JSONL 路径列表）
  - `build_unified_dataset(normalized_dir: Path, pricing_table_path: Path, model_mapping_path: Path, out_parquet: Path, out_manifest: Path, seed: int = 42) -> DatasetSummary`
  - `assert_no_split_leakage(task_ids: Iterable[str], manifest_path: Path, allowed_splits: set[str]) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_ingest_pipeline.py
from pathlib import Path
import pandas as pd
import pytest
from offline.ingest.pipeline import assert_no_split_leakage, build_unified_dataset

def test_grouped_four_way_split_preserves_family_and_nan_mask(tmp_path: Path):
    # 构造 4 份标准化 JSONL（模拟 benchmark-data/*/convert.py 输出），含同源 group_key、重复 trial、超时成本=0、缺失模型
    norm_dir = tmp_path / "normalized"
    _write_synthetic_normalized_jsonls(norm_dir)
    pricing = tmp_path / "pricing.json"
    pricing.write_text('{"deepseek-flash": {"in": 0.1, "cached_in": 0.02, "out": 0.3}}', encoding="utf-8")
    mapping = tmp_path / "model_mapping.json"
    mapping.write_text('{"raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": null, "is_proxy": false, "proxy_penalty_usd": 0.0}}', encoding="utf-8")
    out_pq = tmp_path / "benchmark_results.parquet"
    out_mf = tmp_path / "dataset_split_manifest.json"

    summary = build_unified_dataset(norm_dir, pricing, mapping, out_pq, out_mf, seed=42)
    df = pd.read_parquet(out_pq)
    # 同源 group_key 严禁跨 split
    assert df.groupby("group_key")["split"].nunique().max() == 1
    assert set(df["split"].unique()) == {"discovery", "cv_train", "auto_gate_val", "frozen_milestone_holdout"}
    # 超时导致的 cost=0 标记下界，缺失模型为 NaN 绝不填 0
    timeout_rows = df[df["failure_type"] == "timeout"]
    assert timeout_rows["cost_is_lower_bound"].all()
    piv = df.pivot_table(index="task_id", columns="canonical_model_id", values="pass_rate", aggfunc="first")
    assert piv.isna().any().any()
    # 校验防泄漏断言
    holdout_ids = df[df["split"] == "frozen_milestone_holdout"]["task_id"].unique().tolist()
    with pytest.raises(ValueError, match="leakage"):
        assert_no_split_leakage(holdout_ids[:1], out_mf, allowed_splits={"discovery"})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_ingest_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `offline/ingest/pipeline.py`, `data/pricing_table.json`, and `data/model_mapping.json`**

- `pipeline.py` 通过 `run_all_benchmark_adapters` 编排执行 `benchmark-data/<source>/download.py` 与 `convert.py`；读取 `data/raw/normalized/*.jsonl`，按 `(task_id, raw_model_id, harness, thinking, trial_id)` 去重合并为 `n_trials` 与 `pass_rate`，通过 `model_mapping.json` 映射至 `canonical_model_id` 并附带 `is_proxy_mapping` / `proxy_penalty_usd`；缺失 `cost_usd` 但有 token 时用 `pricing_table.json` 计算并标 `cost_source="derived_from_tokens"`，`failure_type=="timeout"` 时置 `cost_is_lower_bound=True`；按 `group_key=(source_benchmark, task_family_or_repo)` 实现约 25%/45%/15%/15% 四层切分并输出含 SHA-256 的 `dataset_split_manifest.json`、覆盖率矩阵与严格公共交集列表。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/offline/test_ingest_pipeline.py -v`
Expected: PASS.

- [ ] **Step 5: 执行真实 P0 四数据源下载/转换与 232 题四层切分冻结（P0 Exit Gate）**

Run: `.venv/bin/python -m offline.ingest.pipeline --fetch-all --benchmark-data-dir benchmark-data --raw-dir data/raw --pricing data/pricing_table.json --mapping data/model_mapping.json --out-parquet data/processed/benchmark_results.parquet --out-manifest data/dataset_split_manifest.json`
Expected: 4 套 `benchmark-data/<source>/{download.py, convert.py}` 全部成功执行，产出 `data/raw/normalized/*.jsonl`、`data/processed/benchmark_results.parquet` 与 `data/dataset_split_manifest.json`；核验 4 基准共 232 题（`66+89+47+30`）描述完整率 100%、缺失单元保持 `NaN`、未下载任何 Docker/检索语料。

- [ ] **Step 6: Commit**

```bash
git add docs/config.yaml data/pricing_table.json data/model_mapping.json data/dataset_split_manifest.json offline/ingest/pipeline.py tests/offline/test_ingest_pipeline.py
git commit -m "feat(p0): add unified ingest fusion pipeline, model mapping, and grouped 4-way split manifest"
```

---

### Task 3: 统一 Jev/Clef 决策客户端与出站 Secret 脱敏器

**Files:**
- Create: `control_plane/privacy/__init__.py`, `control_plane/privacy/redactor.py`
- Create: `control_plane/jev_client/__init__.py`, `control_plane/jev_client/client.py`
- Test: `tests/control_plane/test_jev_client.py`

**Interfaces:**
- Consumes: `DecisionModelConfig` (Task 1)
- Produces:
  - `redact_secrets(text: str) -> tuple[str, int]`（遮蔽常见 API Key / Bearer Token / PEM 私钥，返回脱敏文本与命中计数）
  - `QuestionSpec(id: str, prompt: str, options: list[str])`（硬校验：`"unclear"` 必须在 `options` 内）
  - `DecisionResult(probabilities: dict[str, dict[str, float]], latency_ms: float, classifier_cost_usd: float, raw_question_count: int)`
  - `MalformedDecisionError(RuntimeError)`
  - `JevDecisionClient(config: DecisionModelConfig, redact_enabled: bool = True, timeout_sec: float = 1.2, cost_per_call_usd: float = 0.0002)`
  - `async JevDecisionClient.classify_once(packet_text: str, questions: list[QuestionSpec]) -> DecisionResult`（严格单次请求返回全部 ≤9 问，任何缺问/非法概率和/缺少 `"unclear"` 立即抛 `MalformedDecisionError` 且绝不重试造成多次 Clef 调用）

- [ ] **Step 1: Write the failing test**

```python
# tests/control_plane/test_jev_client.py
import httpx, pytest
from control_plane.config_loader.loader import DecisionModelConfig
from control_plane.jev_client.client import JevDecisionClient, MalformedDecisionError, QuestionSpec
from control_plane.privacy.redactor import redact_secrets

def test_redactor_masks_tokens_and_keys():
    cleaned, count = redact_secrets("Authorization: Bearer sk-abc12345678901234567890 and ghp_1234567890abcdef1234567890abcdef1234")
    assert count == 2
    assert "sk-abc" not in cleaned and "ghp_1234" not in cleaned

@pytest.mark.asyncio
async def test_classify_once_rejects_partial_answers_without_retrying():
    calls = 0
    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"answers": {"q1": {"yes": 0.8, "no": 0.1, "unclear": 0.1}}})
    cfg = DecisionModelConfig(model_id="clef", base_url="https://cf.test/ai/run/", auth_token="tok", llm_type="openai_response")
    qs = [
        QuestionSpec(id="q1", prompt="needs grouping?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q2", prompt="missing evidence?", options=["yes", "no", "unclear"]),
    ]
    client = JevDecisionClient(cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(MalformedDecisionError, match="missing questions"):
        await client.classify_once("task text", qs)
    assert calls == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/control_plane/test_jev_client.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `redactor.py` and `client.py` (aligned with `references/dsh-system1` & Cloudflare `/ai/run/`)**

先对照 `references/dsh-system1` 中的 Jev/Clef 请求/响应结构与 Cloudflare Workers AI `/ai/run/<clef_slug>` / OpenAI `responses`（`llm_type == "openai_response"`）格式实现协议适配层（安全拼接 `base_url` 与可配置 `clef_model_slug`，避免双斜杠或把本地测试 Mock 结构写死为唯一格式，并保存一份真实响应契约 fixture 单测）；`QuestionSpec` 校验 `options` 必含 `"unclear"`；`classify_once` 严格校验 `1 <= len(questions) <= 9`（离线批量 P2 可传 `allow_candidate_batch=True` 放宽至 60），单次 HTTP 调用核对每个 `q.id` 均存在、各选项概率在 `[0,1]` 且总和在 `[0.95, 1.05]` 内并归一化，否则抛 `MalformedDecisionError` 供上层 Fail-Closed。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/control_plane/test_jev_client.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add control_plane/privacy control_plane/jev_client tests/control_plane/test_jev_client.py
git commit -m "feat(jev): add Jev/Clef single-call client with strict validation and secret redactor"
```

---

### Task 4: P1 `agy` subagent（Neon）发现差异包、Schema 校验与 Label Reliability Gate

**Files:**
- Create: `offline/discovery/__init__.py`, `offline/discovery/packet.py`, `offline/discovery/validator.py`, `offline/discovery/reliability_gate.py`
- Create: `offline/discovery/prompts/p1_neon_discovery.md`（交由 `agy` subagent 运行 Neon 的结构化指令模板）
- Test: `tests/offline/test_discovery_gate.py`

**Interfaces:**
- Consumes: `assert_no_split_leakage` (Task 2B), `QuestionSpec` (Task 3)
- Produces:
  - `build_discovery_diff_packet(parquet_path: Path, manifest_path: Path, flash_model: str, strong_models: list[str], out_packet: Path) -> int`（硬断言只读取 `discovery` 切片）
  - `validate_candidate_questions(path: Path, min_q: int = 30, max_q: int = 60) -> list[QuestionSpec]`
  - `evaluate_label_reliability(teacher_a: dict[str, dict[str, str]], teacher_b: dict[str, dict[str, str]], clef_preds: dict[str, dict[str, str]], min_teacher_agree: float = 0.85, min_clef_match: float = 0.80) -> ReliabilityReport`

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_discovery_gate.py
from offline.discovery.reliability_gate import evaluate_label_reliability
from offline.discovery.validator import validate_candidate_questions
import json, pytest

def test_reliability_gate_filters_ambiguous_and_unreproducible_questions():
    # q_good: 双教师 100% 一致，Clef 90% 复现 -> 保留
    # q_ambig: 双教师仅 60% 一致 -> 淘汰
    # q_hard_for_clef: 双教师 100% 一致，Clef 仅 50% 复现 -> 淘汰
    ta = {f"t{i}": {"q_good": "yes", "q_ambig": "yes", "q_hard_for_clef": "yes"} for i in range(10)}
    tb = {f"t{i}": {"q_good": "yes", "q_ambig": "yes" if i < 6 else "no", "q_hard_for_clef": "yes"} for i in range(10)}
    cl = {f"t{i}": {"q_good": "yes" if i < 9 else "no", "q_ambig": "yes", "q_hard_for_clef": "yes" if i < 5 else "no"} for i in range(10)}
    rep = evaluate_label_reliability(ta, tb, cl, min_teacher_agree=0.85, min_clef_match=0.80)
    assert rep.passed_question_ids == ["q_good"]
    assert set(rep.rejected_reasons.keys()) == {"q_ambig", "q_hard_for_clef"}

def test_validator_rejects_question_without_unclear_option(tmp_path):
    p = tmp_path / "cand.json"
    p.write_text(json.dumps([{"id": f"q{i}", "prompt": "p?", "options": ["yes", "no"]} for i in range(30)]), encoding="utf-8")
    with pytest.raises(ValueError, match="unclear"):
        validate_candidate_questions(p)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_discovery_gate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `packet.py`, `validator.py`, `reliability_gate.py` and `p1_neon_discovery.md`**

`build_discovery_diff_packet` 先调 `assert_no_split_leakage(..., allowed_splits={"discovery"})`，按 Flash 失败而强模型成功、或强模型间分歧（尤以 MaxxBench 指令微调样本优先）排序输出紧凑 JSON；`evaluate_label_reliability` 计算每题的 `teacher_agreement` 与 `clef_match_on_agreed`，双阈值过关方进入 P2。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/offline/test_discovery_gate.py -v`
Expected: PASS.

- [ ] **Step 5: 生成真实 `discovery` 差异包，调用 `agy` subagent（Neon）并跑通 Label Reliability Gate（P1 Exit Gate）**

Run: `.venv/bin/python -m offline.discovery.packet --parquet data/processed/benchmark_results.parquet --manifest data/dataset_split_manifest.json --out data/processed/p1_discovery_diff.json`
由 `agy` subagent 按 `p1_neon_discovery.md` 生成 30～60 个含 `"unclear"` 候选问后，运行 `.venv/bin/python -m offline.discovery.reliability_gate --candidates data/processed/raw_candidates.json --out data/processed/candidate_questions.json` 校验双强一致率 ≥85% 且 Clef 复现 ≥80%。

- [ ] **Step 6: Commit**

```bash
git add offline/discovery tests/offline/test_discovery_gate.py
git commit -m "feat(p1): add agy subagent discovery packet, schema validator, and label reliability gate"
```

---

### Task 5: P2 Clef 批量分类、共线性去重、消融与 5 折分组嵌套 CV（≤9 问）

**Files:**
- Create: `offline/selection/__init__.py`, `offline/selection/selector.py`
- Test: `tests/offline/test_question_selection.py`

**Interfaces:**
- Consumes: `assert_no_split_leakage` (Task 2B), `JevDecisionClient`, `QuestionSpec` (Task 3)
- Produces:
  - `async batch_classify_tasks(parquet_path: Path, questions: list[QuestionSpec], client: JevDecisionClient, out_features: Path, merge_existing: bool = True) -> Path`（支持 `merge_existing=True` 仅对新增/改写问题增量调用 Clef 并与已有特征列合并，供 P2 与 P5 共用）
  - `select_top_questions(features_parquet: Path, results_parquet: Path, manifest_path: Path, candidate_questions: list[QuestionSpec], max_questions: int = 9, corr_threshold: float = 0.90, seed: int = 42) -> SelectionOutput`（输出冻结 `questions.json` 含固定顺序与 `questions_sha256` 及消融报告，硬断言仅使用 `cv_train`）

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_question_selection.py
import numpy as np, pandas as pd
from offline.selection.selector import select_top_questions
from control_plane.jev_client.client import QuestionSpec

def test_selector_prunes_collinear_features_and_caps_at_nine(tmp_path):
    # 20 个候选问题中仅 q0, q1 真正区分 flash 与 strong，q2 与 q0 完全共线(r=0.999)，其余为随机噪声
    feats_pq, res_pq, mf = _build_synthetic_selection_data(tmp_path, n_tasks=120, n_questions=20)
    cands = [QuestionSpec(id=f"q{i}", prompt=f"Q{i}?", options=["yes", "no", "unclear"]) for i in range(20)]
    out = select_top_questions(feats_pq, res_pq, mf, cands, max_questions=9, corr_threshold=0.90, seed=42)
    ids = [q.id for q in out.selected_questions]
    assert 1 <= len(ids) <= 9
    assert "q0" in ids or "q2" in ids
    assert not ("q0" in ids and "q2" in ids)  # 共线性去重生效
    assert "q1" in ids
    assert len(out.ablation_rows) >= len(ids)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_question_selection.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `offline/selection/selector.py`**

仅读取 `split == "cv_train"` 并校验 `assert_no_split_leakage`；基于各题 `P(yes)`/`P(unclear)` 特征先做 Pearson `|r| >= corr_threshold` 聚类去重，再用 `StratifiedGroupKFold(n_splits=5)` 跑贪心前向+消融打分（以 Flash vs 强模型成败分化 AUC / Brier 增益为指标），截断至 `<= max_questions` 并固化稳定顺序与 SHA-256。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/offline/test_question_selection.py -v`
Expected: PASS.

- [ ] **Step 5: 执行真实 232 题 Clef 批量分类与 ≤9 问冻结（P2 Exit Gate）**

Run: `.venv/bin/python -m offline.selection.selector --results data/processed/benchmark_results.parquet --manifest data/dataset_split_manifest.json --candidates data/processed/candidate_questions.json --out-features data/processed/clef_features.parquet --out-questions data/processed/questions.json`
Expected: 产出 `clef_features.parquet`、冻结 `questions.json`（≤9 问，均含 `"unclear"`，单次请求重试后失败率 <0.5%）及消融/CV 报告。

- [ ] **Step 6: Commit**

```bash
git add offline/selection tests/offline/test_question_selection.py
git commit -m "feat(p2): add Clef batch classifier, collinearity pruning, and grouped CV selector"
```

---

### Task 6: P3 Prompt Cache 成本引擎、四类策略训练、确定性复现单测与 4 基线离线回放

**Files:**
- Create: `control_plane/policy_engine/__init__.py`, `control_plane/policy_engine/cache_cost.py`, `control_plane/policy_engine/engine.py`
- Create: `offline/policy/__init__.py`, `offline/policy/trainer.py`, `offline/policy/baselines.py`
- Test: `tests/offline/test_policy_and_cache.py`

**Interfaces:**
- Consumes: `ExecutionAction` (Task 1), `assert_no_split_leakage` (Task 2B), `QuestionSpec` (Task 3)
- Produces:
  - `CacheState(sticky_model: str | None, sticky_thinking: str | None, sticky_model_family: str | None, sticky_endpoint_family: str | None, prefix_tokens: int, expected_new_tokens: int, seconds_since_last_turn: float, cache_ttl_sec: float = 300.0)`
  - `CacheControlConfig(downgrade_suppress_tokens: int = 16000, hysteresis_rel_margin: float = 0.15, hysteresis_abs_usd: float = 0.002, same_family_penalty_factor: float = 1.5, cross_endpoint_penalty_factor: float = 2.0, thinking_switch_breaks_cache: bool = True, rebound_prob: float = 0.35, critical_unclear_threshold: float = 0.50)`
  - `estimate_effective_cost(action: ExecutionAction, cache_state: CacheState, pricing: dict, cfg: CacheControlConfig) -> tuple[float, bool]`（返回 `(effective_cost_usd, is_cache_warm)`；**硬规则：`is_cache_warm` 仅当 `action.model_id == cache_state.sticky_model` 且未超 TTL 且满足 `thinking_switch_breaks_cache` 时为 `True`，绝不因共享 `sudocode.run` 误判跨模型热缓存**）
  - `train_and_select_policy(results_pq: Path, features_pq: Path, manifest_path: Path, questions: list[QuestionSpec], pricing_path: Path, model_mapping_path: Path, out_bundle_dir: Path, seed: int = 42) -> TrainingReport`（对比 `sparse_tree_1_2`、`shallow_tree_d4`、`cross_source_knn_12`、`l2_logreg`；所有模型统一输出叶节点/样本级各候选动作平滑通过率后验 $\hat{s}_m(x)$、`critical_question_ids: list[str]`、`routing_policy.json` + `model.joblib` + `bundle_sha256`）
  - `evaluate_four_baselines(bundle_dir: Path, results_pq: Path, features_pq: Path, manifest_path: Path, split: str, shift_router_ref_dir: Path = Path("references/dsh-shift-router"), n_bootstrap: int = 500, seed: int = 42) -> BaselineComparisonReport`（同时输出全量掩码、严格公共交集、单跳+神谕升级双口径、含 `classifier_cost_usd`、Bootstrap 95% CI）
  - `PolicyEngine.choose(probs: dict[str, dict[str, float]], candidates: list[ExecutionAction], cache_state: CacheState, strong_anchor: ExecutionAction) -> RouteDecision`（支持 `critical_question_ids` 上 `"unclear"` 占优或超阈值时直接 Fail-Closed 返回 `strong_anchor`；支持 `candidates` 子集/别名交集过滤及 $\delta_{\text{proxy}}(m)$ 惩罚；单轮切换迟滞相对边际按执行期望损失计算，整轮评测总成本计入 `classifier_cost_usd`）

- [ ] **Step 1: Write the failing test**

```python
# tests/offline/test_policy_and_cache.py
from control_plane.config_loader.loader import ExecutionAction
from control_plane.policy_engine.cache_cost import CacheControlConfig, CacheState, estimate_effective_cost
from control_plane.policy_engine.engine import PolicyEngine
from offline.policy.trainer import train_and_select_policy

def test_warm_cache_downgrade_suppression_and_hysteresis_prevent_thrashing():
    strong_max = ExecutionAction("claude-opus-5-5", "max", "https://sudocode.run", "t", "anthropic_message", None, "claude", "sudocode.run:anthropic_message")
    strong = ExecutionAction("claude-opus-5-5", "none", "https://sudocode.run", "t", "anthropic_message", None, "claude", "sudocode.run:anthropic_message")
    sonnet = ExecutionAction("claude-sonnet-5-5", "none", "https://sudocode.run", "t", "anthropic_message", None, "claude", "sudocode.run:anthropic_message")
    flash = ExecutionAction("deepseek-flash", None, "https://api.deepseek.com/", "t", "openai_completion", 393216, "deepseek", "api.deepseek.com:openai_completion")
    # 热缓存 24K prefix，强模型刚用过 30 秒：同 sudocode.run 的 sonnet 绝不能误判热缓存；且弱模型单轮便宜 8% 仍应抑制降级
    state = CacheState(sticky_model="claude-opus-5-5", sticky_thinking="none", sticky_model_family="claude", sticky_endpoint_family=strong.endpoint_family, prefix_tokens=24000, expected_new_tokens=500, seconds_since_last_turn=30.0)
    assert estimate_effective_cost(sonnet, state, _mock_pricing(), CacheControlConfig())[1] is False
    engine = PolicyEngine.from_mock_scores({("claude-opus-5-5", "none"): 0.99, ("deepseek-flash", None): 0.96}, cache_cfg=CacheControlConfig())
    decision = engine.choose({"q1": {"yes": 0.1, "no": 0.85, "unclear": 0.05}}, [strong_max, strong, flash], state, strong_anchor=strong_max)
    assert decision.selected_model == "claude-opus-5-5"
    assert decision.cache_suppressed_downgrade is True

def test_trainer_reproduces_frozen_policy_deterministically(tmp_path):
    res_pq, feat_pq, mf, qs, pricing, mapping = _build_synthetic_p3_fixtures(tmp_path)
    r1 = train_and_select_policy(res_pq, feat_pq, mf, qs, pricing, mapping, tmp_path / "b1", seed=42)
    r2 = train_and_select_policy(res_pq, feat_pq, mf, qs, pricing, mapping, tmp_path / "b2", seed=42)
    assert r1.bundle_sha256 == r2.bundle_sha256
    assert r1.winner_family in {"sparse_tree_1_2", "shallow_tree_d4", "cross_source_knn_12", "l2_logreg"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/offline/test_policy_and_cache.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `cache_cost.py`, `engine.py`, `trainer.py`, `baselines.py`**

- `cache_cost.py` 实现 §9.5 精确冷/热成本公式（含 `thinking_switch_breaks_cache`、`downgrade_suppress_tokens=16000`、`hysteresis_rel_margin=0.15`、`hysteresis_abs_usd=0.002` 与 `same_family_penalty_factor=1.5`）。
- `trainer.py` 固定随机种子、严格按 `NaN` 掩码拟合 4 类模型（KNN 必须执行跨 `group_key` 12 近邻 + 全局通过率先验平滑），按验证集满足「成功率降 ≤3pp 且含分类器总成本最低」选优并支持自动弃用高风险模型，产出不可变 bundle 与校验和。
- `baselines.py` 实现 4 基线回放（全 Flash、全强锚点、单跳+神谕升级上界、原版 `dsh-shift-router` Judge 提示词），同时报全量与严格公共交集子集及 500 次 Bootstrap 95% CI。

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/offline/test_policy_and_cache.py -v`
Expected: PASS.

- [ ] **Step 5: 训练冻结真实 `data/registry/v1/` 策略包并完成 `frozen_milestone_holdout` 4 基线验真（P3 Exit Gate）**

Run: `.venv/bin/python -m offline.policy.trainer --freeze-bundle data/registry/v1 && .venv/bin/python -m offline.policy.baselines --bundle data/registry/v1 --split frozen_milestone_holdout --out data/processed/p3_baseline_report.md`
Expected: 冻结生成 `data/registry/v1/`（含确定性复现校验通过），并在 `frozen_milestone_holdout` 与严格公共交集上验证成功率下降 ≤3pp（含 Bootstrap 95% CI）、总成本降 ≥30%。

- [ ] **Step 6: Commit**

```bash
git add control_plane/policy_engine offline/policy tests/offline/test_policy_and_cache.py
git commit -m "feat(p3): add cache-aware policy engine, 4-model trainer, reproducibility test, and baselines"
```

---

### Task 7: 本机 FastAPI Control Plane v1（SQLite WAL、Fail-Closed 护栏与会话分桶）

**Files:**
- Create: `control_plane/storage/__init__.py`, `control_plane/storage/db.py`
- Create: `control_plane/rollout/__init__.py`, `control_plane/rollout/bucketer.py`
- Create: `control_plane/api/__init__.py`, `control_plane/api/schemas.py`, `control_plane/api/app.py`
- Create: `data/schemas/control_plane_v1.schema.json`（由 `schemas.py` 导出的权威 `snake_case` HTTP 契约，供 Plan 2 TS 插件契约测试共享）
- Test: `tests/control_plane/test_api_route_and_telemetry.py`

**Interfaces:**
- Consumes: `load_config` (Task 1), `JevDecisionClient` (Task 3), `PolicyEngine`, `CacheState` (Task 6)
- Produces:
  - `SQLiteStore(db_path: Path)`（WAL 模式；表 `routing_decisions`, `telemetry_events`, `session_assignments`, `rollout_state`, `blocked_versions`；`telemetry_events` 支持 `route_source: Literal["sidecar_routed", "plugin_fail_closed", "sidecar_fallback", "manual_override"]`，允许插件本地短路或离线环形缓冲恢复补发的自生成 `trace_id` 独立落库而不触发外键报错）
  - `assign_bucket(store: SQLiteStore, session_id: str, rollout_id: str, stable_version: str, canary_version: str | None, canary_ratio: float) -> tuple[Literal["stable", "canary"], str]`（**会话级粘性绑定**：先查 `session_assignments` 是否已锁定当前 `rollout_id` 下的版本，仅新 `session_id` 执行 SHA-256 分桶并持久化，确保 `20%→50%` 扩量绝不导致存量会话中途切版；若已绑定的 `canary_version` 被回滚拉黑，则自动安全降级至 `stable_version`）
  - `create_app(config: LoadedConfig, registry_dir: Path, db_path: Path, jev_client: JevDecisionClient | None = None) -> FastAPI`（默认绑定 `127.0.0.1:18790`，可通过 `DSH_SMARTSAVER_PORT` 覆盖；协议字段统一 `snake_case`，`POST /v1/route` 支持可选 `candidate_models` 列表过滤，锚点统一返回 `(selected_model, thinking)` 二元组）
  - HTTP Endpoints: `POST /v1/route`, `POST /v1/telemetry`, `GET /v1/health`, `GET /v1/status`

- [ ] **Step 1: Write the failing test**

```python
# tests/control_plane/test_api_route_and_telemetry.py
from fastapi.testclient import TestClient
from control_plane.api.app import create_app

def test_route_fail_closed_on_attachment_or_clipped_packet_without_calling_clef(tmp_path):
    app, spy_clef = _make_test_app(tmp_path, max_packet_tokens=4000)
    client = TestClient(app)
    r1 = client.post("/v1/route", json=_base_route_payload(has_attachment=True))
    assert r1.status_code == 200
    assert r1.json()["selected_model"] == "claude-opus-5-5"
    assert r1.json()["decision_reason"] == "fail_closed_attachment"
    assert spy_clef.call_count == 0

    r2 = client.post("/v1/route", json=_base_route_payload(request_text="word " * 5000))
    assert r2.status_code == 200
    assert r2.json()["selected_model"] == "claude-opus-5-5"
    assert r2.json()["decision_reason"] == "fail_closed_clipped_packet"
    assert spy_clef.call_count == 0

def test_route_calls_clef_once_persists_all_questions_and_handles_malformed_fail_closed(tmp_path):
    app, spy_clef = _make_test_app(tmp_path)
    client = TestClient(app)
    ok = client.post("/v1/route", json=_base_route_payload())
    assert ok.status_code == 200
    assert spy_clef.call_count == 1
    assert len(ok.json()["clef_probs"]) == 9
    # 上报遥测含 cache_hit_ratio、classifier_cost_usd，且兼容插件本地短路/离线恢复的自生成 trace_id
    tel = client.post("/v1/telemetry", json=_base_telemetry_payload(ok.json()["trace_id"], route_source="sidecar_routed", cache_hit_ratio=0.82))
    assert tel.status_code == 202
    orphan_tel = client.post("/v1/telemetry", json=_base_telemetry_payload("plugin-local-uuid-1", route_source="plugin_fail_closed", cache_hit_ratio=0.90))
    assert orphan_tel.status_code == 202
    # 模拟 Clef 返回残缺 JSON -> Fail-Closed 走强模型二元组且仍只调 1 次
    spy_clef.fail_malformed = True
    fb = client.post("/v1/route", json=_base_route_payload())
    assert fb.status_code == 200
    assert (fb.json()["selected_model"], fb.json()["thinking"]) == ("claude-opus-5-5", "max")
    assert fb.json()["decision_reason"] == "fail_closed_classifier_error"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/control_plane/test_api_route_and_telemetry.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `db.py`, `bucketer.py`, `schemas.py`, `app.py`**

`POST /v1/route` 严格按顺序执行：(1) 校验与剥离任何意外传入的 `tool_output`/`hidden_messages`/`reasoning` 字段；(2) 检查 `has_attachment` 或拼接 Routing Packet 超过 `max_packet_tokens=4000` → Fail-Closed 跳过 Clef 返回强锚点；(3) `assign_bucket(session_id)` 选定不可变版本包并原样传全部 `questions.json` 调 `jev_client.classify_once`；(4) 捕获 `MalformedDecisionError`/超时/关键问 `"unclear"` 占优 → Fail-Closed 返回强锚点；(5) 调 `PolicyEngine.choose` 返回 `(selected_model, thinking, fallback_chain, policy_version, bucket, clef_probs, classifier_cost_usd)` 并将全量 ≤9 问落入 SQLite WAL。

- [ ] **Step 4: Run full Plan 1 test suite and verify local latency SLA**

Run: `.venv/bin/pytest tests/ -v`
Expected: ALL PASS，且在测试中校验 `POST /v1/route`（Mock Clef 0ms 下）P95 本地推理耗时 ≤30ms。

- [ ] **Step 5: Commit**

```bash
git add data/schemas/control_plane_v1.schema.json control_plane/storage control_plane/rollout control_plane/api tests/control_plane/test_api_route_and_telemetry.py
git commit -m "feat(control-plane): add FastAPI v1 sidecar with Fail-Closed guards, SQLite WAL, and bucketing"
```
