# DSH Adaptive Router — Plan 2: P4 独立重写 DSH TypeScript 插件 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在本地拉取 `dsh-shift-router` 与 `dsh-system1` 仅作只读设计参考后，从零完全独立重写零外部插件依赖的 TypeScript DSH 插件（`plugin/`），对接本机 FastAPI Sidecar，完整实现每轮路由、Packet 黑名单与 Fail-Closed 短路、Turn Pinning、跨供应商私有 Reasoning 清洗、Prefix 字节稳定保护、多协议执行器与异步全量遥测。

**Architecture:** `plugin/` 是独立 TypeScript 包（pnpm + Vitest + Node 24），先核对 `references/dsh-shift-router` 真实的 DSH 宿主插件生命周期钩子（`setModel`/`thinkingLevel`/消息变换/缓存 token 用量上报），定义显式宿主适配层 `dshHost.ts`，避免自建 HTTP 执行器与宿主流式工具循环或审批 UI 冲突；同时保留轻量多协议适配器供独立联调与回放使用。插件直接解析 `docs/config.yaml`，在每个新用户轮次启动前以 `1500ms` 短超时调用 `http://127.0.0.1:18790/v1/route`（`snake_case` 契约对齐 `data/schemas/control_plane_v1.schema.json`），落实 Turn Pinning、同模型家族续聊 Prefix 字节稳定、跨模型家族/跨协议及 `thinking: max→none` 切换清洗，以及全来源可追踪遥测。

**Tech Stack:** Node.js v24.22.3, `pnpm`, TypeScript 5, `yaml`, `vitest`.

**Spec:** `docs/superpowers/specs/2026-12-01-dsh-adaptive-router-design.md`

---

## Global Constraints

- **完全独立重写，零外部 DSH 插件依赖**：`plugin/package.json` 严禁依赖 `dsh-shift-router` 或 `dsh-system1`；两个开源仓仅克隆至 `references/`（已被 `.gitignore` 忽略）供只读参考。
- **每用户轮次触发 1 次路由**：绝不在 Agent 内部多步工具调用循环中触发 `POST /v1/route`。
- **Routing Packet 黑名单**：仅允许组装 `Request Text`、`Last Two Visible Messages`、`Start of Loaded Skill Prefix`；严禁包含 `tool output`、`attachments`、`hidden messages`、`private reasoning / thinking`。
- **Fail-Closed 与 Manual Override**：用户手动指定模型时直接跳过路由器并在会话内持久化；含附件或 Packet 超 `4,000 tokens` 直接 Fail-Closed 路由最强锚点（不调 Sidecar/Clef）；Sidecar 超时（`1500ms`）或非 2xx 零报错静默回退安全强模型链。
- **Turn Pinning & 权限不变性**：选定 `(model, thinking)` 与 `policy_version` 在 executor 启动前持久化锁定整轮（审批暂停、提问暂停、重连、热回滚不改变进行中的 turn）；工具与审批权限绝不随模型切换改变。
- **Prompt Cache Prefix 稳定与跨家清洗协同**：同供应商续聊严禁向系统提示词/历史消息/工具列表注入动态时间戳或 `trace_id`；**仅在跨供应商切换时**剥离上一供应商私有 reasoning/thinking signature 块。
- **多协议配置源**：读取 `docs/config.yaml` 支持 `anthropic_message`（含 `thinking: none | max`）、`openai_completion`（含 `deepseek-flash` `max_output_tokens: 393216`）与 `openai_response`，同时展开 `llm_base_url`/`llm_auth_token` 环境变量。

## Review Focus

1. **同代理（`sudocode.run`）跨模型家族及 `thinking: max→none` 的上下文清洗边界**：同模型家族续聊（如 `claude-opus-5-5` 同档位连续两轮）必须原样保留前缀字节以保护 Anthropic Prompt Cache；但从 `claude-opus-5-5` 切至同在 `sudocode.run` 下的 `gpt-6.2-sol` 或跨站 `deepseek-flash`，或 `anthropic_message` 从 `thinking="max"` 切回 `"none"` 且上游拒绝历史 thinking 块时，必须剥离私有 `thinking`/`signature` 块避免 API 400，并将实测结果同步至 `thinking_switch_breaks_cache`。（验证归属：Task 4）
2. **审批暂停或断线重连期间控制面发生了热回滚**：正在进行的 turn 必须继续由 Turn Pin 锁定的原 `(modelId, thinking)` 完成，绝不中途换模型。（验证归属：Task 4）
3. **本机 Sidecar 进程未启动（`ECONNREFUSED`）或卡死超过 `1500ms`**：插件必须在 `<=1600ms` 内静默降级至 `strongAnchor`（`claude-opus-5-5:max`）执行，对话零异常中断，生成本地 `traceId` 并标记 `routeSource="sidecar_fallback"` 写入环形缓冲待恢复后补发。（验证归属：Task 3）
4. **工具循环步（tool_result 消息触发的续跑）再次进入拦截器**：拦截器必须识别其非新用户轮次，跳过 `/v1/route` 直接沿用当前 Turn Pin（Clef 调用次数 = 0）。（验证归属：Task 2）
5. **DSH 宿主生命周期对齐与非 `anthropic_message` 模型过滤 `thinking`**：插件在宿主内通过 `dshHost.ts` 钩子切换模型/思考档位而不破坏宿主流式工具循环与审批门禁；独立多协议载荷构造严禁给 `openai_completion` 发送 `thinking` 字段。（验证归属：Task 1 & Task 5）

---

## File Structure

- `references/`（gitignored，已在 Plan 1 Task 1 拉取）: 本地只读对照 `green-dalii/dsh-shift-router` 与 `exoticknight/dsh-system1` 的真实 DSH 插件钩子签名。
- `plugin/package.json`, `plugin/tsconfig.json`, `plugin/vitest.config.ts`: 独立 TS 包工程配置（零外部 DSH 插件依赖）。
- `plugin/src/types/dshHost.ts`, `plugin/src/config/configLoader.ts`: DSH 宿主生命周期契约类型定义，以及与 Python 侧 100% 同构的 TS 版 `docs/config.yaml` 加载器（区分 `modelFamily`/`endpointFamily` 与 `flashAnchor`/`strongAnchor` 二元组）。
- `plugin/src/interceptor/packetBuilder.ts`, `plugin/src/interceptor/turnGate.ts`: Routing Packet 白名单/黑名单过滤、附件与 4K token 截断检测（生成可追踪本地 `traceId` 与 `routeSource`）、Manual Override 与新用户轮次判定。
- `plugin/src/router_client/sidecarClient.ts`, `plugin/src/telemetry/ringQueue.ts`: 默认 `http://127.0.0.1:18790` 短超时（`1500ms`）客户端（显式映射服务端 `snake_case` JSON Schema）、静默降级逻辑与非阻塞异步遥测环形缓冲。
- `plugin/src/execution/turnPin.ts`, `plugin/src/execution/contextSanitizer.ts`, `plugin/src/execution/prefixGuard.ts`: Turn Pinning 持久化、基于 `(modelFamily, llmType, thinking)` 的私有 Reasoning 清洗、Prefix 字节稳定断言。
- `plugin/src/execution/protocolExecutor.ts`, `plugin/src/execution/fallbackRunner.ts`, `plugin/src/index.ts`: 宿主钩子绑定与独立多协议适配器、排序多档 `fallback_chain`、指数退避、失败升级、权限不变性封装与 DSH 插件主入口。

---

### Task 1: 核验 `references/` 宿主契约 + 初始化独立 `plugin/` 工程与 TS 配置加载器

**Files:**
- Create: `plugin/package.json`, `plugin/tsconfig.json`, `plugin/vitest.config.ts`
- Create: `plugin/src/types/dshHost.ts`, `plugin/src/config/configLoader.ts`
- Test: `plugin/tests/configLoader.test.ts`

**Interfaces:**
- Consumes: `docs/config.yaml`, `references/dsh-shift-router`（只读核对钩子签名）
- Produces:
  - `ExecutionModelSpec { modelId: string; thinking: "none" | "max" | null; baseUrl: string; authToken: string; llmType: "anthropic_message" | "openai_completion" | "openai_response"; maxOutputTokens?: number; modelFamily: string; endpointFamily: string }`
  - `DshHostContext` & `DshPluginHooks`（在 `dshHost.ts` 中对齐真实 DSH 插件入口、模型/思考档位切换、上下文消息变换与缓存 token 统计钩子，零外部运行时包依赖）
  - `loadPluginConfig(yamlPath: string, env?: Record<string, string | undefined>): { executionModels: ExecutionModelSpec[]; flashAnchor: ExecutionModelSpec; strongAnchor: ExecutionModelSpec }`

- [ ] **Step 1: 核对 `references/` 宿主插件导出契约并初始化独立 `plugin/`**

Run:
```bash
cd /Sites/dsh-addoil/dsh-smartsaver && pwd
test -d references/dsh-shift-router || git clone --depth 1 https://github.com/green-dalii/dsh-shift-router.git references/dsh-shift-router
test -d references/dsh-system1 || git clone --depth 1 https://github.com/exoticknight/dsh-system1.git references/dsh-system1
git status --short
```
Expected: `references/` 被 `.gitignore` 忽略；阅读 `references/dsh-shift-router` 的 `package.json` 与主入口钩子（确认宿主 `setModel`/思考档位、消息清洗与 usage 回调契约并沉淀到 `plugin/src/types/dshHost.ts`），在 `plugin/` 下初始化 `pnpm` 与 `typescript`, `vitest`, `yaml`（确保 `dependencies` 零外部 DSH 插件依赖）。

- [ ] **Step 2: Write the failing test**

```ts
// plugin/tests/configLoader.test.ts
import { describe, expect, it } from "vitest";
import { loadPluginConfig } from "../src/config/configLoader";

describe("loadPluginConfig", () => {
  it("expands env vars, excludes clef, and maps thinking only for anthropic_message", () => {
    const res = loadPluginConfig(tmpYamlPath, {
      DEEPSEEK_TOKEN: "d", CLAUDE_TOKEN: "c", GPT_TOKEN: "g",
      CLOUDFLARE_TOKEN: "cf", CLOUDFLARE_AI_URL: "https://cf.test/ai/run/",
    });
    expect(res.executionModels.map((m) => `${m.modelId}:${m.thinking}`)).not.toContain("clef:null");
    expect(res.executionModels).toHaveLength(9);
    expect(`${res.strongAnchor.modelId}:${res.strongAnchor.thinking}`).toBe("claude-opus-5-5:max");
    expect(`${res.flashAnchor.modelId}:${res.flashAnchor.thinking}`).toBe("deepseek-flash:null");
  });
});
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pnpm --dir plugin test -- tests/configLoader.test.ts`
Expected: FAIL with module not found.

- [ ] **Step 4: Implement `plugin/src/config/configLoader.ts`**

与 Plan 1 Task 1 保持 100% 同构规则：同时展开 `llm_base_url` 与 `llm_auth_token` 的 `${ENV_VAR}`，剔除 `clef`，仅对 `anthropic_message` 展开 `thinking: "none" | "max"`。

- [ ] **Step 5: Run test to verify it passes & commit**

Run: `pnpm --dir plugin test -- tests/configLoader.test.ts`
Expected: PASS.
```bash
git add plugin/package.json plugin/tsconfig.json plugin/vitest.config.ts plugin/src/config plugin/tests/configLoader.test.ts
git commit -m "feat(plugin): init standalone TS package and config.yaml loader"
```

---

### Task 2: 每轮拦截器、Manual Override、Packet 黑名单与 Fail-Closed 短路

**Files:**
- Create: `plugin/src/interceptor/packetBuilder.ts`, `plugin/src/interceptor/turnGate.ts`
- Test: `plugin/tests/interceptor.test.ts`

**Interfaces:**
- Consumes: `TurnPinRecord` (Task 4 interface shape), `SessionMessage`
- Produces:
  - `RouteSource = "sidecar_routed" | "plugin_fail_closed" | "sidecar_fallback" | "manual_override"`
  - `PacketBuildResult = { status: "ok"; packet: RoutingPacket; estimatedTokens: number } | { status: "fail_closed"; traceId: string; routeSource: "plugin_fail_closed"; reason: "attachment" | "clipped_packet" }`
  - `buildRoutingPacket(input: { requestText: string; messages: SessionMessage[]; loadedSkillPrefix: string; hasAttachment: boolean; maxPacketTokens?: number }): PacketBuildResult`
  - `evaluateTurnGate(ctx: { isNewUserTurn: boolean; manualOverrideModel?: { modelId: string; thinking: "none" | "max" | null }; activePin?: TurnPinRecord }): { action: "use_manual" | "reuse_pin" | "route_now"; traceId?: string; routeSource?: RouteSource; pinnedSpec?: { modelId: string; thinking: "none" | "max" | null } }`

- [ ] **Step 1: Write the failing test**

```ts
// plugin/tests/interceptor.test.ts
import { describe, expect, it } from "vitest";
import { buildRoutingPacket } from "../src/interceptor/packetBuilder";
import { evaluateTurnGate } from "../src/interceptor/turnGate";

describe("Routing Packet & Turn Gate", () => {
  it("strips tool_output, hidden, and reasoning messages and keeps only last two visible", () => {
    const res = buildRoutingPacket({
      requestText: "fix bug",
      loadedSkillPrefix: "skill-a",
      hasAttachment: false,
      messages: [
        { role: "user", visible: true, text: "m1" },
        { role: "tool", visible: false, text: "SECRET_TOOL_OUT" },
        { role: "assistant", visible: true, text: "m2", privateReasoning: "SECRET_THINK" },
        { role: "user", visible: true, text: "m3" },
      ],
    });
    expect(res.status).toBe("ok");
    if (res.status === "ok") {
      expect(JSON.stringify(res.packet)).not.toContain("SECRET_TOOL_OUT");
      expect(JSON.stringify(res.packet)).not.toContain("SECRET_THINK");
      expect(res.packet.lastTwoVisibleMessages).toHaveLength(2);
    }
  });

  it("returns fail_closed on attachment or >4000 token packet, and skips routing on tool loop steps", () => {
    expect(buildRoutingPacket({ requestText: "x", messages: [], loadedSkillPrefix: "", hasAttachment: true }).status).toBe("fail_closed");
    expect(buildRoutingPacket({ requestText: "w ".repeat(5000), messages: [], loadedSkillPrefix: "", hasAttachment: false }).status).toBe("fail_closed");
    expect(evaluateTurnGate({ isNewUserTurn: false, activePin: { turnId: "t1", modelId: "deepseek-flash", thinking: null, policyVersion: "v1" } }).action).toBe("reuse_pin");
    expect(evaluateTurnGate({ isNewUserTurn: true, manualOverrideModel: { modelId: "claude-opus-5-5", thinking: "max" } }).action).toBe("use_manual");
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pnpm --dir plugin test -- tests/interceptor.test.ts`
Expected: FAIL.

- [ ] **Step 3: Implement `packetBuilder.ts` and `turnGate.ts`**

黑名单硬过滤 `role === "tool"`、`visible === false`、`attachments` 与 `privateReasoning`；超出 `maxPacketTokens=4000` 或 `hasAttachment=true` 返回 `fail_closed`。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `pnpm --dir plugin test -- tests/interceptor.test.ts`
Expected: PASS.
```bash
git add plugin/src/interceptor plugin/tests/interceptor.test.ts
git commit -m "feat(plugin): add turn gate, manual override, and strict routing packet blacklist"
```

---

### Task 3: 1500ms 短超时 Sidecar 客户端与异步非阻塞遥测环形缓冲

**Files:**
- Create: `plugin/src/router_client/sidecarClient.ts`, `plugin/src/telemetry/ringQueue.ts`
- Test: `plugin/tests/sidecarClient.test.ts`

**Interfaces:**
- Consumes: `RoutingPacket`, `RouteSource` (Task 2), `ExecutionModelSpec` (Task 1), `data/schemas/control_plane_v1.schema.json` (Plan 1 Task 7)
- Produces:
  - `DEFAULT_SIDECAR_URL = process.env.DSH_SMARTSAVER_URL ?? "http://127.0.0.1:18790"`
  - `SidecarRouteResponse { traceId: string; routeSource: RouteSource; selectedModel: string; thinking: "none" | "max" | null; policyVersion: string; bucket: "stable" | "canary"; fallbackChain: Array<{ modelId: string; thinking: "none" | "max" | null }>; classifierCostUsd: number; decisionReason: string; fallbackTriggered: boolean }`
  - `SidecarClient.route(req: SidecarRouteRequest, strongAnchor: ExecutionModelSpec): Promise<SidecarRouteResponse>`（线协议严格按 `data/schemas/control_plane_v1.schema.json` 的 `snake_case` 收发并在内部映射为 TS `camelCase`；默认 `timeoutMs=1500`，断网/超时/5xx 永不抛错，生成本地 `traceId` 并返回 `routeSource="sidecar_fallback"`, `fallbackTriggered=true` 与 `strongAnchor`）
  - `TelemetryRingQueue(endpointUrl: string, maxItems?: number)`：`enqueue(event: TelemetryPayload): void`（序列化为服务端 `snake_case` 格式含 `route_source`，fire-and-forget，失败暂存环形缓冲并在后续请求异步补发）

- [ ] **Step 1: Write the failing test**

```ts
// plugin/tests/sidecarClient.test.ts
import { describe, expect, it } from "vitest";
import { SidecarClient } from "../src/router_client/sidecarClient";
import { TelemetryRingQueue } from "../src/telemetry/ringQueue";

describe("SidecarClient & TelemetryRingQueue", () => {
  it("silently degrades to strongAnchor on ECONNREFUSED or >1500ms timeout", async () => {
    const slowFetch = (_u: string, init?: RequestInit) =>
      new Promise<Response>((_res, rej) => init?.signal?.addEventListener("abort", () => rej(new Error("aborted"))));
    const client = new SidecarClient("http://127.0.0.1:18790", { timeoutMs: 80, fetchImpl: slowFetch as typeof fetch });
    const res = await client.route(sampleRouteReq, strongAnchorSpec);
    expect(`${res.selectedModel}:${res.thinking}`).toBe(`${strongAnchorSpec.modelId}:${strongAnchorSpec.thinking}`);
    expect(res.routeSource).toBe("sidecar_fallback");
    expect(res.fallbackTriggered).toBe(true);
  });

  it("buffers failed telemetry events in bounded ring queue and flushes snake_case wire payload later", async () => {
    let online = false;
    const sent: Array<Record<string, unknown>> = [];
    const queue = new TelemetryRingQueue("http://127.0.0.1:18790/v1/telemetry", 2, async (_u, init) => {
      if (!online) throw new Error("ECONNREFUSED");
      sent.push(JSON.parse(String(init?.body)));
      return new Response(null, { status: 202 });
    });
    queue.enqueue({ traceId: "1", routeSource: "sidecar_routed", cacheHitRatio: 0.9 });
    queue.enqueue({ traceId: "2", routeSource: "plugin_fail_closed", cacheHitRatio: 0.8 });
    queue.enqueue({ traceId: "3", routeSource: "sidecar_fallback", cacheHitRatio: 0.7 }); // 覆盖最旧的 "1"
    online = true;
    await queue.flush();
    expect(sent).toHaveLength(2);
    expect(sent[0]).toMatchObject({ trace_id: "2", route_source: "plugin_fail_closed", cache_hit_ratio: 0.8 });
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pnpm --dir plugin test -- tests/sidecarClient.test.ts`
Expected: FAIL.

- [ ] **Step 3: Implement `sidecarClient.ts` and `ringQueue.ts`**

使用 `AbortController` 实现严格超时保护，任何网络/超时/非 2xx 均捕获并降级到 `strongAnchor` + 标记 `fallbackTriggered: true`。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `pnpm --dir plugin test -- tests/sidecarClient.test.ts`
Expected: PASS.
```bash
git add plugin/src/router_client plugin/src/telemetry plugin/tests/sidecarClient.test.ts
git commit -m "feat(plugin): add 1500ms fail-safe sidecar client and non-blocking telemetry ring queue"
```

---

### Task 4: Turn Pinning、Prefix 字节稳定守卫与跨供应商私有 Reasoning 清洗

**Files:**
- Create: `plugin/src/execution/turnPin.ts`, `plugin/src/execution/contextSanitizer.ts`, `plugin/src/execution/prefixGuard.ts`
- Test: `plugin/tests/turnPinAndSanitizer.test.ts`

**Interfaces:**
- Consumes: `ExecutionModelSpec` (Task 1)
- Produces:
  - `TurnPinStore`: `pinTurn(sessionId: string, turnId: string, record: TurnPinRecord): void`, `getPin(sessionId: string, turnId: string): TurnPinRecord | undefined`（持久化到会话状态，确保暂停/重连/热回滚不漂移）
  - `sanitizeForModelTransition(messages: ConversationMessage[], fromSpec: Pick<ExecutionModelSpec, "modelFamily" | "llmType" | "thinking"> | null, toSpec: Pick<ExecutionModelSpec, "modelFamily" | "llmType" | "thinking">, opts?: { stripThinkingOnAnthropicDisable?: boolean }): ConversationMessage[]`（**同 `(modelFamily, llmType)` 且未关闭 thinking 时原引用字节级不变**；跨模型家族/跨协议——包括同在 `sudocode.run` 下的 `claude` → `gpt`——或 `anthropic_message` 从 `thinking="max"` 切 `"none"` 且开启兼容剥离时，清理 `thinking` / `redacted_thinking` / `reasoning` / `signature` 私有块，保留纯文本与标准 tool_use / tool_result）
  - `assertPrefixByteStable(prevPrefixSerialized: string, nextPrefixSerialized: string): boolean`

- [ ] **Step 1: Write the failing test**

```ts
// plugin/tests/turnPinAndSanitizer.test.ts
import { describe, expect, it } from "vitest";
import { sanitizeForModelTransition } from "../src/execution/contextSanitizer";
import { TurnPinStore } from "../src/execution/turnPin";

describe("TurnPin & Model-Transition Context Sanitization", () => {
  it("preserves exact prefix bytes on same-family continuation and strips private reasoning across families even on same proxy", () => {
    const history = [
      { role: "assistant" as const, content: [{ type: "thinking", thinking: "chain", signature: "sig-1" }, { type: "text", text: "done" }] },
    ];
    const opusMax = { modelFamily: "claude", llmType: "anthropic_message" as const, thinking: "max" as const };
    const gptOnSameProxy = { modelFamily: "gpt", llmType: "openai_completion" as const, thinking: null };
    const same = sanitizeForModelTransition(history, opusMax, opusMax);
    expect(JSON.stringify(same)).toBe(JSON.stringify(history)); // 字节级一致保护 Prompt Cache

    const cross = sanitizeForModelTransition(history, opusMax, gptOnSameProxy);
    expect(JSON.stringify(cross)).not.toContain("sig-1");
    expect(JSON.stringify(cross)).not.toContain("thinking");
    expect(JSON.stringify(cross)).toContain("done");
  });

  it("keeps active turn pinned across reconnect or policy hot-rollback", () => {
    const store = new TurnPinStore();
    store.pinTurn("s1", "turn-7", { turnId: "turn-7", modelId: "deepseek-flash", thinking: null, policyVersion: "v2-canary" });
    expect(store.getPin("s1", "turn-7")?.modelId).toBe("deepseek-flash");
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pnpm --dir plugin test -- tests/turnPinAndSanitizer.test.ts`
Expected: FAIL.

- [ ] **Step 3: Implement `turnPin.ts`, `contextSanitizer.ts`, `prefixGuard.ts`**

`contextSanitizer.ts` 严格检查 `fromProviderFamily === toProviderFamily` 时直接原样返回，杜绝破坏服务端 KV Cache Prefix Hash；跨供应商时深拷贝过滤所有 `type === "thinking" | "redacted_thinking" | "reasoning"` 块及供应商私有 signature 元数据。

- [ ] **Step 4: Run test to verify it passes & commit**

Run: `pnpm --dir plugin test -- tests/turnPinAndSanitizer.test.ts`
Expected: PASS.
```bash
git add plugin/src/execution/turnPin.ts plugin/src/execution/contextSanitizer.ts plugin/src/execution/prefixGuard.ts plugin/tests/turnPinAndSanitizer.test.ts
git commit -m "feat(plugin): add turn pinning, prefix stability guard, and cross-provider reasoning sanitizer"
```

---

### Task 5: 多协议执行器、多档 Fallback/退避/失败升级与独立 DSH 插件入口

**Files:**
- Create: `plugin/src/execution/protocolExecutor.ts`, `plugin/src/execution/fallbackRunner.ts`, `plugin/src/index.ts`
- Test: `plugin/tests/pluginEndToEnd.test.ts`

**Interfaces:**
- Consumes: `loadPluginConfig`, `DshPluginHooks` (Task 1), `buildRoutingPacket`, `evaluateTurnGate` (Task 2), `SidecarClient`, `TelemetryRingQueue` (Task 3), `TurnPinStore`, `sanitizeForModelTransition` (Task 4)
- Produces:
  - `buildProviderPayload(spec: ExecutionModelSpec, messages: ConversationMessage[], tools: ToolDef[]): { url: string; headers: Record<string, string>; body: Record<string, unknown> }`（仅 `anthropic_message` 注入 `thinking`；`openai_completion` 注入 `max_output_tokens`；工具与审批定义原样透传不变）
  - `executeWithFallbackChain(chain: ExecutionModelSpec[], runner: ExecuteFn, opts?: { maxRetries?: number; baseBackoffMs?: number }): Promise<ExecutionOutcome>`（记录 `escalated`, `retryCount`, `cacheHitRatio`, `cacheBreakCount`）
  - `createAdaptiveRouterPlugin(opts: PluginInitOptions): DshPlugin`（参考 `references/dsh-shift-router` 生命周期接口，独立零外部插件依赖导出）

- [ ] **Step 1: Write the failing test**

```ts
// plugin/tests/pluginEndToEnd.test.ts
import { describe, expect, it } from "vitest";
import { buildProviderPayload } from "../src/execution/protocolExecutor";
import { executeWithFallbackChain } from "../src/execution/fallbackRunner";

describe("Protocol Executor & Fallback Chain", () => {
  it("never sends Anthropic thinking field to openai_completion and keeps identical tools across models", () => {
    const tools = [{ name: "run_shell", approvalRequired: true }];
    const dsPayload = buildProviderPayload(deepseekSpec, sampleMsgs, tools);
    expect(dsPayload.body).not.toHaveProperty("thinking");
    expect(dsPayload.body.tools).toEqual(tools);
    const claudeMax = buildProviderPayload(claudeOpusMaxSpec, sampleMsgs, tools);
    expect(claudeMax.body).toHaveProperty("thinking");
    expect(claudeMax.body.tools).toEqual(tools);
  });

  it("escalates down ordered fallbackChain with exponential backoff and marks escalated=true", async () => {
    const attempted: string[] = [];
    const out = await executeWithFallbackChain([deepseekSpec, claudeOpusNoneSpec], async (spec) => {
      attempted.push(spec.modelId);
      if (spec.modelId === "deepseek-flash") throw new Error("429 rate limit");
      return { text: "ok", inputTokens: 1000, cachedTokens: 800, outputTokens: 200, costUsd: 0.01 };
    }, { maxRetries: 1, baseBackoffMs: 1 });
    expect(attempted).toEqual(["deepseek-flash", "claude-opus-5-5"]);
    expect(out.escalated).toBe(true);
    expect(out.cacheHitRatio).toBeCloseTo(0.8);
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pnpm --dir plugin test -- tests/pluginEndToEnd.test.ts`
Expected: FAIL.

- [ ] **Step 3: Implement `protocolExecutor.ts`, `fallbackRunner.ts`, and `plugin/src/index.ts`**

`plugin/src/index.ts` 对接 `dshHost.ts` 宿主生命周期钩子（在宿主环境下通过原生模型/思考档位切换与消息过滤钩子工作，不劫持宿主流式工具循环和审批门禁；在独立运行/回放模式下可调用 `protocolExecutor.ts` + `fallbackRunner.ts`），串联拦截器、Sidecar 客户端、Turn Pinning、模型切换清洗与异步遥测队列，并在联调测试中实测 `sudocode.run` 下 `thinking: none ↔ max` 缓存命中行为以写回 `thinking_switch_breaks_cache`。

- [ ] **Step 4: Run full plugin test suite & typecheck**

Run: `pnpm --dir plugin exec tsc --noEmit && pnpm --dir plugin test`
Expected: 0 TypeScript errors，ALL Vitest tests PASS；验证 `plugin/package.json` 不含 `dsh-system1` 或 `dsh-shift-router`。

- [ ] **Step 5: Commit**

```bash
git add plugin/src/execution plugin/src/index.ts plugin/tests/pluginEndToEnd.test.ts
git commit -m "feat(plugin): implement standalone multi-protocol executor, fallback chain, and DSH entry"
```
