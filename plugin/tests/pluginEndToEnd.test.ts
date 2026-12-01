import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import type { ExecutionModelSpec, LoadedPluginConfig } from "../src/config/configLoader.js";
import {
  buildProviderPayload,
  executeProviderRequest,
} from "../src/execution/protocolExecutor.js";
import { executeWithFallbackChain } from "../src/execution/fallbackRunner.js";
import {
  assertPrefixByteStable,
  serializeStablePrefix,
} from "../src/execution/prefixGuard.js";
import {
  createAdaptiveRouterPlugin,
  DEFAULT_STRIP_THINKING_ON_ANTHROPIC_DISABLE,
  DEFAULT_THINKING_SWITCH_BREAKS_CACHE,
  dshAdaptiveRouterPlugin,
  name as pluginName,
  inject as pluginInject,
  apply as pluginApply,
} from "../src/index.js";
import type {
  DshAgent,
  DshCommandDefinition,
  DshHostContext,
  DshHostEventMap,
  DshLlmCallConfig,
  DshPreStepDecision,
  DshRequestErrorAction,
  DshSession,
  DshToolDefinition,
} from "../src/types/dshHost.js";
import type { ConversationMessage } from "../src/execution/contextSanitizer.js";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = resolve(THIS_DIR, "..");
const REPO_ROOT = resolve(PLUGIN_ROOT, "..");
const SCHEMA_PATH = resolve(REPO_ROOT, "data/schemas/control_plane_v1.schema.json");
const tempDirs: string[] = [];

function createTempPinPersistPath(): string {
  const dir = mkdtempSync(join(tmpdir(), "dsh-smartsaver-e2e-"));
  tempDirs.push(dir);
  return join(dir, "turn-pins.json");
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

const deepseekSpec: ExecutionModelSpec = {
  modelId: "deepseek-flash",
  thinking: null,
  baseUrl: "https://api.deepseek.com/",
  authToken: "ds-test-token",
  llmType: "openai_completion",
  maxOutputTokens: 393216,
  modelFamily: "deepseek",
  endpointFamily: "api.deepseek.com:openai_completion",
};

const claudeOpusMaxSpec: ExecutionModelSpec = {
  modelId: "claude-opus-5-5",
  thinking: "max",
  baseUrl: "https://sudocode.run",
  authToken: "cl-test-token",
  llmType: "anthropic_message",
  modelFamily: "claude",
  endpointFamily: "sudocode.run:anthropic_message",
};

const claudeOpusNoneSpec: ExecutionModelSpec = {
  modelId: "claude-opus-5-5",
  thinking: "none",
  baseUrl: "https://sudocode.run",
  authToken: "cl-test-token",
  llmType: "anthropic_message",
  modelFamily: "claude",
  endpointFamily: "sudocode.run:anthropic_message",
};

const gptSolSpec: ExecutionModelSpec = {
  modelId: "gpt-6.2-sol",
  thinking: null,
  baseUrl: "https://sudocode.run",
  authToken: "gp-test-token",
  llmType: "openai_completion",
  modelFamily: "gpt",
  endpointFamily: "sudocode.run:openai_completion",
};

const gptAstraSpec: ExecutionModelSpec = {
  modelId: "gpt-6.2-astra",
  thinking: null,
  baseUrl: "https://sudocode.run",
  authToken: "gp-test-token",
  llmType: "openai_completion",
  modelFamily: "gpt",
  endpointFamily: "sudocode.run:openai_completion",
};

const openaiRespSpec: ExecutionModelSpec = {
  modelId: "gpt-6.2-resp",
  thinking: null,
  baseUrl: "https://api.openai.example",
  authToken: "oa-test-token",
  llmType: "openai_response",
  maxOutputTokens: 4096,
  modelFamily: "gpt",
  endpointFamily: "api.openai.example:openai_response",
};

const sampleConfig: LoadedPluginConfig = {
  executionModels: [
    deepseekSpec,
    claudeOpusNoneSpec,
    claudeOpusMaxSpec,
    gptAstraSpec,
    gptSolSpec,
  ],
  flashAnchor: deepseekSpec,
  strongAnchor: claudeOpusMaxSpec,
  decisionModel: {
    modelId: "clef",
    baseUrl: "https://cf.example/ai/run/",
    authToken: "cf-test-token",
    llmType: "openai_response",
  },
  rawEntriesCount: 4,
};

const sampleMsgs: ConversationMessage[] = [
  { role: "user", content: [{ type: "text", text: "Fix the failing unit test." }] },
];

interface MockHostHarness {
  ctx: DshHostContext;
  commands: Map<string, DshCommandDefinition>;
  emitPreStep: (
    payload: Parameters<DshHostEventMap["agent/pre-step"]>[0],
  ) => Promise<DshPreStepDecision>;
  emitRequest: (agent: DshAgent, baseConfig: DshLlmCallConfig) => Promise<DshLlmCallConfig>;
  emitRequestError: (
    payload: Parameters<DshHostEventMap["agent/request-error"]>[0],
  ) => Promise<DshRequestErrorAction>;
  emitTurnStopping: (agent: DshAgent) => Promise<void>;
  emitSessionEvent: (
    session: DshSession,
    event: Parameters<DshHostEventMap["session/event"]>[1],
  ) => void;
  emitToolResult: (
    exec: Parameters<DshHostEventMap["tools/result"]>[0],
    result: Parameters<DshHostEventMap["tools/result"]>[1],
  ) => void;
}

function createMockHostHarness(): MockHostHarness {
  const listeners = new Map<string, Array<(...args: unknown[]) => unknown>>();
  const agentsMap = new Map<string, DshAgent>();
  const toolsMap = new Map<string, DshToolDefinition>();
  const commandsMap = new Map<string, DshCommandDefinition>();

  const ctx: DshHostContext = {
    llm: {
      resolveModelInfo: async (provider, model) => ({
        provider,
        model,
        reasoning: { efforts: ["none", "max"] },
      }),
      listProviders: () => [
        { id: "deepseek" },
        { id: "claude" },
        { id: "gpt" },
      ],
      listModels: async () => [],
      stream: async function* () {
        yield { type: "finish", reason: { kind: "stop" } };
      },
    },
    tools: {
      get: (toolName) => toolsMap.get(toolName),
      register: (tool) => {
        toolsMap.set(tool.name, tool);
        return () => toolsMap.delete(tool.name);
      },
    },
    commands: {
      register: (def) => {
        commandsMap.set(def.name, def);
        return () => commandsMap.delete(def.name);
      },
    },
    agents: {
      get: (sessionId) => agentsMap.get(sessionId),
    },
    systemPrompt: {
      section: () => () => undefined,
      variable: () => () => undefined,
    },
    logger: {
      info: () => undefined,
      warn: () => undefined,
      error: () => undefined,
      debug: () => undefined,
    },
    on(event, listener) {
      const list = listeners.get(event) ?? [];
      list.push(listener as (...args: unknown[]) => unknown);
      listeners.set(event, list);
      return () => {
        const cur = listeners.get(event) ?? [];
        listeners.set(
          event,
          cur.filter((fn) => fn !== (listener as unknown)),
        );
      };
    },
    get: () => undefined,
    inject: () => () => undefined,
    effect: (cb) => {
      const dispose = cb();
      return () => {
        if (typeof dispose === "function") dispose();
      };
    },
  };

  async function runWaterfall<T>(
    event: string,
    payload: unknown,
    terminal: () => Promise<T>,
  ): Promise<T> {
    const fns = (listeners.get(event) ?? []) as Array<
      (p: unknown, next: () => Promise<T>) => Promise<T>
    >;
    let idx = 0;
    const next = (): Promise<T> => {
      if (idx < fns.length) {
        const fn = fns[idx++]!;
        return fn(payload, next);
      }
      return terminal();
    };
    return next();
  }

  return {
    ctx,
    commands: commandsMap,
    emitPreStep: (payload) => {
      agentsMap.set(payload.agent.session.id, payload.agent);
      return runWaterfall<DshPreStepDecision>("agent/pre-step", payload, async () => ({
        kind: "enter",
        messages: payload.messages,
      }));
    },
    emitRequest: (agent, baseConfig) => {
      agentsMap.set(agent.session.id, agent);
      return runWaterfall<DshLlmCallConfig>("agent/request", { agent }, async () => baseConfig);
    },
    emitRequestError: (payload) => {
      agentsMap.set(payload.agent.session.id, payload.agent);
      return runWaterfall<DshRequestErrorAction>("agent/request-error", payload, async () => ({
        kind: "fail",
      }));
    },
    emitTurnStopping: async (agent) => {
      const fns = (listeners.get("agent/turn-stopping") ?? []) as Array<
        (p: { agent: DshAgent }) => Promise<void> | void
      >;
      for (const fn of fns) {
        await fn({ agent });
      }
    },
    emitSessionEvent: (session, event) => {
      const fns = (listeners.get("session/event") ?? []) as Array<
        (s: DshSession, e: Parameters<DshHostEventMap["session/event"]>[1]) => void
      >;
      for (const fn of fns) {
        fn(session, event);
      }
    },
    emitToolResult: (exec, result) => {
      const fns = (listeners.get("tools/result") ?? []) as Array<
        (
          e: Parameters<DshHostEventMap["tools/result"]>[0],
          r: Parameters<DshHostEventMap["tools/result"]>[1],
        ) => void
      >;
      for (const fn of fns) {
        fn(exec, result);
      }
    },
  };
}

function makeAgent(
  sessionId: string,
  origin: "user" | "subagent" = "user",
  delegationDepth = 0,
): {
  agent: DshAgent;
  selectedLog: Array<{ provider: string; model: string; reasoningEffort?: string }>;
} {
  const selectedLog: Array<{ provider: string; model: string; reasoningEffort?: string }> = [];
  let current = { provider: "claude", model: "claude-opus-5-5", reasoningEffort: "max" as string | undefined };
  const agent: DshAgent = {
    session: {
      id: sessionId,
      header: {
        id: sessionId,
        origin,
        delegationDepth,
        createdAt: 1700000000000,
      },
    },
    model: {
      current: () => current,
      select: (sel) => {
        selectedLog.push(sel);
        current = { provider: sel.provider, model: sel.model, reasoningEffort: sel.reasoningEffort };
      },
    },
  };
  return { agent, selectedLog };
}

describe("Protocol Executor & Fallback Chain", () => {
  it("never sends Anthropic thinking field to openai_completion/openai_response and keeps identical tools across models", () => {
    const tools: DshToolDefinition[] = [
      { name: "run_shell", description: "Run shell command", approvalRequired: true },
      { name: "read_file", approvalRequired: false },
    ];

    const dsPayload = buildProviderPayload(deepseekSpec, sampleMsgs, tools);
    expect(dsPayload.url).toBe("https://api.deepseek.com/v1/chat/completions");
    expect(dsPayload.headers.authorization).toBe("Bearer ds-test-token");
    expect(dsPayload.body).not.toHaveProperty("thinking");
    expect(dsPayload.body.max_output_tokens).toBe(393216);
    expect(dsPayload.body.max_tokens).toBe(393216);
    expect(dsPayload.body.tools).toEqual(tools);

    const gptPayload = buildProviderPayload(gptSolSpec, sampleMsgs, tools);
    expect(gptPayload.url).toBe("https://sudocode.run/v1/chat/completions");
    expect(gptPayload.body).not.toHaveProperty("thinking");
    expect(gptPayload.body.tools).toEqual(tools);

    const respPayload = buildProviderPayload(openaiRespSpec, sampleMsgs, tools);
    expect(respPayload.url).toBe("https://api.openai.example/v1/responses");
    expect(respPayload.body).not.toHaveProperty("thinking");
    expect(respPayload.body.max_output_tokens).toBe(4096);
    expect(respPayload.body.tools).toEqual(tools);

    const claudeMax = buildProviderPayload(claudeOpusMaxSpec, sampleMsgs, tools, {
      system: "You are a precise engineer.",
    });
    expect(claudeMax.url).toBe("https://sudocode.run/v1/messages");
    expect(claudeMax.headers["x-api-key"]).toBe("cl-test-token");
    expect(claudeMax.headers["anthropic-version"]).toBe("2023-06-01");
    expect(claudeMax.body).toHaveProperty("thinking");
    expect(claudeMax.body.thinking).toMatchObject({ type: "enabled" });
    expect(claudeMax.body.tools).toEqual(tools);

    const claudeNone = buildProviderPayload(claudeOpusNoneSpec, sampleMsgs, tools);
    expect(claudeNone.body.thinking).toEqual({ type: "disabled" });
    expect(claudeNone.body.tools).toEqual(tools);
  });

  it("executes provider HTTP requests and normalizes Anthropic & OpenAI cache usage", async () => {
    const anthropicResult = await executeProviderRequest(
      claudeOpusMaxSpec,
      sampleMsgs,
      [],
      {
        fetchImpl: (async () =>
          new Response(
            JSON.stringify({
              content: [
                { type: "thinking", thinking: "plan", signature: "sig-1" },
                { type: "text", text: "Fixed it." },
              ],
              usage: {
                input_tokens: 100,
                cache_read_input_tokens: 800,
                cache_creation_input_tokens: 100,
                output_tokens: 50,
              },
            }),
            { status: 200 },
          )) as typeof fetch,
      },
    );
    expect(anthropicResult.text).toBe("Fixed it.");
    expect(anthropicResult.inputTokens).toBe(1000);
    expect(anthropicResult.cachedTokens).toBe(800);
    expect(anthropicResult.cacheWriteTokens).toBe(100);
    expect(anthropicResult.outputTokens).toBe(50);

    const openaiResult = await executeProviderRequest(deepseekSpec, sampleMsgs, [], {
      fetchImpl: (async () =>
        new Response(
          JSON.stringify({
            choices: [{ message: { role: "assistant", content: "Done." } }],
            usage: {
              prompt_tokens: 500,
              prompt_cache_hit_tokens: 400,
              completion_tokens: 40,
            },
          }),
          { status: 200 },
        )) as typeof fetch,
    });
    expect(openaiResult.text).toBe("Done.");
    expect(openaiResult.inputTokens).toBe(500);
    expect(openaiResult.cachedTokens).toBe(400);
    expect(openaiResult.outputTokens).toBe(40);
  });

  it("escalates down ordered fallbackChain with exponential backoff and marks escalated=true", async () => {
    const attempted: string[] = [];
    const sleepCalls: number[] = [];

    const outImmediate = await executeWithFallbackChain(
      [deepseekSpec, claudeOpusNoneSpec],
      async (spec) => {
        attempted.push(spec.modelId);
        if (spec.modelId === "deepseek-flash") throw new Error("429 rate limit");
        return { text: "ok", inputTokens: 1000, cachedTokens: 800, outputTokens: 200, costUsd: 0.01 };
      },
      { maxRetries: 0, baseBackoffMs: 1 },
    );
    expect(attempted).toEqual(["deepseek-flash", "claude-opus-5-5"]);
    expect(outImmediate.escalated).toBe(true);
    expect(outImmediate.retryCount).toBe(0);
    expect(outImmediate.cacheHitRatio).toBeCloseTo(0.8);
    expect(outImmediate.spec.modelId).toBe("claude-opus-5-5");

    const attemptedWithBackoff: string[] = [];
    const outBackoff = await executeWithFallbackChain(
      [deepseekSpec, claudeOpusMaxSpec],
      async (spec) => {
        attemptedWithBackoff.push(spec.modelId);
        if (spec.modelId === "deepseek-flash") {
          const err = new Error("503 service unavailable") as Error & { status?: number };
          err.status = 503;
          throw err;
        }
        return { text: "recovered", inputTokens: 2000, cachedTokens: 0, outputTokens: 100, costUsd: 0.05 };
      },
      {
        maxRetries: 2,
        baseBackoffMs: 10,
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        },
        previousSpec: deepseekSpec,
      },
    );
    expect(attemptedWithBackoff).toEqual([
      "deepseek-flash",
      "deepseek-flash",
      "deepseek-flash",
      "claude-opus-5-5",
    ]);
    expect(sleepCalls).toEqual([10, 20]);
    expect(outBackoff.retryCount).toBe(2);
    expect(outBackoff.escalated).toBe(true);
    expect(outBackoff.cacheBreakCount).toBe(1);
    expect(outBackoff.attemptedModels).toEqual(["deepseek-flash", "claude-opus-5-5"]);
    expect(outBackoff.spec).toEqual(claudeOpusMaxSpec);
  });

  it("recovers on same-model retry without escalation", async () => {
    let calls = 0;
    const sleepCalls: number[] = [];
    const out = await executeWithFallbackChain(
      [deepseekSpec, claudeOpusMaxSpec],
      async () => {
        calls += 1;
        if (calls === 1) throw new Error("429 temporary");
        return { text: "ok", inputTokens: 1000, cachedTokens: 900, outputTokens: 50, costUsd: 0.001 };
      },
      {
        maxRetries: 2,
        baseBackoffMs: 5,
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        },
        previousSpec: deepseekSpec,
      },
    );

    expect(calls).toBe(2);
    expect(sleepCalls).toEqual([5]);
    expect(out.escalated).toBe(false);
    expect(out.retryCount).toBe(1);
    expect(out.cacheBreakCount).toBe(0);
    expect(out.cacheHitRatio).toBeCloseTo(0.9);
  });

  it("skips retries on non-transient HTTP 400 and escalates immediately", async () => {
    const attempted: string[] = [];
    const sleepCalls: number[] = [];
    const out = await executeWithFallbackChain(
      [deepseekSpec, claudeOpusMaxSpec],
      async (spec) => {
        attempted.push(spec.modelId);
        if (spec.modelId === "deepseek-flash") {
          const err = new Error("HTTP 400 bad request") as Error & { status?: number };
          err.status = 400;
          throw err;
        }
        return { text: "ok", inputTokens: 200, cachedTokens: 0, outputTokens: 20, costUsd: 0.005 };
      },
      {
        maxRetries: 3,
        baseBackoffMs: 25,
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        },
      },
    );
    expect(attempted).toEqual(["deepseek-flash", "claude-opus-5-5"]);
    expect(sleepCalls).toEqual([]);
    expect(out.retryCount).toBe(0);
    expect(out.escalated).toBe(true);
  });
});

describe("Adaptive Router Plugin End-to-End (DSH Host Lifecycle & Standalone)", () => {
  it("exports standalone DshPluginModule contract free of external DSH deps", () => {
    const pkg = JSON.parse(readFileSync(resolve(PLUGIN_ROOT, "package.json"), "utf8")) as {
      dependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
    };
    const deps = [
      ...Object.keys(pkg.dependencies ?? {}),
      ...Object.keys(pkg.devDependencies ?? {}),
    ];
    expect(deps).not.toContain("dsh-shift-router");
    expect(deps).not.toContain("dsh-system1");

    expect(pluginName).toBe("dsh-smartsaver");
    expect(pluginInject).toEqual(["llm", "tools", "commands", "agents", "systemPrompt"]);
    expect(typeof pluginApply).toBe("function");
    expect(dshAdaptiveRouterPlugin.name).toBe("dsh-smartsaver");
  });

  it("routes once per new user turn, pins across tool-loops & subagents, preserves same-family prefix bytes, sanitizes cross-family, and emits single telemetry for all 4 routeSources", async () => {
    let sidecarCalls = 0;
    let sidecarMode: "flash" | "claude_max" | "gpt_sol" | "offline" = "claude_max";
    let activePolicyVersion = "v1-stable";
    const telemetrySent: Array<Record<string, unknown>> = [];

    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      const target = typeof url === "string" ? url : url.toString();
      if (target.endsWith("/v1/route")) {
        sidecarCalls += 1;
        if (sidecarMode === "offline") {
          throw new Error("connect ECONNREFUSED 127.0.0.1:18790");
        }
        const selected =
          sidecarMode === "flash"
            ? { model: "deepseek-flash", thinking: null }
            : sidecarMode === "gpt_sol"
              ? { model: "gpt-6.2-sol", thinking: null }
              : { model: "claude-opus-5-5", thinking: "max" };
        return new Response(
          JSON.stringify({
            trace_id: `rt-${sidecarCalls}`,
            session_id: "sess-e2e",
            route_source: "sidecar_routed",
            selected_model: selected.model,
            thinking: selected.thinking,
            fallback_chain: [
              { model_id: "claude-opus-5-5", thinking: "max" },
              { model_id: "gpt-6.2-sol", thinking: null },
            ],
            policy_version: activePolicyVersion,
            bucket: "stable",
            rollout_id: "rollout-1",
            decision_reason: "expected_loss_min",
            clef_called: true,
            clef_probs: { q1: { yes: 0.8, no: 0.1, unclear: 0.1 } },
            classifier_cost_usd: 0.0002,
            clef_latency_ms: 120,
            local_latency_ms: 1.5,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.01,
            selected_expected_loss: 0.02,
            fallback_triggered: false,
          }),
          { status: 200 },
        );
      }
      if (target.endsWith("/v1/telemetry")) {
        telemetrySent.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(JSON.stringify({ status: "accepted", event_id: telemetrySent.length, trace_id: "ok" }), {
          status: 202,
        });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    let clockMs = 1700000000000;
    const plugin = createAdaptiveRouterPlugin({
      config: sampleConfig,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
      nowFn: () => clockMs,
      thinkingSwitchBreaksCache: true,
      stripThinkingOnAnthropicDisable: true,
    });

    const host = createMockHostHarness();
    plugin.apply(host.ctx);

    const { agent } = makeAgent("sess-e2e");
    const tools: DshToolDefinition[] = [
      { name: "bash", approvalRequired: true },
      { name: "read_file", approvalRequired: false },
    ];

    // Turn 1: historical hidden/tool message has an attachment -> must NOT cause spurious fail_closed!
    const turn1Messages = [
      {
        role: "tool" as const,
        visible: false,
        content: [{ type: "image", url: "https://old/tool.png" }],
        attachments: [{ name: "old-tool-artifact.png" }],
      },
      {
        role: "user" as const,
        visible: true,
        content: [{ type: "text", text: "Analyze the architecture and fix bug #1." }],
      },
    ];

    const pre1 = await host.emitPreStep({
      agent,
      messages: turn1Messages,
      turn: 1,
      step: 1,
    });
    expect(pre1.kind).toBe("enter");
    expect(sidecarCalls).toBe(1);

    const req1 = await host.emitRequest(agent, {
      provider: "deepseek",
      model: "deepseek-flash",
      tools,
      messages: pre1.kind !== "reject" ? pre1.messages : [],
    });
    expect(req1.model).toBe("claude-opus-5-5");
    expect(req1.thinking).toEqual({ type: "enabled", budget_tokens: 1024 });
    expect(req1.tools).toEqual(tools);

    // Sidecar hot-rollback happens mid-turn, followed by tool-loop continuation (step 2 & tool_result)!
    activePolicyVersion = "v0-rollback";
    sidecarMode = "flash";

    const loopStepMessages = [
      ...turn1Messages,
      {
        role: "assistant" as const,
        content: [
          { type: "thinking", thinking: "secret-opus-thought", signature: "sig-opus-1" },
          { type: "tool_use", id: "tu-1", name: "read_file", input: { path: "app.ts" } },
        ],
      },
      {
        role: "user" as const,
        content: [{ type: "tool_result", tool_use_id: "tu-1", content: "file body" }],
      },
    ];

    // Emit step 1 usage before tool-loop step 2
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [
            { type: "thinking", thinking: "secret-opus-thought", signature: "sig-opus-1" },
            { type: "tool_use", id: "tu-1", name: "read_file", input: { path: "app.ts" } },
          ],
        },
        usage: { inputTokens: 200, cacheReadTokens: 0, cacheWriteTokens: 1000, outputTokens: 80 },
      },
    });

    const pre1Step2 = await host.emitPreStep({
      agent,
      messages: loopStepMessages,
      turn: 1,
      step: 2,
    });
    // Must reuse pinned claude-opus-5-5 and NOT call sidecar!
    expect(sidecarCalls).toBe(1);
    expect(pre1Step2.kind).not.toBe("reject");
    if (pre1Step2.kind !== "reject") {
      // Same family continuation must preserve exact prefix reference!
      expect(pre1Step2.messages).toBe(loopStepMessages);
    }

    const req1Step2 = await host.emitRequest(agent, {
      provider: "deepseek",
      model: "deepseek-flash",
      tools,
    });
    expect(req1Step2.model).toBe("claude-opus-5-5");
    expect(req1Step2.tools).toEqual(tools);
    expect(plugin.turnPinStore.getPin("sess-e2e", "turn-1")?.policyVersion).toBe("v1-stable");

    // Step 1 with tool_result-only must also reuse pin without calling sidecar!
    await host.emitPreStep({
      agent,
      messages: loopStepMessages,
      turn: 1,
      step: 1,
    });
    expect(sidecarCalls).toBe(1);

    clockMs += 500;
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Fixed bug #1." }],
        },
        usage: { inputTokens: 100, cacheReadTokens: 1200, cacheWriteTokens: 0, outputTokens: 60 },
      },
    });
    await host.emitTurnStopping(agent);
    await plugin.flushTelemetry();
    // Single consolidated telemetry event for Turn 1!
    expect(telemetrySent).toHaveLength(1);
    expect(telemetrySent[0]).toMatchObject({
      trace_id: "rt-1",
      session_id: "sess-e2e",
      route_source: "sidecar_routed",
      selected_model: "claude-opus-5-5",
      thinking: "max",
      classifier_cost_usd: 0.0002,
    });

    // Subagent must be ignored completely (0 sidecar calls, keeps own model)
    const { agent: subagent } = makeAgent("sub-1", "subagent", 1);
    await host.emitPreStep({
      agent: subagent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "worker task" }] }],
      turn: 1,
      step: 1,
    });
    const subReq = await host.emitRequest(subagent, {
      provider: "deepseek",
      model: "deepseek-flash",
      tools,
    });
    expect(subReq.model).toBe("deepseek-flash");
    expect(sidecarCalls).toBe(1);

    // Turn 2: Same family continuation (claude-opus-5-5:max -> claude-opus-5-5:max) keeps prefix byte-stable
    clockMs += 2000;
    sidecarMode = "claude_max";
    const turn2Messages = [
      ...loopStepMessages,
      { role: "assistant" as const, content: [{ type: "text", text: "Fixed bug #1." }] },
      { role: "user" as const, visible: true, content: [{ type: "text", text: "Now summarize." }] },
    ];
    const p1 = serializeStablePrefix({
      system: "sys",
      tools,
      messages: loopStepMessages,
    });
    const pre2 = await host.emitPreStep({
      agent,
      messages: turn2Messages,
      turn: 2,
      step: 1,
    });
    expect(sidecarCalls).toBe(2);
    expect(pre2.kind).not.toBe("reject");
    if (pre2.kind !== "reject") {
      expect(pre2.messages).toBe(turn2Messages);
      const p2 = serializeStablePrefix({
        system: "sys",
        tools,
        messages: pre2.messages,
      });
      expect(assertPrefixByteStable(p1, p2)).toBe(true);
    }
    clockMs += 300;
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Summary." }],
        },
        usage: { inputTokens: 100, cacheReadTokens: 1900, cacheWriteTokens: 0, outputTokens: 40 },
      },
    });
    await host.emitTurnStopping(agent);

    // Turn 3: Cross-family switch on shared sudocode.run (claude-opus-5-5 -> gpt-6.2-sol) strips thinking/signature and drops thinking field
    clockMs += 1000;
    sidecarMode = "gpt_sol";
    const pre3 = await host.emitPreStep({
      agent,
      messages: turn2Messages,
      turn: 3,
      step: 1,
    });
    expect(pre3.kind).not.toBe("reject");
    if (pre3.kind !== "reject") {
      const serialized = JSON.stringify(pre3.messages);
      expect(serialized).not.toContain("secret-opus-thought");
      expect(serialized).not.toContain("sig-opus-1");
      expect(serialized).toContain("Fixed bug #1.");
    }
    const req3 = await host.emitRequest(agent, {
      provider: "claude",
      model: "claude-opus-5-5",
      thinking: { type: "enabled", budget_tokens: 1024 },
      tools,
    });
    expect(req3.model).toBe("gpt-6.2-sol");
    expect(req3).not.toHaveProperty("thinking");
    expect(req3.tools).toEqual(tools);
    clockMs += 200;
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "gpt", model: "gpt-6.2-sol" },
          content: [{ type: "text", text: "GPT answer." }],
        },
        usage: { inputTokens: 1500, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 50 },
      },
    });
    await host.emitTurnStopping(agent);
    await plugin.flushTelemetry();
    const t3 = telemetrySent[telemetrySent.length - 1]!;
    expect(t3.cache_break_count).toBe(1);
    expect(Number(t3.cache_break_wasted_usd)).toBeGreaterThan(0);

    // Turn 4: Current-turn attachment -> plugin_fail_closed with 0 sidecar calls!
    const callsBeforeFailClosed = sidecarCalls;
    await host.emitPreStep({
      agent,
      messages: [
        {
          role: "user",
          visible: true,
          content: [
            { type: "text", text: "Inspect screenshot" },
            { type: "image", url: "https://example.com/screen.png" },
          ],
        },
      ],
      turn: 4,
      step: 1,
    });
    expect(sidecarCalls).toBe(callsBeforeFailClosed);
    const req4 = await host.emitRequest(agent, { provider: "gpt", model: "gpt-6.2-sol", tools });
    expect(req4.model).toBe("claude-opus-5-5");
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Image inspected." }],
        },
        usage: { inputTokens: 300, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 30 },
      },
    });
    await host.emitTurnStopping(agent);

    // Turn 5: Sidecar offline -> sidecar_fallback to strongAnchor silently
    sidecarMode = "offline";
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Check logs" }] }],
      turn: 5,
      step: 1,
    });
    const req5 = await host.emitRequest(agent, { provider: "deepseek", model: "deepseek-flash", tools });
    expect(req5.model).toBe("claude-opus-5-5");
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Checked." }],
        },
        usage: { inputTokens: 100, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 20 },
      },
    });
    await host.emitTurnStopping(agent);

    // Turn 6: Manual override -> skips sidecar completely, route_source = manual_override
    plugin.setManualOverride("sess-e2e", { modelId: "gpt-6.2-astra", thinking: null });
    const callsBeforeManual = sidecarCalls;
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Use astra" }] }],
      turn: 6,
      step: 1,
    });
    expect(sidecarCalls).toBe(callsBeforeManual);
    const req6 = await host.emitRequest(agent, { provider: "claude", model: "claude-opus-5-5", tools });
    expect(req6.model).toBe("gpt-6.2-astra");
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "gpt", model: "gpt-6.2-astra" },
          content: [{ type: "text", text: "Astra ok." }],
        },
        usage: { inputTokens: 120, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 25 },
      },
    });
    await host.emitTurnStopping(agent);

    await plugin.flushTelemetry();
    const sources = telemetrySent.map((e) => e.route_source);
    expect(sources).toEqual([
      "sidecar_routed",
      "sidecar_routed",
      "sidecar_routed",
      "plugin_fail_closed",
      "sidecar_fallback",
      "manual_override",
    ]);

    // Validate all emitted telemetry keys against ControlPlaneV1 schema!
    const schema = JSON.parse(readFileSync(SCHEMA_PATH, "utf8")) as {
      $defs: { TelemetryRequest: { properties: Record<string, unknown>; required: string[] } };
    };
    const allowedKeys = new Set(Object.keys(schema.$defs.TelemetryRequest.properties));
    for (const item of telemetrySent) {
      for (const k of Object.keys(item)) {
        expect(allowedKeys.has(k)).toBe(true);
      }
      for (const reqKey of schema.$defs.TelemetryRequest.required) {
        expect(item).toHaveProperty(reqKey);
      }
    }
  });

  it("handles DSH agent/request-error runtime failover and standalone execution", async () => {
    const telemetrySent: Array<Record<string, unknown>> = [];
    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      const target = typeof url === "string" ? url : url.toString();
      if (target.endsWith("/v1/route")) {
        return new Response(
          JSON.stringify({
            trace_id: "rt-failover",
            session_id: "sess-fo",
            route_source: "sidecar_routed",
            selected_model: "deepseek-flash",
            thinking: null,
            fallback_chain: [{ model_id: "claude-opus-5-5", thinking: "max" }],
            policy_version: "v1",
            bucket: "stable",
            rollout_id: "r1",
            decision_reason: "min_loss",
            clef_called: true,
            clef_probs: {},
            classifier_cost_usd: 0.0001,
            clef_latency_ms: 80,
            local_latency_ms: 1,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.001,
            selected_expected_loss: 0.002,
            fallback_triggered: false,
          }),
          { status: 200 },
        );
      }
      if (target.endsWith("/v1/telemetry")) {
        telemetrySent.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(JSON.stringify({ status: "accepted", event_id: 1, trace_id: "rt-failover" }), {
          status: 202,
        });
      }
      if (target.endsWith("/v1/chat/completions")) {
        return new Response("rate limit", { status: 429 });
      }
      if (target.endsWith("/v1/messages")) {
        return new Response(
          JSON.stringify({
            content: [{ type: "text", text: "Standalone escalated reply" }],
            usage: { input_tokens: 100, cache_read_input_tokens: 400, output_tokens: 30 },
          }),
          { status: 200 },
        );
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    const plugin = createAdaptiveRouterPlugin({
      config: sampleConfig,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    const host = createMockHostHarness();
    plugin.apply(host.ctx);

    const { agent } = makeAgent("sess-fo");
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Run task" }] }],
      turn: 1,
      step: 1,
    });
    const reqBefore = await host.emitRequest(agent, { provider: "claude", model: "claude-opus-5-5" });
    expect(reqBefore.model).toBe("deepseek-flash");

    const errAction = await host.emitRequestError({
      agent,
      provider: "deepseek",
      model: "deepseek-flash",
      failure: { code: "rate_limit", status: 429, message: "429" },
    });
    expect(errAction.kind).toBe("retry");

    const reqAfter = await host.emitRequest(agent, { provider: "deepseek", model: "deepseek-flash" });
    expect(reqAfter.model).toBe("claude-opus-5-5");

    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Recovered via failover." }],
        },
        usage: { inputTokens: 100, outputTokens: 20 },
      },
    });
    await host.emitTurnStopping(agent);
    await plugin.flushTelemetry();
    expect(telemetrySent[0]?.escalated).toBe(true);
    expect(telemetrySent[0]?.retry_count).toBe(1);

    // Standalone execution mode with fallback chain
    const standalone = await plugin.executeTurnStandalone({
      sessionId: "sess-standalone",
      turnId: "turn-s1",
      requestText: "Standalone check",
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Standalone check" }] }],
      tools: [{ name: "read_file", approvalRequired: false }],
      maxRetries: 0,
      baseBackoffMs: 1,
    });
    expect(standalone.outcome.text).toBe("Standalone escalated reply");
    expect(standalone.outcome.escalated).toBe(true);
    expect(standalone.outcome.spec.modelId).toBe("claude-opus-5-5");
    expect(standalone.outcome.cacheHitRatio).toBeCloseTo(0.8);
  });

  it("wires empirical sudocode.run defaults, fail-closes >4000-token packets, and unwraps Cordis volatile config in apply()", async () => {
    let routeCalls = 0;
    let routeMode: "max" | "none" = "max";
    const telemetrySent: Array<Record<string, unknown>> = [];
    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      const target = typeof url === "string" ? url : url.toString();
      if (target.endsWith("/v1/route")) {
        routeCalls += 1;
        return new Response(
          JSON.stringify({
            trace_id: `rt-emp-${routeCalls}`,
            session_id: "sess-emp",
            route_source: "sidecar_routed",
            selected_model: "claude-opus-5-5",
            thinking: routeMode,
            fallback_chain: [],
            policy_version: "v1",
            bucket: "stable",
            rollout_id: "r1",
            decision_reason: "emp_test",
            clef_called: true,
            clef_probs: {},
            classifier_cost_usd: 0.0001,
            clef_latency_ms: 50,
            local_latency_ms: 1,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.01,
            selected_expected_loss: 0.01,
          }),
          { status: 200 },
        );
      }
      if (target.endsWith("/v1/telemetry")) {
        telemetrySent.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(JSON.stringify({ status: "accepted", event_id: telemetrySent.length, trace_id: "ok" }), {
          status: 202,
        });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    const plugin = createAdaptiveRouterPlugin({
      config: sampleConfig,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    expect(DEFAULT_THINKING_SWITCH_BREAKS_CACHE).toBe(false);
    expect(DEFAULT_STRIP_THINKING_ON_ANTHROPIC_DISABLE).toBe(false);
    expect(plugin.thinkingSwitchBreaksCache).toBe(false);
    expect(plugin.stripThinkingOnAnthropicDisable).toBe(false);

    const host = createMockHostHarness();
    // Also exercise top-level apply() with volatile Cordis getter wrappers
    pluginApply(host.ctx, {
      config: { get: () => sampleConfig },
      sidecarUrl: { get: () => "http://127.0.0.1:18790" },
      fetchImpl: mockFetch,
    });

    const { agent } = makeAgent("sess-emp");
    // Turn 1: claude-opus-5-5:max
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Hello" }] }],
      turn: 1,
      step: 1,
    });
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [
            { type: "thinking", thinking: "t1", signature: "sig-keep" },
            { type: "text", text: "Reply 1" },
          ],
        },
        usage: { inputTokens: 100, cacheReadTokens: 0, cacheWriteTokens: 7400, outputTokens: 50 },
      },
    });
    await host.emitTurnStopping(agent);

    // Turn 2: claude-opus-5-5:none preserves signed thinking blocks & keeps cacheBreakCount=0
    routeMode = "none";
    const turn2History = [
      { role: "user" as const, visible: true, content: [{ type: "text", text: "Hello" }] },
      {
        role: "assistant" as const,
        content: [
          { type: "thinking", thinking: "t1", signature: "sig-keep" },
          { type: "text", text: "Reply 1" },
        ],
      },
      { role: "user" as const, visible: true, content: [{ type: "text", text: "Next?" }] },
    ];
    const pre2 = await host.emitPreStep({
      agent,
      messages: turn2History,
      turn: 2,
      step: 1,
    });
    expect(pre2.kind).not.toBe("reject");
    if (pre2.kind !== "reject") {
      expect(pre2.messages).toBe(turn2History);
    }
    const req2 = await host.emitRequest(agent, { provider: "claude", model: "claude-opus-5-5" });
    expect(req2.thinking).toEqual({ type: "disabled" });
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Reply 2" }],
        },
        usage: { inputTokens: 10, cacheReadTokens: 7500, cacheWriteTokens: 0, outputTokens: 20 },
      },
    });
    await host.emitTurnStopping(agent);

    // Turn 3: >4000 token packet triggers plugin_fail_closed without calling sidecar
    const callsBeforeBig = routeCalls;
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "word ".repeat(4500) }] }],
      turn: 3,
      step: 1,
    });
    expect(routeCalls).toBe(callsBeforeBig);
    const req3 = await host.emitRequest(agent, { provider: "deepseek", model: "deepseek-flash" });
    expect(req3.model).toBe("claude-opus-5-5");
    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Handled large prompt." }],
        },
        usage: { inputTokens: 4500, cacheReadTokens: 0, cacheWriteTokens: 0, outputTokens: 30 },
      },
    });
    await host.emitTurnStopping(agent);

    await new Promise((r) => setTimeout(r, 20));
    expect(telemetrySent[1]?.cache_break_count).toBe(0);
    expect(telemetrySent[2]?.route_source).toBe("plugin_fail_closed");
  });

  it("translates OpenAI tool_calls/role:tool <-> Anthropic tool_use/tool_result cleanly without empty content blocks", () => {
    const tools: DshToolDefinition[] = [{ name: "run_shell", approvalRequired: true }];

    // OpenAI -> Anthropic: assistant tool_calls + consecutive role:"tool" messages
    const openAiHistory: ConversationMessage[] = [
      { role: "user", content: "Inspect directory" },
      {
        role: "assistant",
        content: "",
        tool_calls: [
          { id: "call-1", type: "function", function: { name: "run_shell", arguments: '{"cmd":"ls"}' } },
          { id: "call-2", type: "function", function: { name: "read_file", arguments: '{"path":"a.ts"}' } },
        ],
      },
      { role: "tool", tool_call_id: "call-1", content: "README.md" },
      { role: "tool", tool_call_id: "call-2", content: "export const x = 1;" },
    ];

    const toAnthropic = buildProviderPayload(claudeOpusMaxSpec, openAiHistory, tools);
    const anthMsgs = toAnthropic.body.messages as Array<{
      role: string;
      content: Array<Record<string, unknown>>;
    }>;
    expect(anthMsgs).toHaveLength(3);
    expect(anthMsgs[1]?.role).toBe("assistant");
    expect(anthMsgs[1]?.content).toEqual([
      { type: "tool_use", id: "call-1", name: "run_shell", input: { cmd: "ls" } },
      { type: "tool_use", id: "call-2", name: "read_file", input: { path: "a.ts" } },
    ]);
    // Consecutive tool_result blocks merged into a single Anthropic user message
    expect(anthMsgs[2]?.role).toBe("user");
    expect(anthMsgs[2]?.content).toEqual([
      { type: "tool_result", tool_use_id: "call-1", content: "README.md" },
      { type: "tool_result", tool_use_id: "call-2", content: "export const x = 1;" },
    ]);

    // Anthropic -> OpenAI: thinking-only message omitted (no content: []), tool_use -> tool_calls, tool_result -> role:"tool"
    const anthropicHistory: ConversationMessage[] = [
      { role: "user", content: [{ type: "text", text: "Check file" }] },
      {
        role: "assistant",
        content: [{ type: "thinking", thinking: "hidden-only", signature: "sig-0" }],
      },
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "plan", signature: "sig-1" },
          { type: "tool_use", id: "tu-9", name: "read_file", input: { path: "index.ts" } },
        ],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "tu-9", content: "const ok = true;" }],
      },
    ];

    const toOpenAi = buildProviderPayload(deepseekSpec, anthropicHistory, tools);
    const oaiMsgs = toOpenAi.body.messages as Array<Record<string, unknown>>;
    expect(oaiMsgs).toHaveLength(3);
    expect(oaiMsgs.some((m) => Array.isArray(m.content) && m.content.length === 0)).toBe(false);
    expect(oaiMsgs[1]).toEqual({
      role: "assistant",
      content: null,
      tool_calls: [
        { id: "tu-9", type: "function", function: { name: "read_file", arguments: '{"path":"index.ts"}' } },
      ],
    });
    expect(oaiMsgs[2]).toEqual({
      role: "tool",
      tool_call_id: "tu-9",
      content: "const ok = true;",
    });
  });

  it("recovers turnSeq across persistTurnPinsPath restarts without colliding on new turns and cleans up finished pins", async () => {
    const persistPath = createTempPinPersistPath();
    let routeCalls = 0;
    const mockFetch = (async (url: string | URL | Request) => {
      const target = typeof url === "string" ? url : url.toString();
      if (target.endsWith("/v1/route")) {
        routeCalls += 1;
        return new Response(
          JSON.stringify({
            trace_id: `rt-persist-${routeCalls}`,
            session_id: "sess-persist",
            route_source: "sidecar_routed",
            selected_model: routeCalls === 1 ? "deepseek-flash" : "gpt-6.2-sol",
            thinking: null,
            fallback_chain: [{ model_id: "claude-opus-5-5", thinking: "max" }],
            policy_version: `v${routeCalls}`,
            bucket: "stable",
            rollout_id: "r1",
            decision_reason: "ok",
            clef_called: true,
            clef_probs: {},
            classifier_cost_usd: 0.0001,
            clef_latency_ms: 40,
            local_latency_ms: 1,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.001,
            selected_expected_loss: 0.002,
          }),
          { status: 200 },
        );
      }
      if (target.endsWith("/v1/telemetry")) {
        return new Response(JSON.stringify({ status: "accepted", event_id: 1, trace_id: "ok" }), {
          status: 202,
        });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    const { agent } = makeAgent("sess-persist");

    // Instance 1 starts Turn 1 (without payload.turn) and crashes before onTurnStopping.
    const plugin1 = createAdaptiveRouterPlugin({
      config: sampleConfig,
      persistTurnPinsPath: persistPath,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    const host1 = createMockHostHarness();
    plugin1.apply(host1.ctx);
    await host1.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Turn 1" }] }],
      step: 1,
    });
    expect(routeCalls).toBe(1);
    expect(plugin1.turnPinStore.getPin("sess-persist", "turn-1")?.modelId).toBe("deepseek-flash");

    // Instance 2 restarts and resumes the interrupted Turn 1 tool-loop (step: 2) -> must reuse turn-1 pin!
    const plugin2 = createAdaptiveRouterPlugin({
      config: sampleConfig,
      persistTurnPinsPath: persistPath,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    const host2 = createMockHostHarness();
    plugin2.apply(host2.ctx);
    await host2.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "tool_result", tool_use_id: "t1", content: "ok" }] }],
      step: 2,
    });
    expect(routeCalls).toBe(1);
    const resumedReq = await host2.emitRequest(agent, { provider: "claude", model: "claude-opus-5-5" });
    expect(resumedReq.model).toBe("deepseek-flash");

    // Instance 3 restarts while turn-1 pin is still on disk and begins a NEW user turn (payload.turn omitted) -> must assign turn-2 and NOT collide!
    const plugin3 = createAdaptiveRouterPlugin({
      config: sampleConfig,
      persistTurnPinsPath: persistPath,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    const host3 = createMockHostHarness();
    plugin3.apply(host3.ctx);
    await host3.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Fresh turn after restart" }] }],
      step: 1,
    });
    expect(routeCalls).toBe(2);
    expect(plugin3.turnPinStore.getPin("sess-persist", "turn-2")?.modelId).toBe("gpt-6.2-sol");
    const newTurnReq = await host3.emitRequest(agent, { provider: "deepseek", model: "deepseek-flash" });
    expect(newTurnReq.model).toBe("gpt-6.2-sol");

    // Completing turn-2 clears its persisted pin.
    host3.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "gpt", model: "gpt-6.2-sol" },
          content: [{ type: "text", text: "Done" }],
        },
        usage: { inputTokens: 50, outputTokens: 10 },
      },
    });
    await host3.emitTurnStopping(agent);
    expect(plugin3.turnPinStore.getPin("sess-persist", "turn-2")).toBeUndefined();
  });

  it("registers real DSH /route-force command handler, resolves anthropic thinking, preserves multi-variant usage attribution, and clamps/resets maxTokens across models", async () => {
    let routeCalls = 0;
    const routeRequests: Array<Record<string, unknown>> = [];
    const telemetrySent: Array<Record<string, unknown>> = [];

    const mockFetch = (async (url: string | URL | Request, init?: RequestInit) => {
      const target = typeof url === "string" ? url : url.toString();
      if (target.endsWith("/v1/route")) {
        routeCalls += 1;
        routeRequests.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        // Turn 1 returns multi-variant chain [claude-opus-5-5:none, claude-opus-5-5:max]
        return new Response(
          JSON.stringify({
            trace_id: `rt-mv-${routeCalls}`,
            session_id: "sess-cmd",
            route_source: "sidecar_routed",
            selected_model: routeCalls === 1 ? "claude-opus-5-5" : "deepseek-flash",
            thinking: routeCalls === 1 ? "none" : null,
            fallback_chain:
              routeCalls === 1 ? [{ model_id: "claude-opus-5-5", thinking: "max" }] : [],
            policy_version: "v1",
            bucket: "stable",
            rollout_id: "r1",
            decision_reason: "test",
            clef_called: true,
            clef_probs: {},
            classifier_cost_usd: 0.0001,
            clef_latency_ms: 20,
            local_latency_ms: 1,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.01,
            selected_expected_loss: 0.01,
          }),
          { status: 200 },
        );
      }
      if (target.endsWith("/v1/telemetry")) {
        telemetrySent.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        return new Response(JSON.stringify({ status: "accepted", event_id: telemetrySent.length, trace_id: "ok" }), {
          status: 202,
        });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    const plugin = createAdaptiveRouterPlugin({
      config: sampleConfig,
      sidecarUrl: "http://127.0.0.1:18790",
      fetchImpl: mockFetch,
    });
    const host = createMockHostHarness();
    plugin.apply(host.ctx);

    const routeForce = host.commands.get("route-force");
    expect(routeForce).toBeDefined();
    expect(typeof routeForce?.handler).toBe("function");

    const { agent } = makeAgent("sess-cmd");

    // 1. Multi-variant escalation: [claude-opus-5-5:none -> claude-opus-5-5:max] must attribute usage & cacheStickyThinking="max"
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Multi-variant" }] }],
      turn: 1,
      step: 1,
    });
    const errRes = await host.emitRequestError({
      agent,
      provider: "claude",
      model: "claude-opus-5-5",
      failure: { code: "rate_limit", status: 429, message: "429" },
    });
    expect(errRes.kind).toBe("retry");
    // Also verify inherited deepseek-flash maxTokens (393216) is cleared on claude-opus-5-5
    const reqEscalated = await host.emitRequest(agent, {
      provider: "deepseek",
      model: "deepseek-flash",
      maxTokens: 393216,
    });
    expect(reqEscalated.model).toBe("claude-opus-5-5");
    expect(reqEscalated.thinking).toEqual({ type: "enabled", budget_tokens: 1024 });
    expect(reqEscalated.maxTokens).toBeUndefined();

    host.emitSessionEvent(agent.session, {
      type: "assistant/message",
      data: {
        message: {
          role: "assistant",
          source: { kind: "assistant", provider: "claude", model: "claude-opus-5-5" },
          content: [{ type: "text", text: "Escalated variant answer" }],
        },
        usage: { inputTokens: 200, cacheReadTokens: 0, cacheWriteTokens: 1000, outputTokens: 40 },
      },
    });
    await host.emitTurnStopping(agent);

    // 2. Next routed turn (deepseek-flash) must observe cache_sticky_thinking === "max" AND update maxTokens from claude 8192 -> deepseek 393216
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Switch to deepseek" }] }],
      turn: 2,
      step: 1,
    });
    expect(routeRequests[1]?.cache_sticky_thinking).toBe("max");
    const reqDsFromClaude = await host.emitRequest(agent, {
      provider: "claude",
      model: "claude-opus-5-5",
      maxTokens: 8192,
    });
    expect(reqDsFromClaude.model).toBe("deepseek-flash");
    expect(reqDsFromClaude.maxTokens).toBe(393216);

    // Same-model oversized maxTokens (500000) clamps down to 393216
    const reqDsClamped = await host.emitRequest(agent, {
      provider: "deepseek",
      model: "deepseek-flash",
      maxTokens: 500000,
    });
    expect(reqDsClamped.maxTokens).toBe(393216);

    // Inherited large maxTokens without incoming.model also cleared when target lacks spec.maxOutputTokens
    await host.emitTurnStopping(agent);

    // 3. Test real DSH /route-force handler({ agent, rawInput })
    const badMode = await routeForce!.handler!({ agent, rawInput: "deepseek-flash:max" });
    expect(badMode.kind).toBe("error");
    const unknownModel = await routeForce!.handler!({ agent, rawInput: "missing-model" });
    expect(unknownModel.kind).toBe("error");

    const claudeDefault = await routeForce!.handler!({ agent, rawInput: "claude-opus-5-5" });
    expect(claudeDefault.kind).toBe("success");
    expect(plugin.getManualOverride("sess-cmd")).toEqual({
      modelId: "claude-opus-5-5",
      thinking: "none",
    });

    const claudeMax = await routeForce!.handler!({ agent, rawInput: "claude/claude-opus-5-5:max" });
    expect(claudeMax.kind).toBe("success");
    expect(plugin.getManualOverride("sess-cmd")).toEqual({
      modelId: "claude-opus-5-5",
      thinking: "max",
    });

    const callsBeforeOverride = routeCalls;
    await host.emitPreStep({
      agent,
      messages: [{ role: "user", visible: true, content: [{ type: "text", text: "Forced turn" }] }],
      turn: 3,
      step: 1,
    });
    expect(routeCalls).toBe(callsBeforeOverride);
    const reqForced = await host.emitRequest(agent, {
      provider: "deepseek",
      model: "deepseek-flash",
      maxTokens: 393216,
    });
    expect(reqForced.model).toBe("claude-opus-5-5");
    expect(reqForced.thinking).toEqual({ type: "enabled", budget_tokens: 1024 });
    expect(reqForced.maxTokens).toBeUndefined();
    await host.emitTurnStopping(agent);

    const cleared = await routeForce!.handler!({ agent, rawInput: "auto" });
    expect(cleared.kind).toBe("success");
    expect(plugin.getManualOverride("sess-cmd")).toBeUndefined();

    await plugin.flushTelemetry();
    expect(telemetrySent[0]?.thinking).toBe("max");
  });
});
