import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { ExecutionModelSpec } from "../src/config/configLoader";
import {
  DEFAULT_SIDECAR_TIMEOUT_MS,
  DEFAULT_SIDECAR_URL,
  SidecarClient,
  type SidecarRouteRequest,
} from "../src/router_client/sidecarClient";
import { TelemetryRingQueue, type TelemetryPayload } from "../src/telemetry/ringQueue";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, "../..");
const SCHEMA_PATH = resolve(REPO_ROOT, "data/schemas/control_plane_v1.schema.json");

const strongAnchorSpec: ExecutionModelSpec = {
  modelId: "claude-opus-5-5",
  thinking: "max",
  baseUrl: "https://sudocode.run",
  authToken: "cl-token",
  llmType: "anthropic_message",
  modelFamily: "claude",
  endpointFamily: "sudocode.run:anthropic_message",
};

const sampleRouteReq: SidecarRouteRequest = {
  sessionId: "sess-123",
  requestText: "Refactor the auth middleware and add unit tests.",
  lastTwoVisibleMessages: ["Previous message", "Please inspect auth.ts"],
  loadedSkillPrefix: "skill-ts",
  hasAttachment: false,
};

interface SchemaModelDef {
  properties?: Record<string, unknown>;
  required?: string[];
}

function loadContractDefs(): {
  RouteRequest: SchemaModelDef;
  RouteResponse: SchemaModelDef;
  TelemetryRequest: SchemaModelDef;
} {
  const raw = JSON.parse(readFileSync(SCHEMA_PATH, "utf8")) as {
    $defs: {
      RouteRequest: SchemaModelDef;
      RouteResponse: SchemaModelDef;
      TelemetryRequest: SchemaModelDef;
    };
  };
  return raw.$defs;
}

describe("SidecarClient & TelemetryRingQueue", () => {
  it("exports default sidecar URL and 1500ms timeout", () => {
    expect(DEFAULT_SIDECAR_TIMEOUT_MS).toBe(1500);
    expect(DEFAULT_SIDECAR_URL.length).toBeGreaterThan(0);
  });

  it("silently degrades to strongAnchor on ECONNREFUSED or >1500ms timeout", async () => {
    const slowFetch = (_u: string, init?: RequestInit) =>
      new Promise<Response>((_res, rej) =>
        init?.signal?.addEventListener("abort", () => rej(new Error("aborted"))),
      );
    const client = new SidecarClient("http://127.0.0.1:18790", {
      timeoutMs: 80,
      fetchImpl: slowFetch as typeof fetch,
    });
    const res = await client.route(sampleRouteReq, strongAnchorSpec);
    expect(`${res.selectedModel}:${res.thinking}`).toBe(
      `${strongAnchorSpec.modelId}:${strongAnchorSpec.thinking}`,
    );
    expect(res.routeSource).toBe("sidecar_fallback");
    expect(res.fallbackTriggered).toBe(true);
    expect(res.policyVersion).toBe("fallback");
    expect(res.bucket).toBe("stable");
    expect(res.classifierCostUsd).toBe(0);
    expect(res.traceId.length).toBeGreaterThan(0);
    expect(res.decisionReason).toMatch(/^sidecar_fallback_/);
    expect(res.fallbackChain).toEqual([
      { modelId: strongAnchorSpec.modelId, thinking: strongAnchorSpec.thinking },
    ]);

    const connRefusedFetch = async () => {
      throw new Error("connect ECONNREFUSED 127.0.0.1:18790");
    };
    const clientRefused = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: connRefusedFetch as typeof fetch,
    });
    const resRefused = await clientRefused.route(sampleRouteReq, strongAnchorSpec);
    expect(resRefused.routeSource).toBe("sidecar_fallback");
    expect(resRefused.fallbackTriggered).toBe(true);
    expect(resRefused.selectedModel).toBe(strongAnchorSpec.modelId);
    expect(resRefused.thinking).toBe(strongAnchorSpec.thinking);
  });

  it("completes within <=1600ms wall-clock under default 1500ms timeout when sidecar hangs", async () => {
    const neverFetch = (_u: string, init?: RequestInit) =>
      new Promise<Response>((_res, rej) => {
        init?.signal?.addEventListener("abort", () => rej(new DOMException("Aborted", "AbortError")));
      });
    const client = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: neverFetch as typeof fetch,
    });
    const startedAt = performance.now();
    const res = await client.route(sampleRouteReq, strongAnchorSpec);
    const elapsedMs = performance.now() - startedAt;

    expect(elapsedMs).toBeLessThanOrEqual(1600);
    expect(res.routeSource).toBe("sidecar_fallback");
    expect(res.fallbackTriggered).toBe(true);
  });

  it("degrades cleanly on HTTP 500, malformed JSON, and invalid response schema", async () => {
    const http500Client = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: (async () => new Response("internal error", { status: 500 })) as typeof fetch,
    });
    const res500 = await http500Client.route(sampleRouteReq, strongAnchorSpec);
    expect(res500.routeSource).toBe("sidecar_fallback");
    expect(res500.fallbackTriggered).toBe(true);
    expect(res500.selectedModel).toBe(strongAnchorSpec.modelId);

    const badJsonClient = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: (async () => new Response("{not-json", { status: 200 })) as typeof fetch,
    });
    const resBadJson = await badJsonClient.route(sampleRouteReq, strongAnchorSpec);
    expect(resBadJson.routeSource).toBe("sidecar_fallback");
    expect(resBadJson.fallbackTriggered).toBe(true);

    const missingFieldsClient = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: (async () =>
        new Response(
          JSON.stringify({
            trace_id: "t-1",
            selected_model: "deepseek-flash",
            thinking: null,
            bucket: "invalid_bucket",
            policy_version: "v1",
            fallback_chain: [],
            classifier_cost_usd: 0,
            decision_reason: "ok",
          }),
          { status: 200 },
        )) as typeof fetch,
    });
    const resInvalid = await missingFieldsClient.route(sampleRouteReq, strongAnchorSpec);
    expect(resInvalid.routeSource).toBe("sidecar_fallback");
    expect(resInvalid.fallbackTriggered).toBe(true);
    expect(resInvalid.selectedModel).toBe(strongAnchorSpec.modelId);
  });

  it("maps valid snake_case RouteResponse to camelCase SidecarRouteResponse including optional fields", async () => {
    const client = new SidecarClient("http://127.0.0.1:18790/", {
      fetchImpl: (async (url, init) => {
        expect(url).toBe("http://127.0.0.1:18790/v1/route");
        expect(init?.method).toBe("POST");
        return new Response(
          JSON.stringify({
            trace_id: "rt-abc",
            session_id: "sess-123",
            route_source: "sidecar_routed",
            selected_model: "deepseek-flash",
            thinking: null,
            fallback_chain: [
              { model_id: "gpt-6.2-sol", thinking: null },
              { model_id: "claude-opus-5-5", thinking: "max" },
            ],
            policy_version: "v1.2",
            bucket: "canary",
            rollout_id: "rollout-1",
            decision_reason: "expected_loss_min",
            clef_called: true,
            clef_probs: { q1: { easy: 0.85, hard: 0.15 } },
            classifier_cost_usd: 0.0002,
            clef_latency_ms: 140.5,
            local_latency_ms: 2.3,
            cache_suppressed_downgrade: false,
            cache_break: true,
            expected_cost_usd: 0.004,
            selected_expected_loss: 0.012,
            fallback_triggered: false,
          }),
          { status: 200 },
        );
      }) as typeof fetch,
    });

    const res = await client.route(sampleRouteReq, strongAnchorSpec);
    expect(res).toMatchObject({
      traceId: "rt-abc",
      sessionId: "sess-123",
      routeSource: "sidecar_routed",
      selectedModel: "deepseek-flash",
      thinking: null,
      policyVersion: "v1.2",
      bucket: "canary",
      rolloutId: "rollout-1",
      fallbackChain: [
        { modelId: "gpt-6.2-sol", thinking: null },
        { modelId: "claude-opus-5-5", thinking: "max" },
      ],
      classifierCostUsd: 0.0002,
      decisionReason: "expected_loss_min",
      fallbackTriggered: false,
      clefCalled: true,
      clefProbs: { q1: { easy: 0.85, hard: 0.15 } },
      clefLatencyMs: 140.5,
      localLatencyMs: 2.3,
      cacheSuppressedDowngrade: false,
      cacheBreak: true,
      expectedCostUsd: 0.004,
      selectedExpectedLoss: 0.012,
    });
  });

  it("buffers failed telemetry events in bounded ring queue and flushes snake_case wire payload later", async () => {
    let online = false;
    const sent: Array<Record<string, unknown>> = [];
    const queue = new TelemetryRingQueue("http://127.0.0.1:18790/v1/telemetry", 2, (async (
      _u,
      init,
    ) => {
      if (!online) throw new Error("ECONNREFUSED");
      sent.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      return new Response(null, { status: 202 });
    }) as typeof fetch);

    queue.enqueue({ traceId: "1", routeSource: "sidecar_routed", cacheHitRatio: 0.9 });
    queue.enqueue({ traceId: "2", routeSource: "plugin_fail_closed", cacheHitRatio: 0.8 });
    queue.enqueue({ traceId: "3", routeSource: "sidecar_fallback", cacheHitRatio: 0.7 }); // 覆盖最旧的 "1"
    online = true;
    await queue.flush();

    expect(sent).toHaveLength(2);
    expect(sent[0]).toMatchObject({
      trace_id: "2",
      route_source: "plugin_fail_closed",
      cache_hit_ratio: 0.8,
    });
    expect(sent[1]).toMatchObject({
      trace_id: "3",
      route_source: "sidecar_fallback",
      cache_hit_ratio: 0.7,
    });
    expect(typeof sent[0]?.session_id).toBe("string");
    expect((sent[0]?.session_id as string).length).toBeGreaterThan(0);
    expect(typeof sent[0]?.selected_model).toBe("string");
    expect((sent[0]?.selected_model as string).length).toBeGreaterThan(0);
  });

  it("serializes concurrent flush() calls with zero double-send and zero unhandled rejections", async () => {
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);

    try {
      let online = false;
      const deliveredIds: string[] = [];
      const queue = new TelemetryRingQueue("http://127.0.0.1:18790/v1/telemetry", 16, (async (
        _u,
        init,
      ) => {
        await new Promise((r) => setTimeout(r, 10));
        if (!online) {
          return new Response("unavailable", { status: 503 });
        }
        const body = JSON.parse(String(init?.body)) as { trace_id: string };
        deliveredIds.push(body.trace_id);
        return new Response(null, { status: 202 });
      }) as typeof fetch);

      queue.enqueue({
        traceId: "evt-a",
        sessionId: "s-1",
        routeSource: "sidecar_routed",
        selectedModel: "deepseek-flash",
      });
      // Wait for background auto-flush attempt while offline.
      await new Promise((r) => setTimeout(r, 25));
      expect(queue.size).toBe(1);

      queue.enqueue({
        traceId: "evt-b",
        sessionId: "s-1",
        routeSource: "sidecar_fallback",
        selectedModel: "claude-opus-5-5",
      });
      queue.enqueue({
        traceId: "evt-c",
        sessionId: "s-1",
        routeSource: "manual_override",
        selectedModel: "gpt-6.2-astra",
      });

      online = true;
      await Promise.all([queue.flush(), queue.flush(), queue.flush()]);

      expect(deliveredIds).toEqual(["evt-a", "evt-b", "evt-c"]);
      expect(queue.size).toBe(0);
      expect(unhandled).toEqual([]);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  });

  it("waits for retry drain2 before resolving concurrent flush() when auto-flush was in flight offline", async () => {
    let online = false;
    let attemptCount = 0;
    const deliveredIds: string[] = [];

    let markFirstStarted!: () => void;
    const firstAttemptStarted = new Promise<void>((resolve) => {
      markFirstStarted = resolve;
    });
    let releaseFirstAttempt!: () => void;
    const firstAttemptGate = new Promise<void>((resolve) => {
      releaseFirstAttempt = resolve;
    });

    const queue = new TelemetryRingQueue("http://127.0.0.1:18790/v1/telemetry", 16, (async (
      _u,
      init,
    ) => {
      attemptCount += 1;
      const attemptOnlineAtStart = online;
      if (attemptCount === 1) {
        markFirstStarted();
        await firstAttemptGate;
      } else {
        await new Promise((r) => setTimeout(r, 25));
      }
      if (!attemptOnlineAtStart) {
        throw new Error("ECONNREFUSED");
      }
      const body = JSON.parse(String(init?.body)) as { trace_id: string };
      deliveredIds.push(body.trace_id);
      return new Response(null, { status: 202 });
    }) as typeof fetch);

    // Enqueue triggers background microtask auto-flush (drain1) while offline.
    queue.enqueue({
      traceId: "evt-inflight",
      sessionId: "s-race",
      routeSource: "sidecar_routed",
      selectedModel: "deepseek-flash",
    });

    await firstAttemptStarted;

    // Sidecar comes online while drain1 is still in flight, and callers concurrently flush().
    online = true;
    const flushAll = Promise.all([queue.flush(), queue.flush()]);

    // Allow drain1 to reject; drain2 must run and complete BEFORE flushAll resolves.
    releaseFirstAttempt();
    await flushAll;

    expect(attemptCount).toBe(2);
    expect(deliveredIds).toEqual(["evt-inflight"]);
    expect(queue.size).toBe(0);
  });

  it("aligns outgoing RouteRequest and TelemetryRequest snake_case keys with control_plane_v1.schema.json", async () => {
    const defs = loadContractDefs();
    const routeReqProps = new Set(Object.keys(defs.RouteRequest.properties ?? {}));
    const routeReqRequired = defs.RouteRequest.required ?? [];
    const telemetryReqProps = new Set(Object.keys(defs.TelemetryRequest.properties ?? {}));
    const telemetryReqRequired = defs.TelemetryRequest.required ?? [];

    let capturedRouteBody: Record<string, unknown> | null = null;
    const client = new SidecarClient("http://127.0.0.1:18790", {
      fetchImpl: (async (_u, init) => {
        capturedRouteBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            trace_id: "rt-schema",
            session_id: "sess-schema",
            route_source: "sidecar_routed",
            selected_model: "deepseek-flash",
            thinking: null,
            fallback_chain: [],
            policy_version: "v1",
            bucket: "stable",
            rollout_id: "r1",
            decision_reason: "ok",
            clef_called: false,
            clef_probs: {},
            classifier_cost_usd: 0,
            clef_latency_ms: 0,
            local_latency_ms: 1,
            cache_suppressed_downgrade: false,
            cache_break: false,
            expected_cost_usd: 0.001,
            selected_expected_loss: 0.002,
          }),
          { status: 200 },
        );
      }) as typeof fetch,
    });

    const fullRouteReq: SidecarRouteRequest = {
      sessionId: "sess-schema",
      turnId: "turn-1",
      requestText: "Check schema alignment",
      lastTwoVisibleMessages: [
        { role: "user", visible: true, text: "hi" },
        "previous text",
      ],
      loadedSkillPrefix: "skill-1",
      hasAttachment: false,
      candidateModels: ["deepseek-flash", "claude-opus-5-5"],
      cacheStickyModel: "claude-opus-5-5",
      cacheStickyThinking: "max",
      cacheStickyModelFamily: "claude",
      cacheStickyEndpointFamily: "sudocode.run:anthropic_message",
      cacheProvider: "sudocode.run:anthropic_message",
      prefixTokens: 2048,
      expectedNewInputTokens: 256,
      expectedOutputTokens: 512,
      lastTurnTimestamp: 1700000000,
      secondsSinceLastTurn: 12.5,
      cacheTtlSec: 300,
    };

    await client.route(fullRouteReq, strongAnchorSpec);
    expect(capturedRouteBody).not.toBeNull();
    const sentRouteKeys = Object.keys(capturedRouteBody!);
    for (const key of sentRouteKeys) {
      expect(routeReqProps.has(key)).toBe(true);
    }
    for (const reqKey of routeReqRequired) {
      expect(sentRouteKeys).toContain(reqKey);
    }

    let capturedTelemetryBody: Record<string, unknown> | null = null;
    const queue = new TelemetryRingQueue("http://127.0.0.1:18790/v1/telemetry", 16, (async (
      _u,
      init,
    ) => {
      capturedTelemetryBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(null, { status: 202 });
    }) as typeof fetch);

    const fullTelemetry: TelemetryPayload = {
      traceId: "rt-schema",
      sessionId: "sess-schema",
      policyVersion: "v1",
      bucket: "stable",
      routeSource: "sidecar_routed",
      selectedModel: "deepseek-flash",
      thinking: null,
      misrouteSuspected: false,
      fallbackTriggered: false,
      executionCostUsd: 0.0012,
      classifierCostUsd: 0.0001,
      cacheHitRatio: 0.85,
      cacheBreakCount: 0,
      cacheBreakWastedUsd: 0,
      e2eLatencyMs: 220.4,
      clefError: false,
      controlPlaneError: false,
      escalated: false,
      retryCount: 0,
      toolErrorCount: 0,
      userCorrectionSignal: false,
      extra: { source: "test" },
      createdAt: 1700000001,
    };

    queue.enqueue(fullTelemetry);
    await queue.flush();

    expect(capturedTelemetryBody).not.toBeNull();
    const sentTelemetryKeys = Object.keys(capturedTelemetryBody!);
    for (const key of sentTelemetryKeys) {
      expect(telemetryReqProps.has(key)).toBe(true);
    }
    for (const reqKey of telemetryReqRequired) {
      expect(sentTelemetryKeys).toContain(reqKey);
    }
  });
});
