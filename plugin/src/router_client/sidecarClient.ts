import { randomUUID } from "node:crypto";
import type { ExecutionModelSpec } from "../config/configLoader.js";
import type { ThinkingMode } from "../types/dshHost.js";
import type { PinnedModelSpec, RouteSource } from "../types/routing.js";

/** Default local Control Plane sidecar base URL. */
export const DEFAULT_SIDECAR_URL =
  process.env.DSH_SMARTSAVER_URL?.trim() || "http://127.0.0.1:18790";

/** Default strict wall-clock timeout for `/v1/route` calls in milliseconds. */
export const DEFAULT_SIDECAR_TIMEOUT_MS = 1500;

/** Sanitized visible message shape accepted by `/v1/route`. */
export interface SidecarVisibleMessage {
  role?: string;
  visible?: boolean;
  text?: string | null;
  content?: string | null;
}

/** TS camelCase request mapped to Control Plane `RouteRequest` (`snake_case`). */
export interface SidecarRouteRequest {
  sessionId: string;
  turnId?: string | null;
  requestText: string;
  lastTwoVisibleMessages: readonly (string | SidecarVisibleMessage)[];
  loadedSkillPrefix: string;
  hasAttachment?: boolean;
  candidateModels?: readonly string[] | null;
  cacheStickyModel?: string | null;
  cacheStickyThinking?: ThinkingMode | null;
  cacheStickyModelFamily?: string | null;
  cacheStickyEndpointFamily?: string | null;
  cacheProvider?: string | null;
  prefixTokens?: number;
  expectedNewInputTokens?: number;
  expectedOutputTokens?: number;
  lastTurnTimestamp?: number | null;
  secondsSinceLastTurn?: number | null;
  cacheTtlSec?: number;
}

/** TS camelCase routing decision returned by `SidecarClient.route()`. */
export interface SidecarRouteResponse {
  traceId: string;
  routeSource: RouteSource;
  selectedModel: string;
  thinking: ThinkingMode | null;
  policyVersion: string;
  bucket: "stable" | "canary";
  fallbackChain: PinnedModelSpec[];
  classifierCostUsd: number;
  decisionReason: string;
  fallbackTriggered: boolean;
  sessionId?: string;
  rolloutId?: string;
  clefCalled?: boolean;
  clefProbs?: Record<string, Record<string, number>>;
  clefLatencyMs?: number;
  localLatencyMs?: number;
  cacheSuppressedDowngrade?: boolean;
  cacheBreak?: boolean;
  expectedCostUsd?: number;
  selectedExpectedLoss?: number;
}

/** Configuration options for `SidecarClient`. */
export interface SidecarClientOptions {
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

const OPTIONAL_ROUTE_FIELDS: readonly (readonly [keyof SidecarRouteRequest, string])[] = [
  ["turnId", "turn_id"],
  ["candidateModels", "candidate_models"],
  ["cacheStickyModel", "cache_sticky_model"],
  ["cacheStickyThinking", "cache_sticky_thinking"],
  ["cacheStickyModelFamily", "cache_sticky_model_family"],
  ["cacheStickyEndpointFamily", "cache_sticky_endpoint_family"],
  ["cacheProvider", "cache_provider"],
  ["prefixTokens", "prefix_tokens"],
  ["expectedNewInputTokens", "expected_new_input_tokens"],
  ["expectedOutputTokens", "expected_output_tokens"],
  ["lastTurnTimestamp", "last_turn_timestamp"],
  ["secondsSinceLastTurn", "seconds_since_last_turn"],
  ["cacheTtlSec", "cache_ttl_sec"],
];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isValidThinking(value: unknown): value is ThinkingMode | null {
  return value === null || value === "none" || value === "max";
}

function serializeRouteRequest(req: SidecarRouteRequest): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    session_id: req.sessionId,
    request_text: req.requestText,
    last_two_visible_messages: req.lastTwoVisibleMessages,
    loaded_skill_prefix: req.loadedSkillPrefix,
    has_attachment: req.hasAttachment ?? false,
  };

  for (const [camelKey, snakeKey] of OPTIONAL_ROUTE_FIELDS) {
    const val = req[camelKey];
    if (val !== undefined) {
      payload[snakeKey] = val;
    }
  }

  return payload;
}

function parseFallbackChain(rawChain: unknown): PinnedModelSpec[] | null {
  if (!Array.isArray(rawChain)) {
    return null;
  }
  const parsed: PinnedModelSpec[] = [];
  for (const entry of rawChain) {
    if (!isPlainRecord(entry) || !isNonEmptyString(entry.model_id)) {
      return null;
    }
    const thinkingRaw = entry.thinking === undefined ? null : entry.thinking;
    if (!isValidThinking(thinkingRaw)) {
      return null;
    }
    parsed.push({
      modelId: entry.model_id,
      thinking: thinkingRaw,
    });
  }
  return parsed;
}

function parseClefProbs(raw: unknown): Record<string, Record<string, number>> | undefined {
  if (!isPlainRecord(raw)) {
    return undefined;
  }
  const out: Record<string, Record<string, number>> = {};
  for (const [qid, dist] of Object.entries(raw)) {
    if (!isPlainRecord(dist)) {
      return undefined;
    }
    const mappedDist: Record<string, number> = {};
    for (const [label, prob] of Object.entries(dist)) {
      if (!isFiniteNumber(prob)) {
        return undefined;
      }
      mappedDist[label] = prob;
    }
    out[qid] = mappedDist;
  }
  return out;
}

function parseRouteResponse(raw: unknown): SidecarRouteResponse | null {
  if (!isPlainRecord(raw)) {
    return null;
  }

  if (
    !isNonEmptyString(raw.trace_id) ||
    !isNonEmptyString(raw.selected_model) ||
    !isValidThinking(raw.thinking) ||
    !isNonEmptyString(raw.policy_version) ||
    (raw.bucket !== "stable" && raw.bucket !== "canary") ||
    !isFiniteNumber(raw.classifier_cost_usd) ||
    raw.classifier_cost_usd < 0 ||
    typeof raw.decision_reason !== "string"
  ) {
    return null;
  }

  const fallbackChain = parseFallbackChain(raw.fallback_chain);
  if (fallbackChain === null) {
    return null;
  }

  let fallbackTriggered = false;
  if (raw.fallback_triggered !== undefined) {
    if (typeof raw.fallback_triggered !== "boolean") {
      return null;
    }
    fallbackTriggered = raw.fallback_triggered;
  }

  const result: SidecarRouteResponse = {
    traceId: raw.trace_id,
    routeSource: "sidecar_routed",
    selectedModel: raw.selected_model,
    thinking: raw.thinking,
    policyVersion: raw.policy_version,
    bucket: raw.bucket,
    fallbackChain,
    classifierCostUsd: raw.classifier_cost_usd,
    decisionReason: raw.decision_reason,
    fallbackTriggered,
  };

  if (typeof raw.session_id === "string") {
    result.sessionId = raw.session_id;
  }
  if (typeof raw.rollout_id === "string") {
    result.rolloutId = raw.rollout_id;
  }
  if (typeof raw.clef_called === "boolean") {
    result.clefCalled = raw.clef_called;
  }
  const clefProbs = parseClefProbs(raw.clef_probs);
  if (clefProbs !== undefined) {
    result.clefProbs = clefProbs;
  }
  if (isFiniteNumber(raw.clef_latency_ms)) {
    result.clefLatencyMs = raw.clef_latency_ms;
  }
  if (isFiniteNumber(raw.local_latency_ms)) {
    result.localLatencyMs = raw.local_latency_ms;
  }
  if (typeof raw.cache_suppressed_downgrade === "boolean") {
    result.cacheSuppressedDowngrade = raw.cache_suppressed_downgrade;
  }
  if (typeof raw.cache_break === "boolean") {
    result.cacheBreak = raw.cache_break;
  }
  if (isFiniteNumber(raw.expected_cost_usd)) {
    result.expectedCostUsd = raw.expected_cost_usd;
  }
  if (isFiniteNumber(raw.selected_expected_loss)) {
    result.selectedExpectedLoss = raw.selected_expected_loss;
  }

  return result;
}

function buildFallbackResponse(
  strongAnchor: Pick<ExecutionModelSpec, "modelId" | "thinking">,
  reason: string,
): SidecarRouteResponse {
  return {
    traceId: randomUUID(),
    routeSource: "sidecar_fallback",
    selectedModel: strongAnchor.modelId,
    thinking: strongAnchor.thinking,
    policyVersion: "fallback",
    bucket: "stable",
    fallbackChain: [
      {
        modelId: strongAnchor.modelId,
        thinking: strongAnchor.thinking,
      },
    ],
    classifierCostUsd: 0,
    decisionReason: reason,
    fallbackTriggered: true,
  };
}

/**
 * Fail-safe HTTP client for local Control Plane `/v1/route` with strict
 * `AbortController` timeout protection and silent `strongAnchor` fallback.
 */
export class SidecarClient {
  private readonly routeUrl: string;
  private readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(baseUrl: string = DEFAULT_SIDECAR_URL, options: SidecarClientOptions = {}) {
    const trimmedBase = baseUrl.trim();
    const normalizedBase =
      (trimmedBase || DEFAULT_SIDECAR_URL).trim().replace(/\/+$/, "") ||
      "http://127.0.0.1:18790";
    this.routeUrl = `${normalizedBase}/v1/route`;
    const candidateTimeout = options.timeoutMs ?? DEFAULT_SIDECAR_TIMEOUT_MS;
    this.timeoutMs =
      Number.isFinite(candidateTimeout) && candidateTimeout > 0
        ? candidateTimeout
        : DEFAULT_SIDECAR_TIMEOUT_MS;
    this.fetchImpl = options.fetchImpl ?? fetch;
  }

  /**
   * Request a routing decision from the local sidecar. Never throws: on any
   * connection error, timeout, non-2xx HTTP status, or malformed payload, returns
   * a `sidecar_fallback` decision pinned to `strongAnchor`.
   */
  async route(
    req: SidecarRouteRequest,
    strongAnchor: Pick<ExecutionModelSpec, "modelId" | "thinking">,
  ): Promise<SidecarRouteResponse> {
    const controller = new AbortController();
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const wireReq = serializeRouteRequest(req);

    const requestWork = (async (): Promise<SidecarRouteResponse> => {
      const response = await this.fetchImpl(this.routeUrl, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(wireReq),
        signal: controller.signal,
      });
      if (!response.ok) {
        void response.body?.cancel?.().catch(() => undefined);
        return buildFallbackResponse(strongAnchor, `sidecar_fallback_http_${response.status}`);
      }
      let json: unknown;
      try {
        json = await response.json();
      } catch {
        return buildFallbackResponse(strongAnchor, "sidecar_fallback_invalid_json");
      }
      const parsed = parseRouteResponse(json);
      if (!parsed) {
        return buildFallbackResponse(strongAnchor, "sidecar_fallback_invalid_response");
      }
      return parsed;
    })();
    // Guard against unhandled rejection if the timeout wins the race.
    requestWork.catch(() => undefined);

    const timeoutPromise = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
        reject(new Error(`Sidecar route timed out after ${this.timeoutMs}ms`));
      }, this.timeoutMs);
    });

    try {
      return await Promise.race([requestWork, timeoutPromise]);
    } catch (err) {
      if (timedOut || (err instanceof Error && err.name === "AbortError")) {
        return buildFallbackResponse(strongAnchor, "sidecar_fallback_timeout");
      }
      return buildFallbackResponse(strongAnchor, "sidecar_fallback_network_error");
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    }
  }
}
