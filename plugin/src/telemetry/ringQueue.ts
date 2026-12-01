import { randomUUID } from "node:crypto";
import type { ThinkingMode } from "../types/dshHost.js";
import type { RouteSource } from "../types/routing.js";

/** Default bounded capacity for the in-memory telemetry ring buffer. */
export const DEFAULT_TELEMETRY_MAX_ITEMS = 256;

/** Default HTTP timeout per telemetry delivery attempt in milliseconds. */
export const DEFAULT_TELEMETRY_TIMEOUT_MS = 1500;

/** TS camelCase telemetry event mapped to Control Plane `TelemetryRequest` (`snake_case`). */
export interface TelemetryPayload {
  traceId: string;
  sessionId?: string;
  policyVersion?: string | null;
  bucket?: "stable" | "canary" | null;
  routeSource: RouteSource;
  selectedModel?: string;
  thinking?: ThinkingMode | null;
  misrouteSuspected?: boolean;
  fallbackTriggered?: boolean;
  executionCostUsd?: number;
  classifierCostUsd?: number;
  cacheHitRatio?: number | null;
  cacheBreakCount?: number;
  cacheBreakWastedUsd?: number;
  e2eLatencyMs?: number | null;
  clefError?: boolean;
  controlPlaneError?: boolean;
  escalated?: boolean | null;
  retryCount?: number | null;
  toolErrorCount?: number | null;
  userCorrectionSignal?: boolean | null;
  extra?: Record<string, unknown> | null;
  createdAt?: number | null;
}

/** Optional configuration for `TelemetryRingQueue`. */
export interface TelemetryRingQueueOptions {
  timeoutMs?: number;
}

const OPTIONAL_TELEMETRY_FIELDS: readonly (readonly [keyof TelemetryPayload, string])[] = [
  ["policyVersion", "policy_version"],
  ["bucket", "bucket"],
  ["thinking", "thinking"],
  ["misrouteSuspected", "misroute_suspected"],
  ["fallbackTriggered", "fallback_triggered"],
  ["executionCostUsd", "execution_cost_usd"],
  ["classifierCostUsd", "classifier_cost_usd"],
  ["cacheHitRatio", "cache_hit_ratio"],
  ["cacheBreakCount", "cache_break_count"],
  ["cacheBreakWastedUsd", "cache_break_wasted_usd"],
  ["e2eLatencyMs", "e2e_latency_ms"],
  ["clefError", "clef_error"],
  ["controlPlaneError", "control_plane_error"],
  ["escalated", "escalated"],
  ["retryCount", "retry_count"],
  ["toolErrorCount", "tool_error_count"],
  ["userCorrectionSignal", "user_correction_signal"],
  ["extra", "extra"],
  ["createdAt", "created_at"],
];

function serializeTelemetryPayload(event: TelemetryPayload): Record<string, unknown> {
  const wire: Record<string, unknown> = {
    trace_id: event.traceId.trim() || randomUUID(),
    session_id: event.sessionId?.trim() || "unknown",
    route_source: event.routeSource,
    selected_model: event.selectedModel?.trim() || "unknown",
  };

  for (const [camelKey, snakeKey] of OPTIONAL_TELEMETRY_FIELDS) {
    const val = event[camelKey];
    if (val !== undefined) {
      wire[snakeKey] = val;
    }
  }

  return wire;
}

/**
 * Bounded FIFO ring buffer for non-blocking fire-and-forget telemetry delivery.
 * Drops the oldest item when at capacity and retries failed items in order on
 * subsequent `enqueue()` or explicit `flush()` calls.
 */
export class TelemetryRingQueue {
  private readonly endpointUrl: string;
  private readonly maxItems: number;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;
  private readonly buffer: Record<string, unknown>[] = [];

  private inFlight: Promise<void> | null = null;
  private rerunRequested = false;
  private microtaskScheduled = false;
  private pendingAutoFlush = false;

  constructor(
    endpointUrl: string,
    maxItems: number = DEFAULT_TELEMETRY_MAX_ITEMS,
    fetchImpl: typeof fetch = fetch,
    options: TelemetryRingQueueOptions = {},
  ) {
    if (!Number.isInteger(maxItems) || maxItems <= 0) {
      throw new RangeError(`maxItems must be a positive integer, got ${String(maxItems)}`);
    }
    this.endpointUrl = endpointUrl;
    this.maxItems = maxItems;
    this.fetchImpl = fetchImpl;
    const candidateTimeout = options.timeoutMs ?? DEFAULT_TELEMETRY_TIMEOUT_MS;
    this.timeoutMs =
      Number.isFinite(candidateTimeout) && candidateTimeout > 0
        ? candidateTimeout
        : DEFAULT_TELEMETRY_TIMEOUT_MS;
  }

  /** Number of telemetry events currently buffered awaiting delivery. */
  get size(): number {
    return this.buffer.length;
  }

  /**
   * Enqueue a telemetry event without blocking the caller. Evicts the oldest
   * buffered item if the ring buffer is full and schedules an async flush.
   */
  enqueue(event: TelemetryPayload): void {
    if (this.buffer.length >= this.maxItems) {
      this.buffer.shift();
    }
    this.buffer.push(serializeTelemetryPayload(event));

    this.pendingAutoFlush = true;
    if (!this.microtaskScheduled) {
      this.microtaskScheduled = true;
      queueMicrotask(() => {
        this.microtaskScheduled = false;
        if (this.pendingAutoFlush) {
          this.pendingAutoFlush = false;
          void this.runSerialized(false);
        }
      });
    }
  }

  /**
   * Flush buffered events in FIFO order. Concurrent calls are serialized so
   * items are never double-sent, and failed deliveries remain buffered.
   */
  async flush(): Promise<void> {
    this.pendingAutoFlush = false;
    await this.runSerialized(true);
  }

  private async runSerialized(explicit: boolean): Promise<void> {
    if (this.inFlight) {
      if (explicit) {
        this.rerunRequested = true;
      }
      await this.inFlight;
      if (!explicit || !this.rerunRequested || this.buffer.length === 0) {
        return;
      }
      // If another resumed caller already started the retry pass, join it and finish.
      if (this.inFlight) {
        await this.inFlight;
        return;
      }
    }

    do {
      this.rerunRequested = false;
      const drain = this.drainLoop();
      this.inFlight = drain;
      try {
        await drain;
      } finally {
        if (this.inFlight === drain) {
          this.inFlight = null;
        }
      }
    } while (this.rerunRequested && this.buffer.length > 0);
  }

  private async drainLoop(): Promise<void> {
    while (this.buffer.length > 0) {
      const head = this.buffer[0];
      if (!head) {
        break;
      }
      const ok = await this.postItem(head);
      if (!ok) {
        break;
      }
      // Only remove head if it was not already evicted by an overflow during flight.
      if (this.buffer[0] === head) {
        this.buffer.shift();
      }
    }
  }

  private async postItem(wirePayload: Record<string, unknown>): Promise<boolean> {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    const postWork = (async (): Promise<boolean> => {
      const response = await this.fetchImpl(this.endpointUrl, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(wirePayload),
        signal: controller.signal,
      });
      return response.ok;
    })();
    postWork.catch(() => undefined);

    const timeoutPromise = new Promise<boolean>((resolve) => {
      timer = setTimeout(() => {
        controller.abort();
        resolve(false);
      }, this.timeoutMs);
    });

    try {
      return await Promise.race([postWork, timeoutPromise]);
    } catch {
      return false;
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    }
  }
}
