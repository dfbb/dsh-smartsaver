import type { ExecutionModelSpec } from "../config/configLoader.js";

/** Result shape returned by a single model execution attempt. */
export interface RunnerCallResult {
  text: string;
  inputTokens: number;
  cachedTokens: number;
  cacheWriteTokens?: number;
  outputTokens: number;
  costUsd: number;
  raw?: unknown;
}

/** Attempt metadata passed to the caller's execution callback. */
export interface ExecuteAttemptMeta {
  chainIndex: number;
  retryAttempt: number;
}

/** Single-model execution callback invoked by `executeWithFallbackChain`. */
export type ExecuteFn = (
  spec: ExecutionModelSpec,
  meta: ExecuteAttemptMeta,
) => Promise<RunnerCallResult>;

/** Configuration for `executeWithFallbackChain`. */
export interface FallbackRunnerOptions {
  /** Number of retries per model after its initial attempt on transient failures. */
  maxRetries?: number;
  /** Initial exponential backoff delay in milliseconds (`baseBackoffMs * 2 ** attempt`). */
  baseBackoffMs?: number;
  /** Injectable sleep implementation for deterministic unit testing. */
  sleepFn?: (ms: number) => Promise<void>;
  /** Sticky model from the prior completed turn/step used to detect cache breaks. */
  previousSpec?: ExecutionModelSpec | null;
  /** Whether switching `thinking` on the same model breaks the prompt cache. */
  thinkingSwitchBreaksCache?: boolean;
  /** Optional custom predicate classifying retryable errors. */
  isRetryable?: (err: unknown) => boolean;
  /** Optional abort signal cancelling execution immediately without retries or escalation. */
  signal?: AbortSignal;
}

/** Aggregated execution outcome including escalation, retry, and cache telemetry. */
export interface ExecutionOutcome {
  spec: ExecutionModelSpec;
  text: string;
  inputTokens: number;
  cachedTokens: number;
  cacheWriteTokens: number;
  outputTokens: number;
  costUsd: number;
  escalated: boolean;
  retryCount: number;
  cacheHitRatio: number;
  cacheBreakCount: number;
  attemptedModels: string[];
  raw?: unknown;
}

const DEFAULT_MAX_RETRIES = 2;
const DEFAULT_BASE_BACKOFF_MS = 100;
const NON_RETRYABLE_STATUSES = new Set([400, 401, 403, 404, 422]);

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Determine whether two execution specs preserve prompt-cache continuity.
 * Mirrors `control_plane/policy_engine/cache_cost.py:is_action_cache_warm`.
 */
export function isCacheCompatible(
  prev: Pick<ExecutionModelSpec, "modelId" | "thinking" | "endpointFamily">,
  next: Pick<ExecutionModelSpec, "modelId" | "thinking" | "endpointFamily">,
  thinkingSwitchBreaksCache: boolean = false,
): boolean {
  if (prev.modelId !== next.modelId) {
    return false;
  }
  if (prev.endpointFamily !== next.endpointFamily) {
    return false;
  }
  if (thinkingSwitchBreaksCache && prev.thinking !== next.thinking) {
    return false;
  }
  return true;
}

function isAbortError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "AbortError"
  );
}

function createAbortError(signal?: AbortSignal): Error {
  if (signal && isAbortError(signal.reason) && signal.reason instanceof Error) {
    return signal.reason;
  }
  return Object.assign(new Error("Execution aborted"), { name: "AbortError" });
}

/** Classify whether an execution error is transient (429/5xx/network/timeout). */
export function isTransientExecutionError(err: unknown): boolean {
  if (isAbortError(err)) {
    return false;
  }
  if (typeof err === "object" && err !== null && "status" in err) {
    const status = (err as { status?: unknown }).status;
    if (typeof status === "number" && NON_RETRYABLE_STATUSES.has(status)) {
      return false;
    }
  }
  if (err instanceof Error) {
    const match = /\bHTTP\s+(\d{3})\b|\b(400|401|403|404|422)\b/.exec(err.message);
    if (match) {
      const code = Number(match[1] ?? match[2]);
      if (NON_RETRYABLE_STATUSES.has(code)) {
        return false;
      }
    }
  }
  return true;
}

/**
 * Execute an ordered `fallbackChain` with bounded per-model exponential-backoff
 * retries and escalation down the chain on exhaustion.
 */
export async function executeWithFallbackChain(
  chain: readonly ExecutionModelSpec[],
  runner: ExecuteFn,
  opts: FallbackRunnerOptions = {},
): Promise<ExecutionOutcome> {
  if (chain.length === 0) {
    throw new Error("executeWithFallbackChain requires a non-empty fallback chain");
  }

  const maxRetries = Math.max(0, opts.maxRetries ?? DEFAULT_MAX_RETRIES);
  const baseBackoffMs = Math.max(0, opts.baseBackoffMs ?? DEFAULT_BASE_BACKOFF_MS);
  const sleepFn = opts.sleepFn ?? defaultSleep;
  const isRetryable = opts.isRetryable ?? isTransientExecutionError;
  const thinkingBreaksCache = opts.thinkingSwitchBreaksCache ?? false;

  if (opts.signal?.aborted) {
    throw createAbortError(opts.signal);
  }

  const attemptedModels: string[] = [];
  let retryCount = 0;
  let lastError: unknown;

  for (let chainIndex = 0; chainIndex < chain.length; chainIndex += 1) {
    const spec = chain[chainIndex]!;
    attemptedModels.push(spec.modelId);

    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      if (opts.signal?.aborted) {
        throw createAbortError(opts.signal);
      }
      try {
        const res = await runner(spec, { chainIndex, retryAttempt: attempt });
        const inputTokens = Math.max(0, res.inputTokens);
        const cachedTokens = Math.max(0, res.cachedTokens);
        const cacheHitRatio =
          inputTokens > 0 ? Math.max(0, Math.min(1, cachedTokens / inputTokens)) : 0;
        const cacheBreakCount =
          opts.previousSpec && !isCacheCompatible(opts.previousSpec, spec, thinkingBreaksCache)
            ? 1
            : 0;

        return {
          spec,
          text: res.text,
          inputTokens,
          cachedTokens,
          cacheWriteTokens: Math.max(0, res.cacheWriteTokens ?? 0),
          outputTokens: Math.max(0, res.outputTokens),
          costUsd: Math.max(0, res.costUsd),
          escalated: chainIndex > 0,
          retryCount,
          cacheHitRatio,
          cacheBreakCount,
          attemptedModels,
          ...(res.raw !== undefined ? { raw: res.raw } : {}),
        };
      } catch (err) {
        if (opts.signal?.aborted || isAbortError(err)) {
          throw isAbortError(err) && err instanceof Error
            ? err
            : createAbortError(opts.signal);
        }
        lastError = err;
        if (!isRetryable(err) || attempt >= maxRetries) {
          break;
        }
        const delayMs = baseBackoffMs * 2 ** attempt;
        if (delayMs > 0) {
          await sleepFn(delayMs);
        }
        if (opts.signal?.aborted) {
          throw createAbortError(opts.signal);
        }
        retryCount += 1;
      }
    }
  }

  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}
