import { randomUUID } from "node:crypto";
import { resolve } from "node:path";
import {
  loadPluginConfig,
  type ActionKeySpec,
  type DecisionModelSpec,
  type ExecutionModelSpec,
  type LoadedPluginConfig,
  type LoadPluginConfigOptions,
  PluginConfigError,
} from "./config/configLoader.js";
import {
  sanitizeForModelTransition,
  type ConversationMessage,
  type ModelTransitionSpec,
  type SanitizeTransitionOptions,
} from "./execution/contextSanitizer.js";
import {
  executeWithFallbackChain,
  isCacheCompatible,
  isTransientExecutionError,
  type ExecuteAttemptMeta,
  type ExecuteFn,
  type ExecutionOutcome,
  type FallbackRunnerOptions,
  type RunnerCallResult,
} from "./execution/fallbackRunner.js";
import {
  assertPrefixByteStable,
  PrefixStabilityError,
  serializeStablePrefix,
  type StablePrefixParts,
} from "./execution/prefixGuard.js";
import {
  buildAnthropicThinkingParam,
  buildProviderPayload,
  DEFAULT_MODEL_PRICING,
  estimateExecutionCostUsd,
  executeProviderRequest,
  type BuildProviderPayloadOptions,
  type ExecuteProviderOptions,
  type ModelPricingEntry,
  type ProviderExecutionResult,
  type ProviderPayload,
  type ToolDef,
} from "./execution/protocolExecutor.js";
import {
  TurnPinStore,
  type PinTurnOptions,
  type TurnPinStoreOptions,
} from "./execution/turnPin.js";
import {
  buildRoutingPacket,
  DEFAULT_MAX_PACKET_TOKENS,
  estimatePacketTokens,
  type BuildRoutingPacketInput,
} from "./interceptor/packetBuilder.js";
import {
  evaluateTurnGate,
  type TurnGateContext,
  type TurnGateDecision,
} from "./interceptor/turnGate.js";
import {
  DEFAULT_SIDECAR_TIMEOUT_MS,
  DEFAULT_SIDECAR_URL,
  SidecarClient,
  type SidecarClientOptions,
  type SidecarRouteRequest,
  type SidecarRouteResponse,
  type SidecarVisibleMessage,
} from "./router_client/sidecarClient.js";
import {
  DEFAULT_TELEMETRY_MAX_ITEMS,
  DEFAULT_TELEMETRY_TIMEOUT_MS,
  TelemetryRingQueue,
  type TelemetryPayload,
  type TelemetryRingQueueOptions,
} from "./telemetry/ringQueue.js";
import type {
  DshAgent,
  DshAgentRequestPayload,
  DshCommandContext,
  DshCommandDefinition,
  DshCommandResult,
  DshContentBlock,
  DshHostContext,
  DshHostEventMap,
  DshLlmCallConfig,
  DshLlmFailure,
  DshMessage,
  DshModelInfo,
  DshModelSelection,
  DshPluginHooks,
  DshPluginModule,
  DshPreStepDecision,
  DshPreStepPayload,
  DshReasoningEffort,
  DshRequestErrorAction,
  DshRequestErrorPayload,
  DshSession,
  DshSessionEvent,
  DshSessionHeader,
  DshThinkingConfig,
  DshTokenUsage,
  DshToolDefinition,
  DshUsageReport,
  LlmType,
  ThinkingMode,
} from "./types/dshHost.js";
import type {
  PacketBuildResult,
  PinnedModelSpec,
  RouteSource,
  RoutingPacket,
  SessionMessage,
  TurnPinRecord,
} from "./types/routing.js";

export {
  assertPrefixByteStable,
  buildAnthropicThinkingParam,
  buildProviderPayload,
  buildRoutingPacket,
  DEFAULT_MAX_PACKET_TOKENS,
  DEFAULT_MODEL_PRICING,
  DEFAULT_SIDECAR_TIMEOUT_MS,
  DEFAULT_SIDECAR_URL,
  DEFAULT_TELEMETRY_MAX_ITEMS,
  DEFAULT_TELEMETRY_TIMEOUT_MS,
  estimateExecutionCostUsd,
  estimatePacketTokens,
  evaluateTurnGate,
  executeProviderRequest,
  executeWithFallbackChain,
  isCacheCompatible,
  isTransientExecutionError,
  loadPluginConfig,
  PluginConfigError,
  PrefixStabilityError,
  sanitizeForModelTransition,
  serializeStablePrefix,
  SidecarClient,
  TelemetryRingQueue,
  TurnPinStore,
};

export type {
  ActionKeySpec,
  BuildProviderPayloadOptions,
  BuildRoutingPacketInput,
  ConversationMessage,
  DecisionModelSpec,
  DshAgent,
  DshAgentRequestPayload,
  DshCommandContext,
  DshCommandDefinition,
  DshCommandResult,
  DshContentBlock,
  DshHostContext,
  DshHostEventMap,
  DshLlmCallConfig,
  DshLlmFailure,
  DshMessage,
  DshModelInfo,
  DshModelSelection,
  DshPluginHooks,
  DshPluginModule,
  DshPreStepDecision,
  DshPreStepPayload,
  DshReasoningEffort,
  DshRequestErrorAction,
  DshRequestErrorPayload,
  DshSession,
  DshSessionEvent,
  DshSessionHeader,
  DshThinkingConfig,
  DshTokenUsage,
  DshToolDefinition,
  DshUsageReport,
  ExecuteAttemptMeta,
  ExecuteFn,
  ExecuteProviderOptions,
  ExecutionModelSpec,
  ExecutionOutcome,
  FallbackRunnerOptions,
  LlmType,
  LoadedPluginConfig,
  LoadPluginConfigOptions,
  ModelPricingEntry,
  ModelTransitionSpec,
  PacketBuildResult,
  PinnedModelSpec,
  PinTurnOptions,
  ProviderExecutionResult,
  ProviderPayload,
  RouteSource,
  RoutingPacket,
  RunnerCallResult,
  SanitizeTransitionOptions,
  SessionMessage,
  SidecarClientOptions,
  SidecarRouteRequest,
  SidecarRouteResponse,
  SidecarVisibleMessage,
  StablePrefixParts,
  TelemetryPayload,
  TelemetryRingQueueOptions,
  ThinkingMode,
  ToolDef,
  TurnGateContext,
  TurnGateDecision,
  TurnPinRecord,
  TurnPinStoreOptions,
};

/**
 * Empirically measured on `https://sudocode.run/v1/messages` (`claude-opus-5-5`):
 * switching `thinking: { type: "enabled" } <-> { type: "disabled" }` while keeping
 * signed historical thinking blocks returns HTTP 200 and preserves 100% prompt-cache
 * reads (`cache_read_input_tokens: 8159`, `cache_creation_input_tokens: 0`).
 * Stripping thinking blocks instead triggers a partial cache rewrite (`569` tokens).
 */
export const DEFAULT_THINKING_SWITCH_BREAKS_CACHE = false;
export const DEFAULT_STRIP_THINKING_ON_ANTHROPIC_DISABLE = false;
export const DEFAULT_CACHE_TTL_SEC = 300;
export const DEFAULT_THINKING_BUDGET_TOKENS = 1024;

/** DSH plugin identifier and required Cordis services. */
export const name = "dsh-smartsaver";
export const inject = ["llm", "tools", "commands", "agents", "systemPrompt"] as const;

/** Initialization options for `createAdaptiveRouterPlugin`. */
export interface PluginInitOptions {
  config?: LoadedPluginConfig;
  configPath?: string;
  env?: Record<string, string | undefined>;
  sidecarUrl?: string;
  sidecarTimeoutMs?: number;
  telemetryEndpointUrl?: string;
  telemetryMaxItems?: number;
  telemetryTimeoutMs?: number;
  persistTurnPinsPath?: string;
  fetchImpl?: typeof fetch;
  maxPacketTokens?: number;
  cacheTtlSec?: number;
  thinkingBudgetTokens?: number;
  thinkingSwitchBreaksCache?: boolean;
  stripThinkingOnAnthropicDisable?: boolean;
  pricingTable?: Readonly<Record<string, ModelPricingEntry>>;
  providerResolver?: (spec: ExecutionModelSpec) => string;
  getLoadedSkillPrefix?: (agent: DshAgent) => string;
  nowFn?: () => number;
}

/** Input parameters for standalone / replay turn execution outside the DSH host loop. */
export interface StandaloneTurnParams {
  sessionId: string;
  turnId?: string;
  requestText: string;
  messages: ConversationMessage[];
  tools?: readonly ToolDef[];
  system?: string;
  loadedSkillPrefix?: string;
  hasAttachment?: boolean;
  isNewUserTurn?: boolean;
  maxRetries?: number;
  baseBackoffMs?: number;
  sleepFn?: (ms: number) => Promise<void>;
  maxTokens?: number;
  signal?: AbortSignal;
}

/** Result returned by `executeTurnStandalone`. */
export interface StandaloneTurnOutcome {
  turnId: string;
  traceId: string;
  routeSource: RouteSource;
  policyVersion: string;
  bucket: "stable" | "canary" | null;
  classifierCostUsd: number;
  fallbackTriggered: boolean;
  sanitizedMessages: ConversationMessage[];
  outcome: ExecutionOutcome;
}

/** Standalone DSH Adaptive Router plugin instance (`DshPluginModule` + lifecycle API). */
export interface DshPlugin extends DshPluginModule {
  readonly config: LoadedPluginConfig;
  readonly sidecarClient: SidecarClient;
  readonly telemetryQueue: TelemetryRingQueue;
  readonly turnPinStore: TurnPinStore;
  readonly hooks: DshPluginHooks;
  readonly thinkingSwitchBreaksCache: boolean;
  readonly stripThinkingOnAnthropicDisable: boolean;
  setManualOverride(sessionId: string, spec: PinnedModelSpec): void;
  clearManualOverride(sessionId: string): void;
  getManualOverride(sessionId: string): PinnedModelSpec | undefined;
  executeTurnStandalone(params: StandaloneTurnParams): Promise<StandaloneTurnOutcome>;
  flushTelemetry(): Promise<void>;
}

export type AdaptiveRouterPlugin = DshPlugin;

interface ActiveTurnState {
  turnId: string;
  traceId: string;
  routeSource: RouteSource;
  policyVersion: string;
  bucket: "stable" | "canary" | null;
  classifierCostUsd: number;
  fallbackTriggered: boolean;
  clefError: boolean;
  controlPlaneError: boolean;
  startedAtMs: number;
  retryCount: number;
  escalated: boolean;
  toolErrorCount: number;
  attemptIndex: number;
  activeChain: ExecutionModelSpec[];
  inputTokens: number;
  cachedTokens: number;
  cacheWriteTokens: number;
  outputTokens: number;
  executionCostUsd: number;
  cacheBreakCount: number;
  cacheBreakWastedUsd: number;
  emitted: boolean;
}

interface SessionRuntimeState {
  turnSeq: number;
  manualOverride?: PinnedModelSpec;
  lastCompletedSpec: ExecutionModelSpec | null;
  lastActivityAtMs: number | null;
  lastPrefixTokens: number;
  seenFamilies: Set<string>;
  hadAnthropicDisableStrip: boolean;
  recentVisibleMessages: string[];
  lastUserPromptTurnId?: string;
  activeTurn?: ActiveTurnState;
}

const ATTACHMENT_BLOCK_TYPES = new Set([
  "image",
  "image_url",
  "file",
  "document",
  "attachment",
]);
const EXCLUDED_PACKET_ROLES = new Set(["tool", "tool_output"]);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function unwrapVolatileConfig(value: unknown): unknown {
  if (typeof value !== "object" || value === null) return value;
  const maybeVolatile = value as { get?: unknown };
  if (typeof maybeVolatile.get === "function") {
    return unwrapVolatileConfig((maybeVolatile.get as () => unknown).call(value));
  }
  if (Array.isArray(value)) {
    return value.map(unwrapVolatileConfig);
  }
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value)) {
    out[k] = unwrapVolatileConfig(v);
  }
  return out;
}

function isRoutableAgent(agent: DshAgent): boolean {
  const header = agent.session?.header;
  if (!header) return true;
  if (header.origin === "subagent") return false;
  if ((header.delegationDepth ?? 0) > 0) return false;
  return true;
}

function isToolResultContinuation(messages: readonly (SessionMessage | DshMessage)[]): boolean {
  if (messages.length === 0) return false;
  const last = messages[messages.length - 1];
  if (!last) return false;
  const role = typeof last.role === "string" ? last.role.trim().toLowerCase() : "";
  if (role === "tool" || role === "tool_output") return true;
  if (role === "user" && Array.isArray(last.content) && last.content.length > 0) {
    return last.content.every(
      (block) => isPlainRecord(block) && block.type === "tool_result",
    );
  }
  return false;
}

function messageHasAttachment(msg: SessionMessage | DshMessage): boolean {
  if (msg.attachments !== undefined && msg.attachments !== null) {
    if (Array.isArray(msg.attachments)) {
      if (msg.attachments.length > 0) return true;
    } else if (Boolean(msg.attachments)) {
      return true;
    }
  }
  if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (isPlainRecord(block) && typeof block.type === "string" && ATTACHMENT_BLOCK_TYPES.has(block.type)) {
        return true;
      }
    }
  }
  return false;
}

function extractPlainText(msg: SessionMessage | DshMessage): string {
  const maybeText = "text" in msg ? msg.text : undefined;
  if (typeof maybeText === "string" && maybeText.trim().length > 0) {
    return maybeText.trim();
  }
  if (typeof msg.content === "string") {
    return msg.content.trim();
  }
  if (Array.isArray(msg.content)) {
    const parts: string[] = [];
    for (const block of msg.content) {
      if (isPlainRecord(block) && block.type === "text" && typeof block.text === "string") {
        const trimmed = block.text.trim();
        if (trimmed) parts.push(trimmed);
      }
    }
    return parts.join("\n").trim();
  }
  return "";
}

function stripAttachmentFields(msg: SessionMessage | DshMessage): SessionMessage {
  const base = msg as SessionMessage;
  if (!messageHasAttachment(msg)) return base;
  const copy: SessionMessage = { ...base, attachments: undefined };
  if (Array.isArray(msg.content)) {
    copy.content = msg.content.filter(
      (b) => !(isPlainRecord(b) && typeof b.type === "string" && ATTACHMENT_BLOCK_TYPES.has(b.type)),
    );
  }
  return copy;
}

function extractCurrentTurnPacketInputs(messages: readonly (SessionMessage | DshMessage)[]): {
  requestText: string;
  priorVisibleMessages: SessionMessage[];
  hasCurrentAttachment: boolean;
} {
  const visible = messages.filter((msg) => {
    if (!isPlainRecord(msg)) return false;
    if (msg.visible === false || msg.hidden === true) return false;
    const role = typeof msg.role === "string" ? msg.role.trim().toLowerCase() : "";
    return !EXCLUDED_PACKET_ROLES.has(role);
  });

  if (visible.length === 0) {
    return { requestText: "", priorVisibleMessages: [], hasCurrentAttachment: false };
  }

  const last = visible[visible.length - 1]!;
  const lastRole = typeof last.role === "string" ? last.role.trim().toLowerCase() : "";
  const isTrailingUser = lastRole !== "assistant";
  const requestMsg = isTrailingUser ? last : undefined;
  const priorSlice = isTrailingUser ? visible.slice(0, -1).slice(-2) : visible.slice(-2);

  return {
    requestText: requestMsg ? extractPlainText(requestMsg) : "",
    priorVisibleMessages: priorSlice.map(stripAttachmentFields),
    hasCurrentAttachment: requestMsg ? messageHasAttachment(requestMsg) : false,
  };
}

function resolveSpecByKey(
  config: LoadedPluginConfig,
  modelId: string,
  thinking: ThinkingMode | null,
): ExecutionModelSpec | undefined {
  const exact = config.executionModels.find(
    (m) => m.modelId === modelId && m.thinking === thinking,
  );
  if (exact) return exact;
  if (thinking === null) {
    const anthropicDefault = config.executionModels.find(
      (m) => m.modelId === modelId && m.thinking === "none",
    );
    if (anthropicDefault) return anthropicDefault;
  }
  return config.executionModels.find((m) => m.modelId === modelId);
}

function normalizeOverrideSpec(
  config: LoadedPluginConfig,
  spec: PinnedModelSpec,
): PinnedModelSpec {
  const trimmedId = spec.modelId.trim();
  const matches = config.executionModels.filter((m) => m.modelId === trimmedId);
  if (matches.length === 0) {
    return { modelId: trimmedId, thinking: spec.thinking };
  }
  if (matches.some((m) => m.thinking === spec.thinking)) {
    return { modelId: trimmedId, thinking: spec.thinking };
  }
  const defaultSpec = matches.find((m) => m.thinking === "none") ?? matches[0]!;
  return { modelId: defaultSpec.modelId, thinking: defaultSpec.thinking };
}

function parseRouteForceCommandInput(
  rawInput: string,
  config: LoadedPluginConfig,
):
  | { action: "clear" }
  | { action: "set"; spec: PinnedModelSpec }
  | { action: "error"; message: string } {
  const raw = rawInput.trim();
  if (!raw || raw.toLowerCase() === "auto") {
    return { action: "clear" };
  }

  let targetPart = raw;
  const slashIdx = raw.indexOf("/");
  if (slashIdx !== -1) {
    const providerPart = raw.slice(0, slashIdx).trim();
    const afterSlash = raw.slice(slashIdx + 1).trim();
    if (!providerPart || !afterSlash) {
      return {
        action: "error",
        message: "Usage: /route-force <auto|model|model:thinking|provider/model>",
      };
    }
    targetPart = afterSlash;
  }

  let modelId = targetPart;
  let explicitThinking: ThinkingMode | null | undefined;
  const colonIdx = targetPart.lastIndexOf(":");
  if (colonIdx !== -1) {
    const candidateMode = targetPart.slice(colonIdx + 1).trim().toLowerCase();
    const candidateModel = targetPart.slice(0, colonIdx).trim();
    if (!candidateModel) {
      return {
        action: "error",
        message: "Usage: /route-force <auto|model|model:thinking|provider/model>",
      };
    }
    if (candidateMode === "none" || candidateMode === "max") {
      modelId = candidateModel;
      explicitThinking = candidateMode;
    } else if (candidateMode === "null") {
      modelId = candidateModel;
      explicitThinking = null;
    } else {
      return {
        action: "error",
        message: `Unsupported thinking mode '${candidateMode}'. Expected 'none' or 'max'.`,
      };
    }
  }

  const matches = config.executionModels.filter((m) => m.modelId === modelId);
  if (matches.length === 0) {
    return {
      action: "error",
      message: `Unknown execution model '${modelId}'.`,
    };
  }

  if (explicitThinking !== undefined) {
    const matched = matches.find((m) => m.thinking === explicitThinking);
    if (!matched) {
      return {
        action: "error",
        message: `Unsupported thinking mode '${String(explicitThinking)}' for '${modelId}'.`,
      };
    }
    return {
      action: "set",
      spec: { modelId: matched.modelId, thinking: matched.thinking },
    };
  }

  const defaultMatch =
    matches[0]?.llmType === "anthropic_message"
      ? (matches.find((m) => m.thinking === "none") ?? matches[0]!)
      : matches[0]!;
  return {
    action: "set",
    spec: { modelId: defaultMatch.modelId, thinking: defaultMatch.thinking },
  };
}

function buildOrderedExecutionChain(
  config: LoadedPluginConfig,
  primary: ExecutionModelSpec,
  fallbackSpecs: readonly PinnedModelSpec[] = [],
): ExecutionModelSpec[] {
  const chain: ExecutionModelSpec[] = [primary];
  const seen = new Set<string>([`${primary.modelId}:${primary.thinking ?? "null"}`]);

  const pushIfNew = (spec: ExecutionModelSpec | undefined) => {
    if (!spec) return;
    const key = `${spec.modelId}:${spec.thinking ?? "null"}`;
    if (seen.has(key)) return;
    seen.add(key);
    chain.push(spec);
  };

  for (const fb of fallbackSpecs) {
    pushIfNew(resolveSpecByKey(config, fb.modelId, fb.thinking));
  }
  pushIfNew(config.strongAnchor);
  return chain;
}

function buildPinnedFallbackSpecs(chain: readonly ExecutionModelSpec[]): PinnedModelSpec[] {
  return chain.slice(1).map((spec) => ({
    modelId: spec.modelId,
    thinking: spec.thinking,
  }));
}

function getModelFamilyKey(
  spec: Pick<ExecutionModelSpec, "modelFamily" | "llmType">,
): string {
  return `${spec.modelFamily}:${spec.llmType}`;
}

function needsCrossFamilySanitization(
  st: SessionRuntimeState | undefined,
  toSpec: Pick<ExecutionModelSpec, "modelFamily" | "llmType">,
): boolean {
  if (!st) return false;
  if (st.hadAnthropicDisableStrip) return true;
  const targetKey = getModelFamilyKey(toSpec);
  for (const seenKey of st.seenFamilies) {
    if (seenKey !== targetKey) {
      return true;
    }
  }
  return false;
}

function appendRecentVisibleMessage(st: SessionRuntimeState, rawText: string): void {
  const trimmed = rawText.trim();
  if (!trimmed) return;
  st.recentVisibleMessages.push(trimmed);
  if (st.recentVisibleMessages.length > 2) {
    st.recentVisibleMessages.splice(0, st.recentVisibleMessages.length - 2);
  }
}

function extractPureAssistantVisibleText(msg: DshMessage | SessionMessage): string {
  if (!isPlainRecord(msg)) return "";
  if (msg.visible === false || (msg as SessionMessage).hidden === true) return "";
  const role = typeof msg.role === "string" ? msg.role.trim().toLowerCase() : "";
  if (role && EXCLUDED_PACKET_ROLES.has(role)) return "";
  if (messageHasAttachment(msg)) return "";

  if (Array.isArray(msg.content)) {
    const parts: string[] = [];
    for (const block of msg.content) {
      if (isPlainRecord(block) && block.type === "text" && typeof block.text === "string") {
        const trimmed = block.text.trim();
        if (trimmed) parts.push(trimmed);
      }
    }
    return parts.join("\n").trim();
  }
  if (typeof msg.content === "string") {
    return msg.content.trim();
  }
  return "";
}

function isSessionCacheWithinTtl(
  st: SessionRuntimeState,
  nowMs: number,
  cacheTtlSec: number,
): boolean {
  return (
    st.lastActivityAtMs !== null &&
    cacheTtlSec > 0 &&
    (nowMs - st.lastActivityAtMs) / 1000 <= cacheTtlSec &&
    st.lastPrefixTokens > 0
  );
}

function estimateCacheBreakWaste(
  targetSpec: ExecutionModelSpec,
  cacheWriteTokens: number,
  fallbackPrefixTokens: number,
  pricingTable: Readonly<Record<string, ModelPricingEntry>>,
): number {
  const pricing = pricingTable[targetSpec.modelId];
  if (!pricing) return 0;
  const isAnthropic =
    targetSpec.llmType === "anthropic_message" ||
    targetSpec.modelId.toLowerCase().startsWith("claude");
  const cacheWritePrice = pricing.cache_write ?? (isAnthropic ? pricing.in * 1.25 : pricing.in);
  const tokensLost = cacheWriteTokens > 0 ? cacheWriteTokens : fallbackPrefixTokens;
  return (Math.max(0, tokensLost) * cacheWritePrice) / 1_000_000;
}

function sanitizeCallMessages(
  messages: readonly DshMessage[] | readonly ConversationMessage[] | undefined,
  fromSpec: ModelTransitionSpec | null,
  toSpec: ModelTransitionSpec,
  stripThinkingOnAnthropicDisable: boolean,
  forceSanitize: boolean = false,
): readonly DshMessage[] | undefined {
  if (!messages) return undefined;
  return sanitizeForModelTransition(
    messages as ConversationMessage[],
    fromSpec,
    toSpec,
    {
      stripThinkingOnAnthropicDisable,
      ...(forceSanitize ? { forceSanitize: true } : {}),
    },
  ) as unknown as readonly DshMessage[];
}

const DEFAULT_UNSPECIFIED_MAX_TOKENS_CEILING = 32_768;

function applyTargetMaxTokens(
  wire: DshLlmCallConfig,
  incoming: DshLlmCallConfig,
  spec: ExecutionModelSpec,
  thinkingBudgetTokens: number,
): void {
  const switchedModel =
    incoming.model !== undefined && incoming.model !== spec.modelId;

  if (spec.maxOutputTokens !== undefined) {
    if (incoming.maxTokens === undefined || switchedModel) {
      wire.maxTokens = spec.maxOutputTokens;
    } else {
      wire.maxTokens = Math.min(incoming.maxTokens, spec.maxOutputTokens);
    }
    return;
  }

  if (wire.maxTokens !== undefined) {
    if (switchedModel || wire.maxTokens > DEFAULT_UNSPECIFIED_MAX_TOKENS_CEILING) {
      delete wire.maxTokens;
    } else if (
      spec.llmType === "anthropic_message" &&
      spec.thinking === "max" &&
      wire.maxTokens <= thinkingBudgetTokens
    ) {
      wire.maxTokens = thinkingBudgetTokens + 1024;
    }
  }
}

function makeWireConfigForSpec(
  incoming: DshLlmCallConfig,
  spec: ExecutionModelSpec,
  provider: string,
  prevSpec: ModelTransitionSpec | null,
  thinkingBudgetTokens: number,
  stripThinkingOnAnthropicDisable: boolean,
  forceSanitize: boolean = false,
): DshLlmCallConfig {
  const wire: DshLlmCallConfig = {
    ...incoming,
    provider,
    model: spec.modelId,
    ...(incoming.tools !== undefined ? { tools: incoming.tools } : {}),
  };

  if (incoming.messages !== undefined) {
    wire.messages = sanitizeCallMessages(
      incoming.messages,
      prevSpec,
      spec,
      stripThinkingOnAnthropicDisable,
      forceSanitize,
    );
  }

  applyTargetMaxTokens(wire, incoming, spec, thinkingBudgetTokens);

  if (spec.llmType === "anthropic_message") {
    const thinkingParam = buildAnthropicThinkingParam(spec.thinking, thinkingBudgetTokens);
    if (thinkingParam !== undefined) {
      wire.thinking = thinkingParam;
    }
    wire.reasoningEffort = spec.thinking === "max" ? "max" : "none";
  } else {
    delete wire.thinking;
    delete wire.reasoningEffort;
  }

  return wire;
}

/**
 * Create a standalone DSH Adaptive Router plugin instance bridging DSH Cordis
 * lifecycle hooks (`agent/pre-step`, `agent/request`, `agent/request-error`,
 * `agent/turn-stopping`, `tools/result`, `session/event`) with Turn Pinning,
 * Packet Fail-Closed boundaries, cross-family context sanitization, and
 * non-blocking telemetry.
 */
export function createAdaptiveRouterPlugin(opts: PluginInitOptions = {}): DshPlugin {
  const config =
    opts.config ??
    loadPluginConfig(
      opts.configPath ?? resolve(process.cwd(), "docs/config.yaml"),
      opts.env,
    );
  const rawSidecarUrl = (opts.sidecarUrl ?? "").trim();
  const sidecarBaseUrl =
    (rawSidecarUrl || DEFAULT_SIDECAR_URL).trim().replace(/\/+$/, "") ||
    "http://127.0.0.1:18790";
  const sidecarClient = new SidecarClient(sidecarBaseUrl, {
    timeoutMs: opts.sidecarTimeoutMs ?? DEFAULT_SIDECAR_TIMEOUT_MS,
    ...(opts.fetchImpl !== undefined ? { fetchImpl: opts.fetchImpl } : {}),
  });
  const rawTelemetryUrl = (opts.telemetryEndpointUrl ?? "").trim();
  const telemetryQueue = new TelemetryRingQueue(
    rawTelemetryUrl || `${sidecarBaseUrl}/v1/telemetry`,
    opts.telemetryMaxItems ?? DEFAULT_TELEMETRY_MAX_ITEMS,
    opts.fetchImpl ?? fetch,
    { timeoutMs: opts.telemetryTimeoutMs ?? DEFAULT_TELEMETRY_TIMEOUT_MS },
  );
  const turnPinStore = new TurnPinStore(
    opts.persistTurnPinsPath ? { persistPath: opts.persistTurnPinsPath } : {},
  );

  const thinkingSwitchBreaksCache =
    opts.thinkingSwitchBreaksCache ?? DEFAULT_THINKING_SWITCH_BREAKS_CACHE;
  const stripThinkingOnAnthropicDisable =
    opts.stripThinkingOnAnthropicDisable ?? DEFAULT_STRIP_THINKING_ON_ANTHROPIC_DISABLE;
  const maxPacketTokens = opts.maxPacketTokens ?? DEFAULT_MAX_PACKET_TOKENS;
  const cacheTtlSec = opts.cacheTtlSec ?? DEFAULT_CACHE_TTL_SEC;
  const thinkingBudgetTokens = opts.thinkingBudgetTokens ?? DEFAULT_THINKING_BUDGET_TOKENS;
  const pricingTable = opts.pricingTable ?? DEFAULT_MODEL_PRICING;
  const resolveProvider = opts.providerResolver ?? ((spec: ExecutionModelSpec) => spec.modelFamily);
  const nowFn = opts.nowFn ?? (() => Date.now());

  const sessions = new Map<string, SessionRuntimeState>();
  const ensureSession = (sessionId: string): SessionRuntimeState => {
    let st = sessions.get(sessionId);
    if (!st) {
      let maxTurnSeq = 0;
      for (const pin of turnPinStore.getSessionPins(sessionId)) {
        const match = /^turn-(\d+)$/.exec(pin.turnId);
        if (match) {
          const parsedSeq = Number(match[1]);
          if (Number.isSafeInteger(parsedSeq) && parsedSeq > maxTurnSeq) {
            maxTurnSeq = parsedSeq;
          }
        }
      }
      st = {
        turnSeq: maxTurnSeq,
        lastCompletedSpec: null,
        lastActivityAtMs: null,
        lastPrefixTokens: 0,
        seenFamilies: new Set<string>(),
        hadAnthropicDisableStrip: false,
        recentVisibleMessages: [],
      };
      sessions.set(sessionId, st);
    }
    return st;
  };

  const recordCompletionPurity = (
    st: SessionRuntimeState,
    spec: ExecutionModelSpec,
    prevSpec: ExecutionModelSpec | null,
  ): void => {
    st.seenFamilies.add(getModelFamilyKey(spec));
    if (
      stripThinkingOnAnthropicDisable &&
      spec.llmType === "anthropic_message" &&
      spec.thinking === "none" &&
      prevSpec?.llmType === "anthropic_message" &&
      prevSpec.thinking === "max"
    ) {
      st.hadAnthropicDisableStrip = true;
    }
  };

  const resolveActiveSpec = (sessionId: string): ExecutionModelSpec | undefined => {
    const st = sessions.get(sessionId);
    const activeTurn = st?.activeTurn;
    if (activeTurn) {
      return activeTurn.activeChain[activeTurn.attemptIndex] ?? activeTurn.activeChain[0];
    }
    const pin = turnPinStore.getActiveTurnPin(sessionId);
    if (!pin) return undefined;
    return resolveSpecByKey(config, pin.modelId, pin.thinking) ?? config.strongAnchor;
  };

  const buildRouteCacheFields = (
    st: SessionRuntimeState,
    expectedNewInputTokens: number,
  ): Partial<SidecarRouteRequest> => {
    if (!st.lastCompletedSpec || st.lastActivityAtMs === null) {
      return { expectedNewInputTokens, cacheTtlSec };
    }
    const secondsSinceLastTurn = Math.max(0, (nowFn() - st.lastActivityAtMs) / 1000);
    return {
      cacheStickyModel: st.lastCompletedSpec.modelId,
      cacheStickyThinking: st.lastCompletedSpec.thinking,
      cacheStickyModelFamily: st.lastCompletedSpec.modelFamily,
      cacheStickyEndpointFamily: st.lastCompletedSpec.endpointFamily,
      cacheProvider: st.lastCompletedSpec.endpointFamily,
      prefixTokens: st.lastPrefixTokens,
      expectedNewInputTokens,
      lastTurnTimestamp: st.lastActivityAtMs / 1000,
      secondsSinceLastTurn,
      cacheTtlSec,
    };
  };

  const startOrReuseTurnPin = async (params: {
    sessionId: string;
    turnId: string;
    isNewUserTurn: boolean;
    messages: readonly (SessionMessage | DshMessage)[];
    loadedSkillPrefix: string;
    explicitRequestText?: string;
    explicitHasAttachment?: boolean;
    scopedInputs?: ReturnType<typeof extractCurrentTurnPacketInputs>;
  }): Promise<{
    selectedSpec: ExecutionModelSpec;
    activeTurn: ActiveTurnState;
  }> => {
    const st = ensureSession(params.sessionId);
    const existingActivePin = params.isNewUserTurn
      ? undefined
      : turnPinStore.getActiveTurnPin(params.sessionId);

    const gate = evaluateTurnGate({
      isNewUserTurn: params.isNewUserTurn,
      manualOverrideModel: st.manualOverride,
      activePin: existingActivePin,
    });

    if (gate.action === "reuse_pin" && existingActivePin) {
      if (st.activeTurn && st.activeTurn.turnId === existingActivePin.turnId) {
        const spec =
          st.activeTurn.activeChain[st.activeTurn.attemptIndex] ??
          resolveSpecByKey(config, existingActivePin.modelId, existingActivePin.thinking) ??
          config.strongAnchor;
        return { selectedSpec: spec, activeTurn: st.activeTurn };
      }

      const pinnedSpec =
        resolveSpecByKey(config, existingActivePin.modelId, existingActivePin.thinking) ??
        config.strongAnchor;
      const chain = buildOrderedExecutionChain(
        config,
        pinnedSpec,
        existingActivePin.fallbackChain ?? [],
      );
      const hydrated: ActiveTurnState = {
        turnId: existingActivePin.turnId,
        traceId: existingActivePin.traceId ?? randomUUID(),
        routeSource: existingActivePin.routeSource ?? "sidecar_routed",
        policyVersion: existingActivePin.policyVersion,
        bucket: null,
        classifierCostUsd: 0,
        fallbackTriggered: existingActivePin.routeSource === "sidecar_fallback",
        clefError: false,
        controlPlaneError: existingActivePin.routeSource === "sidecar_fallback",
        startedAtMs: nowFn(),
        retryCount: 0,
        escalated: false,
        toolErrorCount: 0,
        attemptIndex: 0,
        activeChain: chain,
        inputTokens: 0,
        cachedTokens: 0,
        cacheWriteTokens: 0,
        outputTokens: 0,
        executionCostUsd: 0,
        cacheBreakCount: 0,
        cacheBreakWastedUsd: 0,
        emitted: false,
      };
      st.activeTurn = hydrated;
      return { selectedSpec: pinnedSpec, activeTurn: hydrated };
    }

    // If a turn pin was already persisted for this exact turnId (e.g. reconnect / hot rollback), honor it.
    const existingSameTurnPin = turnPinStore.getPin(params.sessionId, params.turnId);
    if (existingSameTurnPin) {
      const pinnedSpec =
        resolveSpecByKey(config, existingSameTurnPin.modelId, existingSameTurnPin.thinking) ??
        config.strongAnchor;
      const chain = buildOrderedExecutionChain(
        config,
        pinnedSpec,
        existingSameTurnPin.fallbackChain ?? [],
      );
      if (st.activeTurn && st.activeTurn.turnId === existingSameTurnPin.turnId) {
        return {
          selectedSpec:
            st.activeTurn.activeChain[st.activeTurn.attemptIndex] ?? pinnedSpec,
          activeTurn: st.activeTurn,
        };
      }
      const turnState: ActiveTurnState = {
        turnId: existingSameTurnPin.turnId,
        traceId: existingSameTurnPin.traceId ?? randomUUID(),
        routeSource: existingSameTurnPin.routeSource ?? "sidecar_routed",
        policyVersion: existingSameTurnPin.policyVersion,
        bucket: null,
        classifierCostUsd: 0,
        fallbackTriggered: existingSameTurnPin.routeSource === "sidecar_fallback",
        clefError: false,
        controlPlaneError: existingSameTurnPin.routeSource === "sidecar_fallback",
        startedAtMs: nowFn(),
        retryCount: 0,
        escalated: false,
        toolErrorCount: 0,
        attemptIndex: 0,
        activeChain: chain,
        inputTokens: 0,
        cachedTokens: 0,
        cacheWriteTokens: 0,
        outputTokens: 0,
        executionCostUsd: 0,
        cacheBreakCount: 0,
        cacheBreakWastedUsd: 0,
        emitted: false,
      };
      st.activeTurn = turnState;
      return { selectedSpec: pinnedSpec, activeTurn: turnState };
    }

    let selectedSpec: ExecutionModelSpec;
    let chain: ExecutionModelSpec[];
    let traceId: string;
    let routeSource: RouteSource;
    let policyVersion: string;
    let bucket: "stable" | "canary" | null = null;
    let classifierCostUsd = 0;
    let fallbackTriggered = false;
    let clefError = false;
    let controlPlaneError = false;

    if (gate.action === "use_manual" && gate.pinnedSpec) {
      selectedSpec =
        resolveSpecByKey(config, gate.pinnedSpec.modelId, gate.pinnedSpec.thinking) ??
        config.strongAnchor;
      chain = buildOrderedExecutionChain(config, selectedSpec);
      traceId = gate.traceId ?? randomUUID();
      routeSource = "manual_override";
      policyVersion = "manual";
    } else {
      const scoped = params.scopedInputs ?? extractCurrentTurnPacketInputs(params.messages);
      const requestText = params.explicitRequestText ?? scoped.requestText;
      const hasAttachment = params.explicitHasAttachment ?? scoped.hasCurrentAttachment;
      const priorMessages: SessionMessage[] =
        scoped.priorVisibleMessages.length > 0
          ? scoped.priorVisibleMessages
          : st.recentVisibleMessages.slice(-2).map((text) => ({
              role: "user",
              visible: true,
              text,
            }));
      const packetRes = buildRoutingPacket({
        requestText,
        messages: priorMessages,
        loadedSkillPrefix: params.loadedSkillPrefix,
        hasAttachment,
        maxPacketTokens,
      });

      if (packetRes.status === "fail_closed") {
        selectedSpec = config.strongAnchor;
        chain = buildOrderedExecutionChain(config, selectedSpec);
        traceId = packetRes.traceId;
        routeSource = "plugin_fail_closed";
        policyVersion = "fail_closed";
      } else {
        const routeRes = await sidecarClient.route(
          {
            sessionId: params.sessionId,
            turnId: params.turnId,
            requestText: packetRes.packet.requestText,
            lastTwoVisibleMessages: packetRes.packet.lastTwoVisibleMessages,
            loadedSkillPrefix: packetRes.packet.loadedSkillPrefix,
            hasAttachment: false,
            ...buildRouteCacheFields(st, packetRes.estimatedTokens),
          },
          config.strongAnchor,
        );

        selectedSpec =
          resolveSpecByKey(config, routeRes.selectedModel, routeRes.thinking) ??
          config.strongAnchor;
        chain = buildOrderedExecutionChain(config, selectedSpec, routeRes.fallbackChain);
        traceId = routeRes.traceId;
        routeSource = routeRes.routeSource;
        policyVersion = routeRes.policyVersion;
        bucket = routeRes.bucket;
        classifierCostUsd = routeRes.classifierCostUsd;
        fallbackTriggered = routeRes.fallbackTriggered;
        clefError = routeRes.decisionReason === "fail_closed_classifier_error";
        controlPlaneError = routeRes.routeSource === "sidecar_fallback";
      }
    }

    turnPinStore.pinTurn(params.sessionId, params.turnId, {
      turnId: params.turnId,
      modelId: selectedSpec.modelId,
      thinking: selectedSpec.thinking,
      policyVersion,
      traceId,
      routeSource,
      provider: resolveProvider(selectedSpec),
      fallbackChain: buildPinnedFallbackSpecs(chain),
      createdAt: nowFn(),
    });

    const activeTurn: ActiveTurnState = {
      turnId: params.turnId,
      traceId,
      routeSource,
      policyVersion,
      bucket,
      classifierCostUsd,
      fallbackTriggered,
      clefError,
      controlPlaneError,
      startedAtMs: nowFn(),
      retryCount: 0,
      escalated: false,
      toolErrorCount: 0,
      attemptIndex: 0,
      activeChain: chain,
      inputTokens: 0,
      cachedTokens: 0,
      cacheWriteTokens: 0,
      outputTokens: 0,
      executionCostUsd: 0,
      cacheBreakCount: 0,
      cacheBreakWastedUsd: 0,
      emitted: false,
    };
    st.activeTurn = activeTurn;
    return { selectedSpec, activeTurn };
  };

  const recordUsageIntoState = (
    sessionId: string,
    modelId: string,
    usage: DshTokenUsage | undefined,
  ): ExecutionModelSpec => {
    const st = ensureSession(sessionId);
    const activeTurn = st.activeTurn;
    const currentAttemptSpec = activeTurn?.activeChain[activeTurn.attemptIndex];
    const hintedThinking = currentAttemptSpec?.thinking ?? null;
    const actualSpec =
      currentAttemptSpec && currentAttemptSpec.modelId === modelId
        ? currentAttemptSpec
        : activeTurn?.activeChain.find((s) => s.modelId === modelId) ??
          resolveSpecByKey(config, modelId, hintedThinking) ??
          config.strongAnchor;

    const nowMs = nowFn();
    const prevSpec = st.lastCompletedSpec;
    const withinCacheTtl = isSessionCacheWithinTtl(st, nowMs, cacheTtlSec);
    const uncachedIn = Math.max(0, usage?.inputTokens ?? 0);
    const cacheRead = Math.max(0, usage?.cacheReadTokens ?? 0);
    const cacheWrite = Math.max(0, usage?.cacheWriteTokens ?? 0);
    const output = Math.max(0, usage?.outputTokens ?? 0);
    const totalIn = uncachedIn + cacheRead + cacheWrite;

    const stepCost = estimateExecutionCostUsd(
      actualSpec.modelId,
      {
        uncachedInput: uncachedIn,
        cachedInput: cacheRead,
        cacheWrite,
        output,
      },
      actualSpec.llmType,
      pricingTable,
    );

    let stepCacheBreak = 0;
    let stepWastedUsd = 0;
    if (
      prevSpec &&
      withinCacheTtl &&
      !isCacheCompatible(prevSpec, actualSpec, thinkingSwitchBreaksCache)
    ) {
      stepCacheBreak = 1;
      stepWastedUsd = estimateCacheBreakWaste(
        actualSpec,
        cacheWrite,
        st.lastPrefixTokens,
        pricingTable,
      );
    }

    recordCompletionPurity(st, actualSpec, prevSpec);
    st.lastCompletedSpec = actualSpec;
    st.lastActivityAtMs = nowMs;
    if (totalIn > 0) {
      st.lastPrefixTokens = totalIn;
    }

    if (activeTurn) {
      activeTurn.inputTokens += totalIn;
      activeTurn.cachedTokens += cacheRead;
      activeTurn.cacheWriteTokens += cacheWrite;
      activeTurn.outputTokens += output;
      activeTurn.executionCostUsd += stepCost;
      activeTurn.cacheBreakCount += stepCacheBreak;
      activeTurn.cacheBreakWastedUsd += stepWastedUsd;
    }

    return actualSpec;
  };

  const emitTurnTelemetryOnce = (
    sessionId: string,
    extraOpts?: { interrupted?: boolean },
  ): void => {
    const st = sessions.get(sessionId);
    const activeTurn = st?.activeTurn;
    if (!st || !activeTurn || activeTurn.emitted) {
      return;
    }
    activeTurn.emitted = true;
    st.activeTurn = undefined;

    const winningSpec =
      activeTurn.activeChain[activeTurn.attemptIndex] ??
      activeTurn.activeChain[0] ??
      config.strongAnchor;
    if (!extraOpts?.interrupted) {
      recordCompletionPurity(st, winningSpec, st.lastCompletedSpec);
    }
    const cacheHitRatio =
      activeTurn.inputTokens > 0
        ? Math.max(0, Math.min(1, activeTurn.cachedTokens / activeTurn.inputTokens))
        : null;
    const e2eLatencyMs = Math.max(0, nowFn() - activeTurn.startedAtMs);
    const misrouteSuspected =
      activeTurn.escalated ||
      activeTurn.retryCount >= 2 ||
      activeTurn.toolErrorCount >= 2;

    telemetryQueue.enqueue({
      traceId: activeTurn.traceId,
      sessionId,
      policyVersion: activeTurn.policyVersion,
      bucket: activeTurn.bucket,
      routeSource: activeTurn.routeSource,
      selectedModel: winningSpec.modelId,
      thinking: winningSpec.thinking,
      misrouteSuspected,
      fallbackTriggered: activeTurn.fallbackTriggered,
      executionCostUsd: activeTurn.executionCostUsd,
      classifierCostUsd: activeTurn.classifierCostUsd,
      cacheHitRatio,
      cacheBreakCount: activeTurn.cacheBreakCount,
      cacheBreakWastedUsd: activeTurn.cacheBreakWastedUsd,
      e2eLatencyMs,
      clefError: activeTurn.clefError,
      controlPlaneError: activeTurn.controlPlaneError,
      escalated: activeTurn.escalated,
      retryCount: activeTurn.retryCount,
      toolErrorCount: activeTurn.toolErrorCount,
      ...(extraOpts?.interrupted ? { extra: { interrupted: true } } : {}),
      createdAt: nowFn() / 1000,
    });
    turnPinStore.clearTurn(sessionId, activeTurn.turnId);
  };

  const prepareNewTurnState = (
    sessionId: string,
    st: SessionRuntimeState,
    nextTurnId: string,
  ): void => {
    if (st.activeTurn && !st.activeTurn.emitted && st.activeTurn.turnId !== nextTurnId) {
      emitTurnTelemetryOnce(sessionId, { interrupted: true });
    }
    for (const pin of turnPinStore.getSessionPins(sessionId)) {
      if (pin.turnId !== nextTurnId) {
        turnPinStore.clearTurn(sessionId, pin.turnId);
      }
    }
  };

  const hooks: DshPluginHooks = {
    onPreStep: async (payload: DshPreStepPayload, next): Promise<DshPreStepDecision> => {
      if (!isRoutableAgent(payload.agent)) {
        return next();
      }
      const sessionId = payload.agent.session.id;
      const st = ensureSession(sessionId);
      const isNewUserTurn =
        payload.step === 1 && !isToolResultContinuation(payload.messages);

      let turnId: string;
      if (isNewUserTurn) {
        if (payload.turn !== undefined && Number.isInteger(payload.turn) && payload.turn >= 0) {
          turnId = `turn-${payload.turn}`;
          st.turnSeq = Math.max(st.turnSeq, payload.turn);
        } else {
          st.turnSeq += 1;
          turnId = `turn-${st.turnSeq}`;
        }
        prepareNewTurnState(sessionId, st, turnId);
      } else {
        const activePin = turnPinStore.getActiveTurnPin(sessionId);
        turnId =
          activePin?.turnId ??
          st.activeTurn?.turnId ??
          `turn-${Math.max(1, st.turnSeq)}`;
      }

      const prevSpec = st.lastCompletedSpec;
      const scopedInputs = isNewUserTurn
        ? extractCurrentTurnPacketInputs(payload.messages)
        : undefined;
      const { selectedSpec } = await startOrReuseTurnPin({
        sessionId,
        turnId,
        isNewUserTurn,
        messages: payload.messages,
        loadedSkillPrefix: opts.getLoadedSkillPrefix?.(payload.agent) ?? "",
        ...(scopedInputs ? { scopedInputs } : {}),
      });

      if (payload.agent.model?.select) {
        await payload.agent.model.select({
          provider: resolveProvider(selectedSpec),
          model: selectedSpec.modelId,
          ...(selectedSpec.thinking !== null
            ? { reasoningEffort: selectedSpec.thinking === "max" ? "max" : "none" }
            : {}),
        });
      }

      const decision = await next();
      if (decision.kind === "reject") {
        return decision;
      }

      if (
        isNewUserTurn &&
        scopedInputs &&
        !scopedInputs.hasCurrentAttachment &&
        st.lastUserPromptTurnId !== turnId
      ) {
        st.lastUserPromptTurnId = turnId;
        appendRecentVisibleMessage(st, scopedInputs.requestText);
      }

      const forceSanitize = needsCrossFamilySanitization(st, selectedSpec);
      const sanitized = sanitizeForModelTransition(
        decision.messages as ConversationMessage[],
        prevSpec,
        selectedSpec,
        {
          stripThinkingOnAnthropicDisable,
          ...(forceSanitize ? { forceSanitize: true } : {}),
        },
      );
      if (sanitized === (decision.messages as readonly ConversationMessage[])) {
        return decision;
      }
      return {
        ...decision,
        messages: sanitized as unknown as readonly DshMessage[],
      };
    },

    onRequest: async (payload: DshAgentRequestPayload, next): Promise<DshLlmCallConfig> => {
      if (!isRoutableAgent(payload.agent)) {
        return next();
      }
      const incoming = await next();
      const sessionId = payload.agent.session.id;
      const st = sessions.get(sessionId);
      const activeSpec = resolveActiveSpec(sessionId);
      if (!activeSpec) {
        return incoming;
      }
      return makeWireConfigForSpec(
        incoming,
        activeSpec,
        resolveProvider(activeSpec),
        st?.lastCompletedSpec ?? null,
        thinkingBudgetTokens,
        stripThinkingOnAnthropicDisable,
        needsCrossFamilySanitization(st, activeSpec),
      );
    },

    onRequestError: async (
      payload: DshRequestErrorPayload,
      next,
    ): Promise<DshRequestErrorAction> => {
      if (!isRoutableAgent(payload.agent)) {
        return next();
      }
      const activeTurn = sessions.get(payload.agent.session.id)?.activeTurn;
      if (!activeTurn) {
        return next();
      }
      if (
        !isTransientExecutionError({
          status: payload.failure.status,
          message: payload.failure.message ?? payload.failure.code,
        })
      ) {
        return next();
      }
      if (activeTurn.attemptIndex + 1 >= activeTurn.activeChain.length) {
        return next();
      }

      activeTurn.attemptIndex += 1;
      activeTurn.retryCount += 1;
      activeTurn.escalated = true;
      activeTurn.fallbackTriggered = true;

      const nextSpec = activeTurn.activeChain[activeTurn.attemptIndex]!;
      if (payload.agent.model?.select) {
        await payload.agent.model.select({
          provider: resolveProvider(nextSpec),
          model: nextSpec.modelId,
          ...(nextSpec.thinking !== null
            ? { reasoningEffort: nextSpec.thinking === "max" ? "max" : "none" }
            : {}),
        });
      }
      return { kind: "retry" };
    },

    onTurnStopping: async ({ agent }): Promise<void> => {
      if (!isRoutableAgent(agent)) {
        return;
      }
      emitTurnTelemetryOnce(agent.session.id);
    },

    setModel: async (agent, selection) => {
      if (agent.model?.select) {
        await agent.model.select({
          provider: selection.provider,
          model: selection.modelId,
          ...(selection.reasoningEffort !== undefined
            ? { reasoningEffort: selection.reasoningEffort }
            : selection.thinking !== null
              ? { reasoningEffort: selection.thinking === "max" ? "max" : "none" }
              : {}),
        });
      }
    },

    setThinkingLevel: (cfg, thinking) => {
      if (thinking === null) {
        const copy = { ...cfg };
        delete copy.thinking;
        delete copy.reasoningEffort;
        return copy;
      }
      const thinkingParam = buildAnthropicThinkingParam(thinking, thinkingBudgetTokens);
      return {
        ...cfg,
        ...(thinkingParam !== undefined ? { thinking: thinkingParam } : {}),
        reasoningEffort: thinking === "max" ? "max" : "none",
      };
    },

    transformContextMessages: (messages, selection) => {
      const targetSpec =
        resolveSpecByKey(config, selection.modelId, selection.thinking) ?? config.strongAnchor;
      return sanitizeForModelTransition(
        messages as ConversationMessage[],
        null,
        targetSpec,
        { stripThinkingOnAnthropicDisable },
      ) as typeof messages;
    },

    reportUsage: (report: DshUsageReport) => {
      const actualSpec = recordUsageIntoState(report.sessionId, report.modelId, {
        inputTokens: report.inputTokens,
        outputTokens: report.outputTokens,
        cacheReadTokens: report.cacheReadTokens,
        cacheWriteTokens: report.cacheWriteTokens,
      });
      if (!sessions.get(report.sessionId)?.activeTurn) {
        const totalIn =
          report.inputTokens + report.cacheReadTokens + report.cacheWriteTokens;
        telemetryQueue.enqueue({
          traceId: randomUUID(),
          sessionId: report.sessionId,
          routeSource: "sidecar_routed",
          selectedModel: actualSpec.modelId,
          thinking: actualSpec.thinking,
          executionCostUsd: estimateExecutionCostUsd(
            actualSpec.modelId,
            {
              uncachedInput: report.inputTokens,
              cachedInput: report.cacheReadTokens,
              cacheWrite: report.cacheWriteTokens,
              output: report.outputTokens,
            },
            actualSpec.llmType,
            pricingTable,
          ),
          cacheHitRatio:
            totalIn > 0
              ? Math.max(0, Math.min(1, report.cacheReadTokens / totalIn))
              : null,
          createdAt: nowFn() / 1000,
        });
      }
    },
  };

  const applyToHost = (ctx: DshHostContext): void => {
    const disposers: Array<() => void> = [];

    if (hooks.onPreStep) {
      disposers.push(ctx.on("agent/pre-step", hooks.onPreStep));
    }
    if (hooks.onRequest) {
      disposers.push(ctx.on("agent/request", hooks.onRequest));
    }
    if (hooks.onRequestError) {
      disposers.push(ctx.on("agent/request-error", hooks.onRequestError));
    }
    if (hooks.onTurnStopping) {
      disposers.push(ctx.on("agent/turn-stopping", hooks.onTurnStopping));
    }

    disposers.push(
      ctx.on("tools/result", (exec, result) => {
        if (!exec.agent || !isRoutableAgent(exec.agent)) return;
        const activeTurn = sessions.get(exec.agent.session.id)?.activeTurn;
        if (activeTurn && result.isError) {
          activeTurn.toolErrorCount += 1;
        }
      }),
    );

    // Single host usage recording path: session/event updates per-step metrics and
    // agent/turn-stopping emits the consolidated turn TelemetryPayload once.
    disposers.push(
      ctx.on("session/event", (session, event) => {
        if (session.header?.origin === "subagent" || (session.header?.delegationDepth ?? 0) > 0) {
          return;
        }
        if (event.type !== "assistant/message") return;

        const data = (event as {
          type: "assistant/message";
          data: {
            message: DshMessage & { source: { provider: string; model: string } };
            usage?: DshTokenUsage;
          };
        }).data;

        const actualSpec = recordUsageIntoState(
          session.id,
          data.message.source.model,
          data.usage,
        );
        const st = ensureSession(session.id);
        const assistantVisibleText = extractPureAssistantVisibleText(data.message);
        if (assistantVisibleText) {
          appendRecentVisibleMessage(st, assistantVisibleText);
        }
        if (hooks.onUsageTelemetry && data.usage) {
          hooks.onUsageTelemetry(
            {
              sessionId: session.id,
              provider: data.message.source.provider || resolveProvider(actualSpec),
              modelId: actualSpec.modelId,
              inputTokens: data.usage.inputTokens,
              outputTokens: data.usage.outputTokens,
              cacheReadTokens: data.usage.cacheReadTokens ?? 0,
              cacheWriteTokens: data.usage.cacheWriteTokens ?? 0,
            },
            event,
          );
        }
      }),
    );

    const handleRouteForce = (sessionId: string, rawInput: string): DshCommandResult => {
      const parsed = parseRouteForceCommandInput(rawInput, config);
      if (parsed.action === "clear") {
        ensureSession(sessionId).manualOverride = undefined;
        return {
          kind: "success",
          text: "dsh-smartsaver: manual override cleared (auto routing active)",
        };
      }
      if (parsed.action === "error") {
        return { kind: "error", text: parsed.message };
      }
      ensureSession(sessionId).manualOverride = parsed.spec;
      const suffix = parsed.spec.thinking ? `:${parsed.spec.thinking}` : "";
      return {
        kind: "success",
        text: `dsh-smartsaver: manual override pinned to ${parsed.spec.modelId}${suffix}`,
      };
    };

    const routeForceCmd: DshCommandDefinition = {
      name: "route-force",
      description:
        "Pin or clear a manual model override: /route-force <auto|model|model:thinking|provider/model>",
      input: { hint: "auto | model | model:thinking | provider/model" },
      handler: ({ agent, rawInput }: DshCommandContext): DshCommandResult => {
        return handleRouteForce(agent.session.id, rawInput);
      },
      execute: (sessionIdArg?: unknown, modelIdArg?: unknown, thinkingArg?: unknown) => {
        const sid = typeof sessionIdArg === "string" ? sessionIdArg.trim() : "";
        if (!sid) return { kind: "error", text: "Missing sessionId" };
        const modelRaw = typeof modelIdArg === "string" ? modelIdArg.trim() : "";
        if (!modelRaw || modelRaw.toLowerCase() === "auto") {
          return handleRouteForce(sid, "auto");
        }
        const thinkingRaw =
          thinkingArg === "max" || thinkingArg === "none" ? `:${thinkingArg}` : "";
        return handleRouteForce(sid, `${modelRaw}${thinkingRaw}`);
      },
    };
    disposers.push(ctx.commands.register(routeForceCmd));

    ctx.effect(() => () => {
      for (const dispose of disposers) {
        dispose();
      }
    });
  };

  return {
    name,
    inject,
    config,
    sidecarClient,
    telemetryQueue,
    turnPinStore,
    hooks,
    thinkingSwitchBreaksCache,
    stripThinkingOnAnthropicDisable,
    apply: applyToHost,
    setManualOverride(sessionId: string, spec: PinnedModelSpec): void {
      ensureSession(sessionId).manualOverride = normalizeOverrideSpec(config, spec);
    },
    clearManualOverride(sessionId: string): void {
      const st = sessions.get(sessionId);
      if (st) {
        st.manualOverride = undefined;
      }
    },
    getManualOverride(sessionId: string): PinnedModelSpec | undefined {
      const ov = sessions.get(sessionId)?.manualOverride;
      return ov ? { ...ov } : undefined;
    },
    async executeTurnStandalone(params: StandaloneTurnParams): Promise<StandaloneTurnOutcome> {
      const st = ensureSession(params.sessionId);
      const isNewUserTurn = params.isNewUserTurn ?? true;
      let turnId: string;
      if (params.turnId) {
        turnId = params.turnId;
        const match = /^turn-(\d+)$/.exec(turnId);
        if (match) {
          const parsedSeq = Number(match[1]);
          if (Number.isSafeInteger(parsedSeq) && parsedSeq > st.turnSeq) {
            st.turnSeq = parsedSeq;
          }
        }
      } else if (isNewUserTurn) {
        st.turnSeq += 1;
        turnId = `turn-${st.turnSeq}`;
      } else {
        turnId =
          turnPinStore.getActiveTurnPin(params.sessionId)?.turnId ??
          `turn-${Math.max(1, st.turnSeq)}`;
      }

      if (isNewUserTurn) {
        prepareNewTurnState(params.sessionId, st, turnId);
      }

      const prevSpec = st.lastCompletedSpec;
      const isWithinCacheTtl = isSessionCacheWithinTtl(st, nowFn(), cacheTtlSec);
      const scopedInputs = isNewUserTurn
        ? extractCurrentTurnPacketInputs(params.messages)
        : undefined;

      const { selectedSpec, activeTurn } = await startOrReuseTurnPin({
        sessionId: params.sessionId,
        turnId,
        isNewUserTurn,
        messages: params.messages,
        loadedSkillPrefix: params.loadedSkillPrefix ?? "",
        explicitRequestText: params.requestText,
        explicitHasAttachment: params.hasAttachment,
        ...(scopedInputs ? { scopedInputs } : {}),
      });

      const primaryForceSanitize = needsCrossFamilySanitization(st, selectedSpec);
      const sanitizedMessages = sanitizeForModelTransition(
        params.messages,
        prevSpec,
        selectedSpec,
        {
          stripThinkingOnAnthropicDisable,
          ...(primaryForceSanitize ? { forceSanitize: true } : {}),
        },
      );

      const t0 = nowFn();
      let outcome: ExecutionOutcome;
      try {
        outcome = await executeWithFallbackChain(
          activeTurn.activeChain,
          (spec) => {
            const specForceSanitize = needsCrossFamilySanitization(st, spec);
            const callMessages =
              spec.modelFamily === selectedSpec.modelFamily &&
              spec.llmType === selectedSpec.llmType &&
              spec.thinking === selectedSpec.thinking
                ? sanitizedMessages
                : sanitizeForModelTransition(params.messages, prevSpec, spec, {
                    stripThinkingOnAnthropicDisable,
                    ...(specForceSanitize ? { forceSanitize: true } : {}),
                  });
            return executeProviderRequest(spec, callMessages, params.tools ?? [], {
              ...(params.system !== undefined ? { system: params.system } : {}),
              ...(params.maxTokens !== undefined ? { maxTokens: params.maxTokens } : {}),
              thinkingBudgetTokens,
              ...(opts.fetchImpl !== undefined ? { fetchImpl: opts.fetchImpl } : {}),
              ...(params.signal !== undefined ? { signal: params.signal } : {}),
              pricingTable,
            });
          },
          {
            ...(params.maxRetries !== undefined ? { maxRetries: params.maxRetries } : {}),
            ...(params.baseBackoffMs !== undefined ? { baseBackoffMs: params.baseBackoffMs } : {}),
            ...(params.sleepFn !== undefined ? { sleepFn: params.sleepFn } : {}),
            ...(params.signal !== undefined ? { signal: params.signal } : {}),
            previousSpec: isWithinCacheTtl ? prevSpec : null,
            thinkingSwitchBreaksCache,
          },
        );
      } catch (err) {
        const failingSpec =
          activeTurn.activeChain[activeTurn.attemptIndex] ??
          activeTurn.activeChain[0] ??
          selectedSpec;
        activeTurn.emitted = true;
        if (st.activeTurn === activeTurn) {
          st.activeTurn = undefined;
        }
        telemetryQueue.enqueue({
          traceId: activeTurn.traceId,
          sessionId: params.sessionId,
          policyVersion: activeTurn.policyVersion,
          bucket: activeTurn.bucket,
          routeSource: activeTurn.routeSource,
          selectedModel: failingSpec.modelId,
          thinking: failingSpec.thinking,
          misrouteSuspected: true,
          fallbackTriggered: true,
          executionCostUsd: activeTurn.executionCostUsd,
          classifierCostUsd: activeTurn.classifierCostUsd,
          cacheHitRatio: null,
          cacheBreakCount: 0,
          cacheBreakWastedUsd: 0,
          e2eLatencyMs: Math.max(0, nowFn() - t0),
          clefError: activeTurn.clefError,
          controlPlaneError: activeTurn.controlPlaneError,
          escalated: activeTurn.activeChain.length > 1,
          retryCount: activeTurn.retryCount,
          extra: { exhausted: true },
          createdAt: nowFn() / 1000,
        });
        turnPinStore.clearTurn(params.sessionId, turnId);
        throw err;
      }

      const wastedUsd =
        outcome.cacheBreakCount > 0 && prevSpec && isWithinCacheTtl
          ? estimateCacheBreakWaste(
              outcome.spec,
              outcome.cacheWriteTokens,
              st.lastPrefixTokens,
              pricingTable,
            )
          : 0;

      recordCompletionPurity(st, outcome.spec, prevSpec);
      st.lastCompletedSpec = outcome.spec;
      st.lastActivityAtMs = nowFn();
      if (outcome.inputTokens > 0) {
        st.lastPrefixTokens = outcome.inputTokens;
      }
      if (
        isNewUserTurn &&
        !params.hasAttachment &&
        !scopedInputs?.hasCurrentAttachment &&
        st.lastUserPromptTurnId !== turnId
      ) {
        st.lastUserPromptTurnId = turnId;
        appendRecentVisibleMessage(st, params.requestText);
      }
      appendRecentVisibleMessage(st, outcome.text);
      activeTurn.emitted = true;
      st.activeTurn = undefined;

      telemetryQueue.enqueue({
        traceId: activeTurn.traceId,
        sessionId: params.sessionId,
        policyVersion: activeTurn.policyVersion,
        bucket: activeTurn.bucket,
        routeSource: activeTurn.routeSource,
        selectedModel: outcome.spec.modelId,
        thinking: outcome.spec.thinking,
        misrouteSuspected: outcome.escalated || outcome.retryCount >= 2,
        fallbackTriggered: activeTurn.fallbackTriggered || outcome.escalated,
        executionCostUsd: outcome.costUsd,
        classifierCostUsd: activeTurn.classifierCostUsd,
        cacheHitRatio: outcome.inputTokens > 0 ? outcome.cacheHitRatio : null,
        cacheBreakCount: outcome.cacheBreakCount,
        cacheBreakWastedUsd: wastedUsd,
        e2eLatencyMs: Math.max(0, nowFn() - t0),
        clefError: activeTurn.clefError,
        controlPlaneError: activeTurn.controlPlaneError,
        escalated: outcome.escalated,
        retryCount: outcome.retryCount,
        createdAt: nowFn() / 1000,
      });
      turnPinStore.clearTurn(params.sessionId, turnId);

      return {
        turnId,
        traceId: activeTurn.traceId,
        routeSource: activeTurn.routeSource,
        policyVersion: activeTurn.policyVersion,
        bucket: activeTurn.bucket,
        classifierCostUsd: activeTurn.classifierCostUsd,
        fallbackTriggered: activeTurn.fallbackTriggered || outcome.escalated,
        sanitizedMessages,
        outcome,
      };
    },
    async flushTelemetry(): Promise<void> {
      await telemetryQueue.flush();
    },
  };
}

/** Top-level Cordis `apply` entrypoint for DSH host loading. */
export function apply(ctx: DshHostContext, rawConfig?: unknown): void {
  const unwrapped = unwrapVolatileConfig(rawConfig);
  const opts = isPlainRecord(unwrapped) ? (unwrapped as PluginInitOptions) : {};
  const plugin = createAdaptiveRouterPlugin(opts);
  plugin.apply(ctx, rawConfig);
}

/** Standalone `DshPluginModule` export matching `references/dsh-shift-router`. */
export const dshAdaptiveRouterPlugin: DshPluginModule = {
  name,
  inject,
  apply,
};

export default dshAdaptiveRouterPlugin;
