/**
 * Structural TypeScript contracts for the DeepSeek Harness (DSH) host plugin lifecycle.
 *
 * Verified read-only against `references/dsh-shift-router` (Cordis-based DSH plugin host,
 * audited baseline `dsh >=0.2.0-rc.2 <0.2.2-alpha.2`, plus optional `agent.model.select`
 * / `reasoningEffort` seams documented in `ALIGNMENT.md` §R16.5 & §R17).
 *
 * Zero external DSH runtime or package dependencies: every type here is purely structural.
 */

/** Supported thinking modes for Anthropic execution models. */
export type ThinkingMode = "none" | "max";

/** Wire protocol types defined in `docs/config.yaml`. */
export type LlmType = "anthropic_message" | "openai_completion" | "openai_response";

/** DSH reasoning effort identifier (`LlmCallControls.reasoningEffort` / `resolveModelInfo`). */
export type DshReasoningEffort = "none" | "low" | "medium" | "high" | "max" | (string & {});

/** Thinking configuration passed through `DshLlmCallConfig`. */
export type DshThinkingConfig =
  | { type: "enabled"; budget_tokens?: number }
  | { type: "disabled" }
  | ThinkingMode;

/** Structured content block carried on DSH session messages. */
export type DshContentBlock =
  | { type: "text"; text: string }
  | { type: "thinking"; thinking: string; signature?: string }
  | { type: "redacted_thinking"; data?: string; [key: string]: unknown }
  | { type: "reasoning"; text?: string; thinking?: string; signature?: string; [key: string]: unknown }
  | { type: "tool_use"; id: string; name: string; input: unknown }
  | { type: "tool_result"; tool_use_id: string; content: unknown; is_error?: boolean }
  | { type: string; [key: string]: unknown };

/** Producer-owned v4 message source descriptors in DSH sessions. */
export type DshMessageSource =
  | { kind: "user" }
  | { kind: "assistant"; provider: string; model: string }
  | { kind: "model-selection"; form: "notice"; summary: string }
  | { kind: string; [key: string]: unknown };

/** DSH message shape passed through `agent/pre-step`, `agent/request`, and `session/event`. */
export interface DshMessage {
  role?: "user" | "assistant" | "system" | "tool";
  content: readonly DshContentBlock[];
  source?: DshMessageSource;
  visible?: boolean;
  attachments?: readonly unknown[];
  privateReasoning?: string;
}

/** User message admitted into a DSH session (`createUserMessage`). */
export interface DshUserMessage extends DshMessage {
  role?: "user";
  source: DshMessageSource;
}

/** Assistant message emitted on `session/event` (`assistant/message`). */
export interface DshAssistantMessage extends DshMessage {
  role?: "assistant";
  source: { kind: string; provider: string; model: string; [key: string]: unknown };
}

/** Session metadata used to separate top-level routable agents from subagent workers. */
export interface DshSessionHeader {
  id: string;
  origin: "user" | "subagent" | (string & {});
  delegationDepth?: number;
  parentSession?: string;
  createdAt: number;
}

/** DSH session handle exposed on `agent.session` and `session/event`. */
export interface DshSession {
  id: string;
  header: DshSessionHeader;
}

/** Target model/thinking selection applied to a DSH turn or step. */
export interface DshModelSelection {
  provider: string;
  modelId: string;
  thinking: ThinkingMode | null;
  reasoningEffort?: DshReasoningEffort;
}

/** DSH agent instance passed to `agent/pre-step`, `agent/request`, `agent/request-error`, and `agent/turn-stopping`. */
export interface DshAgent {
  session: DshSession;
  model?: {
    current?: () => { provider: string; model: string; reasoningEffort?: DshReasoningEffort } | undefined;
    select?: (selection: {
      provider: string;
      model: string;
      reasoningEffort?: DshReasoningEffort;
    }) => void | Promise<void>;
  };
}

/** Tool definition registered on `ctx.tools` or forwarded in `DshLlmCallConfig`. */
export interface DshToolDefinition {
  name: string;
  description?: string;
  parameters?: Record<string, unknown>;
  approvalRequired?: boolean;
  timeoutMs?: number;
  isConcurrencySafe?: (args: unknown) => boolean;
  execute?: (
    args: unknown,
    exec: { agent?: DshAgent; signal: AbortSignal },
  ) => Promise<unknown>;
  [key: string]: unknown;
}

/** Tool execution context delivered to `tools/pre-execute` and `tools/result`. */
export interface DshToolExecution {
  name: string;
  args?: unknown;
  agent?: DshAgent;
  signal?: AbortSignal;
}

/** Output payload delivered to `tools/result`. */
export interface DshToolExecutionResult {
  content: readonly DshContentBlock[];
  isError?: boolean;
}

/** Waterfall return value of `tools/pre-execute`. */
export type DshPreToolDecision =
  | { kind: "allow" }
  | { kind: "deny"; reason: string }
  | { kind: string; [key: string]: unknown };

/** Wire call configuration consumed and returned by the `agent/request` waterfall. */
export interface DshLlmCallConfig {
  provider?: string;
  model?: string;
  system?: string;
  messages?: readonly DshMessage[];
  tools?: readonly DshToolDefinition[];
  maxTokens?: number;
  temperature?: number;
  reasoningEffort?: DshReasoningEffort;
  thinking?: DshThinkingConfig;
  signal?: AbortSignal;
  [key: string]: unknown;
}

/** Stream chunk emitted by `ctx.llm.stream()`. */
export type DshStreamChunk =
  | { type: "block-start"; index: number; blockType: string }
  | { type: "text-delta"; index: number; text: string }
  | { type: "block-end"; index: number; block: DshContentBlock }
  | { type: "finish"; reason: { kind: string } }
  | { type: string; [key: string]: unknown };

/** Normalized LLM adapter failure delivered to `agent/request-error`. */
export interface DshLlmFailure {
  code: string;
  status?: number;
  message?: string;
}

/** Model capability metadata returned by `ctx.llm.resolveModelInfo()`. */
export interface DshModelInfo {
  provider: string;
  model: string;
  reasoning?: {
    efforts?: readonly DshReasoningEffort[];
  };
  [key: string]: unknown;
}

/** Payload delivered to `agent/pre-step`. `step === 1` marks a new user turn; `step > 1` marks tool-loop steps. */
export interface DshPreStepPayload {
  agent: DshAgent;
  messages: readonly DshMessage[];
  turn?: number;
  step: number;
  signal?: AbortSignal;
}

/** Waterfall return value of `agent/pre-step`. */
export type DshPreStepDecision =
  | { kind: "enter" | "continue"; messages: readonly DshMessage[] }
  | { kind: "reject"; reason?: string };

/** Payload delivered to `agent/request`. */
export interface DshAgentRequestPayload {
  agent: DshAgent;
}

/** Payload delivered to `agent/request-error`. */
export interface DshRequestErrorPayload {
  agent: DshAgent;
  provider: string;
  model?: string;
  failure: DshLlmFailure;
}

/** Waterfall return value of `agent/request-error`. */
export type DshRequestErrorAction =
  | { kind: "retry" }
  | { kind: "fail" }
  | { kind: string; [key: string]: unknown };

/** Per-message token and prompt-cache usage reported on `session/event` (`assistant/message`). */
export interface DshTokenUsage {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
}

/** Normalized usage report passed to telemetry handlers. */
export interface DshUsageReport {
  sessionId: string;
  provider: string;
  modelId: string;
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
}

/** Session lifecycle events emitted through `session/event`. */
export type DshSessionEvent =
  | {
      type: "assistant/message";
      data: {
        message: DshAssistantMessage;
        usage?: DshTokenUsage;
      };
    }
  | {
      type: string;
      data?: unknown;
    };

/** Required DSH LLM service (`ctx.llm`). */
export interface DshLlmService {
  resolveModelInfo(provider: string, model: string): Promise<DshModelInfo | undefined>;
  listProviders(): readonly { id: string; name?: string }[];
  listModels(provider: string): Promise<readonly { id: string; name?: string }[]>;
  stream(config: DshLlmCallConfig): AsyncIterable<DshStreamChunk>;
}

/** Required DSH tool registry service (`ctx.tools`). */
export interface DshToolsService {
  get(name: string): DshToolDefinition | undefined;
  register(tool: DshToolDefinition): () => void;
}

/** Return value of a DSH slash-command `handler`. */
export interface DshCommandResult {
  kind: "success" | "error" | "info" | (string & {});
  text: string;
}

/** Invocation context delivered to a DSH slash-command `handler`. */
export interface DshCommandContext {
  agent: DshAgent;
  rawInput: string;
}

/** Command definition accepted by `ctx.commands.register()`. */
export interface DshCommandDefinition {
  name: string;
  description?: string;
  input?: { hint?: string };
  handler?: (ctx: DshCommandContext) => DshCommandResult | Promise<DshCommandResult>;
  execute?: (...args: unknown[]) => unknown;
  [key: string]: unknown;
}

/** Required DSH command service (`ctx.commands`). */
export interface DshCommandsService {
  register(definition: DshCommandDefinition): () => void;
}

/** Required DSH active-agent lookup service (`ctx.agents`). */
export interface DshAgentsService {
  get(sessionId: string): DshAgent | undefined;
}

/** Required DSH system-prompt composition service (`ctx.systemPrompt`). */
export interface DshSystemPromptService {
  section(def: {
    name: string;
    order: number;
    text: (context: { agent?: DshAgent }) => string;
  }): () => void;
  variable(name: string, fn: (context: { agent?: DshAgent }) => string): () => void;
}

/** Structured host logger (`ctx.logger`). */
export interface DshLogger {
  info(message: string, ...args: unknown[]): void;
  warn(message: string, ...args: unknown[]): void;
  error(message: string, ...args: unknown[]): void;
  debug?(message: string, ...args: unknown[]): void;
}

/** Event and waterfall listener signatures registered via `ctx.on()`. */
export interface DshHostEventMap {
  "agent/pre-step": (
    payload: DshPreStepPayload,
    next: () => Promise<DshPreStepDecision>,
  ) => Promise<DshPreStepDecision>;
  "agent/request": (
    payload: DshAgentRequestPayload,
    next: () => Promise<DshLlmCallConfig>,
  ) => Promise<DshLlmCallConfig>;
  "agent/request-error": (
    payload: DshRequestErrorPayload,
    next: () => Promise<DshRequestErrorAction>,
  ) => Promise<DshRequestErrorAction>;
  "agent/turn-stopping": (payload: { agent: DshAgent }) => Promise<void> | void;
  "tools/pre-execute": (
    exec: DshToolExecution,
    next: () => Promise<DshPreToolDecision>,
  ) => Promise<DshPreToolDecision>;
  "tools/result": (exec: DshToolExecution, result: Readonly<DshToolExecutionResult>) => void;
  "session/event": (session: DshSession, event: DshSessionEvent) => void;
  "loader/volatile-update": () => void;
}

/**
 * Cordis host plugin context injected into `apply(ctx, rawConfig)`.
 *
 * Services declared in `export const inject` are directly readable (`llm`, `tools`,
 * `commands`, `agents`, `systemPrompt`); optional services MUST be probed via `ctx.get()`
 * or `ctx.inject()` to avoid Cordis proxy `cannot get property without inject` throws.
 */
export interface DshHostContext {
  llm: DshLlmService;
  tools: DshToolsService;
  commands: DshCommandsService;
  agents: DshAgentsService;
  systemPrompt: DshSystemPromptService;
  logger: DshLogger;
  on<K extends keyof DshHostEventMap>(event: K, listener: DshHostEventMap[K]): () => void;
  get<T = unknown>(serviceName: string): T | undefined;
  inject(services: readonly string[], callback: (ctx: DshHostContext) => void): () => void;
  effect(callback: () => (() => void) | void): () => void;
}

/** Top-level Cordis plugin module contract loaded by DSH. */
export interface DshPluginModule {
  readonly name: string;
  readonly inject?: readonly string[];
  apply(ctx: DshHostContext, rawConfig?: unknown): void;
}

/**
 * High-level plugin hook facade bridging real DSH lifecycle events with
 * standalone execution/replay adapters:
 * - turn-start vs tool-loop classification (`onPreStep`)
 * - per-step model & thinking-level override (`onRequest`, `setModel`, `setThinkingLevel`)
 * - cross-provider message sanitization (`transformContextMessages`)
 * - prompt-cache & token telemetry (`onUsageTelemetry`, `reportUsage`)
 */
export interface DshPluginHooks {
  onPreStep?: DshHostEventMap["agent/pre-step"];
  onRequest?: DshHostEventMap["agent/request"];
  onRequestError?: DshHostEventMap["agent/request-error"];
  onTurnStopping?: DshHostEventMap["agent/turn-stopping"];
  onUsageTelemetry?: (report: DshUsageReport, event: DshSessionEvent) => void;
  setModel?: (agent: DshAgent, selection: DshModelSelection) => void | Promise<void>;
  setThinkingLevel?: (
    config: DshLlmCallConfig,
    thinking: ThinkingMode | null,
  ) => DshLlmCallConfig;
  transformContextMessages?: (
    messages: readonly DshMessage[],
    selection: DshModelSelection,
  ) => readonly DshMessage[];
  reportUsage?: (report: DshUsageReport) => void;
}
