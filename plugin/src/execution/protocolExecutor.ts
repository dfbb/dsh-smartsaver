import type { ExecutionModelSpec, LlmType, ThinkingMode } from "../config/configLoader.js";
import type { DshContentBlock, DshToolDefinition } from "../types/dshHost.js";
import type { ConversationMessage } from "./contextSanitizer.js";

/** Tool definition forwarded verbatim to execution providers (permission invariance). */
export type ToolDef = DshToolDefinition;

/** Pricing row in USD per 1M tokens. */
export interface ModelPricingEntry {
  in: number;
  cached_in: number;
  out: number;
  cache_write?: number;
}

/** Default per-1M-token pricing aligned with `data/pricing_table.json`. */
export const DEFAULT_MODEL_PRICING: Readonly<Record<string, ModelPricingEntry>> = {
  "deepseek-flash": { in: 0.15, cached_in: 0.003, out: 0.6, cache_write: 0.15 },
  "claude-opus-5-5": { in: 5.0, cached_in: 0.2, out: 20.0, cache_write: 6.25 },
  "claude-fable-5-2": { in: 10.0, cached_in: 0.2, out: 40.0, cache_write: 12.5 },
  "claude-sonnet-5-5": { in: 2.4, cached_in: 0.2, out: 10.0, cache_write: 3.0 },
  "gpt-6.2-astra": { in: 8.0, cached_in: 0.4, out: 40.0, cache_write: 8.0 },
  "gpt-6.2-sol": { in: 2.0, cached_in: 0.1, out: 10.0, cache_write: 2.0 },
};

/** Estimate USD cost for token usage against a pricing table. */
export function estimateExecutionCostUsd(
  modelId: string,
  tokens: {
    uncachedInput: number;
    cachedInput: number;
    cacheWrite: number;
    output: number;
  },
  llmType?: LlmType,
  pricingTable: Readonly<Record<string, ModelPricingEntry>> = DEFAULT_MODEL_PRICING,
): number {
  const entry = pricingTable[modelId];
  if (!entry) {
    return 0;
  }
  const isAnthropic = llmType === "anthropic_message" || modelId.toLowerCase().startsWith("claude");
  const cacheWritePrice = entry.cache_write ?? (isAnthropic ? entry.in * 1.25 : entry.in);
  return (
    (Math.max(0, tokens.uncachedInput) * entry.in +
      Math.max(0, tokens.cachedInput) * entry.cached_in +
      Math.max(0, tokens.cacheWrite) * cacheWritePrice +
      Math.max(0, tokens.output) * entry.out) /
    1_000_000
  );
}

/** Optional controls for `buildProviderPayload`. */
export interface BuildProviderPayloadOptions {
  system?: string;
  maxTokens?: number;
  thinkingBudgetTokens?: number;
  extraBody?: Record<string, unknown>;
}

/** Serialized HTTP request components for an execution model call. */
export interface ProviderPayload {
  url: string;
  headers: Record<string, string>;
  body: Record<string, unknown>;
}

/** Optional controls for `executeProviderRequest`. */
export interface ExecuteProviderOptions extends BuildProviderPayloadOptions {
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  signal?: AbortSignal;
  pricingTable?: Readonly<Record<string, ModelPricingEntry>>;
}

/** Normalized execution result from a single HTTP provider attempt. */
export interface ProviderExecutionResult {
  text: string;
  inputTokens: number;
  cachedTokens: number;
  cacheWriteTokens: number;
  outputTokens: number;
  costUsd: number;
  raw?: unknown;
}

const DEFAULT_ANTHROPIC_MAX_TOKENS = 8192;
const DEFAULT_THINKING_BUDGET_TOKENS = 1024;
const DEFAULT_EXECUTION_TIMEOUT_MS = 60_000;
const PRIVATE_BLOCK_TYPES = new Set(["thinking", "redacted_thinking", "reasoning"]);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function buildEndpointUrl(baseUrl: string, llmType: LlmType): string {
  const base = baseUrl.trim().replace(/\/+$/, "");
  if (llmType === "anthropic_message") {
    if (base.endsWith("/v1/messages")) return base;
    if (base.endsWith("/v1")) return `${base}/messages`;
    return `${base}/v1/messages`;
  }
  if (llmType === "openai_completion") {
    if (base.endsWith("/chat/completions")) return base;
    if (base.endsWith("/v1")) return `${base}/chat/completions`;
    return `${base}/v1/chat/completions`;
  }
  if (base.endsWith("/responses")) return base;
  if (base.endsWith("/v1")) return `${base}/responses`;
  return `${base}/v1/responses`;
}

function extractMessageText(msg: ConversationMessage): string {
  if (typeof msg.text === "string" && msg.text.length > 0) {
    return msg.text;
  }
  if (typeof msg.content === "string") {
    return msg.content;
  }
  if (Array.isArray(msg.content)) {
    const parts: string[] = [];
    for (const block of msg.content) {
      if (isPlainRecord(block) && block.type === "text" && typeof block.text === "string") {
        parts.push(block.text);
      }
    }
    return parts.join("\n");
  }
  return "";
}

function serializeToolContentToString(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (Array.isArray(content)) {
    const textParts: string[] = [];
    for (const item of content) {
      if (isPlainRecord(item) && item.type === "text" && typeof item.text === "string") {
        textParts.push(item.text);
      }
    }
    if (textParts.length > 0 && textParts.length === content.length) {
      return textParts.join("\n");
    }
  }
  if (content === undefined || content === null) {
    return "";
  }
  try {
    return JSON.stringify(content);
  } catch {
    return String(content);
  }
}

function parseToolArguments(rawArgs: unknown): unknown {
  if (isPlainRecord(rawArgs) || Array.isArray(rawArgs)) {
    return rawArgs;
  }
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) {
      return {};
    }
    try {
      return JSON.parse(trimmed);
    } catch {
      return { raw: rawArgs };
    }
  }
  return {};
}

function convertOpenAiToolCallsToAnthropic(rawToolCalls: unknown): Record<string, unknown>[] {
  if (!Array.isArray(rawToolCalls)) {
    return [];
  }
  const out: Record<string, unknown>[] = [];
  for (let i = 0; i < rawToolCalls.length; i += 1) {
    const tc = rawToolCalls[i];
    if (!isPlainRecord(tc)) continue;
    const fn = isPlainRecord(tc.function) ? tc.function : tc;
    const name =
      typeof fn.name === "string"
        ? fn.name
        : typeof tc.name === "string"
          ? tc.name
          : "";
    if (!name) continue;
    const id = typeof tc.id === "string" && tc.id ? tc.id : `call_${i}`;
    const input =
      tc.input !== undefined ? tc.input : parseToolArguments(fn.arguments);
    out.push({ type: "tool_use", id, name, input });
  }
  return out;
}

function pushAnthropicMessageMergingToolResults(
  target: Record<string, unknown>[],
  role: "user" | "assistant",
  blocks: unknown[],
): void {
  if (blocks.length === 0) return;
  const isToolResultOnly =
    role === "user" &&
    blocks.every((b) => isPlainRecord(b) && b.type === "tool_result");
  const prev = target[target.length - 1];
  if (
    isToolResultOnly &&
    prev &&
    prev.role === "user" &&
    Array.isArray(prev.content) &&
    prev.content.every((b) => isPlainRecord(b) && b.type === "tool_result")
  ) {
    prev.content = [...prev.content, ...blocks];
    return;
  }
  target.push({ role, content: blocks });
}

function formatAnthropicMessages(
  messages: readonly ConversationMessage[],
  explicitSystem?: string,
): { system?: string; messages: Record<string, unknown>[] } {
  const systemParts: string[] = explicitSystem ? [explicitSystem] : [];
  const formatted: Record<string, unknown>[] = [];

  for (const msg of messages) {
    const rawRole = typeof msg.role === "string" ? msg.role.trim().toLowerCase() : "user";
    if (rawRole === "system") {
      if (explicitSystem === undefined) {
        const text = extractMessageText(msg);
        if (text) systemParts.push(text);
      }
      continue;
    }

    if (rawRole === "tool" || rawRole === "tool_output") {
      if (
        Array.isArray(msg.content) &&
        msg.content.some((b) => isPlainRecord(b) && b.type === "tool_result")
      ) {
        pushAnthropicMessageMergingToolResults(formatted, "user", msg.content);
        continue;
      }
      const toolCallId =
        typeof msg.tool_call_id === "string" && msg.tool_call_id
          ? msg.tool_call_id
          : typeof msg.tool_use_id === "string" && msg.tool_use_id
            ? msg.tool_use_id
            : "tool_call";
      const resultContent =
        typeof msg.content === "string"
          ? msg.content
          : Array.isArray(msg.content)
            ? msg.content
            : typeof msg.text === "string"
              ? msg.text
              : serializeToolContentToString(msg.content);
      const block: Record<string, unknown> = {
        type: "tool_result",
        tool_use_id: toolCallId,
        content: resultContent,
      };
      if (msg.is_error === true) {
        block.is_error = true;
      }
      pushAnthropicMessageMergingToolResults(formatted, "user", [block]);
      continue;
    }

    const mappedRole: "user" | "assistant" = rawRole === "assistant" ? "assistant" : "user";
    const blocks: unknown[] = [];

    if (Array.isArray(msg.content)) {
      for (const b of msg.content) {
        if (
          isPlainRecord(b) &&
          b.type === "text" &&
          typeof b.text === "string" &&
          b.text.length === 0
        ) {
          continue;
        }
        blocks.push(b);
      }
    } else {
      const text = typeof msg.content === "string" ? msg.content : extractMessageText(msg);
      if (text.length > 0) {
        blocks.push({ type: "text", text });
      }
    }

    if (mappedRole === "assistant" && "tool_calls" in msg) {
      const existingToolUseIds = new Set(
        blocks
          .filter((b) => isPlainRecord(b) && b.type === "tool_use" && typeof b.id === "string")
          .map((b) => String((b as { id: string }).id)),
      );
      for (const toolUse of convertOpenAiToolCallsToAnthropic(msg.tool_calls)) {
        if (!existingToolUseIds.has(String(toolUse.id))) {
          blocks.push(toolUse);
        }
      }
    }

    if (blocks.length === 0 && mappedRole === "user") {
      blocks.push({ type: "text", text: "" });
    }
    pushAnthropicMessageMergingToolResults(formatted, mappedRole, blocks);
  }

  return {
    ...(systemParts.length > 0 ? { system: systemParts.join("\n\n") } : {}),
    messages: formatted,
  };
}

function convertAnthropicToolUseToOpenAi(block: Record<string, unknown>, index: number): Record<string, unknown> {
  const id = typeof block.id === "string" && block.id ? block.id : `call_${index}`;
  const name = typeof block.name === "string" ? block.name : "";
  const rawInput = block.input;
  const serializedArgs =
    typeof rawInput === "string" ? rawInput : JSON.stringify(rawInput ?? {});
  return {
    id,
    type: "function",
    function: {
      name,
      arguments: serializedArgs,
    },
  };
}

function pushOpenAiToolMessage(
  formatted: Record<string, unknown>[],
  msg: ConversationMessage,
  content: string,
): void {
  const entry: Record<string, unknown> = {
    role: "tool",
    content,
  };
  if ("tool_call_id" in msg && msg.tool_call_id !== undefined) {
    entry.tool_call_id = msg.tool_call_id;
  }
  formatted.push(entry);
}

function formatOpenAiMessages(
  messages: readonly ConversationMessage[],
  explicitSystem?: string,
): Record<string, unknown>[] {
  const formatted: Record<string, unknown>[] = [];
  if (explicitSystem !== undefined && explicitSystem.length > 0) {
    formatted.push({ role: "system", content: explicitSystem });
  }

  for (const msg of messages) {
    const role = typeof msg.role === "string" && msg.role ? msg.role : "user";
    const existingToolCalls = Array.isArray(msg.tool_calls) ? [...msg.tool_calls] : [];

    if (Array.isArray(msg.content)) {
      const cleaned = msg.content.filter(
        (b) => !(isPlainRecord(b) && typeof b.type === "string" && PRIVATE_BLOCK_TYPES.has(b.type)),
      );

      const textParts: string[] = [];
      const toolUses: Record<string, unknown>[] = [];
      const toolResults: Record<string, unknown>[] = [];
      const otherBlocks: unknown[] = [];

      for (const block of cleaned) {
        if (!isPlainRecord(block)) {
          otherBlocks.push(block);
          continue;
        }
        if (block.type === "text" && typeof block.text === "string") {
          if (block.text.length > 0) {
            textParts.push(block.text);
          }
        } else if (block.type === "tool_use") {
          toolUses.push(block);
        } else if (block.type === "tool_result") {
          toolResults.push(block);
        } else {
          otherBlocks.push(block);
        }
      }

      if (toolResults.length > 0) {
        if (textParts.length > 0 || otherBlocks.length > 0) {
          formatted.push({
            role,
            content:
              otherBlocks.length === 0
                ? textParts.join("\n")
                : [
                    ...textParts.map((t) => ({ type: "text", text: t })),
                    ...otherBlocks,
                  ],
          });
        }
        for (const tr of toolResults) {
          const toolCallId =
            typeof tr.tool_use_id === "string" && tr.tool_use_id
              ? tr.tool_use_id
              : typeof tr.id === "string"
                ? tr.id
                : "";
          formatted.push({
            role: "tool",
            tool_call_id: toolCallId,
            content: serializeToolContentToString(tr.content),
          });
        }
        continue;
      }

      const combinedToolCalls = [...existingToolCalls];
      const existingIds = new Set(
        combinedToolCalls
          .filter((tc): tc is Record<string, unknown> => isPlainRecord(tc) && typeof tc.id === "string")
          .map((tc) => String(tc.id)),
      );
      for (let i = 0; i < toolUses.length; i += 1) {
        const converted = convertAnthropicToolUseToOpenAi(toolUses[i]!, i);
        if (!existingIds.has(String(converted.id))) {
          combinedToolCalls.push(converted);
        }
      }

      if (combinedToolCalls.length > 0) {
        const entry: Record<string, unknown> = {
          role: role === "user" ? "assistant" : role,
          content:
            otherBlocks.length > 0
              ? [
                  ...textParts.map((t) => ({ type: "text", text: t })),
                  ...otherBlocks,
                ]
              : textParts.length > 0
                ? textParts.join("\n")
                : null,
          tool_calls: combinedToolCalls,
        };
        formatted.push(entry);
        continue;
      }

      const normalizedRole = role.trim().toLowerCase();
      if (normalizedRole === "tool" || normalizedRole === "tool_output") {
        const toolContent =
          otherBlocks.length === 0
            ? textParts.length > 0
              ? textParts.join("\n")
              : typeof msg.text === "string"
                ? msg.text
                : ""
            : serializeToolContentToString([
                ...textParts.map((t) => ({ type: "text", text: t })),
                ...otherBlocks,
              ]);
        pushOpenAiToolMessage(formatted, msg, toolContent);
        continue;
      }

      if (textParts.length === 0 && otherBlocks.length === 0) {
        if (typeof msg.text === "string" && msg.text.length > 0) {
          formatted.push({ role, content: msg.text });
        }
        // Skip messages whose only content was stripped private thinking blocks (avoid content: []).
        continue;
      }

      formatted.push({
        role,
        content:
          otherBlocks.length === 0
            ? textParts.join("\n")
            : [
                ...textParts.map((t) => ({ type: "text", text: t })),
                ...otherBlocks,
              ],
      });
      continue;
    }

    const rawText = typeof msg.content === "string" ? msg.content : extractMessageText(msg);
    const normalizedRole = role.trim().toLowerCase();
    if (normalizedRole === "tool" || normalizedRole === "tool_output") {
      pushOpenAiToolMessage(formatted, msg, rawText);
      continue;
    }

    if (existingToolCalls.length > 0) {
      formatted.push({
        role,
        content: rawText.length > 0 ? rawText : null,
        tool_calls: existingToolCalls,
      });
      continue;
    }

    formatted.push({
      role,
      content: rawText,
    });
  }

  return formatted;
}

function cloneToolsVerbatim(tools: readonly ToolDef[]): ToolDef[] {
  return tools.map((tool) => ({ ...tool }));
}

/** Build Anthropic `thinking` parameter only for `anthropic_message` models. */
export function buildAnthropicThinkingParam(
  thinking: ThinkingMode | null,
  budgetTokens: number = DEFAULT_THINKING_BUDGET_TOKENS,
): { type: "enabled"; budget_tokens: number } | { type: "disabled" } | undefined {
  if (thinking === "max") {
    return { type: "enabled", budget_tokens: budgetTokens };
  }
  if (thinking === "none") {
    return { type: "disabled" };
  }
  return undefined;
}

/**
 * Construct protocol-specific HTTP request payload for `anthropic_message`,
 * `openai_completion`, or `openai_response`.
 *
 * Guarantees:
 * - `thinking` is injected ONLY for `anthropic_message` (strictly omitted elsewhere).
 * - `tools` (and their `approvalRequired` / schema fields) pass through identically across models.
 */
export function buildProviderPayload(
  spec: ExecutionModelSpec,
  messages: readonly ConversationMessage[],
  tools: readonly ToolDef[] = [],
  opts: BuildProviderPayloadOptions = {},
): ProviderPayload {
  const url = buildEndpointUrl(spec.baseUrl, spec.llmType);
  const baseExtra = opts.extraBody ? { ...opts.extraBody } : {};
  const preservedTools = tools.length > 0 ? cloneToolsVerbatim(tools) : undefined;

  if (spec.llmType === "anthropic_message") {
    const headers: Record<string, string> = {
      "content-type": "application/json",
      "x-api-key": spec.authToken,
      "anthropic-version": "2023-06-01",
    };
    const formatted = formatAnthropicMessages(messages, opts.system);
    const budgetTokens = opts.thinkingBudgetTokens ?? DEFAULT_THINKING_BUDGET_TOKENS;
    const requestedMax = opts.maxTokens ?? spec.maxOutputTokens ?? DEFAULT_ANTHROPIC_MAX_TOKENS;
    const maxTokens =
      spec.thinking === "max" ? Math.max(requestedMax, budgetTokens + 1024) : requestedMax;
    const thinkingParam = buildAnthropicThinkingParam(spec.thinking, budgetTokens);

    const body: Record<string, unknown> = {
      ...baseExtra,
      model: spec.modelId,
      max_tokens: maxTokens,
      messages: formatted.messages,
    };
    if (formatted.system !== undefined) {
      body.system = formatted.system;
    }
    if (thinkingParam !== undefined) {
      body.thinking = thinkingParam;
    }
    if (preservedTools !== undefined) {
      body.tools = preservedTools;
    }
    return { url, headers, body };
  }

  // OpenAI Completion and OpenAI Response share Bearer auth and must NEVER carry `thinking`.
  delete baseExtra.thinking;
  const headers: Record<string, string> = {
    "content-type": "application/json",
    authorization: `Bearer ${spec.authToken}`,
  };
  const resolvedMax = opts.maxTokens ?? spec.maxOutputTokens;

  if (spec.llmType === "openai_completion") {
    const body: Record<string, unknown> = {
      ...baseExtra,
      model: spec.modelId,
      messages: formatOpenAiMessages(messages, opts.system),
    };
    if (resolvedMax !== undefined) {
      // Emit both standard Chat Completions `max_tokens` and `max_output_tokens` from config/brief.
      body.max_tokens = resolvedMax;
      body.max_output_tokens = resolvedMax;
    }
    if (preservedTools !== undefined) {
      body.tools = preservedTools;
    }
    return { url, headers, body };
  }

  // openai_response
  const body: Record<string, unknown> = {
    ...baseExtra,
    model: spec.modelId,
    input: formatOpenAiMessages(messages),
  };
  if (opts.system !== undefined && opts.system.length > 0) {
    body.instructions = opts.system;
  }
  if (resolvedMax !== undefined) {
    body.max_output_tokens = resolvedMax;
  }
  if (preservedTools !== undefined) {
    body.tools = preservedTools;
  }
  return { url, headers, body };
}

function asFiniteNonNeg(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0;
}

function parseProviderResponse(
  spec: ExecutionModelSpec,
  rawJson: unknown,
  pricingTable: Readonly<Record<string, ModelPricingEntry>>,
): ProviderExecutionResult {
  const obj = isPlainRecord(rawJson) ? rawJson : {};
  const usage = isPlainRecord(obj.usage) ? obj.usage : {};

  if (spec.llmType === "anthropic_message") {
    const contentBlocks = Array.isArray(obj.content) ? obj.content : [];
    const text = contentBlocks
      .filter((b) => isPlainRecord(b) && b.type === "text" && typeof b.text === "string")
      .map((b) => String((b as { text: string }).text))
      .join("\n");

    const uncachedInput = asFiniteNonNeg(usage.input_tokens);
    const cachedTokens = asFiniteNonNeg(usage.cache_read_input_tokens);
    const cacheWriteTokens = asFiniteNonNeg(usage.cache_creation_input_tokens);
    const outputTokens = asFiniteNonNeg(usage.output_tokens);
    const inputTokens = uncachedInput + cachedTokens + cacheWriteTokens;

    return {
      text,
      inputTokens,
      cachedTokens,
      cacheWriteTokens,
      outputTokens,
      costUsd: estimateExecutionCostUsd(
        spec.modelId,
        { uncachedInput, cachedInput: cachedTokens, cacheWrite: cacheWriteTokens, output: outputTokens },
        spec.llmType,
        pricingTable,
      ),
      raw: rawJson,
    };
  }

  if (spec.llmType === "openai_completion") {
    const choices = Array.isArray(obj.choices) ? obj.choices : [];
    const first = isPlainRecord(choices[0]) ? choices[0] : {};
    const msg = isPlainRecord(first.message) ? first.message : {};
    const text = typeof msg.content === "string" ? msg.content : "";

    const promptTokens = asFiniteNonNeg(usage.prompt_tokens);
    const promptDetails = isPlainRecord(usage.prompt_tokens_details)
      ? usage.prompt_tokens_details
      : {};
    const cachedTokens = asFiniteNonNeg(
      usage.prompt_cache_hit_tokens ?? promptDetails.cached_tokens,
    );
    const outputTokens = asFiniteNonNeg(usage.completion_tokens);
    const uncachedInput = Math.max(0, promptTokens - cachedTokens);

    return {
      text,
      inputTokens: promptTokens,
      cachedTokens,
      cacheWriteTokens: 0,
      outputTokens,
      costUsd: estimateExecutionCostUsd(
        spec.modelId,
        { uncachedInput, cachedInput: cachedTokens, cacheWrite: 0, output: outputTokens },
        spec.llmType,
        pricingTable,
      ),
      raw: rawJson,
    };
  }

  // openai_response
  let text = typeof obj.output_text === "string" ? obj.output_text : "";
  if (!text && Array.isArray(obj.output)) {
    const chunks: string[] = [];
    for (const item of obj.output) {
      if (!isPlainRecord(item) || !Array.isArray(item.content)) continue;
      for (const part of item.content) {
        if (isPlainRecord(part) && typeof part.text === "string") {
          chunks.push(part.text);
        }
      }
    }
    text = chunks.join("\n");
  }
  const totalIn = asFiniteNonNeg(usage.input_tokens);
  const inputDetails = isPlainRecord(usage.input_tokens_details)
    ? usage.input_tokens_details
    : {};
  const cachedTokens = asFiniteNonNeg(inputDetails.cached_tokens);
  const outputTokens = asFiniteNonNeg(usage.output_tokens);
  const uncachedInput = Math.max(0, totalIn - cachedTokens);

  return {
    text,
    inputTokens: totalIn,
    cachedTokens,
    cacheWriteTokens: 0,
    outputTokens,
    costUsd: estimateExecutionCostUsd(
      spec.modelId,
      { uncachedInput, cachedInput: cachedTokens, cacheWrite: 0, output: outputTokens },
      spec.llmType,
      pricingTable,
    ),
    raw: rawJson,
  };
}

/** Execute a single provider HTTP call in standalone/replay mode. */
export async function executeProviderRequest(
  spec: ExecutionModelSpec,
  messages: readonly ConversationMessage[],
  tools: readonly ToolDef[] = [],
  opts: ExecuteProviderOptions = {},
): Promise<ProviderExecutionResult> {
  const payload = buildProviderPayload(spec, messages, tools, opts);
  const fetchImpl = opts.fetchImpl ?? fetch;
  const timeoutMs =
    opts.timeoutMs !== undefined && Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0
      ? opts.timeoutMs
      : DEFAULT_EXECUTION_TIMEOUT_MS;

  const controller = new AbortController();
  const onExternalAbort = () => controller.abort();
  if (opts.signal) {
    if (opts.signal.aborted) {
      controller.abort();
    } else {
      opts.signal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(payload.url, {
      method: "POST",
      headers: payload.headers,
      body: JSON.stringify(payload.body),
      signal: controller.signal,
    });
    if (!response.ok) {
      const errBody = await response.text().catch(() => "");
      const err = new Error(
        `HTTP ${response.status} from ${spec.modelId}${errBody ? `: ${errBody.slice(0, 300)}` : ""}`,
      ) as Error & { status?: number };
      err.status = response.status;
      throw err;
    }
    const json: unknown = await response.json();
    return parseProviderResponse(spec, json, opts.pricingTable ?? DEFAULT_MODEL_PRICING);
  } finally {
    clearTimeout(timer);
    opts.signal?.removeEventListener("abort", onExternalAbort);
  }
}
