import type { ExecutionModelSpec } from "../config/configLoader.js";
import type { SessionMessage } from "../types/routing.js";

/** Message structure accepted by cross-provider context sanitization. */
export type ConversationMessage = SessionMessage;

/** Minimal model specification needed to decide transition sanitization boundaries. */
export type ModelTransitionSpec = Pick<ExecutionModelSpec, "modelFamily" | "llmType" | "thinking">;

/** Optional compatibility controls for `sanitizeForModelTransition`. */
export interface SanitizeTransitionOptions {
  /**
   * When true, strip thinking blocks when transitioning an `anthropic_message`
   * model from `thinking: "max"` (or unknown source) to `thinking: "none"`.
   */
  stripThinkingOnAnthropicDisable?: boolean;
  /**
   * When true, history contains messages from another `(modelFamily, llmType)`
   * or an earlier thinking-disable strip, so reference preservation is disabled.
   */
  forceSanitize?: boolean;
}

const PRIVATE_REASONING_BLOCK_TYPES = new Set<string>([
  "thinking",
  "redacted_thinking",
  "reasoning",
]);

const PRIVATE_METADATA_KEYS = new Set<string>([
  "reasoning",
  "reasoning_content",
  "privateReasoning",
  "thinking",
  "signature",
  "reasoning_details",
  "thinking_signature",
]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function deepCloneRaw<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => deepCloneRaw(item)) as unknown as T;
  }
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = deepCloneRaw(v);
    }
    return out as T;
  }
  return value;
}

function deepCloneStrippingMetadata(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => deepCloneStrippingMetadata(item));
  }
  if (!isPlainObject(value)) {
    return value;
  }
  const out: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(value)) {
    if (PRIVATE_METADATA_KEYS.has(key)) {
      continue;
    }
    out[key] = deepCloneStrippingMetadata(val);
  }
  return out;
}

function sanitizeContentBlock(block: unknown): unknown | undefined {
  if (!isPlainObject(block)) {
    return deepCloneStrippingMetadata(block);
  }
  if (typeof block.type === "string" && PRIVATE_REASONING_BLOCK_TYPES.has(block.type)) {
    return undefined;
  }

  const blockType = typeof block.type === "string" ? block.type : "";
  const out: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(block)) {
    if (PRIVATE_METADATA_KEYS.has(key)) {
      continue;
    }
    // Preserve tool payloads intact so arbitrary domain keys inside tool arguments/outputs survive.
    if (
      (blockType === "tool_use" && key === "input") ||
      (blockType === "tool_result" && key === "content")
    ) {
      out[key] = deepCloneRaw(val);
      continue;
    }
    out[key] = deepCloneStrippingMetadata(val);
  }
  return out;
}

function sanitizeMessage(msg: ConversationMessage): ConversationMessage | undefined {
  const out: Record<string, unknown> = {};
  let hadNonEmptyContentBlocks = false;
  let remainingContentBlocks = 0;

  for (const [key, val] of Object.entries(msg)) {
    if (PRIVATE_METADATA_KEYS.has(key)) {
      continue;
    }
    if (key === "content" && Array.isArray(val)) {
      hadNonEmptyContentBlocks = val.length > 0;
      const sanitizedBlocks: unknown[] = [];
      for (const block of val) {
        const cleaned = sanitizeContentBlock(block);
        if (cleaned !== undefined) {
          sanitizedBlocks.push(cleaned);
        }
      }
      remainingContentBlocks = sanitizedBlocks.length;
      out.content = sanitizedBlocks;
      continue;
    }
    if (key === "tool_calls" && Array.isArray(val)) {
      out.tool_calls = deepCloneRaw(val);
      continue;
    }
    out[key] = deepCloneStrippingMetadata(val);
  }

  if (hadNonEmptyContentBlocks && remainingContentBlocks === 0) {
    const hasToolCalls = Array.isArray(out.tool_calls) && out.tool_calls.length > 0;
    const hasText = typeof out.text === "string" && out.text.trim().length > 0;
    if (!hasToolCalls && !hasText) {
      return undefined;
    }
    delete out.content;
  }

  return out as ConversationMessage;
}

function shouldPreserveOriginalReference(
  fromSpec: ModelTransitionSpec | null,
  toSpec: ModelTransitionSpec,
  opts?: SanitizeTransitionOptions,
): boolean {
  if (opts?.forceSanitize === true) {
    return false;
  }
  const stripOnDisable = opts?.stripThinkingOnAnthropicDisable === true;
  if (fromSpec === null) {
    return (
      toSpec.llmType === "anthropic_message" &&
      !(toSpec.thinking === "none" && stripOnDisable)
    );
  }

  if (fromSpec.modelFamily !== toSpec.modelFamily || fromSpec.llmType !== toSpec.llmType) {
    return false;
  }

  const isAnthropicMaxToNone =
    fromSpec.llmType === "anthropic_message" &&
    fromSpec.thinking === "max" &&
    toSpec.thinking === "none";

  return !(isAnthropicMaxToNone && stripOnDisable);
}

/**
 * Sanitize conversation history across model/protocol transitions.
 *
 * Returns the exact original `messages` reference byte-for-byte on same
 * `(modelFamily, llmType)` continuations so Prompt Cache prefix hashes stay
 * intact, and deep-clones while stripping provider-private reasoning/thinking/
 * signature blocks when crossing model families or wire protocols.
 */
export function sanitizeForModelTransition<T extends ConversationMessage = ConversationMessage>(
  messages: T[],
  fromSpec: ModelTransitionSpec | null,
  toSpec: ModelTransitionSpec,
  opts?: SanitizeTransitionOptions,
): T[] {
  if (shouldPreserveOriginalReference(fromSpec, toSpec, opts)) {
    return messages;
  }

  const sanitized: T[] = [];
  for (const msg of messages) {
    const cleaned = sanitizeMessage(msg);
    if (cleaned !== undefined) {
      sanitized.push(cleaned as T);
    }
  }
  return sanitized;
}
