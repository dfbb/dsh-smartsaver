import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  sanitizeForModelTransition,
  type ConversationMessage,
  type ModelTransitionSpec,
} from "../src/execution/contextSanitizer.js";
import {
  PrefixStabilityError,
  assertPrefixByteStable,
  serializeStablePrefix,
} from "../src/execution/prefixGuard.js";
import { TurnPinStore, type TurnPinRecord } from "../src/execution/turnPin.js";

const tempDirs: string[] = [];

function createTempPinPath(): string {
  const dir = mkdtempSync(join(tmpdir(), "dsh-smartsaver-pin-"));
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

const OPUS_MAX: ModelTransitionSpec = {
  modelFamily: "claude",
  llmType: "anthropic_message",
  thinking: "max",
};

const OPUS_NONE: ModelTransitionSpec = {
  modelFamily: "claude",
  llmType: "anthropic_message",
  thinking: "none",
};

const SONNET_MAX: ModelTransitionSpec = {
  modelFamily: "claude",
  llmType: "anthropic_message",
  thinking: "max",
};

const GPT_SAME_PROXY: ModelTransitionSpec = {
  modelFamily: "gpt",
  llmType: "openai_completion",
  thinking: null,
};

const DEEPSEEK_FLASH: ModelTransitionSpec = {
  modelFamily: "deepseek",
  llmType: "openai_completion",
  thinking: null,
};

describe("TurnPin & Model-Transition Context Sanitization", () => {
  it("preserves exact prefix bytes and reference on same-family continuation and strips private reasoning across families even on same proxy", () => {
    const history: ConversationMessage[] = [
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "chain", signature: "sig-1" },
          { type: "redacted_thinking", data: "enc-1" },
          { type: "text", text: "done" },
          { type: "tool_use", id: "call-1", name: "read_file", input: { path: "README.md" } },
        ],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "call-1", content: "ok" }],
      },
    ];

    const same = sanitizeForModelTransition(history, OPUS_MAX, SONNET_MAX);
    expect(same).toBe(history);
    expect(JSON.stringify(same)).toBe(JSON.stringify(history));

    const cross = sanitizeForModelTransition(history, OPUS_MAX, GPT_SAME_PROXY);
    expect(cross).not.toBe(history);
    const crossJson = JSON.stringify(cross);
    expect(crossJson).not.toContain("sig-1");
    expect(crossJson).not.toContain("enc-1");
    expect(crossJson).not.toContain("redacted_thinking");
    expect(crossJson).not.toContain('"thinking"');
    expect(crossJson).toContain("done");
    expect(crossJson).toContain("tool_use");
    expect(crossJson).toContain("tool_result");
    expect(crossJson).toContain("README.md");
    // Original history must remain untouched.
    expect(JSON.stringify(history)).toContain("sig-1");
  });

  it("handles anthropic_message max -> none according to stripThinkingOnAnthropicDisable flag", () => {
    const history: ConversationMessage[] = [
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "deep-thought", signature: "sig-anth" },
          { type: "text", text: "final answer" },
        ],
      },
    ];

    const preserved = sanitizeForModelTransition(history, OPUS_MAX, OPUS_NONE);
    expect(preserved).toBe(history);
    expect(JSON.stringify(preserved)).toContain("sig-anth");

    const preservedExplicitFalse = sanitizeForModelTransition(history, OPUS_MAX, OPUS_NONE, {
      stripThinkingOnAnthropicDisable: false,
    });
    expect(preservedExplicitFalse).toBe(history);

    const stripped = sanitizeForModelTransition(history, OPUS_MAX, OPUS_NONE, {
      stripThinkingOnAnthropicDisable: true,
    });
    expect(stripped).not.toBe(history);
    const strippedJson = JSON.stringify(stripped);
    expect(strippedJson).not.toContain("sig-anth");
    expect(strippedJson).not.toContain("deep-thought");
    expect(strippedJson).toContain("final answer");
  });

  it("strips reasoning across claude <-> deepseek, handles fromSpec=null, and avoids empty-content crashes", () => {
    const mixedHistory: ConversationMessage[] = [
      {
        role: "assistant",
        content: [{ type: "thinking", thinking: "only-thinking", signature: "sig-only" }],
      },
      {
        role: "assistant",
        reasoning_content: "ds-chain-of-thought",
        reasoning: { summary: "hidden" },
        privateReasoning: "internal-note",
        signature: "top-sig",
        content: [
          { type: "reasoning", text: "step-1", signature: "sig-r1" },
          { type: "text", text: "visible reply", signature: "block-sig" },
          {
            type: "tool_use",
            id: "tu-2",
            name: "explain",
            input: { reasoning: "user-domain-field" },
          },
        ],
        tool_calls: [{ id: "tc-1", type: "function", function: { name: "ls", arguments: "{}" } }],
      },
    ];

    // DeepSeek/OpenAI -> Claude switches modelFamily & llmType.
    const toClaude = sanitizeForModelTransition(mixedHistory, DEEPSEEK_FLASH, OPUS_MAX);
    const toClaudeJson = JSON.stringify(toClaude);
    expect(toClaude.some((m) => m === undefined)).toBe(false);
    expect(toClaude).toHaveLength(1);
    expect(toClaudeJson).not.toContain("only-thinking");
    expect(toClaudeJson).not.toContain("ds-chain-of-thought");
    expect(toClaudeJson).not.toContain("internal-note");
    expect(toClaudeJson).not.toContain("top-sig");
    expect(toClaudeJson).not.toContain("sig-r1");
    expect(toClaudeJson).not.toContain("block-sig");
    expect(toClaudeJson).toContain("visible reply");
    expect(toClaudeJson).toContain("user-domain-field");
    expect(toClaudeJson).toContain("tool_calls");

    // fromSpec === null targeting non-anthropic strips private blocks.
    const fromNullToDeepSeek = sanitizeForModelTransition(mixedHistory, null, DEEPSEEK_FLASH);
    expect(fromNullToDeepSeek).not.toBe(mixedHistory);
    expect(JSON.stringify(fromNullToDeepSeek)).not.toContain("sig-only");
    expect(JSON.stringify(fromNullToDeepSeek)).toContain("visible reply");

    // fromSpec === null targeting anthropic_message with thinking disabled + strip option strips.
    const fromNullToAnthropicNone = sanitizeForModelTransition(mixedHistory, null, OPUS_NONE, {
      stripThinkingOnAnthropicDisable: true,
    });
    expect(fromNullToAnthropicNone).not.toBe(mixedHistory);
    expect(JSON.stringify(fromNullToAnthropicNone)).not.toContain("sig-only");

    // fromSpec === null targeting anthropic_message max keeps reference intact.
    const fromNullToAnthropicMax = sanitizeForModelTransition(mixedHistory, null, OPUS_MAX);
    expect(fromNullToAnthropicMax).toBe(mixedHistory);
  });

  it("keeps active turn pinned and immutable across hot-rollbacks and disk reconnects", () => {
    const persistPath = createTempPinPath();
    const store1 = new TurnPinStore({ persistPath });

    const originalRecord: TurnPinRecord = {
      turnId: "turn-7",
      modelId: "deepseek-flash",
      thinking: null,
      policyVersion: "v2-canary",
      traceId: "trace-7",
      routeSource: "sidecar_routed",
      fallbackChain: [{ modelId: "claude-opus-5-5", thinking: "max" }],
    };

    store1.pinTurn("s1", "turn-7", originalRecord);

    // External mutation of original input must not mutate the stored pin.
    originalRecord.modelId = "mutated-model";

    // Concurrent policy hot-rollback attempting to overwrite an active turn without force must be ignored.
    store1.pinTurn("s1", "turn-7", {
      turnId: "turn-7",
      modelId: "claude-opus-5-5",
      thinking: "max",
      policyVersion: "v1-rollback",
    });

    const fetched = store1.getPin("s1", "turn-7");
    expect(fetched?.modelId).toBe("deepseek-flash");
    expect(fetched?.policyVersion).toBe("v2-canary");
    expect(store1.getActiveTurnPin("s1")?.turnId).toBe("turn-7");

    // Reconnect / process restart hydrates exact pinned turn from disk.
    const store2 = new TurnPinStore({ persistPath });
    const rehydrated = store2.getPin("s1", "turn-7");
    expect(rehydrated).toEqual({
      turnId: "turn-7",
      modelId: "deepseek-flash",
      thinking: null,
      policyVersion: "v2-canary",
      traceId: "trace-7",
      routeSource: "sidecar_routed",
      fallbackChain: [{ modelId: "claude-opus-5-5", thinking: "max" }],
    });
    expect(store2.getActiveTurnPin("s1")?.modelId).toBe("deepseek-flash");

    // Pinning a newer turn updates active turn while keeping turn-7; clearTurn falls back.
    store2.pinTurn("s1", "turn-8", {
      turnId: "turn-8",
      modelId: "claude-sonnet-5-5",
      thinking: "none",
      policyVersion: "v1-rollback",
    });
    expect(store2.getActiveTurnPin("s1")?.turnId).toBe("turn-8");

    store2.clearTurn("s1", "turn-8");
    expect(store2.getPin("s1", "turn-8")).toBeUndefined();
    expect(store2.getActiveTurnPin("s1")?.turnId).toBe("turn-7");

    // Explicit force=true can overwrite when intentional, and clearSession removes only that session.
    store2.pinTurn("s2", "turn-1", {
      turnId: "turn-1",
      modelId: "gpt-6.2-sol",
      thinking: null,
      policyVersion: "v2",
    });
    store2.pinTurn(
      "s2",
      "turn-1",
      {
        turnId: "turn-1",
        modelId: "claude-opus-5-5",
        thinking: "max",
        policyVersion: "v3-forced",
      },
      { force: true },
    );
    expect(store2.getPin("s2", "turn-1")?.modelId).toBe("claude-opus-5-5");

    store2.clearSession("s1");
    expect(store2.getPin("s1", "turn-7")).toBeUndefined();
    expect(store2.getActiveTurnPin("s1")).toBeUndefined();
    expect(store2.getPin("s2", "turn-1")?.modelId).toBe("claude-opus-5-5");

    const store3 = new TurnPinStore({ persistPath });
    expect(store3.getPin("s1", "turn-7")).toBeUndefined();
    expect(store3.getPin("s2", "turn-1")?.modelId).toBe("claude-opus-5-5");
    expect(store3.getPin("s2", "turn-1")?.policyVersion).toBe("v3-forced");
  });

  it("enforces prefix byte stability and rejects injected trace_id or timestamps", () => {
    const prefix1 = serializeStablePrefix({
      system: "You are DSH.",
      loadedSkillPrefix: "skill:smart-routing",
      tools: [{ name: "read_file", parameters: { type: "object" } }],
      messages: [{ role: "user", content: [{ type: "text", text: "你好, fix bug" }] }],
    });

    const prefix2Append = serializeStablePrefix({
      system: "You are DSH.",
      loadedSkillPrefix: "skill:smart-routing",
      tools: [{ name: "read_file", parameters: { type: "object" } }],
      messages: [
        { role: "user", content: [{ type: "text", text: "你好, fix bug" }] },
        { role: "assistant", content: [{ type: "text", text: "working on it" }] },
      ],
    });

    expect(assertPrefixByteStable(prefix1, prefix1)).toBe(true);
    expect(assertPrefixByteStable(prefix1, prefix2Append)).toBe(true);

    const mutatedPrefix = prefix1.replace("You are DSH.", "You are DSH!");
    expect(assertPrefixByteStable(prefix1, mutatedPrefix)).toBe(false);
    expect(assertPrefixByteStable(prefix2Append, prefix1)).toBe(false);
    expect(
      assertPrefixByteStable(
        '{"system":"sys","trace_id":"a"}',
        '{"system":"sys","trace_id":"b"}',
      ),
    ).toBe(false);
    expect(
      assertPrefixByteStable(
        '{"system":"sys","timestamp":1000}',
        '{"system":"sys","timestamp":1001}',
      ),
    ).toBe(false);

    expect(() =>
      serializeStablePrefix({
        system: "You are DSH.",
        messages: [{ role: "user", trace_id: "t-123", text: "hi" }],
      }),
    ).toThrow(PrefixStabilityError);

    expect(() =>
      serializeStablePrefix({
        system: "You are DSH.",
        tools: [{ name: "read_file", timestamp: Date.now() }],
      }),
    ).toThrow(PrefixStabilityError);
  });

  it("allows shared non-cyclic objects across tools/messages while still rejecting true circular references", () => {
    const sharedSchema = {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
    };

    const serialized = serializeStablePrefix({
      system: "You are DSH.",
      tools: [
        { name: "read_file", parameters: sharedSchema },
        { name: "stat_file", parameters: sharedSchema },
      ],
      messages: [
        { role: "user", content: [{ type: "text", text: "inspect" }] },
      ],
    });
    expect(serialized).toContain("read_file");
    expect(serialized).toContain("stat_file");

    const cyclicTool: Record<string, unknown> = { name: "bad_tool" };
    cyclicTool.self = cyclicTool;
    expect(() =>
      serializeStablePrefix({
        system: "You are DSH.",
        tools: [cyclicTool],
      }),
    ).toThrow(/Circular reference detected/);
  });

  it("forces sanitization on same-family calls when forceSanitize is true and omits empty content on tool_calls messages", () => {
    const history: ConversationMessage[] = [
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "old-opus-thought", signature: "old-sig" },
          { type: "text", text: "ok" },
        ],
      },
      {
        role: "assistant",
        content: [{ type: "thinking", thinking: "tool-step-thought", signature: "sig-tc" }],
        tool_calls: [{ id: "tc-only", type: "function", function: { name: "ls", arguments: "{}" } }],
      },
    ];

    const forced = sanitizeForModelTransition(history, GPT_SAME_PROXY, GPT_SAME_PROXY, {
      forceSanitize: true,
    });
    expect(forced).not.toBe(history);
    expect(JSON.stringify(forced)).not.toContain("old-sig");
    expect(JSON.stringify(forced)).not.toContain("sig-tc");
    expect(forced[1]).toEqual({
      role: "assistant",
      tool_calls: [{ id: "tc-only", type: "function", function: { name: "ls", arguments: "{}" } }],
    });
    expect("content" in forced[1]!).toBe(false);
  });
});
