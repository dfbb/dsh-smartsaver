import { describe, expect, it } from "vitest";
import { buildRoutingPacket, estimatePacketTokens } from "../src/interceptor/packetBuilder";
import { evaluateTurnGate } from "../src/interceptor/turnGate";
import type { SessionMessage, TurnPinRecord } from "../src/types/routing";

describe("Routing Packet & Turn Gate", () => {
  it("strips tool_output, hidden, and reasoning messages and keeps only last two visible", () => {
    const res = buildRoutingPacket({
      requestText: "fix bug",
      loadedSkillPrefix: "skill-a",
      hasAttachment: false,
      messages: [
        { role: "user", visible: true, text: "m1" },
        { role: "tool", visible: false, text: "SECRET_TOOL_OUT" },
        { role: "assistant", visible: true, text: "m2", privateReasoning: "SECRET_THINK" },
        { role: "user", visible: true, text: "m3" },
      ],
    });
    expect(res.status).toBe("ok");
    if (res.status === "ok") {
      expect(JSON.stringify(res.packet)).not.toContain("SECRET_TOOL_OUT");
      expect(JSON.stringify(res.packet)).not.toContain("SECRET_THINK");
      expect(res.packet.lastTwoVisibleMessages).toHaveLength(2);
      expect(res.packet.lastTwoVisibleMessages).toEqual(["m2", "m3"]);
      expect(Object.keys(res.packet).sort()).toEqual([
        "lastTwoVisibleMessages",
        "loadedSkillPrefix",
        "requestText",
      ]);
      expect(res.estimatedTokens).toBeGreaterThan(0);
    }
  });

  it("returns fail_closed on attachment or >4000 token packet, and skips routing on tool loop steps", () => {
    const attachRes = buildRoutingPacket({
      requestText: "x",
      messages: [],
      loadedSkillPrefix: "",
      hasAttachment: true,
    });
    expect(attachRes.status).toBe("fail_closed");
    if (attachRes.status === "fail_closed") {
      expect(attachRes.reason).toBe("attachment");
      expect(attachRes.routeSource).toBe("plugin_fail_closed");
      expect(attachRes.traceId.length).toBeGreaterThan(0);
    }

    const clippedRes = buildRoutingPacket({
      requestText: "w ".repeat(5000),
      messages: [],
      loadedSkillPrefix: "",
      hasAttachment: false,
    });
    expect(clippedRes.status).toBe("fail_closed");
    if (clippedRes.status === "fail_closed") {
      expect(clippedRes.reason).toBe("clipped_packet");
      expect(clippedRes.routeSource).toBe("plugin_fail_closed");
      expect(clippedRes.traceId.length).toBeGreaterThan(0);
    }

    const pinGate = evaluateTurnGate({
      isNewUserTurn: false,
      activePin: { turnId: "t1", modelId: "deepseek-flash", thinking: null, policyVersion: "v1" },
    });
    expect(pinGate.action).toBe("reuse_pin");
    expect(pinGate.pinnedSpec).toEqual({ modelId: "deepseek-flash", thinking: null });

    const manualGate = evaluateTurnGate({
      isNewUserTurn: true,
      manualOverrideModel: { modelId: "claude-opus-5-5", thinking: "max" },
    });
    expect(manualGate.action).toBe("use_manual");
    expect(manualGate.routeSource).toBe("manual_override");
    expect(manualGate.pinnedSpec).toEqual({ modelId: "claude-opus-5-5", thinking: "max" });
    expect(manualGate.traceId?.length).toBeGreaterThan(0);
  });

  it("triggers fail_closed on message-level non-empty attachments or attachment content blocks", () => {
    const withMsgAttachment = buildRoutingPacket({
      requestText: "summarize this",
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [
        { role: "user", visible: true, text: "see file", attachments: [{ name: "report.pdf" }] },
      ],
    });
    expect(withMsgAttachment.status).toBe("fail_closed");
    if (withMsgAttachment.status === "fail_closed") {
      expect(withMsgAttachment.reason).toBe("attachment");
      expect(withMsgAttachment.routeSource).toBe("plugin_fail_closed");
    }

    const withImageBlock = buildRoutingPacket({
      requestText: "describe image",
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [
        {
          role: "user",
          visible: true,
          content: [
            { type: "text", text: "look at this" },
            { type: "image", url: "https://example.com/a.png" },
          ],
        },
      ],
    });
    expect(withImageBlock.status).toBe("fail_closed");
    if (withImageBlock.status === "fail_closed") {
      expect(withImageBlock.reason).toBe("attachment");
    }

    const withEmptyAttachments = buildRoutingPacket({
      requestText: "hello",
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [{ role: "user", visible: true, text: "hi", attachments: [] }],
    });
    expect(withEmptyAttachments.status).toBe("ok");
  });

  it("strips structured thinking/reasoning/tool/hidden blocks and skips empty or whitespace visible messages", () => {
    const res = buildRoutingPacket({
      requestText: "  next step  ",
      loadedSkillPrefix: "  skill-core  ",
      hasAttachment: false,
      messages: [
        { role: "user", visible: true, text: "earlier visible" },
        { role: "assistant", visible: true, hidden: true, text: "SECRET_HIDDEN_MSG" },
        { role: "tool", visible: true, text: "SECRET_TOOL_EVEN_IF_VISIBLE" },
        {
          role: "assistant",
          visible: true,
          thinking: "SECRET_TOP_THINKING",
          reasoning: "SECRET_TOP_REASONING",
          content: [
            { type: "thinking", thinking: "SECRET_BLOCK_THINKING", signature: "sig-xyz" },
            { type: "redacted_thinking", data: "SECRET_REDACTED" },
            { type: "reasoning", text: "SECRET_BLOCK_REASONING" },
            { type: "hidden", text: "SECRET_HIDDEN_BLOCK" },
            { type: "tool_use", id: "t1", name: "bash", input: { cmd: "SECRET_CMD" } },
            { type: "tool_result", tool_use_id: "t1", content: "SECRET_TOOL_RESULT" },
            { type: "text", text: "actual reply" },
          ],
        },
        { role: "user", visible: true, text: "   \n\t  " },
        {
          role: "assistant",
          visible: true,
          content: [{ type: "text", text: "   " }],
        },
      ],
    });

    expect(res.status).toBe("ok");
    if (res.status === "ok") {
      const serialized = JSON.stringify(res.packet);
      expect(serialized).not.toContain("SECRET_");
      expect(serialized).not.toContain("sig-xyz");
      expect(res.packet.requestText).toBe("next step");
      expect(res.packet.loadedSkillPrefix).toBe("skill-core");
      expect(res.packet.lastTwoVisibleMessages).toEqual(["earlier visible", "actual reply"]);
    }
  });

  it("never mutates caller messages array or nested message objects", () => {
    const block1 = Object.freeze({ type: "thinking", thinking: "secret", signature: "sig" });
    const block2 = Object.freeze({ type: "text", text: "safe text" });
    const content = Object.freeze([block1, block2]);
    const msg1: SessionMessage = Object.freeze({
      role: "assistant",
      visible: true,
      content,
      privateReasoning: "secret-reason",
      attachments: Object.freeze([]),
    });
    const msg2: SessionMessage = Object.freeze({
      role: "user",
      visible: true,
      text: "user follow-up",
    });
    const messages = Object.freeze([msg1, msg2]);
    const snapshot = JSON.stringify(messages);

    const res = buildRoutingPacket({
      requestText: "continue",
      loadedSkillPrefix: "prefix",
      hasAttachment: false,
      messages,
    });

    expect(res.status).toBe("ok");
    expect(JSON.stringify(messages)).toBe(snapshot);
    if (res.status === "ok") {
      expect(res.packet.lastTwoVisibleMessages).toEqual(["safe text", "user follow-up"]);
    }
  });

  it("enforces conservative CJK and ASCII token budgets and rejects non-positive maxPacketTokens", () => {
    expect(estimatePacketTokens("")).toBe(0);
    expect(estimatePacketTokens("测".repeat(4001))).toBe(4001);
    expect(estimatePacketTokens("a".repeat(16001))).toBe(4001);

    const cjkFail = buildRoutingPacket({
      requestText: "测".repeat(4001),
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [],
    });
    expect(cjkFail.status).toBe("fail_closed");
    if (cjkFail.status === "fail_closed") {
      expect(cjkFail.reason).toBe("clipped_packet");
    }

    const customBudgetOk = buildRoutingPacket({
      requestText: "one two three",
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [],
      maxPacketTokens: 5,
    });
    expect(customBudgetOk.status).toBe("ok");

    expect(() =>
      buildRoutingPacket({
        requestText: "hi",
        loadedSkillPrefix: "",
        hasAttachment: false,
        messages: [],
        maxPacketTokens: 0,
      }),
    ).toThrow(RangeError);
  });

  it("evaluates turn gate priority across tool loops, manual overrides, and fresh user turns", () => {
    const activePin: TurnPinRecord = {
      turnId: "turn-9",
      modelId: "claude-sonnet-5-5",
      thinking: "none",
      policyVersion: "v1-stable",
      traceId: "rt-123",
      routeSource: "sidecar_routed",
    };

    const loopReuse = evaluateTurnGate({
      isNewUserTurn: false,
      activePin,
      manualOverrideModel: { modelId: "claude-opus-5-5", thinking: "max" },
    });
    expect(loopReuse).toEqual({
      action: "reuse_pin",
      traceId: "rt-123",
      routeSource: "sidecar_routed",
      pinnedSpec: { modelId: "claude-sonnet-5-5", thinking: "none" },
    });

    const loopNoPinManual = evaluateTurnGate({
      isNewUserTurn: false,
      manualOverrideModel: { modelId: "claude-opus-5-5", thinking: "max" },
    });
    expect(loopNoPinManual.action).toBe("use_manual");
    expect(loopNoPinManual.routeSource).toBe("manual_override");
    expect(loopNoPinManual.pinnedSpec).toEqual({ modelId: "claude-opus-5-5", thinking: "max" });
    expect(loopNoPinManual.traceId).toBeTruthy();

    const loopNoPinNoManual = evaluateTurnGate({ isNewUserTurn: false });
    expect(loopNoPinNoManual).toEqual({ action: "route_now" });

    const newTurnManualWins = evaluateTurnGate({
      isNewUserTurn: true,
      activePin,
      manualOverrideModel: { modelId: "deepseek-flash", thinking: null },
    });
    expect(newTurnManualWins.action).toBe("use_manual");
    expect(newTurnManualWins.routeSource).toBe("manual_override");
    expect(newTurnManualWins.pinnedSpec).toEqual({ modelId: "deepseek-flash", thinking: null });

    const newTurnFreshRoute = evaluateTurnGate({
      isNewUserTurn: true,
      activePin,
    });
    expect(newTurnFreshRoute).toEqual({ action: "route_now" });
  });

  it("ignores attachments inside excluded hidden or tool messages when building RoutingPacket standalone", () => {
    const res = buildRoutingPacket({
      requestText: "Check status",
      loadedSkillPrefix: "",
      hasAttachment: false,
      messages: [
        {
          role: "tool",
          visible: false,
          attachments: [{ name: "old.png" }],
          content: [{ type: "image", url: "https://example.com/old.png" }],
        },
        {
          role: "user",
          hidden: true,
          content: [{ type: "document", name: "hidden.pdf" }],
        },
        { role: "user", visible: true, text: "Previous visible question" },
      ],
    });
    expect(res.status).toBe("ok");
    if (res.status === "ok") {
      expect(res.packet.lastTwoVisibleMessages).toEqual(["Previous visible question"]);
    }
  });
});
