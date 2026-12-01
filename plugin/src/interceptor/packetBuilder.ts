import { randomUUID } from "node:crypto";
import type { DshContentBlock } from "../types/dshHost.js";
import type { PacketBuildResult, RoutingPacket, SessionMessage } from "../types/routing.js";

export type { PacketBuildResult, RoutingPacket, SessionMessage };

/** Default maximum estimated token budget allowed in an outbound RoutingPacket. */
export const DEFAULT_MAX_PACKET_TOKENS = 4000;

const ATTACHMENT_BLOCK_TYPES = new Set<string>([
  "image",
  "image_url",
  "file",
  "document",
  "attachment",
]);

const EXCLUDED_ROLES = new Set<string>(["tool", "tool_output"]);

/** Input parameters for building a sanitized outbound RoutingPacket. */
export interface BuildRoutingPacketInput {
  requestText: string;
  messages: readonly SessionMessage[];
  loadedSkillPrefix: string;
  hasAttachment: boolean;
  maxPacketTokens?: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isAttachmentBlock(block: DshContentBlock): boolean {
  return isRecord(block) && typeof block.type === "string" && ATTACHMENT_BLOCK_TYPES.has(block.type);
}

function messageHasAttachment(msg: SessionMessage): boolean {
  if (msg.attachments !== undefined && msg.attachments !== null) {
    if (Array.isArray(msg.attachments)) {
      if (msg.attachments.length > 0) {
        return true;
      }
    } else if (Boolean(msg.attachments)) {
      return true;
    }
  }

  if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (isAttachmentBlock(block)) {
        return true;
      }
    }
  }

  return false;
}

function isExcludedMessage(msg: SessionMessage): boolean {
  if (msg.visible === false || msg.hidden === true) {
    return true;
  }
  if (typeof msg.role === "string" && EXCLUDED_ROLES.has(msg.role.trim().toLowerCase())) {
    return true;
  }
  return false;
}

function extractVisibleText(msg: SessionMessage): string {
  if (typeof msg.text === "string") {
    const trimmed = msg.text.trim();
    if (trimmed.length > 0) {
      return trimmed;
    }
  }
  if (typeof msg.content === "string") {
    return msg.content.trim();
  }
  if (Array.isArray(msg.content)) {
    const textParts: string[] = [];
    for (const block of msg.content) {
      // Whitelist only plain text blocks; drop thinking/redacted_thinking/reasoning/tool/hidden blocks.
      if (isRecord(block) && block.type === "text" && typeof block.text === "string") {
        const trimmed = block.text.trim();
        if (trimmed.length > 0) {
          textParts.push(trimmed);
        }
      }
    }
    return textParts.join("\n").trim();
  }
  return "";
}

/**
 * Conservative token estimator aligned with Plan 1 `control_plane/api/app.py`,
 * handling both whitespace-delimited words and CJK code points.
 */
export function estimatePacketTokens(text: string): number {
  if (!text) {
    return 0;
  }
  let nonAscii = 0;
  let totalCodePoints = 0;
  for (const ch of text) {
    totalCodePoints += 1;
    if ((ch.codePointAt(0) ?? 0) > 127) {
      nonAscii += 1;
    }
  }
  const asciiChars = totalCodePoints - nonAscii;
  const charEstimate = Math.ceil(asciiChars / 4) + nonAscii;
  const trimmed = text.trim();
  const wordEstimate = trimmed ? trimmed.split(/\s+/).length : 0;
  return Math.max(wordEstimate, charEstimate);
}

/**
 * Build a pure read-only, whitelist-only outbound RoutingPacket and enforce
 * Fail-Closed boundaries for attachments and oversized packets.
 */
export function buildRoutingPacket(input: BuildRoutingPacketInput): PacketBuildResult {
  const maxPacketTokens = input.maxPacketTokens ?? DEFAULT_MAX_PACKET_TOKENS;
  if (!Number.isFinite(maxPacketTokens) || maxPacketTokens <= 0) {
    throw new RangeError(
      `maxPacketTokens must be a positive finite number, got ${String(maxPacketTokens)}`,
    );
  }

  let hasAnyAttachment = Boolean(input.hasAttachment);
  const visibleTexts: string[] = [];

  for (const msg of input.messages) {
    if (!isRecord(msg)) {
      continue;
    }
    if (!hasAnyAttachment && messageHasAttachment(msg)) {
      hasAnyAttachment = true;
    }
    if (isExcludedMessage(msg)) {
      continue;
    }
    const text = extractVisibleText(msg);
    if (text.length > 0) {
      visibleTexts.push(text);
    }
  }

  if (hasAnyAttachment) {
    return {
      status: "fail_closed",
      traceId: randomUUID(),
      routeSource: "plugin_fail_closed",
      reason: "attachment",
    };
  }

  const packet: RoutingPacket = {
    requestText: input.requestText.trim(),
    lastTwoVisibleMessages: visibleTexts.slice(-2),
    loadedSkillPrefix: input.loadedSkillPrefix.trim(),
  };

  const assembled = [
    packet.loadedSkillPrefix,
    ...packet.lastTwoVisibleMessages,
    packet.requestText,
  ]
    .filter((part) => part.length > 0)
    .join("\n\n");

  const estimatedTokens = estimatePacketTokens(assembled);
  if (estimatedTokens > maxPacketTokens) {
    return {
      status: "fail_closed",
      traceId: randomUUID(),
      routeSource: "plugin_fail_closed",
      reason: "clipped_packet",
    };
  }

  return {
    status: "ok",
    packet,
    estimatedTokens,
  };
}
