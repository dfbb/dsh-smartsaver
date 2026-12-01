import type { DshContentBlock, DshMessageSource, ThinkingMode } from "./dshHost.js";

/** Provenance of the selected routing decision for telemetry and turn pinning. */
export type RouteSource =
  | "sidecar_routed"
  | "plugin_fail_closed"
  | "sidecar_fallback"
  | "manual_override";

/** Execution target specification pinned to a turn or manual override. */
export interface PinnedModelSpec {
  modelId: string;
  thinking: ThinkingMode | null;
}

/** Per-turn routing pin stored so tool-loop steps and reconnects do not drift. */
export interface TurnPinRecord {
  turnId: string;
  modelId: string;
  thinking: ThinkingMode | null;
  policyVersion: string;
  traceId?: string;
  routeSource?: RouteSource;
  provider?: string;
  fallbackChain?: readonly PinnedModelSpec[];
  createdAt?: number;
}

/** Read-only session message shape accepted by the outbound packet builder. */
export interface SessionMessage {
  role?: "user" | "assistant" | "system" | "tool" | (string & {});
  visible?: boolean;
  hidden?: boolean;
  text?: string;
  content?: string | readonly DshContentBlock[];
  attachments?: readonly unknown[];
  privateReasoning?: string;
  thinking?: unknown;
  reasoning?: unknown;
  source?: DshMessageSource;
  [key: string]: unknown;
}

/** Strictly whitelisted outbound classification payload sent to the local sidecar. */
export interface RoutingPacket {
  requestText: string;
  lastTwoVisibleMessages: string[];
  loadedSkillPrefix: string;
}

/** Result of outbound packet construction and Fail-Closed boundary checks. */
export type PacketBuildResult =
  | {
      status: "ok";
      packet: RoutingPacket;
      estimatedTokens: number;
    }
  | {
      status: "fail_closed";
      traceId: string;
      routeSource: "plugin_fail_closed";
      reason: "attachment" | "clipped_packet";
    };
