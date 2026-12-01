import { randomUUID } from "node:crypto";
import type { PinnedModelSpec, RouteSource, TurnPinRecord } from "../types/routing.js";

export type { PinnedModelSpec, RouteSource, TurnPinRecord };

/** Context evaluated on each `agent/pre-step` to decide whether to route, reuse a pin, or apply manual override. */
export interface TurnGateContext {
  isNewUserTurn: boolean;
  manualOverrideModel?: PinnedModelSpec;
  activePin?: TurnPinRecord;
}

/** Result of evaluating the per-step turn gate. */
export interface TurnGateDecision {
  action: "use_manual" | "reuse_pin" | "route_now";
  traceId?: string;
  routeSource?: RouteSource;
  pinnedSpec?: PinnedModelSpec;
}

/**
 * Evaluate whether the current step should reuse an active turn pin (on tool-loop
 * continuations), honor a manual model override, or invoke sidecar routing.
 */
export function evaluateTurnGate(ctx: TurnGateContext): TurnGateDecision {
  if (!ctx.isNewUserTurn && ctx.activePin && ctx.activePin.modelId.trim().length > 0) {
    return {
      action: "reuse_pin",
      ...(ctx.activePin.traceId !== undefined ? { traceId: ctx.activePin.traceId } : {}),
      ...(ctx.activePin.routeSource !== undefined
        ? { routeSource: ctx.activePin.routeSource }
        : {}),
      pinnedSpec: {
        modelId: ctx.activePin.modelId.trim(),
        thinking: ctx.activePin.thinking,
      },
    };
  }

  if (ctx.manualOverrideModel && ctx.manualOverrideModel.modelId.trim().length > 0) {
    return {
      action: "use_manual",
      traceId: randomUUID(),
      routeSource: "manual_override",
      pinnedSpec: {
        modelId: ctx.manualOverrideModel.modelId.trim(),
        thinking: ctx.manualOverrideModel.thinking,
      },
    };
  }

  return { action: "route_now" };
}
