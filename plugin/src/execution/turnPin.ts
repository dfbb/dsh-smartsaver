import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { PinnedModelSpec, RouteSource, TurnPinRecord } from "../types/routing.js";

export type { PinnedModelSpec, RouteSource, TurnPinRecord };

/** Options configuring `TurnPinStore`. */
export interface TurnPinStoreOptions {
  /** Optional JSON file path used to persist pinned turns across reconnects/restarts. */
  persistPath?: string;
}

/** Options for `TurnPinStore.pinTurn`. */
export interface PinTurnOptions {
  /** Explicitly overwrite an existing `(sessionId, turnId)` pin when true. */
  force?: boolean;
}

interface PersistedSessionState {
  order: string[];
  pins: Record<string, TurnPinRecord>;
}

interface PersistedTurnPinState {
  version: 1;
  sessions: Record<string, PersistedSessionState>;
}

function cloneFallbackChain(
  chain: readonly PinnedModelSpec[] | undefined,
): PinnedModelSpec[] | undefined {
  if (!chain) {
    return undefined;
  }
  return chain.map((item) => ({
    modelId: item.modelId,
    thinking: item.thinking,
  }));
}

function clonePinRecord(record: TurnPinRecord): TurnPinRecord {
  const clonedFallback = cloneFallbackChain(record.fallbackChain);
  return {
    turnId: record.turnId,
    modelId: record.modelId,
    thinking: record.thinking,
    policyVersion: record.policyVersion,
    ...(record.traceId !== undefined ? { traceId: record.traceId } : {}),
    ...(record.routeSource !== undefined ? { routeSource: record.routeSource } : {}),
    ...(record.provider !== undefined ? { provider: record.provider } : {}),
    ...(clonedFallback !== undefined ? { fallbackChain: clonedFallback } : {}),
    ...(record.createdAt !== undefined ? { createdAt: record.createdAt } : {}),
  };
}

function freezePinRecord(record: TurnPinRecord): Readonly<TurnPinRecord> {
  const cloned = clonePinRecord(record);
  if (cloned.fallbackChain) {
    const frozenChain = cloned.fallbackChain.map((item) => Object.freeze(item));
    cloned.fallbackChain = Object.freeze(frozenChain);
  }
  return Object.freeze(cloned);
}

function requireNonEmptyId(value: string, label: string): string {
  const trimmed = value.trim();
  if (!trimmed) {
    throw new Error(`${label} must be a non-empty string`);
  }
  return trimmed;
}

/**
 * Per-session, per-turn routing pin store.
 *
 * Guarantees active-turn immutability across concurrent policy hot-rollbacks and
 * optionally persists state atomically to disk so reconnects do not drift.
 */
export class TurnPinStore {
  private readonly persistPath: string | undefined;
  private readonly pinsBySession = new Map<string, Map<string, Readonly<TurnPinRecord>>>();
  private readonly turnOrderBySession = new Map<string, string[]>();

  constructor(options: TurnPinStoreOptions = {}) {
    this.persistPath = options.persistPath;
    if (this.persistPath) {
      this.loadFromDisk(this.persistPath);
    }
  }

  /**
   * Pin a routing decision for `(sessionId, turnId)`.
   *
   * By default, an existing pin for the same `(sessionId, turnId)` is kept
   * immutable so active tool-loop turns never drift during policy hot-rollbacks.
   */
  pinTurn(
    sessionId: string,
    turnId: string,
    record: TurnPinRecord,
    opts?: PinTurnOptions,
  ): void {
    const sid = requireNonEmptyId(sessionId, "sessionId");
    const tid = requireNonEmptyId(turnId, "turnId");

    let sessionPins = this.pinsBySession.get(sid);
    if (!sessionPins) {
      sessionPins = new Map<string, Readonly<TurnPinRecord>>();
      this.pinsBySession.set(sid, sessionPins);
    }

    if (sessionPins.has(tid) && !opts?.force) {
      return;
    }

    const frozen = freezePinRecord({
      ...record,
      turnId: record.turnId || tid,
    });
    sessionPins.set(tid, frozen);

    const order = this.turnOrderBySession.get(sid) ?? [];
    const filtered = order.filter((existing) => existing !== tid);
    filtered.push(tid);
    this.turnOrderBySession.set(sid, filtered);

    this.persist();
  }

  /** Return a defensive clone of the pin for `(sessionId, turnId)`, if any. */
  getPin(sessionId: string, turnId: string): TurnPinRecord | undefined {
    const found = this.pinsBySession.get(sessionId)?.get(turnId);
    return found ? clonePinRecord(found) : undefined;
  }

  /** Return defensive clones of all persisted pins for `sessionId` in insertion order. */
  getSessionPins(sessionId: string): TurnPinRecord[] {
    const order = this.turnOrderBySession.get(sessionId);
    if (!order || order.length === 0) {
      return [];
    }
    const out: TurnPinRecord[] = [];
    for (const tid of order) {
      const pin = this.getPin(sessionId, tid);
      if (pin) {
        out.push(pin);
      }
    }
    return out;
  }

  /** Return a defensive clone of the latest active pinned turn for `sessionId`, if any. */
  getActiveTurnPin(sessionId: string): TurnPinRecord | undefined {
    const order = this.turnOrderBySession.get(sessionId);
    if (!order || order.length === 0) {
      return undefined;
    }
    const activeTurnId = order[order.length - 1];
    if (!activeTurnId) {
      return undefined;
    }
    return this.getPin(sessionId, activeTurnId);
  }

  /** Clear a single turn pin; falls back active turn to the previous pinned turn in the session. */
  clearTurn(sessionId: string, turnId: string): boolean {
    const sessionPins = this.pinsBySession.get(sessionId);
    if (!sessionPins || !sessionPins.delete(turnId)) {
      return false;
    }

    const order = this.turnOrderBySession.get(sessionId) ?? [];
    const remaining = order.filter((existing) => existing !== turnId);
    if (remaining.length === 0 || sessionPins.size === 0) {
      this.pinsBySession.delete(sessionId);
      this.turnOrderBySession.delete(sessionId);
    } else {
      this.turnOrderBySession.set(sessionId, remaining);
    }

    this.persist();
    return true;
  }

  /** Remove all pinned turns for `sessionId`. */
  clearSession(sessionId: string): boolean {
    const deletedPins = this.pinsBySession.delete(sessionId);
    const deletedOrder = this.turnOrderBySession.delete(sessionId);
    if (deletedPins || deletedOrder) {
      this.persist();
      return true;
    }
    return false;
  }

  private loadFromDisk(filePath: string): void {
    if (!existsSync(filePath)) {
      return;
    }
    const raw = readFileSync(filePath, "utf8").trim();
    if (!raw) {
      return;
    }
    const parsed = JSON.parse(raw) as Partial<PersistedTurnPinState>;
    if (!parsed || typeof parsed !== "object" || !parsed.sessions) {
      throw new Error(`Invalid TurnPinStore persistence file: ${filePath}`);
    }

    for (const [sid, sessionState] of Object.entries(parsed.sessions)) {
      if (!sessionState || typeof sessionState !== "object" || !sessionState.pins) {
        continue;
      }
      const sessionPins = new Map<string, Readonly<TurnPinRecord>>();
      for (const [tid, rec] of Object.entries(sessionState.pins)) {
        if (rec && typeof rec === "object" && typeof rec.modelId === "string") {
          sessionPins.set(tid, freezePinRecord(rec));
        }
      }
      if (sessionPins.size === 0) {
        continue;
      }
      const rawOrder = Array.isArray(sessionState.order) ? sessionState.order : [];
      const order = rawOrder.filter((tid) => typeof tid === "string" && sessionPins.has(tid));
      for (const tid of sessionPins.keys()) {
        if (!order.includes(tid)) {
          order.push(tid);
        }
      }
      this.pinsBySession.set(sid, sessionPins);
      this.turnOrderBySession.set(sid, order);
    }
  }

  private persist(): void {
    if (!this.persistPath) {
      return;
    }
    const sessions: Record<string, PersistedSessionState> = {};
    for (const [sid, sessionPins] of this.pinsBySession.entries()) {
      const pins: Record<string, TurnPinRecord> = {};
      for (const [tid, rec] of sessionPins.entries()) {
        pins[tid] = clonePinRecord(rec);
      }
      sessions[sid] = {
        order: [...(this.turnOrderBySession.get(sid) ?? [])],
        pins,
      };
    }

    const payload: PersistedTurnPinState = { version: 1, sessions };
    const dir = dirname(this.persistPath);
    mkdirSync(dir, { recursive: true });
    const tmpPath = `${this.persistPath}.tmp-${process.pid}`;
    writeFileSync(tmpPath, JSON.stringify(payload, null, 2), "utf8");
    renameSync(tmpPath, this.persistPath);
  }
}
