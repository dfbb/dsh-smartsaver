/** Error raised when volatile fields (`trace_id`, `timestamp`, etc.) pollute a cache-stable prefix. */
export class PrefixStabilityError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PrefixStabilityError";
    Object.setPrototypeOf(this, PrefixStabilityError.prototype);
  }
}

/** Deterministic prefix components serialized for prompt-cache byte-stability checks. */
export interface StablePrefixParts {
  system?: string;
  loadedSkillPrefix?: string;
  tools?: readonly unknown[];
  messages?: readonly unknown[];
}

const VOLATILE_PREFIX_KEYS = new Set<string>([
  "trace_id",
  "traceId",
  "timestamp",
  "request_id",
  "requestId",
]);

function assertNoVolatileKeys(
  value: unknown,
  path: string,
  ancestors: WeakSet<object>,
  visited: WeakSet<object>,
): void {
  if (typeof value !== "object" || value === null) {
    return;
  }
  if (ancestors.has(value)) {
    throw new PrefixStabilityError(`Circular reference detected in prefix at '${path}'`);
  }
  if (visited.has(value)) {
    return;
  }

  ancestors.add(value);
  try {
    if (Array.isArray(value)) {
      for (let i = 0; i < value.length; i += 1) {
        assertNoVolatileKeys(value[i], `${path}[${i}]`, ancestors, visited);
      }
    } else {
      for (const [key, val] of Object.entries(value)) {
        if (VOLATILE_PREFIX_KEYS.has(key)) {
          throw new PrefixStabilityError(
            `Volatile key '${key}' is forbidden inside cache-stable prefix (${path}.${key})`,
          );
        }
        assertNoVolatileKeys(val, `${path}.${key}`, ancestors, visited);
      }
    }
    visited.add(value);
  } finally {
    ancestors.delete(value);
  }
}

/**
 * Serialize prompt prefix parts into a deterministic append-only UTF-8 string,
 * rejecting any volatile keys (`trace_id`, `traceId`, `timestamp`, `request_id`).
 */
export function serializeStablePrefix(parts: StablePrefixParts): string {
  const ancestors = new WeakSet<object>();
  const visited = new WeakSet<object>();
  assertNoVolatileKeys(parts, "prefix", ancestors, visited);

  const header = JSON.stringify({
    system: parts.system ?? "",
    loadedSkillPrefix: parts.loadedSkillPrefix ?? "",
    tools: parts.tools ?? [],
  });

  const messages = parts.messages ?? [];
  if (messages.length === 0) {
    return header;
  }

  const lines = [header];
  for (const msg of messages) {
    lines.push(JSON.stringify(msg));
  }
  return lines.join("\n");
}

/**
 * Verify strict byte-for-byte prefix stability between two serialized prefixes.
 *
 * Returns `true` iff `nextPrefixSerialized` equals or strictly extends
 * `prevPrefixSerialized` byte-for-byte in UTF-8 without modifying any prior byte.
 */
export function assertPrefixByteStable(
  prevPrefixSerialized: string,
  nextPrefixSerialized: string,
): boolean {
  const prevBuf = Buffer.from(prevPrefixSerialized, "utf8");
  const nextBuf = Buffer.from(nextPrefixSerialized, "utf8");
  if (nextBuf.length < prevBuf.length) {
    return false;
  }
  return nextBuf.subarray(0, prevBuf.length).equals(prevBuf);
}
