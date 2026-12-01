import { existsSync, readFileSync, statSync } from "node:fs";
import { parse as parseYaml } from "yaml";
import type { LlmType, ThinkingMode } from "../types/dshHost.js";

export type { LlmType, ThinkingMode };

const ENV_PATTERN = /\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g;
const VALID_LLM_TYPES = new Set<LlmType>([
  "anthropic_message",
  "openai_completion",
  "openai_response",
]);
const KNOWN_MODEL_FAMILIES = [
  "claude",
  "gpt",
  "deepseek",
  "kimi",
  "glm",
  "neon",
] as const;

/** Error raised when `docs/config.yaml` is invalid, incomplete, or misses required env vars. */
export class PluginConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PluginConfigError";
    Object.setPrototypeOf(this, PluginConfigError.prototype);
  }
}

/** Single candidate execution action expanded from `docs/config.yaml`. */
export interface ExecutionModelSpec {
  modelId: string;
  thinking: ThinkingMode | null;
  baseUrl: string;
  authToken: string;
  llmType: LlmType;
  maxOutputTokens?: number;
  modelFamily: string;
  endpointFamily: string;
}

/** Classifier/decision model configuration separated from execution models. */
export interface DecisionModelSpec {
  modelId: string;
  baseUrl: string;
  authToken: string;
  llmType: LlmType;
}

/** Validated runtime configuration separating decision classifier and execution pool. */
export interface LoadedPluginConfig {
  executionModels: ExecutionModelSpec[];
  flashAnchor: ExecutionModelSpec;
  strongAnchor: ExecutionModelSpec;
  decisionModel: DecisionModelSpec;
  rawEntriesCount: number;
}

/** Action lookup key `(modelId, thinking)`. */
export interface ActionKeySpec {
  modelId: string;
  thinking: ThinkingMode | null;
}

/** Optional overrides for `loadPluginConfig`, matching Python `load_config` defaults. */
export interface LoadPluginConfigOptions {
  decisionModelName?: string;
  flashAnchorKey?: ActionKeySpec;
  strongAnchorKey?: ActionKeySpec;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function actionKeyString(modelId: string, thinking: ThinkingMode | null): string {
  return `${modelId}:${thinking ?? "null"}`;
}

function expandEnv(
  rawValue: unknown,
  fieldName: string,
  envMap: Record<string, string | undefined>,
): string {
  if (typeof rawValue !== "string" || !rawValue.trim()) {
    throw new PluginConfigError(`Field '${fieldName}' must be a non-empty string`);
  }

  const replaced = rawValue.replace(ENV_PATTERN, (_match, varName: string) => {
    const val = Object.hasOwn(envMap, varName) ? envMap[varName] : undefined;
    if (val === undefined || !val.trim()) {
      throw new PluginConfigError(
        `Missing required environment variable '${varName}' for '${fieldName}'`,
      );
    }
    return val;
  });

  const expanded = replaced.trim();
  if (!expanded) {
    throw new PluginConfigError(`Field '${fieldName}' expanded to an empty string`);
  }
  if (expanded.includes("${")) {
    throw new PluginConfigError(`Field '${fieldName}' contains unexpanded placeholder`);
  }
  return expanded;
}

function deriveModelFamily(modelId: string): string {
  const lowered = modelId.toLowerCase();
  for (const family of KNOWN_MODEL_FAMILIES) {
    if (lowered.startsWith(family)) {
      return family;
    }
  }
  return lowered.split("-")[0] || lowered;
}

function deriveEndpointFamily(baseUrl: string, llmType: LlmType): string {
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch {
    throw new PluginConfigError("Invalid llm_base_url: expected valid http: or https: URL");
  }
  if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.host) {
    throw new PluginConfigError("Invalid llm_base_url: expected http: or https: protocol with host");
  }
  return `${parsed.host}:${llmType}`;
}

function parseMaxOutputTokens(entry: Record<string, unknown>): number | undefined {
  const raw = entry.max_output_tokens;
  if (raw === undefined || raw === null) {
    return undefined;
  }
  if (typeof raw !== "number" || !Number.isInteger(raw) || raw <= 0) {
    throw new PluginConfigError(`Invalid max_output_tokens value: ${String(raw)}`);
  }
  return raw;
}

/**
 * Load and validate `docs/config.yaml`, expanding `${ENV_VAR}` on URL and token,
 * separating the `clef` decision classifier, and expanding `thinking: "none" | "max"`
 * only for `anthropic_message` models.
 */
export function loadPluginConfig(
  yamlPath: string,
  env?: Record<string, string | undefined>,
  options: LoadPluginConfigOptions = {},
): LoadedPluginConfig {
  const decisionModelName = options.decisionModelName ?? "clef";
  const flashAnchorKey = options.flashAnchorKey ?? {
    modelId: "deepseek-flash",
    thinking: null,
  };
  const strongAnchorKey = options.strongAnchorKey ?? {
    modelId: "claude-opus-5-5",
    thinking: "max",
  };

  if (!existsSync(yamlPath) || !statSync(yamlPath).isFile()) {
    throw new PluginConfigError(`Config file not found: ${yamlPath}`);
  }

  let rawData: unknown;
  try {
    rawData = parseYaml(readFileSync(yamlPath, "utf8"));
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new PluginConfigError(`Failed to parse YAML config ${yamlPath}: ${reason}`);
  }

  if (!Array.isArray(rawData) || rawData.length === 0) {
    throw new PluginConfigError(`Config ${yamlPath} must be a non-empty YAML list`);
  }

  const envMap = env ?? process.env;
  let decisionModel: DecisionModelSpec | null = null;
  const executionModels: ExecutionModelSpec[] = [];
  const byKey = new Map<string, ExecutionModelSpec>();

  for (let idx = 0; idx < rawData.length; idx += 1) {
    const entry: unknown = rawData[idx];
    if (!isPlainRecord(entry)) {
      throw new PluginConfigError(`Config entry #${idx} must be a mapping`);
    }

    const rawModels = entry.llm_model;
    if (typeof rawModels !== "string" || !rawModels.trim()) {
      throw new PluginConfigError(`Config entry #${idx} missing valid 'llm_model'`);
    }

    const rawLlmType = entry.llm_type;
    if (typeof rawLlmType !== "string" || !VALID_LLM_TYPES.has(rawLlmType as LlmType)) {
      throw new PluginConfigError(
        `Config entry #${idx} has unsupported llm_type=${String(rawLlmType)}`,
      );
    }
    const llmType = rawLlmType as LlmType;

    const baseUrl = expandEnv(entry.llm_base_url, "llm_base_url", envMap);
    const authToken = expandEnv(entry.llm_auth_token, "llm_auth_token", envMap);
    const endpointFamily = deriveEndpointFamily(baseUrl, llmType);
    const maxOutputTokens = parseMaxOutputTokens(entry);

    const modelIds = rawModels.split(",").map((part) => part.trim());
    if (modelIds.some((id) => id.length === 0)) {
      throw new PluginConfigError(`Config entry #${idx} contains empty model name in 'llm_model'`);
    }

    for (const modelId of modelIds) {
      if (modelId === decisionModelName) {
        if (decisionModel !== null) {
          throw new PluginConfigError(`Duplicate decision model '${decisionModelName}'`);
        }
        decisionModel = {
          modelId,
          baseUrl,
          authToken,
          llmType,
        };
        continue;
      }

      const modelFamily = deriveModelFamily(modelId);
      const thinkingModes: readonly (ThinkingMode | null)[] =
        llmType === "anthropic_message" ? ["none", "max"] : [null];

      for (const thinking of thinkingModes) {
        const key = actionKeyString(modelId, thinking);
        if (byKey.has(key)) {
          throw new PluginConfigError(`Duplicate execution action key: ${key}`);
        }
        const spec: ExecutionModelSpec = {
          modelId,
          thinking,
          baseUrl,
          authToken,
          llmType,
          ...(maxOutputTokens !== undefined ? { maxOutputTokens } : {}),
          modelFamily,
          endpointFamily,
        };
        byKey.set(key, spec);
        executionModels.push(spec);
      }
    }
  }

  if (decisionModel === null) {
    throw new PluginConfigError(`Decision model '${decisionModelName}' not found in ${yamlPath}`);
  }

  const flashKey = actionKeyString(flashAnchorKey.modelId, flashAnchorKey.thinking);
  const flashAnchor = byKey.get(flashKey);
  if (!flashAnchor) {
    throw new PluginConfigError(`flashAnchor '${flashKey}' not found in executionModels`);
  }

  const strongKey = actionKeyString(strongAnchorKey.modelId, strongAnchorKey.thinking);
  const strongAnchor = byKey.get(strongKey);
  if (!strongAnchor) {
    throw new PluginConfigError(`strongAnchor '${strongKey}' not found in executionModels`);
  }

  return {
    executionModels,
    flashAnchor,
    strongAnchor,
    decisionModel,
    rawEntriesCount: rawData.length,
  };
}
