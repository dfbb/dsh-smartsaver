import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import {
  PluginConfigError,
  loadPluginConfig,
  type ExecutionModelSpec,
} from "../src/config/configLoader";
import type { DshHostContext, DshPluginHooks } from "../src/types/dshHost";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = resolve(THIS_DIR, "..");
const REPO_ROOT = resolve(PLUGIN_ROOT, "..");

const SAMPLE_YAML = `
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: \${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: \${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: \${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: \${CLOUDFLARE_AI_URL}
  llm_auth_token: \${CLOUDFLARE_TOKEN}
  llm_type: openai_response
`;

const VALID_ENV: Record<string, string> = {
  DEEPSEEK_TOKEN: "ds-1",
  CLAUDE_TOKEN: "cl-1",
  GPT_TOKEN: "gp-1",
  CLOUDFLARE_TOKEN: "cf-1",
  CLOUDFLARE_AI_URL: "https://cf.example/ai/run/",
};

const tempDirs: string[] = [];

function writeTempYaml(content: string): string {
  const dir = mkdtempSync(join(tmpdir(), "dsh-smartsaver-cfg-"));
  tempDirs.push(dir);
  const filePath = join(dir, "config.yaml");
  writeFileSync(filePath, content, "utf8");
  return filePath;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("loadPluginConfig", () => {
  it("expands env vars on URL and token, excludes clef, and maps thinking only for anthropic_message", () => {
    const tmpYamlPath = writeTempYaml(SAMPLE_YAML);
    const res = loadPluginConfig(tmpYamlPath, VALID_ENV);

    const actionKeys = res.executionModels.map((m) => `${m.modelId}:${m.thinking}`);
    expect(actionKeys).not.toContain("clef:null");
    expect(res.executionModels).toHaveLength(9);
    expect(actionKeys).toContain("claude-opus-5-5:none");
    expect(actionKeys).toContain("claude-opus-5-5:max");
    expect(actionKeys).toContain("deepseek-flash:null");
    expect(actionKeys).toContain("gpt-6.2-sol:null");

    expect(`${res.flashAnchor.modelId}:${res.flashAnchor.thinking}`).toBe("deepseek-flash:null");
    expect(res.flashAnchor.maxOutputTokens).toBe(393216);
    expect(res.flashAnchor.authToken).toBe("ds-1");
    expect(res.flashAnchor.baseUrl).toBe("https://api.deepseek.com/");

    expect(`${res.strongAnchor.modelId}:${res.strongAnchor.thinking}`).toBe("claude-opus-5-5:max");
    expect(res.strongAnchor.maxOutputTokens).toBeUndefined();

    expect(res.decisionModel).toEqual({
      modelId: "clef",
      baseUrl: "https://cf.example/ai/run/",
      authToken: "cf-1",
      llmType: "openai_response",
    });
    expect(res.rawEntriesCount).toBe(4);
  });

  it("derives modelFamily and endpointFamily distinguishing claude vs gpt on shared sudocode.run", () => {
    const yamlText = `${SAMPLE_YAML}
- llm_model: kimi-3.1,glm-5.4,neon-pro,qwen-3-72b
  llm_base_url: https://gateway.example.com/v1
  llm_auth_token: \${GW_TOKEN}
  llm_type: openai_completion
`;
    const tmpYamlPath = writeTempYaml(yamlText);
    const res = loadPluginConfig(tmpYamlPath, { ...VALID_ENV, GW_TOKEN: "gw-1" });

    const byKey = new Map<string, ExecutionModelSpec>();
    for (const model of res.executionModels) {
      byKey.set(`${model.modelId}:${model.thinking}`, model);
    }

    const claude = byKey.get("claude-opus-5-5:max");
    const gpt = byKey.get("gpt-6.2-sol:null");
    expect(claude?.modelFamily).toBe("claude");
    expect(claude?.endpointFamily).toBe("sudocode.run:anthropic_message");
    expect(gpt?.modelFamily).toBe("gpt");
    expect(gpt?.endpointFamily).toBe("sudocode.run:openai_completion");

    expect(byKey.get("deepseek-flash:null")?.modelFamily).toBe("deepseek");
    expect(byKey.get("deepseek-flash:null")?.endpointFamily).toBe("api.deepseek.com:openai_completion");
    expect(byKey.get("kimi-3.1:null")?.modelFamily).toBe("kimi");
    expect(byKey.get("glm-5.4:null")?.modelFamily).toBe("glm");
    expect(byKey.get("neon-pro:null")?.modelFamily).toBe("neon");
    expect(byKey.get("qwen-3-72b:null")?.modelFamily).toBe("qwen");
    expect(byKey.get("neon-pro:null")?.endpointFamily).toBe("gateway.example.com:openai_completion");
  });

  it("fails fast with PluginConfigError naming missing or whitespace-only env vars", () => {
    const tmpYamlPath = writeTempYaml(SAMPLE_YAML);

    // Missing token
    try {
      loadPluginConfig(tmpYamlPath, {
        DEEPSEEK_TOKEN: "x",
        CLAUDE_TOKEN: "x",
        GPT_TOKEN: "x",
        CLOUDFLARE_AI_URL: "https://x",
      });
      expect.fail("expected PluginConfigError for missing CLOUDFLARE_TOKEN");
    } catch (err) {
      expect(err).toBeInstanceOf(Error);
      expect(err).toBeInstanceOf(PluginConfigError);
      expect((err as Error).message).toContain("CLOUDFLARE_TOKEN");
    }

    // Missing URL env var
    expect(() =>
      loadPluginConfig(tmpYamlPath, {
        DEEPSEEK_TOKEN: "x",
        CLAUDE_TOKEN: "x",
        GPT_TOKEN: "x",
        CLOUDFLARE_TOKEN: "cf-1",
      }),
    ).toThrow(/CLOUDFLARE_AI_URL/);

    // Whitespace-only token
    expect(() =>
      loadPluginConfig(tmpYamlPath, {
        ...VALID_ENV,
        CLOUDFLARE_TOKEN: "   \t\n  ",
      }),
    ).toThrow(/CLOUDFLARE_TOKEN/);
  });

  it("rejects unexpanded placeholders without echoing expanded secret text in error messages", () => {
    const secretYaml = writeTempYaml(
      SAMPLE_YAML.replace("${CLOUDFLARE_AI_URL}", "https://cf.example/${SECRET_PART}/${MISSING_PART}"),
    );

    try {
      loadPluginConfig(secretYaml, {
        DEEPSEEK_TOKEN: "ds-1",
        CLAUDE_TOKEN: "cl-1",
        GPT_TOKEN: "gp-1",
        CLOUDFLARE_TOKEN: "cf-1",
        SECRET_PART: "super-secret-value-never-leak",
        MISSING_PART: "${UNEXPANDED_INNER}",
      });
      expect.fail("expected PluginConfigError for unexpanded placeholder");
    } catch (err) {
      expect(err).toBeInstanceOf(PluginConfigError);
      expect((err as Error).message).toMatch(/unexpanded/i);
      expect((err as Error).message).not.toContain("super-secret-value-never-leak");
    }

    const tokenSecretYaml = writeTempYaml(
      SAMPLE_YAML.replace("${DEEPSEEK_TOKEN}", "${SECRET_PART}-${UNCLOSED"),
    );
    try {
      loadPluginConfig(tokenSecretYaml, {
        ...VALID_ENV,
        SECRET_PART: "another-secret-never-leak",
      });
      expect.fail("expected PluginConfigError for unclosed placeholder");
    } catch (err) {
      expect(err).toBeInstanceOf(PluginConfigError);
      expect((err as Error).message).not.toContain("another-secret-never-leak");
    }
  });

  it("validates http/https URL protocol, anchors, max_output_tokens, and missing config file", () => {
    const ftpYaml = writeTempYaml(SAMPLE_YAML.replace("https://api.deepseek.com/", "ftp://api.deepseek.com/"));
    expect(() => loadPluginConfig(ftpYaml, VALID_ENV)).toThrow(PluginConfigError);

    const badTokensYaml = writeTempYaml(SAMPLE_YAML.replace("393216", "0"));
    expect(() => loadPluginConfig(badTokensYaml, VALID_ENV)).toThrow(PluginConfigError);

    const noClefYaml = writeTempYaml(
      SAMPLE_YAML.split("- llm_model: clef")[0] ?? "",
    );
    expect(() => loadPluginConfig(noClefYaml, VALID_ENV)).toThrow(/clef/);

    const samplePath = writeTempYaml(SAMPLE_YAML);
    expect(() =>
      loadPluginConfig(samplePath, VALID_ENV, {
        flashAnchorKey: { modelId: "missing-flash", thinking: null },
      }),
    ).toThrow(/flashAnchor/);
    expect(() =>
      loadPluginConfig(samplePath, VALID_ENV, {
        strongAnchorKey: { modelId: "claude-opus-5-5", thinking: null },
      }),
    ).toThrow(/strongAnchor/);

    expect(() => loadPluginConfig(join(PLUGIN_ROOT, "does-not-exist.yaml"), VALID_ENV)).toThrow(
      PluginConfigError,
    );

    const dupModelYaml = writeTempYaml(
      SAMPLE_YAML.replace("deepseek-flash", "deepseek-flash,deepseek-flash"),
    );
    expect(() => loadPluginConfig(dupModelYaml, VALID_ENV)).toThrow(/Duplicate execution action/);

    const nonArrayYaml = writeTempYaml("llm_model: deepseek-flash\n");
    expect(() => loadPluginConfig(nonArrayYaml, VALID_ENV)).toThrow(/non-empty YAML list/);
  });

  it("falls back to process.env when env argument is omitted", () => {
    const tmpYamlPath = writeTempYaml(SAMPLE_YAML);
    const saved: Record<string, string | undefined> = {};
    for (const key of Object.keys(VALID_ENV)) {
      saved[key] = process.env[key];
      process.env[key] = VALID_ENV[key];
    }
    try {
      const loaded = loadPluginConfig(tmpYamlPath);
      expect(loaded.executionModels).toHaveLength(9);
      expect(loaded.decisionModel.authToken).toBe("cf-1");
    } finally {
      for (const [key, prev] of Object.entries(saved)) {
        if (prev === undefined) {
          delete process.env[key];
        } else {
          process.env[key] = prev;
        }
      }
    }
  });

  it("loads the real repo docs/config.yaml cleanly with mock env and enforces zero hardcoded account IDs", () => {
    const realYamlPath = resolve(REPO_ROOT, "docs/config.yaml");
    const raw = readFileSync(realYamlPath, "utf8");
    expect(raw).toContain("${CLOUDFLARE_AI_URL}");
    expect(raw).toContain("${CLOUDFLARE_TOKEN}");
    expect(raw).not.toMatch(/\/accounts\/[0-9a-fA-F]{32}\//);

    const loaded = loadPluginConfig(realYamlPath, {
      DEEPSEEK_TOKEN: "ds-real",
      CLAUDE_TOKEN: "cl-real",
      GPT_TOKEN: "gp-real",
      CLOUDFLARE_TOKEN: "cf-real",
      CLOUDFLARE_AI_URL: "https://cf.example/ai/run/",
    });

    expect(loaded.executionModels).toHaveLength(9);
    expect(loaded.decisionModel.modelId).toBe("clef");
    expect(loaded.decisionModel.authToken).toBe("cf-real");
    expect(`${loaded.flashAnchor.modelId}:${loaded.flashAnchor.thinking}`).toBe("deepseek-flash:null");
    expect(`${loaded.strongAnchor.modelId}:${loaded.strongAnchor.thinking}`).toBe("claude-opus-5-5:max");
  });

  it("keeps plugin/package.json completely free of external DSH plugin dependencies", () => {
    const pkg = JSON.parse(readFileSync(resolve(PLUGIN_ROOT, "package.json"), "utf8")) as {
      dependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
      peerDependencies?: Record<string, string>;
    };
    const allDeps = [
      ...Object.keys(pkg.dependencies ?? {}),
      ...Object.keys(pkg.devDependencies ?? {}),
      ...Object.keys(pkg.peerDependencies ?? {}),
    ];
    expect(allDeps).not.toContain("dsh-shift-router");
    expect(allDeps).not.toContain("dsh-system1");
    expect(allDeps.some((dep) => dep.startsWith("@deepseek-ai/"))).toBe(false);
  });

  it("exposes structurally compatible DshHostContext and DshPluginHooks types", () => {
    const hooks: DshPluginHooks = {
      onPreStep: async (_payload, next) => next(),
      onRequest: async (_payload, next) => next(),
      onTurnStopping: async () => undefined,
      setThinkingLevel: (cfg, thinking) => ({
        ...cfg,
        thinking: thinking === "max" ? { type: "enabled" } : { type: "disabled" },
      }),
    };
    const registerCheck = (_ctx: DshHostContext): void => {
      // Type-level verification that DshHostContext and DshPluginHooks compile cleanly.
    };
    expect(typeof hooks.onPreStep).toBe("function");
    expect(typeof registerCheck).toBe("function");
  });
});
