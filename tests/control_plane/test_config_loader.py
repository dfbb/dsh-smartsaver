from pathlib import Path
import pytest

from control_plane.config_loader.loader import ConfigError, load_config

SAMPLE_YAML = """
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
"""


def test_load_config_expands_env_and_separates_clef(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    env = {
        "DEEPSEEK_TOKEN": "ds-1",
        "CLAUDE_TOKEN": "cl-1",
        "GPT_TOKEN": "gp-1",
        "CLOUDFLARE_TOKEN": "cf-1",
        "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
    }
    loaded = load_config(cfg, env=env)
    assert loaded.decision_model.model_id == "clef"
    assert loaded.decision_model.base_url == "https://cf.example/ai/run/"
    assert loaded.decision_model.auth_token == "cf-1"
    assert loaded.decision_model.llm_type == "openai_response"
    assert loaded.raw_entries_count == 4

    action_keys = [(a.model_id, a.thinking) for a in loaded.execution_actions]
    assert len(action_keys) == 9
    assert ("clef", None) not in action_keys
    assert ("claude-opus-5-5", "none") in action_keys
    assert ("claude-opus-5-5", "max") in action_keys
    assert ("deepseek-flash", None) in action_keys
    assert ("gpt-6.2-sol", None) in action_keys

    assert (loaded.flash_anchor.model_id, loaded.flash_anchor.thinking) == ("deepseek-flash", None)
    assert loaded.flash_anchor.max_output_tokens == 393216
    assert (loaded.strong_anchor.model_id, loaded.strong_anchor.thinking) == ("claude-opus-5-5", "max")


def test_load_config_fails_fast_on_missing_env_var(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    with pytest.raises(ConfigError, match="CLOUDFLARE_TOKEN"):
        load_config(
            cfg,
            env={
                "DEEPSEEK_TOKEN": "x",
                "CLAUDE_TOKEN": "x",
                "GPT_TOKEN": "x",
                "CLOUDFLARE_AI_URL": "https://x",
            },
        )


def test_load_config_fails_on_unexpanded_placeholder_in_base_url(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    with pytest.raises(ConfigError, match="CLOUDFLARE_AI_URL"):
        load_config(
            cfg,
            env={
                "DEEPSEEK_TOKEN": "x",
                "CLAUDE_TOKEN": "x",
                "GPT_TOKEN": "x",
                "CLOUDFLARE_TOKEN": "cf-1",
            },
        )

    # Also fail if env value itself leaves an unexpanded ${...} placeholder
    with pytest.raises(ConfigError, match="unexpanded"):
        load_config(
            cfg,
            env={
                "DEEPSEEK_TOKEN": "x",
                "CLAUDE_TOKEN": "x",
                "GPT_TOKEN": "x",
                "CLOUDFLARE_AI_URL": "https://cf.example/${MISSING_PART}",
                "CLOUDFLARE_TOKEN": "cf-1",
            },
        )


def test_load_config_fails_on_missing_anchor(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")
    env = {
        "DEEPSEEK_TOKEN": "ds-1",
        "CLAUDE_TOKEN": "cl-1",
        "GPT_TOKEN": "gp-1",
        "CLOUDFLARE_TOKEN": "cf-1",
        "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
    }
    with pytest.raises(ConfigError, match="flash_anchor"):
        load_config(cfg, flash_anchor_key=("nonexistent-model", None), env=env)
    with pytest.raises(ConfigError, match="strong_anchor"):
        load_config(cfg, strong_anchor_key=("claude-opus-5-5", None), env=env)


def test_model_family_and_endpoint_family_derivation(tmp_path: Path):
    yaml_text = SAMPLE_YAML + """
- llm_model: kimi-3.1,glm-5.4,neon-pro
  llm_base_url: https://gateway.example.com/v1
  llm_auth_token: ${GW_TOKEN}
  llm_type: openai_completion
"""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml_text, encoding="utf-8")
    env = {
        "DEEPSEEK_TOKEN": "ds-1",
        "CLAUDE_TOKEN": "cl-1",
        "GPT_TOKEN": "gp-1",
        "CLOUDFLARE_TOKEN": "cf-1",
        "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        "GW_TOKEN": "gw-1",
    }
    loaded = load_config(cfg, env=env)
    by_key = {(a.model_id, a.thinking): a for a in loaded.execution_actions}

    # Same host sudocode.run must distinguish claude vs gpt model_family and endpoint_family
    claude_action = by_key[("claude-opus-5-5", "max")]
    gpt_action = by_key[("gpt-6.2-sol", None)]
    assert claude_action.model_family == "claude"
    assert claude_action.endpoint_family == "sudocode.run:anthropic_message"
    assert gpt_action.model_family == "gpt"
    assert gpt_action.endpoint_family == "sudocode.run:openai_completion"

    assert by_key[("deepseek-flash", None)].model_family == "deepseek"
    assert by_key[("deepseek-flash", None)].endpoint_family == "api.deepseek.com:openai_completion"
    assert by_key[("kimi-3.1", None)].model_family == "kimi"
    assert by_key[("glm-5.4", None)].model_family == "glm"
    assert by_key[("neon-pro", None)].model_family == "neon"
    assert by_key[("neon-pro", None)].endpoint_family == "gateway.example.com:openai_completion"


def test_repo_config_yaml_contains_no_hardcoded_account_id():
    import re

    raw = Path("docs/config.yaml").read_text(encoding="utf-8")
    assert "${CLOUDFLARE_AI_URL}" in raw and "${CLOUDFLARE_TOKEN}" in raw
    assert re.search(r"/accounts/[0-9a-fA-F]{32}/", raw) is None


def test_expand_env_rejects_whitespace_only_and_zero_secret_echo(tmp_path: Path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(SAMPLE_YAML, encoding="utf-8")

    # 1. Whitespace-only env var value must fail fast.
    with pytest.raises(ConfigError, match="CLOUDFLARE_TOKEN"):
        load_config(
            cfg,
            env={
                "DEEPSEEK_TOKEN": "ds-1",
                "CLAUDE_TOKEN": "cl-1",
                "GPT_TOKEN": "gp-1",
                "CLOUDFLARE_TOKEN": "   \t  ",
                "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
            },
        )

    # 2. Partial secret expansion + unexpanded placeholder must NOT echo secret in exception text.
    secret_cfg = tmp_path / "secret_config.yaml"
    secret_cfg.write_text(
        SAMPLE_YAML.replace("${CLOUDFLARE_AI_URL}", "https://cf.example/${SECRET_PART}/${MISSING_PART}"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unexpanded") as exc_info:
        load_config(
            secret_cfg,
            env={
                "DEEPSEEK_TOKEN": "ds-1",
                "CLAUDE_TOKEN": "cl-1",
                "GPT_TOKEN": "gp-1",
                "CLOUDFLARE_TOKEN": "cf-1",
                "SECRET_PART": "super-secret-value-never-leak",
                "MISSING_PART": "${UNEXPANDED_INNER}",
            },
        )
    assert "super-secret-value-never-leak" not in str(exc_info.value)

    # 3. Real repo docs/config.yaml loads cleanly with env dict.
    loaded_real = load_config(
        Path("docs/config.yaml"),
        env={
            "DEEPSEEK_TOKEN": "ds-real",
            "CLAUDE_TOKEN": "cl-real",
            "GPT_TOKEN": "gp-real",
            "CLOUDFLARE_TOKEN": "cf-real",
            "CLOUDFLARE_AI_URL": "https://cf.example/ai/run/",
        },
    )
    assert loaded_real.decision_model.model_id == "clef"
    assert loaded_real.decision_model.auth_token == "cf-real"
    assert len(loaded_real.execution_actions) == 9
