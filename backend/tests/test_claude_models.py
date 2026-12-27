"""ADK report/verifier agents use Claude on the Anthropic API (skipped when google-adk is not installed)."""

import pytest

pytest.importorskip("google.adk")

from agents.subagents import claude_models  # noqa: E402


def test_defaults_are_anthropic_api_models(monkeypatch):
    monkeypatch.delenv("ADK_REPORT_MODEL", raising=False)
    llm = claude_models.claude_llm("ADK_REPORT_MODEL", claude_models.DEFAULT_REPORT_MODEL)
    assert llm.model == "anthropic/claude-opus-5-6"
    assert claude_models.DEFAULT_VERIFIER_MODEL == "anthropic/claude-haiku-5-5"
    assert "vertex" not in llm.model


def test_env_override_and_no_unsupported_params(monkeypatch):
    monkeypatch.setenv("ADK_VERIFIER_MODEL", "anthropic/claude-sonnet-5-6")
    llm = claude_models.claude_llm("ADK_VERIFIER_MODEL", claude_models.DEFAULT_VERIFIER_MODEL)
    assert llm.model == "anthropic/claude-sonnet-5-6"
    # Opus/Sonnet 5.6 reject sampling params and disabled thinking; LiteLLM would mangle extra_body.
    assert llm._additional_args == {"max_tokens": claude_models.MAX_OUTPUT_TOKENS}
