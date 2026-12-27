"""
Claude models for the ADK LLM agents, called on the Anthropic API through LiteLLM.

Auth: LiteLLM reads ANTHROPIC_API_KEY from the environment (backend/.env).
Override either model with ADK_REPORT_MODEL / ADK_VERIFIER_MODEL (a LiteLLM model string,
e.g. "anthropic/claude-sonnet-5-6").
"""

import logging

from google.adk.models.lite_llm import LiteLlm

from agents.tools.env_config import get_env

_log = logging.getLogger(__name__)

DEFAULT_REPORT_MODEL = "anthropic/claude-opus-5-6"
DEFAULT_VERIFIER_MODEL = "anthropic/claude-haiku-5-5"

# Room for the JSON report plus the model's (always-on) adaptive thinking.
MAX_OUTPUT_TOKENS = 16_000

# A LiteLLM release that doesn't know a model ID prices it as free (so budgets stop working).
# Register the new ID with its predecessor's entry only when it is missing.
_PREDECESSOR = {
    "claude-opus-5-6": "claude-opus-5-5",
    "claude-sonnet-5-6": "claude-sonnet-5-5",
}

# Not sent: the API's server-side refusal `fallbacks` parameter. LiteLLM treats a `fallbacks`
# kwarg as its own model-fallback list (and fails on "default"), and passes `extra_body` through
# as a literal body field, which the API rejects. A refused report leaves final_report without
# the required keys, and the VerifierAgent lists that as an issue.


def _register_if_unknown(model_id: str) -> None:
    try:
        import litellm

        if model_id in litellm.model_cost or model_id not in _PREDECESSOR:
            return
        base = litellm.model_cost.get(_PREDECESSOR[model_id])
        if base:
            litellm.register_model({model_id: dict(base)})
            _log.info("Registered %s in LiteLLM using %s's entry", model_id, _PREDECESSOR[model_id])
    except Exception as exc:  # never block agent construction on this
        _log.warning("Could not register %s with LiteLLM: %s", model_id, exc)


def claude_llm(env_var: str, default: str) -> LiteLlm:
    """LiteLlm wrapper for the configured Claude model."""
    model = get_env(env_var) or default
    model_id = model.split("/", 1)[-1]
    _register_if_unknown(model_id)
    return LiteLlm(model=model, max_tokens=MAX_OUTPUT_TOKENS)
