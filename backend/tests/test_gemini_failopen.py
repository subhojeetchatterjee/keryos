"""Gemini callers: fail open, never put the API key in the URL."""

import logging
from unittest.mock import patch

import pytest

from agents.tools.image_validator_llm import validate_image_with_vertex_ai
from agents.tools.llm_narrative import generate_claim_narrative
from tests.helpers import make_response

FAKE_KEY = "sk-test-secret-123"


def _ok_body(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def test_validator_without_key_skips_network(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with patch("agents.tools.image_validator_llm.requests.post") as post:
        out = validate_image_with_vertex_ai("AAAA", "2023-07-05")
    post.assert_not_called()
    assert out["is_valid"] is True and out["confidence"] == 0.5


def test_validator_sends_key_in_header_not_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GEMINI_VALIDATOR_MODEL_ID", "m")
    body = _ok_body('{"is_valid": false, "reason": "cloud", "confidence": 0.9}')
    with patch(
        "agents.tools.image_validator_llm.requests.post", return_value=make_response(200, body)
    ) as post:
        out = validate_image_with_vertex_ai("AAAA", "2023-07-05")
    args, kwargs = post.call_args
    assert kwargs["headers"]["x-goog-api-key"] == FAKE_KEY
    assert "params" not in kwargs
    assert FAKE_KEY not in args[0]
    assert out["is_valid"] is False


def test_validator_error_fails_open_and_does_not_log_key(monkeypatch, caplog):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("GEMINI_VALIDATOR_MODEL_ID", "m")
    with (
        caplog.at_level(logging.DEBUG),
        patch("agents.tools.image_validator_llm.requests.post", return_value=make_response(500)),
    ):
        out = validate_image_with_vertex_ai("AAAA", "2023-07-05")
    assert out["is_valid"] is True
    assert FAKE_KEY not in caplog.text


@pytest.fixture
def narrative_kwargs() -> dict:
    return {
        "image_b64": "AAAA",
        "ndvi_stats": {"mean": 0.15},
        "best_date": "2023-07-05",
        "cloud_score": 0.1,
    }


def test_narrative_without_key_returns_fallback(monkeypatch, narrative_kwargs):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with patch("agents.tools.llm_narrative.requests.post") as post:
        out = generate_claim_narrative(**narrative_kwargs)
    post.assert_not_called()
    assert out.get("fallback") is True
