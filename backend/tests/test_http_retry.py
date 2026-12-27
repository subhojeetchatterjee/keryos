"""Catalog / Statistics callers must retry 429 and 5xx through with_retry()."""

from unittest.mock import patch

import pytest

from agents.tools import sentinelhub_catalog, sentinelhub_stats
from tests.helpers import SAMPLE_AOI, make_response


@pytest.fixture(autouse=True)
def _no_sleep_no_token():
    with (
        patch("agents.tools.retry.time.sleep"),
        patch("agents.tools.sentinelhub_catalog.get_token", return_value="tok"),
        patch("agents.tools.sentinelhub_stats.get_token", return_value="tok"),
    ):
        yield


def test_catalog_retries_on_429_then_succeeds():
    body = {"features": [{"properties": {"datetime": "2023-07-05T05:00:00Z", "eo:cloud_cover": 12}}]}
    responses = [make_response(429), make_response(200, body)]
    with patch("agents.tools.sentinelhub_catalog.requests.post", side_effect=responses) as post:
        out = sentinelhub_catalog.find_candidates_s2l2a.__wrapped__(SAMPLE_AOI, "2023-07-01", "2023-07-31")
    assert post.call_count == 2
    assert out == [{"date": "2023-07-05", "cloud_cover": 12}]


def test_catalog_non_retryable_error_raises_runtime_error():
    with patch("agents.tools.sentinelhub_catalog.requests.post", return_value=make_response(400)) as post:
        with pytest.raises(RuntimeError, match="Catalog error 400"):
            sentinelhub_catalog.find_candidates_s2l2a.__wrapped__(SAMPLE_AOI, "2023-07-01", "2023-07-31")
    assert post.call_count == 1


def test_stats_range_retries_on_503_then_succeeds():
    responses = [make_response(503), make_response(200, {"data": []})]
    with patch("agents.tools.sentinelhub_stats.requests.post", side_effect=responses) as post:
        out = sentinelhub_stats.ndvi_stats_range.__wrapped__(SAMPLE_AOI, "2023-07-01", "2023-07-31")
    assert post.call_count == 2
    assert out == {"data": []}


def test_stats_range_soft_fails_after_exhausting_retries():
    with patch("agents.tools.sentinelhub_stats.requests.post", return_value=make_response(503)) as post:
        out = sentinelhub_stats.ndvi_stats_range.__wrapped__(SAMPLE_AOI, "2023-07-01", "2023-07-31")
    assert post.call_count == 3
    assert out["status"] == 503 and "error" in out


def test_stats_range_does_not_cache_errors():
    sentinelhub_stats.ndvi_stats_range.cache_clear()
    responses = [make_response(400), make_response(200, {"data": []})]
    with patch("agents.tools.sentinelhub_stats.requests.post", side_effect=responses) as post:
        first = sentinelhub_stats.ndvi_stats_range(SAMPLE_AOI, "2023-07-01", "2023-07-31")
        second = sentinelhub_stats.ndvi_stats_range(SAMPLE_AOI, "2023-07-01", "2023-07-31")
        third = sentinelhub_stats.ndvi_stats_range(SAMPLE_AOI, "2023-07-01", "2023-07-31")
    assert "error" in first
    assert second == third == {"data": []}
    assert post.call_count == 2  # error not cached; success cached


def test_stats_for_day_raises_on_error():
    with patch("agents.tools.sentinelhub_stats.requests.post", return_value=make_response(400)):
        with pytest.raises(RuntimeError, match="Statistics error 400"):
            sentinelhub_stats.ndvi_stats_for_day.__wrapped__(SAMPLE_AOI, "2023-07-05")


def test_ndvi_evalscript_masks_all_cloud_scl_classes():
    script = sentinelhub_stats.EVALSCRIPT_NDVI_SCL_MASK
    for cls in (1, 3, 8, 9, 10):
        assert f"s.SCL !== {cls}" in script
    assert "__SCL_MASK__" not in script


def test_token_refresh_is_single_flight(monkeypatch):
    """Eight threads with an expired token must trigger exactly one token request."""
    import threading
    import time as _time

    from agents.tools import cdse_auth

    monkeypatch.setenv("SH_CLIENT_ID", "id")
    monkeypatch.setenv("SH_CLIENT_SECRET", "secret")
    monkeypatch.setitem(cdse_auth._CACHE, "token", None)
    monkeypatch.setitem(cdse_auth._CACHE, "exp", 0)

    def slow_post(*_a, **_k):
        _time.sleep(0.05)
        return make_response(200, {"access_token": "T", "expires_in": 600})

    with patch("agents.tools.cdse_auth.requests.post", side_effect=slow_post) as post:
        results: list[str] = []
        threads = [threading.Thread(target=lambda: results.append(cdse_auth.get_token())) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert results == ["T"] * 8
    assert post.call_count == 1


def test_sh_request_with_retry_uses_shared_retry():
    from agents.tools.sentinel_hub import sh_request_with_retry

    responses = [make_response(429), make_response(200, {"ok": True})]
    with patch("agents.tools.sentinel_hub.requests.request", side_effect=responses) as req:
        r = sh_request_with_retry("GET", "https://example.test")
    assert r.json() == {"ok": True} and req.call_count == 2
