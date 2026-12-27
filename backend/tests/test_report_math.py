"""Pooled NDVI stats, confidence scoring, cloud fraction and the TTL cache."""

from unittest.mock import patch

import pytest

from agents.tools.api_cache import is_not_error_result, ttl_cached
from agents.tools.image_score import cloud_fraction_from_scl_png
from agents.tools.report_bundle import _compute_confidence, _compute_pooled_stats
from tests.helpers import scl_png, stats_interval

# ── Pooled stats ──────────────────────────────────────────────────────────────


def test_pooled_weights_by_valid_pixels_not_sample_count():
    agg = {
        "data": [
            stats_interval("2023-07-05", mean=0.6, std=0.0, sample_count=1000, no_data=0),  # clear
            stats_interval("2023-07-10", mean=0.1, std=0.0, sample_count=1000, no_data=600),  # 40 % valid
        ]
    }
    pooled = _compute_pooled_stats(agg)
    assert pooled is not None
    # weights 1000 vs 400 → (0.6*1000 + 0.1*400) / 1400
    assert pooled["mean"] == pytest.approx(0.4571, abs=1e-4)
    assert pooled["totalPixels"] == 1400
    assert pooled["passes"] == 2


def test_mostly_cloudy_day_is_not_a_pass():
    agg = {
        "data": [
            stats_interval("2023-07-05", mean=0.5, std=0.1, sample_count=1000, no_data=100),
            stats_interval("2023-07-10", mean=0.0, std=0.1, sample_count=1000, no_data=950),  # 5 % valid
        ]
    }
    pooled = _compute_pooled_stats(agg)
    assert pooled["passes"] == 1
    assert pooled["observations"] == 2
    assert pooled["mean"] == pytest.approx(0.5)  # cloudy day excluded from the pool
    assert pooled["low_coverage"] is False


def test_all_days_cloudy_falls_back_and_flags_low_coverage():
    agg = {"data": [stats_interval("2023-07-10", mean=0.2, std=0.0, sample_count=1000, no_data=900)]}
    pooled = _compute_pooled_stats(agg)
    assert pooled["passes"] == 0
    assert pooled["low_coverage"] is True
    assert pooled["mean"] == pytest.approx(0.2)


def test_pooled_std_combines_within_and_between_day_variance():
    agg = {
        "data": [
            stats_interval("2023-07-05", mean=0.2, std=0.1, sample_count=100, no_data=0),
            stats_interval("2023-07-10", mean=0.4, std=0.1, sample_count=100, no_data=0),
        ]
    }
    pooled = _compute_pooled_stats(agg)
    # var = mean(sd² + m²) − mean² = (0.05 + 0.17)/2 − 0.09 = 0.02
    assert pooled["stDev"] == pytest.approx(0.02**0.5, abs=1e-4)


def test_pooled_skips_nan_and_empty_and_returns_none_when_nothing_valid():
    agg = {
        "data": [
            stats_interval("2023-07-05", mean=float("nan"), std=0.0, sample_count=100, no_data=0),
            stats_interval("2023-07-06", mean=0.3, std=0.0, sample_count=100, no_data=100),
        ]
    }
    assert _compute_pooled_stats(agg) is None
    assert _compute_pooled_stats({"error": "x", "status": 500}) is None


def test_missing_no_data_count_treated_as_zero():
    interval = stats_interval("2023-07-05", mean=0.3, std=0.0, sample_count=50, no_data=0)
    del interval["outputs"]["data"]["bands"]["B0"]["stats"]["noDataCount"]
    pooled = _compute_pooled_stats({"data": [interval]})
    assert pooled["totalPixels"] == 50


# ── Confidence ────────────────────────────────────────────────────────────────


def test_confidence_weights_and_labels():
    pooled = {"passes": 5, "totalPixels": 100}
    c = _compute_confidence({"cloud_score": 0.0}, pooled, enable_llm=False)
    assert c["overall"] == pytest.approx(0.90)
    assert c["label"] == "High"

    c = _compute_confidence({"cloud_score": 0.5}, {"passes": 1, "totalPixels": 1}, enable_llm=False)
    assert c["overall"] == pytest.approx(0.5 * 0.55 + 0.2 * 0.35)
    assert c["label"] == "Low"


def test_confidence_ai_validation_blend():
    best = {"cloud_score": 0.0, "llm_validation": {"is_valid": True, "confidence": 0.8}}
    c = _compute_confidence(best, {"passes": 5, "totalPixels": 1}, enable_llm=True)
    assert c["overall"] == pytest.approx(0.90 * 0.9 + 0.1)
    assert c["ai_validated"] is True
    best["llm_validation"]["is_valid"] = False
    c = _compute_confidence(best, {"passes": 5, "totalPixels": 1}, enable_llm=True)
    assert c["overall"] == pytest.approx(0.90 * 0.9)


def test_confidence_without_pooled_stats():
    c = _compute_confidence({"cloud_score": 1.0}, None, enable_llm=False)
    assert c["overall"] == 0.0 and c["passes"] == 0


# ── Cloud fraction from SCL ───────────────────────────────────────────────────


def test_cloud_fraction_counts_cloud_classes_and_ignores_nodata():
    # 4 cloud-ish (1,3,8,9) + 1 cirrus (10) + 5 clear (4,5,6,7,2); 3 transparent pixels ignored
    png = scl_png([1, 3, 8, 9, 10, 4, 5, 6, 7, 2], transparent=3)
    assert cloud_fraction_from_scl_png(png) == pytest.approx(0.5)


def test_cloud_fraction_all_transparent_is_zero():
    assert cloud_fraction_from_scl_png(scl_png([], transparent=4)) == 0.0


# ── TTL cache ─────────────────────────────────────────────────────────────────


def test_ttl_cache_hit_expiry_and_should_cache():
    calls = []

    @ttl_cached(ttl_seconds=10, should_cache=is_not_error_result)
    def fn(x):
        calls.append(x)
        return {"error": "boom"} if x == "bad" else {"ok": x}

    fn("a")
    fn("a")
    assert calls == ["a"]
    fn("bad")
    fn("bad")
    assert calls == ["a", "bad", "bad"]

    with patch("agents.tools.api_cache.time.monotonic", return_value=1e12):
        fn("a")  # expired
    assert calls[-1] == "a" and len(calls) == 4


def test_ttl_cache_evicts_least_recently_used():
    calls = []

    @ttl_cached(ttl_seconds=100, max_entries=2)
    def fn(x):
        calls.append(x)
        return x

    fn(1)
    fn(2)
    fn(1)  # 1 is now most recent
    fn(3)  # evicts 2
    fn(1)
    fn(2)
    assert calls == [1, 2, 3, 2]
