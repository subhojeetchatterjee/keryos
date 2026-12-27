"""Crop profiles, emergence window, baseline and the deterministic verdict."""

from datetime import date

import pytest

from agents.tools.claim_verdict import (
    CONTRADICTED,
    INCONCLUSIVE,
    SUPPORTED,
    compute_baseline,
    compute_verdict,
    ndvi_timeseries,
)
from agents.tools.crop_profiles import emergence_window, get_crop_profile, shift_years
from tests.helpers import build_mock_report, stats_interval

PADDY = get_crop_profile("Paddy")
WINDOW = ("2023-08-30", "2023-10-14")


def _pooled(mean: float, passes: int = 4, low_coverage: bool = False) -> dict:
    return {"mean": mean, "stDev": 0.05, "passes": passes, "totalPixels": 1000, "low_coverage": low_coverage}


# ── Crop profiles / windows ───────────────────────────────────────────────────


def test_profile_lookup_is_case_insensitive_with_paddy_fallback():
    assert get_crop_profile("WHEAT")["label"] == "Wheat"
    assert get_crop_profile("sugarcane")["label"] == "Paddy"


def test_emergence_window_offsets_and_clamping():
    assert emergence_window("2023-07-31", "paddy", today=date(2024, 1, 1)) == WINDOW
    # window partly in the future → end clamped to today
    assert emergence_window("2023-07-31", "paddy", today=date(2023, 9, 15)) == ("2023-08-30", "2023-09-15")
    # window not started → None
    assert emergence_window("2023-07-31", "paddy", today=date(2023, 8, 15)) is None


def test_shift_years_handles_leap_day():
    assert shift_years("2024-02-29", -1) == "2023-02-28"
    assert shift_years("2023-08-30", -3) == "2020-08-30"


# ── Baseline ──────────────────────────────────────────────────────────────────


def test_baseline_mean_std_anomaly_and_z():
    per_year = [
        {"year": 2022, "mean": 0.50, "passes": 3},
        {"year": 2021, "mean": 0.60, "passes": 2},
        {"year": 2020, "mean": None, "passes": 0},
    ]
    b = compute_baseline(per_year, current_mean=0.15)
    assert b["years"] == [2022, 2021]
    assert b["mean"] == pytest.approx(0.55)
    assert b["std"] == pytest.approx(0.0707, abs=1e-4)
    assert b["anomaly"] == pytest.approx(-0.40)
    assert b["z_score"] == pytest.approx(-5.66, abs=0.01)


def test_baseline_none_when_no_usable_year_and_no_z_with_one_year():
    assert compute_baseline([{"year": 2022, "mean": None, "passes": 0}], 0.1) is None
    b = compute_baseline([{"year": 2022, "mean": 0.5, "passes": 2}], 0.1)
    assert b["std"] is None and b["z_score"] is None


# ── Verdict ───────────────────────────────────────────────────────────────────


def test_verdict_contradicted_when_crop_emerged():
    v = compute_verdict(_pooled(0.55), None, PADDY, WINDOW)
    assert v["code"] == CONTRADICTED and v["strength"] == "strong"


def test_verdict_supported_strong_with_anomalous_baseline():
    baseline = compute_baseline(
        [{"year": 2022, "mean": 0.55, "passes": 3}, {"year": 2021, "mean": 0.6, "passes": 3}], 0.12
    )
    v = compute_verdict(_pooled(0.12), baseline, PADDY, WINDOW)
    assert v["code"] == SUPPORTED and v["strength"] == "strong"
    assert v["baseline_mean"] == pytest.approx(0.575)


def test_verdict_supported_weak_with_few_passes_and_no_baseline():
    v = compute_verdict(_pooled(0.12, passes=1), None, PADDY, WINDOW)
    assert v["code"] == SUPPORTED and v["strength"] == "weak"


def test_verdict_inconclusive_when_land_always_bare():
    baseline = compute_baseline([{"year": 2022, "mean": 0.10, "passes": 3}], 0.12)
    v = compute_verdict(_pooled(0.12), baseline, PADDY, WINDOW)
    assert v["code"] == INCONCLUSIVE
    assert "not normally be cropped" in " ".join(v["reasons"])


def test_verdict_inconclusive_borderline_no_data_and_too_early():
    assert compute_verdict(_pooled(0.27), None, PADDY, WINDOW)["code"] == INCONCLUSIVE
    assert compute_verdict(None, None, PADDY, WINDOW)["code"] == INCONCLUSIVE
    early = compute_verdict(None, None, PADDY, None)
    assert early["code"] == INCONCLUSIVE and "not started" in early["reasons"][0]


def test_verdict_low_coverage_is_not_strong():
    v = compute_verdict(_pooled(0.6, passes=0, low_coverage=True), None, PADDY, WINDOW)
    assert v["code"] == CONTRADICTED and v["strength"] == "moderate"


# ── Time series ───────────────────────────────────────────────────────────────


def test_ndvi_timeseries_sorted_valid_days_only():
    agg = {
        "data": [
            stats_interval("2023-07-10", 0.3, 0.1, 100, 50),
            stats_interval("2023-07-05", 0.2, 0.1, 100, 0),
            stats_interval("2023-07-07", float("nan"), 0.0, 100, 0),
            stats_interval("2023-07-08", 0.4, 0.1, 100, 100),
        ]
    }
    ts = ndvi_timeseries(agg)
    assert [r["date"] for r in ts] == ["2023-07-05", "2023-07-10"]
    assert ts[1]["valid_fraction"] == 0.5
    assert ndvi_timeseries(None) == [] and ndvi_timeseries({"error": "x"}) == []


# ── Pipeline integration (all network mocked) ─────────────────────────────────


def test_report_bundle_end_to_end_with_mocks():
    from agents.tools import report_bundle

    report = build_mock_report()
    v = report["verdict"]
    assert v["code"] == SUPPORTED
    assert v["strength"] == "strong"
    assert report["emergence"]["window"] == list(WINDOW)
    assert report["baseline"]["years"] == [2022, 2021]
    assert len(report["ndvi_timeseries"]["emergence"]) == 3
    assert report["ndvi_interpretation"]["claim_signal"] == v["claim_signal"]
    md = report["processing_metadata"]
    assert md["pipeline_parameters"]["probe_top_n"] == report_bundle.SCENE_SEARCH_PARAMS["probe_top_n"]
    assert not any("Claude" in s or "Vertex" in s for s in md["pipeline_steps"])


def test_report_bundle_contradicted_when_crop_emerged():
    assert build_mock_report(emergence_mean=0.6)["verdict"]["code"] == CONTRADICTED
