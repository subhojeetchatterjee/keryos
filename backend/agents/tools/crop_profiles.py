"""
Crop-specific timing and NDVI thresholds for prevented-sowing verification.

Why this exists: NDVI measured *during* the sowing window is low even for a crop that was
sown on time (seedlings take weeks to cover the soil). Evidence for or against sowing has
to come from the **emergence window**: the period after the sowing window closes in which a
sown crop would normally show a clear vegetation signal.

The offsets and thresholds below are heuristic defaults for Indian kharif / rabi crops at
Sentinel-2 20 m resolution, not calibrated values. They are surfaced in every report so a
reviewer can see exactly what was assumed. Tune them here (one place) once ground-truth
data is available.
"""

from datetime import date, timedelta
from typing import TypedDict


class CropProfile(TypedDict):
    label: str
    emergence_start_days: int  # days after the sowing window ends
    emergence_end_days: int
    emerged_ndvi: float  # pooled NDVI at/above this → crop clearly present
    not_emerged_ndvi: float  # pooled NDVI below this → no crop signal


CROP_PROFILES: dict[str, CropProfile] = {
    "paddy": {
        "label": "Paddy",
        "emergence_start_days": 30,
        "emergence_end_days": 75,
        "emerged_ndvi": 0.35,
        "not_emerged_ndvi": 0.20,
    },
    "wheat": {
        "label": "Wheat",
        "emergence_start_days": 30,
        "emergence_end_days": 60,
        "emerged_ndvi": 0.35,
        "not_emerged_ndvi": 0.20,
    },
    "cotton": {
        "label": "Cotton",
        "emergence_start_days": 40,
        "emergence_end_days": 80,
        "emerged_ndvi": 0.30,
        "not_emerged_ndvi": 0.18,
    },
}

DEFAULT_CROP = "paddy"


def get_crop_profile(crop_type: str) -> CropProfile:
    """Profile for a crop name (case-insensitive); unknown crops fall back to paddy."""
    return CROP_PROFILES.get((crop_type or "").strip().lower(), CROP_PROFILES[DEFAULT_CROP])


def emergence_window(sowing_end: str, crop_type: str, today: date | None = None) -> tuple[str, str] | None:
    """
    (from, to) ISO dates of the emergence window for a sowing window ending on sowing_end.

    The end is clamped to today. Returns None if the window has not started yet, i.e. it is
    too early in the season to observe emergence.
    """
    profile = get_crop_profile(crop_type)
    end = date.fromisoformat(sowing_end)
    start_d = end + timedelta(days=profile["emergence_start_days"])
    end_d = end + timedelta(days=profile["emergence_end_days"])
    today = today or date.today()
    if start_d > today:
        return None
    end_d = min(end_d, today)
    return start_d.isoformat(), end_d.isoformat()


def shift_years(iso_day: str, years: int) -> str:
    """Shift an ISO date by whole years (29 Feb → 28 Feb in non-leap years)."""
    d = date.fromisoformat(iso_day)
    try:
        return d.replace(year=d.year + years).isoformat()
    except ValueError:
        return d.replace(year=d.year + years, day=28).isoformat()
