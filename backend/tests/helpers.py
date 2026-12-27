"""Shared test helpers (no network)."""

import io
import json

import requests
from PIL import Image

SAMPLE_AOI = {
    "type": "Polygon",
    "coordinates": [[[88.30, 22.90], [88.31, 22.90], [88.31, 22.91], [88.30, 22.91], [88.30, 22.90]]],
}


def make_response(
    status: int, body: object | None = None, url: str = "https://example.test/api"
) -> requests.Response:
    """Build a real requests.Response so raise_for_status() behaves as in production."""
    r = requests.Response()
    r.status_code = status
    r.url = url
    r._content = json.dumps(body if body is not None else {}).encode()
    r.headers["Content-Type"] = "application/json"
    return r


def stats_interval(day: str, mean: float, std: float, sample_count: int, no_data: int) -> dict:
    """One daily interval in the Sentinel Hub Statistics API response shape."""
    return {
        "interval": {"from": f"{day}T00:00:00Z", "to": f"{day}T23:59:59Z"},
        "outputs": {
            "data": {
                "bands": {
                    "B0": {
                        "stats": {
                            "mean": mean,
                            "stDev": std,
                            "sampleCount": sample_count,
                            "noDataCount": no_data,
                        }
                    }
                }
            }
        },
    }


def scl_png(classes: list[int], transparent: int = 0) -> bytes:
    """PNG in the process_png_scl format: red = SCL/11, alpha 255 (plus optional no-data pixels)."""
    n = len(classes) + transparent
    img = Image.new("RGBA", (n, 1))
    px = [(round(c / 11 * 255), 0, 0, 255) for c in classes] + [(0, 0, 0, 0)] * transparent
    img.putdata(px)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def tiny_png_b64(color: tuple[int, int, int] = (60, 120, 60)) -> str:
    """A real 8×8 RGBA PNG, base64-encoded (for UI / PDF rendering tests)."""
    import base64

    img = Image.new("RGBA", (8, 8), (*color, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_mock_report(emergence_mean: float = 0.10, baseline_mean: float = 0.6, crop: str = "Paddy") -> dict:
    """Run get_report_bundle_for_ui() end to end with every network call mocked."""
    import base64
    import os
    from datetime import date
    from unittest.mock import patch

    from agents.tools import report_bundle

    png = tiny_png_b64()
    best = {
        "date": "2023-07-05",
        "cloud_cover": 5.0,
        "cloud_score": 0.05,
        "png_b64": png,
        "swir_png_b64": png,
        "llm_validation": {"is_valid": True, "confidence": 1.0},
        "quality": {"composite_score": 0.8, "quality_grade": "A", "cloud_clarity": 0.95},
    }
    alt = {**best, "date": "2023-07-15", "cloud_score": 0.2}
    sowing = {"data": [stats_interval("2023-07-05", 0.15, 0.05, 1000, 0)]}
    emergence = {
        "data": [
            stats_interval(d, emergence_mean, 0.05, 1000, 0)
            for d in ("2023-09-01", "2023-09-10", "2023-09-20")
        ]
    }
    hist = {"data": [stats_interval("2022-09-05", baseline_mean, 0.05, 1000, 0)]}

    def fake_range(aoi, a, b):
        if a.startswith("2023-07"):
            return sowing
        if a.startswith("2023-08"):
            return emergence
        return hist

    env = {"ENABLE_LLM_VALIDATION": "false", "ENABLE_AI_NARRATIVE": "false", "KERYOS_BASELINE_YEARS": "2"}
    with (
        patch.dict(os.environ, env),
        patch.object(report_bundle, "get_best3_truecolor_auto", return_value=[best, alt]),
        patch.object(report_bundle, "ndvi_stats_range", side_effect=fake_range),
        patch.object(report_bundle, "ndvi_stats_for_day", return_value=sowing),
        patch.object(report_bundle, "process_png_ndvi_color", return_value=base64.b64decode(png)),
        patch("agents.tools.crop_profiles.date") as fake_date,
    ):
        fake_date.today.return_value = date(2024, 1, 1)
        fake_date.fromisoformat = date.fromisoformat
        return report_bundle.get_report_bundle_for_ui(
            {"type": "Polygon", "coordinates": [[[88.3, 22.9], [88.31, 22.9], [88.31, 22.91], [88.3, 22.9]]]},
            "2023-07-01",
            "2023-07-31",
            crop_type=crop,
        )
