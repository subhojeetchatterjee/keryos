# agents/tools/pipeline.py
from __future__ import annotations

from typing import Any

from agents.tools.report_bundle import get_report_bundle_for_ui


def get_report_bundle(aoi_geojson: dict, date_from: str, date_to: str) -> dict[str, Any]:
    """
    Compact report for callers that only need the scenes and per-day NDVI:
    best date + best truecolor PNG (b64), alternative scenes, and NDVI stats for the best day.

    Thin wrapper over get_report_bundle_for_ui() so both paths share one pipeline.
    """
    report = get_report_bundle_for_ui(aoi_geojson, date_from, date_to)
    return {
        "date_from": date_from,
        "date_to": date_to,
        "best_date": report["best_date"],
        "best_image": report["best_image"],  # includes png_b64, cloud_score, etc.
        "alternatives": report["alternatives"],
        "ndvi_stats": report["ndvi_stats"],
    }
