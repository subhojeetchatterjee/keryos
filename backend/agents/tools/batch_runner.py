"""
Batch verification of several claims (one uploaded feature = one claim).

Runs get_report_bundle_for_ui() for each claim one after another (Sentinel Hub quota is
shared, so no claim-level parallelism) and turns the results into summary rows + CSV.
Per-claim failures become error rows; they never abort the batch.

Feature properties recognised (all optional; sidebar values are the defaults):
  claim_id / id / name, crop_type / crop, sowing_start, sowing_end  (YYYY-MM-DD)
"""

import csv
import io
import logging
from collections.abc import Callable
from datetime import date
from typing import Any

from agents.tools.geojson_utils import validate_aoi
from agents.tools.report_bundle import get_report_bundle_for_ui

_log = logging.getLogger(__name__)

MAX_BATCH_CLAIMS = 10

CSV_COLUMNS = [
    "claim_id",
    "crop_type",
    "sowing_start",
    "sowing_end",
    "area_ha",
    "verdict",
    "strength",
    "emergence_window",
    "emergence_ndvi",
    "emergence_passes",
    "baseline_ndvi",
    "z_score",
    "sowing_window_ndvi",
    "confidence",
    "best_scene",
    "error",
]


def claim_params(feature: dict, default_crop: str, default_from: date, default_to: date) -> dict[str, Any]:
    """Crop and sowing window for one feature: its properties first, then the defaults."""
    props = feature.get("properties") or {}

    def _date(key: str, default: date) -> date:
        raw = props.get(key)
        if raw in (None, ""):
            return default
        try:
            return date.fromisoformat(str(raw)[:10])
        except ValueError as exc:
            raise ValueError(f"Property {key}={raw!r} is not a YYYY-MM-DD date.") from exc

    return {
        "claim_id": str(feature.get("id") or "claim"),
        "crop_type": str(props.get("crop_type") or props.get("crop") or default_crop),
        "date_from": _date("sowing_start", default_from),
        "date_to": _date("sowing_end", default_to),
    }


def summary_row(params: dict, report: dict | None, error: str = "") -> dict[str, Any]:
    """One CSV/table row for a claim (report may be None when the claim failed)."""
    row: dict[str, Any] = {
        "claim_id": params.get("claim_id", ""),
        "crop_type": params.get("crop_type", ""),
        "sowing_start": str(params.get("date_from", "")),
        "sowing_end": str(params.get("date_to", "")),
        **dict.fromkeys(CSV_COLUMNS[4:], ""),
        "error": error,
    }
    if not report:
        row["verdict"] = "ERROR"
        return row
    verdict = report.get("verdict") or {}
    baseline = report.get("baseline") or {}
    pooled = report.get("pooled_stats") or {}
    conf = report.get("confidence") or {}
    window = verdict.get("emergence_window")
    row.update(
        area_ha=(report.get("aoi_metadata") or {}).get("area_ha", ""),
        verdict=verdict.get("code", ""),
        strength=verdict.get("strength", ""),
        emergence_window=f"{window[0]}/{window[1]}" if window else "",
        emergence_ndvi=verdict.get("emergence_mean", ""),
        emergence_passes=verdict.get("emergence_passes", ""),
        baseline_ndvi=baseline.get("mean", ""),
        z_score=baseline.get("z_score", ""),
        sowing_window_ndvi=pooled.get("mean", ""),
        confidence=f"{conf.get('label', '')} {conf.get('overall', 0):.0%}" if conf else "",
        best_scene=report.get("best_date", ""),
    )
    return row


def run_batch(
    features: list[dict],
    default_crop: str,
    default_from: date,
    default_to: date,
    *,
    validate_dates: Callable[[date, date], str | None] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """
    Verify each feature as a separate claim. Returns rows (CSV_COLUMNS) plus a "report"
    key holding the full report dict, or None for failed claims.
    """
    if len(features) > MAX_BATCH_CLAIMS:
        raise ValueError(
            f"The file has {len(features)} field boundaries; a batch is limited to {MAX_BATCH_CLAIMS} "
            "to stay within the Sentinel Hub quota."
        )
    rows: list[dict[str, Any]] = []
    total = len(features)
    for i, feature in enumerate(features, 1):
        params: dict[str, Any] = {"claim_id": str(feature.get("id") or f"claim-{i}")}
        if on_progress:
            on_progress(i, total, params["claim_id"])
        try:
            params = claim_params(feature, default_crop, default_from, default_to)
            if validate_dates:
                err = validate_dates(params["date_from"], params["date_to"])
                if err:
                    raise ValueError(err)
            aoi = {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": feature["geometry"], "properties": {}}],
            }
            validate_aoi(aoi)
            report = get_report_bundle_for_ui(
                aoi_geojson=aoi,
                date_from=params["date_from"].isoformat(),
                date_to=params["date_to"].isoformat(),
                crop_type=params["crop_type"],
            )
            row = summary_row(params, report)
            row["report"] = report
        except Exception as exc:
            _log.warning("Batch claim %d/%d failed: %s", i, total, exc)
            row = summary_row(params, None, error=str(exc)[:300])
            row["report"] = None
        rows.append(row)
    return rows


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    """CSV text of the summary rows (the full report dicts are left out)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()
