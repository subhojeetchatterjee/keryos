"""
Build the ADK pipeline's analysis_spec from the user's message (no LLM).

Accepted input: a JSON object with any of
  aoi_geojson (Polygon / MultiPolygon / Feature / FeatureCollection), date_start, date_end,
  crop_type, region_label
or a bare GeoJSON geometry / Feature / FeatureCollection. Anything missing falls back to the
sample Hooghly AOI and July 2023 sowing window; ``used_defaults`` lists which fields did.
"""

import json
import re
from datetime import date
from typing import Any

from agents.tools.geojson_utils import validate_aoi

DEFAULT_AOI: dict[str, Any] = {
    "type": "Polygon",
    "coordinates": [[[88.20, 22.85], [88.45, 22.85], [88.45, 23.05], [88.20, 23.05], [88.20, 22.85]]],
}
DEFAULTS: dict[str, Any] = {
    "aoi_geojson": DEFAULT_AOI,
    "date_start": "2023-07-01",
    "date_end": "2023-07-31",
    "crop_type": "paddy",
    "region_label": "Hooghly (sample AOI)",
}
_GEOJSON_TYPES = ("Polygon", "MultiPolygon", "Feature", "FeatureCollection")


def _extract_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    for candidate in (text, *re.findall(r"\{[\s\S]*\}", text)):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def build_analysis_spec(user_text: str) -> dict[str, Any]:
    """
    analysis_spec dict for the ADK pipeline. Invalid values are reported in ``questions``
    with ``needs_clarification`` set, and replaced by defaults so the pipeline can still run.
    """
    obj = _extract_json(user_text) or {}
    if obj.get("type") in _GEOJSON_TYPES:
        obj = {"aoi_geojson": obj}

    spec: dict[str, Any] = {}
    used_defaults: list[str] = []
    questions: list[str] = []
    for key, default in DEFAULTS.items():
        value = obj.get(key)
        if value in (None, ""):
            spec[key] = default
            used_defaults.append(key)
        else:
            spec[key] = value

    if isinstance(spec["aoi_geojson"], str):
        try:
            spec["aoi_geojson"] = json.loads(spec["aoi_geojson"])
        except json.JSONDecodeError:
            questions.append("aoi_geojson is not valid JSON; using the sample AOI.")
            spec["aoi_geojson"] = DEFAULT_AOI
    try:
        validate_aoi(spec["aoi_geojson"])
    except (ValueError, AttributeError) as exc:
        questions.append(f"AOI rejected ({exc}); using the sample AOI.")
        spec["aoi_geojson"] = DEFAULT_AOI

    for key in ("date_start", "date_end"):
        try:
            spec[key] = date.fromisoformat(str(spec[key])[:10]).isoformat()
        except ValueError:
            questions.append(f"{key}={spec[key]!r} is not YYYY-MM-DD; using {DEFAULTS[key]}.")
            spec[key] = DEFAULTS[key]
    if spec["date_start"] > spec["date_end"]:
        questions.append("date_start is after date_end; using the default sowing window.")
        spec["date_start"], spec["date_end"] = DEFAULTS["date_start"], DEFAULTS["date_end"]

    spec["crop_type"] = str(spec["crop_type"]).lower()
    return {
        "objective": "claim",
        "hazard_type": "prevented_sowing",
        **spec,
        "requested_outputs": ["ndvi_timeseries", "emergence_verdict", "evidence_pack"],
        "used_defaults": used_defaults,
        "needs_clarification": bool(questions),
        "questions": questions,
    }
