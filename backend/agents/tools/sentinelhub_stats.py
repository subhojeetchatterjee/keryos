import datetime as dt
import logging
import math

import requests

from agents.tools.api_cache import is_not_error_result, ttl_cached
from agents.tools.cdse_auth import get_token
from agents.tools.geojson_utils import bounds_latlon, extract_geometry
from agents.tools.image_score import CLOUD_SCL
from agents.tools.retry import with_retry

_log = logging.getLogger(__name__)

STATS_URL = "https://sh.dataspace.copernicus.eu/api/v1/statistics"

# Same SCL classes as the probe-phase cloud scoring (image_score.CLOUD_SCL), so the
# NDVI statistics mask exactly what the report says is masked.
_SCL_MASK_JS = " && ".join(f"s.SCL !== {c}" for c in sorted(CLOUD_SCL))

EVALSCRIPT_NDVI_SCL_MASK = (
    r"""
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B04", "B08", "SCL", "dataMask"] }],
    output: [
      { id: "data", bands: 1, sampleType: "FLOAT32" },
      { id: "dataMask", bands: 1 }
    ]
  };
}
function evaluatePixel(s) {
  let valid = (s.dataMask === 1 && __SCL_MASK__);
  if (!valid || (s.B08 + s.B04) === 0) { return { data: [0], dataMask: [0] }; }
  let ndvi = (s.B08 - s.B04) / (s.B08 + s.B04);
  return { data: [ndvi], dataMask: [1] };
}
"""
).replace("__SCL_MASK__", _SCL_MASK_JS)

_STATS_PAYLOAD_BASE: dict = {
    "calculations": {"default": {"statistics": {"default": {"percentiles": {"k": [10, 25, 50, 75, 90]}}}}}
}


# Sentinel-2 red/NIR are 10 m; 20 m matches the SCL cloud mask the NDVI is filtered with.
STATS_RESOLUTION_M = 20.0
# The Statistics API rejects requests whose bounding box is wider or taller than 2500 px
# ("width = 2550, calculated from resx, is larger than allowed 2500"). Aim a little below it.
STATS_MAX_PX = 2400
_M_PER_DEG_LAT = 111_320.0


def _bbox_metres(geom: dict) -> tuple[float, float, float]:
    """(width_m, height_m, cos(mid-latitude)) of the AOI's bounding box."""
    (south, west), (north, east) = bounds_latlon(geom)
    cos_lat = max(math.cos(math.radians((south + north) / 2.0)), 0.01)  # avoid blow-up at the poles
    return (east - west) * _M_PER_DEG_LAT * cos_lat, (north - south) * _M_PER_DEG_LAT, cos_lat


def stats_resolution_m(geom: dict) -> float:
    """
    Sampling resolution in metres: 20 m, coarsened only when the AOI's bounding box is larger
    than STATS_MAX_PX pixels at 20 m (about 48 km on a side).
    """
    width_m, height_m, _ = _bbox_metres(geom)
    return max(STATS_RESOLUTION_M, max(width_m, height_m) / STATS_MAX_PX)


def stats_resolution_deg(geom: dict, metres: float | None = None) -> tuple[float, float]:
    """
    (resx, resy) for the Statistics API, in degrees.

    The request bounds are a WGS84 geometry, and Sentinel Hub reads resx/resy in the units of the
    bounds CRS, i.e. degrees. Passing metres (e.g. 20) there means 20 degrees, which collapses the
    whole field into a single sample. Longitude degrees shrink with latitude, so resx uses the
    AOI's mid-latitude. `metres` defaults to stats_resolution_m(geom).
    """
    if metres is None:
        metres = stats_resolution_m(geom)
    _, _, cos_lat = _bbox_metres(geom)
    return metres / (_M_PER_DEG_LAT * cos_lat), metres / _M_PER_DEG_LAT


def _time_range(date_from: str, date_to: str) -> dict[str, str]:
    """
    Inclusive day range. The end is the next midnight: the API drops an interval shorter than
    P1D, so ending at 23:59:59 silently lost the last day (and every single-day request).
    """
    end = dt.date.fromisoformat(date_to) + dt.timedelta(days=1)
    return {"from": f"{date_from}T00:00:00Z", "to": f"{end.isoformat()}T00:00:00Z"}


def _aggregation(aoi_geojson: dict, date_from: str, date_to: str) -> dict:
    resx, resy = stats_resolution_deg(extract_geometry(aoi_geojson))
    return {
        "timeRange": _time_range(date_from, date_to),
        "aggregationInterval": {"of": "P1D"},
        "evalscript": EVALSCRIPT_NDVI_SCL_MASK,
        "resx": resx,
        "resy": resy,
    }


def _stats_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


@ttl_cached(ttl_seconds=600)
def ndvi_stats_for_day(aoi_geojson: dict, day: str) -> dict:
    """
    NDVI stats (cloud-masked) for one day over the AOI.
    day: 'YYYY-MM-DD'. Sampled at 20 m (coarser only for very large AOIs; see stats_resolution_m).
    """
    token = get_token()
    payload = {
        "input": {
            "bounds": {"geometry": extract_geometry(aoi_geojson)},
            "data": [{"type": "sentinel-2-l2a", "dataFilter": {"mosaickingOrder": "leastCC"}}],
        },
        "aggregation": _aggregation(aoi_geojson, day, day),
        **_STATS_PAYLOAD_BASE,
    }

    def _post() -> requests.Response:
        resp = requests.post(STATS_URL, headers=_stats_headers(token), json=payload, timeout=180)
        resp.raise_for_status()  # lets with_retry() retry 429 / 5xx
        return resp

    try:
        r = with_retry(_post)
    except requests.exceptions.HTTPError as exc:
        resp = exc.response
        status = resp.status_code if resp is not None else "?"
        text = resp.text if resp is not None else str(exc)
        raise RuntimeError(f"Statistics error {status}: {text}") from exc

    result: dict = r.json()
    _log.debug("Single-day stats: %d intervals returned for %s", len(result.get("data", [])), day)
    return result


@ttl_cached(ttl_seconds=600, should_cache=is_not_error_result)
def ndvi_stats_range(aoi_geojson: dict, date_from: str, date_to: str) -> dict:
    """
    NDVI stats (cloud-masked) for each day in the date range.
    Sampled at 20 m (coarser only for very large AOIs; see stats_resolution_m).
    Returns {"error": ..., "status": N} on non-200 (soft fail).
    """
    token = get_token()
    payload = {
        "input": {
            "bounds": {"geometry": extract_geometry(aoi_geojson)},
            "data": [{"type": "sentinel-2-l2a", "dataFilter": {"mosaickingOrder": "leastCC"}}],
        },
        "aggregation": _aggregation(aoi_geojson, date_from, date_to),
        **_STATS_PAYLOAD_BASE,
    }

    def _post() -> requests.Response:
        resp = requests.post(STATS_URL, headers=_stats_headers(token), json=payload, timeout=180)
        resp.raise_for_status()  # lets with_retry() retry 429 / 5xx
        return resp

    try:
        r = with_retry(_post)
    except requests.exceptions.HTTPError as exc:
        resp = exc.response
        status = resp.status_code if resp is not None else 0
        _log.warning("Stats range non-200: %s", status)
        return {"error": resp.text if resp is not None else str(exc), "status": status}
    except Exception as exc:
        _log.warning("Stats range request failed: %s", exc)
        return {"error": str(exc), "status": 0}

    result: dict = r.json()
    _log.debug(
        "Range stats: %d intervals returned for %s–%s", len(result.get("data", [])), date_from, date_to
    )
    return result
