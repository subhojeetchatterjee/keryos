"""Statistics API payload: resolution in degrees (bounds are WGS84) and inclusive day ranges."""

import math
from unittest.mock import patch

import pytest

from agents.tools import sentinelhub_stats
from tests.helpers import SAMPLE_AOI, make_response


def _square(lat: float, lon: float, side_km: float) -> dict:
    dlat = side_km / 111.32 / 2
    dlon = side_km / (111.32 * math.cos(math.radians(lat))) / 2
    ring = [
        [lon - dlon, lat - dlat],
        [lon + dlon, lat - dlat],
        [lon + dlon, lat + dlat],
        [lon - dlon, lat + dlat],
        [lon - dlon, lat - dlat],
    ]
    return {"type": "Polygon", "coordinates": [ring]}


def test_resolution_is_20m_in_degrees_for_a_field():
    geom = _square(22.95, 88.30, 1.0)
    assert sentinelhub_stats.stats_resolution_m(geom) == 20.0
    resx, resy = sentinelhub_stats.stats_resolution_deg(geom)
    assert resy == pytest.approx(20 / 111_320)
    assert resx == pytest.approx(20 / (111_320 * math.cos(math.radians(22.95))), rel=1e-3)
    assert resx < 0.001 and resy < 0.001  # degrees, never the metre value 20


def test_resolution_coarsens_to_fit_the_2500_px_limit():
    for side_km in (60, 100, 224):
        geom = _square(22.95, 88.30, side_km)
        metres = sentinelhub_stats.stats_resolution_m(geom)
        assert metres > 20
        width_m, height_m, _ = sentinelhub_stats._bbox_metres(geom)
        assert max(width_m, height_m) / metres <= sentinelhub_stats.STATS_MAX_PX + 1e-6


def test_time_range_includes_the_last_day():
    assert sentinelhub_stats._time_range("2023-07-01", "2023-07-31") == {
        "from": "2023-07-01T00:00:00Z",
        "to": "2023-08-01T00:00:00Z",
    }
    assert sentinelhub_stats._time_range("2023-12-31", "2023-12-31")["to"] == "2024-01-01T00:00:00Z"


@pytest.mark.parametrize("call", ["range", "day"])
def test_payload_sends_degrees_and_full_day(call):
    with (
        patch("agents.tools.sentinelhub_stats.get_token", return_value="tok"),
        patch(
            "agents.tools.sentinelhub_stats.requests.post", return_value=make_response(200, {"data": []})
        ) as post,
    ):
        if call == "range":
            sentinelhub_stats.ndvi_stats_range.__wrapped__(SAMPLE_AOI, "2023-07-01", "2023-07-31")
        else:
            sentinelhub_stats.ndvi_stats_for_day.__wrapped__(SAMPLE_AOI, "2023-07-31")
    agg = post.call_args.kwargs["json"]["aggregation"]
    assert agg["resx"] < 0.001 and agg["resy"] < 0.001
    assert agg["timeRange"]["to"] == "2023-08-01T00:00:00Z"
