"""AOI validation: Polygon, MultiPolygon, malformed input."""

import pytest

from agents.tools.geojson_utils import estimate_area_km2, extract_geometry, validate_aoi

# ~1.1 km × 1.0 km square near Hooghly
SQUARE = [[88.30, 22.90], [88.31, 22.90], [88.31, 22.91], [88.30, 22.91], [88.30, 22.90]]
SQUARE_2 = [[88.40, 22.90], [88.41, 22.90], [88.41, 22.91], [88.40, 22.91], [88.40, 22.90]]
HOLE = [[88.302, 22.902], [88.305, 22.902], [88.305, 22.905], [88.302, 22.905], [88.302, 22.902]]


def _fc(geom: dict) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": geom, "properties": {}}],
    }


def test_polygon_area_is_about_one_km2():
    area = estimate_area_km2({"type": "Polygon", "coordinates": [SQUARE]})
    assert 1.0 < area < 1.3


def test_multipolygon_area_sums_parts():
    one = estimate_area_km2({"type": "Polygon", "coordinates": [SQUARE]})
    two = estimate_area_km2({"type": "MultiPolygon", "coordinates": [[SQUARE], [SQUARE_2]]})
    assert two == pytest.approx(2 * one, rel=1e-3)


def test_holes_are_subtracted():
    full = estimate_area_km2({"type": "Polygon", "coordinates": [SQUARE]})
    holed = estimate_area_km2({"type": "Polygon", "coordinates": [SQUARE, HOLE]})
    assert holed < full


def test_validate_accepts_multipolygon_feature_collection():
    geom = validate_aoi(_fc({"type": "MultiPolygon", "coordinates": [[SQUARE], [SQUARE_2]]}))
    assert geom["type"] == "MultiPolygon"


@pytest.mark.parametrize(
    "geom",
    [
        {"type": "Polygon", "coordinates": []},
        {"type": "Polygon", "coordinates": [[[88.3, 22.9], [88.31, 22.9]]]},
        {"type": "Polygon", "coordinates": [[["a", "b"], [1, 2], [3, 4], [1, 2]]]},
        {"type": "MultiPolygon", "coordinates": [[]]},
    ],
)
def test_malformed_geometry_raises_value_error(geom):
    with pytest.raises(ValueError):
        validate_aoi(_fc(geom))


def test_out_of_range_and_size_limits():
    bad = [[200.0, 22.9], [200.1, 22.9], [200.1, 23.0], [200.0, 22.9]]
    with pytest.raises(ValueError, match="Longitude"):
        validate_aoi({"type": "Polygon", "coordinates": [bad]})
    tiny = [[88.3, 22.9], [88.3001, 22.9], [88.3001, 22.9001], [88.3, 22.9]]
    with pytest.raises(ValueError, match="too small"):
        validate_aoi({"type": "Polygon", "coordinates": [tiny]})
    huge = [[70.0, 10.0], [90.0, 10.0], [90.0, 30.0], [70.0, 30.0], [70.0, 10.0]]
    with pytest.raises(ValueError, match="too large"):
        validate_aoi({"type": "Polygon", "coordinates": [huge]})


def test_extract_geometry_rejects_points():
    with pytest.raises(ValueError, match="Polygon"):
        extract_geometry({"type": "Point", "coordinates": [88.3, 22.9]})
