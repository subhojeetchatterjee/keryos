"""AOI upload parsing (GeoJSON / KML) and the batch runner."""

import json
from datetime import date
from unittest.mock import patch

import pytest

from agents.tools.aoi_upload import MAX_UPLOAD_BYTES, parse_aoi_file, to_feature_collection
from agents.tools.batch_runner import CSV_COLUMNS, claim_params, rows_to_csv, run_batch
from agents.tools.geojson_utils import validate_aoi

SQUARE = [[88.30, 22.90], [88.31, 22.90], [88.31, 22.91], [88.30, 22.91], [88.30, 22.90]]
SQUARE_2 = [[88.40, 22.90], [88.41, 22.90], [88.41, 22.91], [88.40, 22.91], [88.40, 22.90]]


def _fc(*features: dict) -> bytes:
    return json.dumps({"type": "FeatureCollection", "features": list(features)}).encode()


def _feat(coords, **props) -> dict:
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [coords]}, "properties": props}


KML = b"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
  <Placemark><name>Field A</name>
    <ExtendedData><Data name="crop_type"><value>wheat</value></Data></ExtendedData>
    <Polygon><outerBoundaryIs><LinearRing><coordinates>
      88.30,22.90,0 88.31,22.90,0 88.31,22.91,0 88.30,22.91,0
    </coordinates></LinearRing></outerBoundaryIs></Polygon>
  </Placemark>
  <Placemark><name>Pin</name><Point><coordinates>88.3,22.9</coordinates></Point></Placemark>
</Document></kml>"""


# ── Upload parsing ────────────────────────────────────────────────────────────


def test_geojson_feature_collection_skips_non_polygons():
    point = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [88.3, 22.9]}, "properties": {}}
    feats = parse_aoi_file("f.geojson", _fc(_feat(SQUARE, claim_id="C-1"), point, _feat(SQUARE_2)))
    assert [f["id"] for f in feats] == ["C-1", "claim-3"]


def test_bare_polygon_geojson_and_bom():
    data = "\ufeff" + json.dumps({"type": "Polygon", "coordinates": [SQUARE]})
    feats = parse_aoi_file("x.json", data.encode("utf-8"))
    assert feats[0]["geometry"]["type"] == "Polygon"


def test_kml_placemarks_names_and_extended_data():
    feats = parse_aoi_file("fields.kml", KML)
    assert len(feats) == 1
    f = feats[0]
    assert f["id"] == "Field A"
    assert f["properties"]["crop_type"] == "wheat"
    ring = f["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]  # closed automatically
    validate_aoi({"type": "Feature", "geometry": f["geometry"]})


@pytest.mark.parametrize(
    ("name", "data", "match"),
    [
        ("a.shp", b"x", "Unsupported file type"),
        ("a.geojson", b"{not json", "not valid GeoJSON"),
        ("a.geojson", _fc(), "No polygon"),
        ("a.kml", b"<kml><Placemark>", "not valid KML"),
        ("a.kml", b'<!DOCTYPE kml [<!ENTITY a "x">]><kml/>', "DOCTYPE"),
        ("a.geojson", b" " * (MAX_UPLOAD_BYTES + 1), "too large"),
    ],
)
def test_upload_rejections(name, data, match):
    with pytest.raises(ValueError, match=match):
        parse_aoi_file(name, data)


def test_to_feature_collection_merges_into_multipolygon():
    feats = parse_aoi_file("f.geojson", _fc(_feat(SQUARE), _feat(SQUARE_2)))
    fc = to_feature_collection(feats)
    geom = fc["features"][0]["geometry"]
    assert geom["type"] == "MultiPolygon" and len(geom["coordinates"]) == 2
    validate_aoi(fc)
    single = to_feature_collection(feats[:1])
    assert single["features"][0]["geometry"]["type"] == "Polygon"


# ── Batch runner ──────────────────────────────────────────────────────────────


def test_claim_params_properties_override_defaults():
    feat = {"id": "C-9", "properties": {"crop": "Cotton", "sowing_start": "2023-06-01"}}
    p = claim_params(feat, "Paddy", date(2023, 7, 1), date(2023, 7, 31))
    assert p == {
        "claim_id": "C-9",
        "crop_type": "Cotton",
        "date_from": date(2023, 6, 1),
        "date_to": date(2023, 7, 31),
    }
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        claim_params({"properties": {"sowing_end": "July"}}, "Paddy", date(2023, 7, 1), date(2023, 7, 31))


def test_run_batch_isolates_failures_and_builds_csv():
    feats = parse_aoi_file(
        "f.geojson",
        _fc(
            _feat(SQUARE, claim_id="ok"),
            _feat(SQUARE_2, claim_id="bad-date", sowing_end="2023-06-01"),
            _feat(SQUARE, claim_id="api-error"),
        ),
    )
    fake_report = {
        "verdict": {"code": "CLAIM_SUPPORTED", "strength": "strong", "emergence_mean": 0.1},
        "aoi_metadata": {"area_ha": 120.0},
        "confidence": {"label": "High", "overall": 0.8},
        "best_date": "2023-07-05",
    }
    calls = []

    def fake_bundle(**kw):
        calls.append(kw)
        if len(calls) == 2:
            raise RuntimeError("Catalog error 503")
        return fake_report

    def validate_dates(a, b):
        return "End date must be after start date." if b < a else None

    progress = []
    with patch("agents.tools.batch_runner.get_report_bundle_for_ui", side_effect=fake_bundle):
        rows = run_batch(
            feats,
            "Paddy",
            date(2023, 7, 1),
            date(2023, 7, 31),
            validate_dates=validate_dates,
            on_progress=lambda i, n, cid: progress.append((i, n, cid)),
        )
    assert [r["verdict"] for r in rows] == ["CLAIM_SUPPORTED", "ERROR", "ERROR"]
    assert "End date" in rows[1]["error"] and "503" in rows[2]["error"]
    assert calls[0]["crop_type"] == "Paddy" and calls[0]["date_to"] == "2023-07-31"
    assert progress == [(1, 3, "ok"), (2, 3, "bad-date"), (3, 3, "api-error")]

    csv_text = rows_to_csv(rows)
    header, first = csv_text.splitlines()[:2]
    assert header.split(",") == CSV_COLUMNS
    assert first.startswith("ok,Paddy,2023-07-01,2023-07-31,120.0,CLAIM_SUPPORTED,strong")
    assert "report" not in header


def test_run_batch_rejects_too_many_claims():
    feats = [{"id": str(i), "geometry": {"type": "Polygon", "coordinates": [SQUARE]}} for i in range(11)]
    with pytest.raises(ValueError, match="limited to 10"):
        run_batch(feats, "Paddy", date(2023, 7, 1), date(2023, 7, 31))
