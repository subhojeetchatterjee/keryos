"""ADK intake: user message → analysis_spec (no ADK import needed)."""

import json

from agents.tools.intake_spec import DEFAULT_AOI, build_analysis_spec

SQUARE = [[88.30, 22.90], [88.31, 22.90], [88.31, 22.91], [88.30, 22.91], [88.30, 22.90]]


def test_empty_message_uses_all_defaults():
    spec = build_analysis_spec("")
    assert spec["aoi_geojson"] == DEFAULT_AOI
    assert set(spec["used_defaults"]) == {
        "aoi_geojson",
        "date_start",
        "date_end",
        "crop_type",
        "region_label",
    }
    assert spec["needs_clarification"] is False


def test_json_spec_inside_prose_is_used():
    msg = "Please check this claim: " + json.dumps(
        {
            "aoi_geojson": {"type": "Polygon", "coordinates": [SQUARE]},
            "date_start": "2024-06-15",
            "date_end": "2024-07-15",
            "crop_type": "Cotton",
        }
    )
    spec = build_analysis_spec(msg)
    assert spec["aoi_geojson"]["coordinates"] == [SQUARE]
    assert (spec["date_start"], spec["date_end"], spec["crop_type"]) == ("2024-06-15", "2024-07-15", "cotton")
    assert spec["used_defaults"] == ["region_label"]


def test_bare_geojson_message():
    spec = build_analysis_spec(json.dumps({"type": "Polygon", "coordinates": [SQUARE]}))
    assert spec["aoi_geojson"]["type"] == "Polygon" and "aoi_geojson" not in spec["used_defaults"]


def test_invalid_values_fall_back_with_questions():
    bad = {
        "aoi_geojson": {"type": "Polygon", "coordinates": [[[1, 2]]]},
        "date_start": "July",
        "date_end": "2023-01-01",
    }
    spec = build_analysis_spec(json.dumps(bad))
    assert spec["needs_clarification"] is True
    assert spec["aoi_geojson"] == DEFAULT_AOI
    assert spec["date_start"] == "2023-07-01" and spec["date_end"] == "2023-07-31"
    assert len(spec["questions"]) >= 2
