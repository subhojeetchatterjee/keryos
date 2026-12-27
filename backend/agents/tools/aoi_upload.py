"""
Parse uploaded field boundaries (GeoJSON or KML) into claim features.

Stdlib only. Each returned feature is {"id": str, "geometry": Polygon|MultiPolygon,
"properties": dict}. Geometry is validated with validate_aoi() by the caller, not here.

KML safety: DOCTYPE / ENTITY declarations are rejected outright (no entity expansion),
and files over MAX_UPLOAD_BYTES are refused before parsing.
"""

import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

_log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_POLY_TYPES = ("Polygon", "MultiPolygon")


def parse_aoi_file(filename: str, data: bytes) -> list[dict[str, Any]]:
    """
    Parse a .geojson / .json / .kml upload into a list of polygon features.

    Raises ValueError (user-facing message) on unsupported type, oversize file,
    malformed content, or when no polygon is found.
    """
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File is too large ({len(data) / 1e6:.1f} MB). The limit is 5 MB.")
    name = (filename or "").lower()
    if name.endswith((".geojson", ".json")):
        features = _parse_geojson(data)
    elif name.endswith(".kml"):
        features = _parse_kml(data)
    else:
        raise ValueError("Unsupported file type. Upload a .geojson, .json or .kml file.")
    if not features:
        raise ValueError("No polygon found in the file. Field boundaries must be Polygon or MultiPolygon.")
    return features


def to_feature_collection(features: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Merge features into ONE AOI FeatureCollection (single-claim mode): one feature
    whose geometry is the Polygon, or a MultiPolygon of every uploaded polygon.
    """
    polys: list[Any] = []
    for f in features:
        g = f["geometry"]
        polys.extend([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"])
    geometry = (
        {"type": "Polygon", "coordinates": polys[0]}
        if len(polys) == 1
        else {"type": "MultiPolygon", "coordinates": polys}
    )
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": geometry, "properties": {}}],
    }


# ── GeoJSON ──────────────────────────────────────────────────────────────────


def _parse_geojson(data: bytes) -> list[dict[str, Any]]:
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"The file is not valid GeoJSON ({exc.__class__.__name__}).") from exc
    if not isinstance(obj, dict):
        raise ValueError("The file is not valid GeoJSON (expected a JSON object).")

    kind = obj.get("type")
    if kind == "FeatureCollection":
        raw = obj.get("features") or []
    elif kind == "Feature":
        raw = [obj]
    elif kind in _POLY_TYPES:
        raw = [{"type": "Feature", "geometry": obj, "properties": {}}]
    else:
        raise ValueError(
            f"Unsupported GeoJSON type {kind!r}. Expected a FeatureCollection, Feature or Polygon."
        )

    out: list[dict[str, Any]] = []
    for i, feat in enumerate(raw, 1):
        geom = (feat or {}).get("geometry") or {}
        if geom.get("type") not in _POLY_TYPES:
            continue
        props = feat.get("properties") or {}
        fid = props.get("claim_id") or props.get("id") or props.get("name") or feat.get("id") or f"claim-{i}"
        out.append({"id": str(fid), "geometry": geom, "properties": dict(props)})
    return out


# ── KML ──────────────────────────────────────────────────────────────────────


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_coords(text: str | None) -> list[list[float]]:
    pts: list[list[float]] = []
    for tok in (text or "").split():
        parts = tok.split(",")
        if len(parts) < 2:
            continue
        try:
            pts.append([float(parts[0]), float(parts[1])])
        except ValueError as exc:
            raise ValueError("KML contains a non-numeric coordinate.") from exc
    if pts and pts[0] != pts[-1]:
        pts.append(list(pts[0]))  # close the ring
    return pts


def _kml_polygon(poly_el: ET.Element) -> list[list[list[float]]] | None:
    outer: list[list[float]] = []
    holes: list[list[list[float]]] = []
    for el in poly_el.iter():
        tag = _strip_ns(el.tag)
        if tag in ("outerBoundaryIs", "innerBoundaryIs"):
            coords_el = next((c for c in el.iter() if _strip_ns(c.tag) == "coordinates"), None)
            ring = _parse_coords(coords_el.text if coords_el is not None else None)
            if tag == "outerBoundaryIs":
                outer = ring
            elif ring:
                holes.append(ring)
    return [outer, *holes] if outer else None


def _parse_kml(data: bytes) -> list[dict[str, Any]]:
    head = data[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise ValueError("KML files with DOCTYPE or ENTITY declarations are not accepted.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"The file is not valid KML ({exc}).") from exc

    out: list[dict[str, Any]] = []
    placemarks = [el for el in root.iter() if _strip_ns(el.tag) == "Placemark"]
    for i, pm in enumerate(placemarks, 1):
        polys = [p for p in (_kml_polygon(el) for el in pm.iter() if _strip_ns(el.tag) == "Polygon") if p]
        if not polys:
            continue
        name_el = next((c for c in pm if _strip_ns(c.tag) == "name"), None)
        name = (name_el.text or "").strip() if name_el is not None else ""
        props: dict[str, Any] = {"name": name} if name else {}
        for data_el in (el for el in pm.iter() if _strip_ns(el.tag) in ("Data", "SimpleData")):
            key = data_el.get("name")
            if not key:
                continue
            val_el = next((c for c in data_el if _strip_ns(c.tag) == "value"), None)
            val = val_el.text if val_el is not None else data_el.text
            props[key] = (val or "").strip()
        geometry = (
            {"type": "Polygon", "coordinates": polys[0]}
            if len(polys) == 1
            else {"type": "MultiPolygon", "coordinates": polys}
        )
        fid = props.get("claim_id") or name or f"claim-{i}"
        out.append({"id": re.sub(r"\s+", " ", str(fid)), "geometry": geometry, "properties": props})
    return out
