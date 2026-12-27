import math
from typing import Any, cast


def extract_geometry(aoi_geojson: dict) -> dict[Any, Any]:
    """
    Normalize any GeoJSON input to a raw Geometry object.
    Handles: Geometry | Feature | FeatureCollection.
    Safe to call multiple times (idempotent).
    """
    if aoi_geojson is None:
        raise ValueError("AOI is None — draw a polygon on the map first.")

    geo_type = aoi_geojson.get("type", "")

    if geo_type == "FeatureCollection":
        features = aoi_geojson.get("features", [])
        if not features:
            raise ValueError("FeatureCollection has no features — draw a polygon first.")
        geom = features[0].get("geometry")
        if not geom:
            raise ValueError("FeatureCollection first feature has no geometry.")
        return cast(dict[Any, Any], geom)

    elif geo_type == "Feature":
        geom = aoi_geojson.get("geometry")
        if not geom:
            raise ValueError("Feature has no geometry.")
        return cast(dict[Any, Any], geom)

    elif geo_type in ("Polygon", "MultiPolygon"):
        return aoi_geojson

    elif geo_type in ("Point", "LineString", "MultiLineString", "MultiPoint"):
        raise ValueError(
            f"AOI must be a Polygon or MultiPolygon — got {geo_type!r}. "
            "Please draw a closed polygon on the map."
        )

    else:
        raise ValueError(
            f"Unrecognised GeoJSON type: {geo_type!r}. Expected Polygon, Feature, or FeatureCollection."
        )


def polygon_list(geom: dict) -> list[list[list[list[float]]]]:
    """
    Return the polygons of a Polygon / MultiPolygon geometry as a list of polygons, each a
    list of rings (outer ring first, then holes), each ring a list of [lon, lat] points.
    Raises ValueError on a malformed coordinate structure.
    """
    geo_type = geom.get("type")
    coords = geom.get("coordinates")
    polygons: list[Any] | None
    if geo_type == "Polygon":
        polygons = [coords]
    elif geo_type == "MultiPolygon":
        polygons = coords if isinstance(coords, list) else None
    else:
        raise ValueError(f"AOI must be a Polygon or MultiPolygon — got {geo_type!r}.")

    if not polygons:
        raise ValueError("AOI geometry has no coordinates — draw a polygon first.")
    for poly in polygons:
        if not isinstance(poly, list) or not poly:
            raise ValueError("AOI polygon has no rings — the GeoJSON coordinates are malformed.")
        for ring in poly:
            if not isinstance(ring, list) or len(ring) < 3:
                raise ValueError("AOI polygon ring needs at least 3 points — the GeoJSON is malformed.")
            for pt in ring:
                if (
                    not isinstance(pt, (list, tuple))
                    or len(pt) < 2
                    or not all(isinstance(v, (int, float)) for v in pt[:2])
                ):
                    raise ValueError("AOI contains a non-numeric coordinate — the GeoJSON is malformed.")
    return cast(list[list[list[list[float]]]], polygons)


def bounds_latlon(geom: dict) -> list[list[float]]:
    """[[south, west], [north, east]] of a Polygon / MultiPolygon (folium bounds order)."""
    pts = [pt for poly in polygon_list(geom) for ring in poly for pt in ring]
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


def _shoelace_area_deg2(ring: list[list[float]]) -> float:
    """Signed area of a coordinate ring in degrees² using the Shoelace formula."""
    n = len(ring)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += ring[i][0] * ring[j][1]
        area -= ring[j][0] * ring[i][1]
    return abs(area) / 2.0


def _ring_area_km2(ring: list[list[float]]) -> float:
    lats = [c[1] for c in ring]
    center_lat = (min(lats) + max(lats)) / 2.0
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(center_lat))
    return _shoelace_area_deg2(ring) * km_per_deg_lat * km_per_deg_lon


def estimate_area_km2(geom: dict) -> float:
    """
    Rough AOI area in km² using the Shoelace formula scaled by a mid-latitude factor.
    Handles Polygon and MultiPolygon (outer rings minus holes).
    Accurate to ±5 % for small polygons; good enough for validation.
    """
    try:
        polygons = polygon_list(geom)
    except ValueError:
        return 0.0
    total = 0.0
    for poly in polygons:
        outer, holes = poly[0], poly[1:]
        total += _ring_area_km2(outer) - sum(_ring_area_km2(h) for h in holes)
    return max(0.0, total)


def validate_aoi(aoi_geojson: dict) -> dict:
    """
    Extract and validate an AOI geometry (Polygon or MultiPolygon).

    Raises ValueError with a specific user-facing message if:
    - The coordinate structure is malformed
    - Coordinates are outside WGS84 bounds
    - AOI is too small (< 0.01 km²) — likely a mis-click
    - AOI is too large (> 50 000 km²) — would exceed API limits

    Returns the raw Geometry dict on success.
    """
    geom = extract_geometry(aoi_geojson)

    # Validate structure + coordinate ranges (every ring of every polygon)
    for poly in polygon_list(geom):
        for ring in poly:
            for pt in ring:
                lon, lat = pt[0], pt[1]
                if not (-180.0 <= lon <= 180.0):
                    raise ValueError(
                        f"Longitude {lon:.4f} is out of range (−180 … 180). "
                        "Re-draw the polygon within valid map bounds."
                    )
                if not (-90.0 <= lat <= 90.0):
                    raise ValueError(
                        f"Latitude {lat:.4f} is out of range (−90 … 90). "
                        "Re-draw the polygon within valid map bounds."
                    )

    # Validate area
    area = estimate_area_km2(geom)
    if area < 0.01:
        raise ValueError(
            f"AOI is too small ({area:.4f} km²). "
            "The polygon must cover at least 0.01 km² (≈ 1 hectare) "
            "for Sentinel-2 to return meaningful data. "
            "Try zooming in and drawing a larger polygon."
        )
    if area > 50_000:
        raise ValueError(
            f"AOI is too large ({area:,.0f} km²). "
            "Please limit your area of interest to 50 000 km² or less "
            "to stay within Sentinel Hub API limits."
        )

    return geom
