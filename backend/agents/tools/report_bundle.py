import hashlib
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from agents.tools.best_images import FULL_FETCH_WORKERS, get_best3_truecolor_auto
from agents.tools.claim_verdict import compute_baseline, compute_verdict, ndvi_timeseries
from agents.tools.crop_profiles import emergence_window, get_crop_profile, shift_years
from agents.tools.geojson_utils import extract_geometry
from agents.tools.image_score import CLOUD_SCL, HARD_REJECT_THRESHOLDS, QUALITY_WEIGHTS
from agents.tools.sentinelhub_process import process_png_ndvi_color
from agents.tools.sentinelhub_stats import ndvi_stats_for_day, ndvi_stats_range, stats_resolution_m
from agents.tools.stats_utils import extract_interval_stats, safe_extract_stats

_log = logging.getLogger(__name__)

_KERYOS_VERSION = "0.1"

# Scene-search parameters: passed to get_best3_truecolor_auto() AND embedded in the
# report's reproducibility metadata, so the two can never disagree.
SCENE_SEARCH_PARAMS: dict[str, int] = {
    "max_cloud": 90,
    "catalog_limit": 100,
    "probe_px": 128,
    "full_px": 512,
    "probe_top_n": 12,
}

# Overall confidence = cloud_clarity·w + temporal_coverage·w, then blended with AI validation.
CONFIDENCE_WEIGHTS: dict[str, float] = {
    "cloud_clarity": 0.55,
    "temporal_coverage": 0.35,
    "ai_validation": 0.10,
}
FULL_TEMPORAL_COVERAGE_PASSES = 5  # this many clear passes = 100 % temporal coverage
NDVI_HEALTHY_THRESHOLD = 0.40
NDVI_MODERATE_THRESHOLD = 0.20

# Sentinel-2 L2A archive start; baseline years before this are skipped.
_S2_L2A_FIRST_YEAR = 2017


# ── Internal helpers ───────────────────────────────────────────────────────────


# A daily interval counts as a usable satellite pass only if at least this fraction of
# its pixels survived the SCL cloud mask.
MIN_PASS_VALID_FRACTION = 0.30


def _compute_pooled_stats(aggregated_stats: dict) -> dict[Any, Any] | None:
    """
    Weighted mean and pooled stDev across the valid daily intervals.

    Weights are the *valid* pixel counts (sampleCount − noDataCount), so a mostly-masked
    (cloudy) day does not count as much as a clear one. Only intervals where at least
    MIN_PASS_VALID_FRACTION of pixels are valid count as passes and are pooled; if none
    qualify, every interval with any valid pixel is pooled and ``low_coverage`` is True.

    Returns {"mean", "stDev", "passes", "observations", "totalPixels", "low_coverage"} or None.
    """

    # (mean, stDev, valid_pixels, valid_fraction)
    observations: list[tuple[float, float, float, float]] = []
    for interval in aggregated_stats.get("data", []):
        s = extract_interval_stats(interval)
        if s is None:
            continue
        try:
            total = float(s.get("sampleCount", 0))
            no_data = float(s.get("noDataCount", 0) or 0)
            n_valid = total - no_data
            m_raw = s.get("mean", "nan")
            m = float(m_raw) if m_raw is not None else float("nan")
            if math.isnan(m) or n_valid <= 0 or total <= 0:
                continue
            sd_raw = s.get("stDev", s.get("std", 0))
            sd = float(sd_raw) if sd_raw is not None else 0.0
            if math.isnan(sd):
                sd = 0.0
            observations.append((m, sd, n_valid, n_valid / total))
        except (TypeError, ValueError, KeyError):
            continue

    if not observations:
        return None

    passes = [o for o in observations if o[3] >= MIN_PASS_VALID_FRACTION]
    pooled = passes or observations

    N = sum(n for _, _, n, _ in pooled)
    wt_mean = sum(m * n for m, _, n, _ in pooled) / N
    wt_second = sum((sd**2 + m**2) * n for m, sd, n, _ in pooled) / N
    wt_std = math.sqrt(max(0.0, wt_second - wt_mean**2))
    return {
        "mean": round(wt_mean, 4),
        "stDev": round(wt_std, 4),
        "passes": len(passes),
        "observations": len(observations),
        "totalPixels": int(N),
        "low_coverage": not passes,
    }


def _baseline_years() -> int:
    """Number of previous seasons used as the NDVI baseline (KERYOS_BASELINE_YEARS, 0–5, default 3)."""
    try:
        return max(0, min(5, int(os.environ.get("KERYOS_BASELINE_YEARS", "3"))))
    except ValueError:
        return 3


def _emergence_evidence(
    aoi_geojson: dict, date_to: str, crop_type: str
) -> tuple[tuple[str, str] | None, dict | None, dict | None, dict | None]:
    """
    Fetch NDVI for the crop's emergence window and the same window in previous seasons.

    Returns (window, emergence_range_stats, emergence_pooled, baseline). Fails soft: any API
    error leaves the affected part as None so the verdict degrades to INCONCLUSIVE.
    """
    window = emergence_window(date_to, crop_type)
    if window is None:
        return None, None, None, None

    n_years = _baseline_years()
    prior: list[tuple[int, str, str]] = []
    for k in range(1, n_years + 1):
        start, end = shift_years(window[0], -k), shift_years(window[1], -k)
        if int(start[:4]) >= _S2_L2A_FIRST_YEAR:
            prior.append((int(start[:4]), start, end))

    with ThreadPoolExecutor(max_workers=1 + len(prior)) as pool:
        current_f = pool.submit(ndvi_stats_range, aoi_geojson, window[0], window[1])
        prior_f = [(year, pool.submit(ndvi_stats_range, aoi_geojson, a, b)) for year, a, b in prior]

        current: dict | None = None
        try:
            current = current_f.result()
        except Exception as exc:
            _log.warning("Emergence-window stats failed: %s", exc)
        per_year: list[dict] = []
        for year, fut in prior_f:
            try:
                pooled_y = _compute_pooled_stats(fut.result())
            except Exception as exc:
                _log.warning("Baseline stats for %d failed: %s", year, exc)
                pooled_y = None
            per_year.append(
                {
                    "year": year,
                    "mean": pooled_y["mean"] if pooled_y and pooled_y["passes"] > 0 else None,
                    "passes": pooled_y["passes"] if pooled_y else 0,
                }
            )

    if current and "error" in current:
        _log.warning("Emergence-window stats error: %s", str(current.get("status")))
        current = None
    emergence_pooled = _compute_pooled_stats(current) if current else None
    baseline = compute_baseline(per_year, emergence_pooled["mean"] if emergence_pooled else None)
    return window, current, emergence_pooled, baseline


def _ndvi_overlay(
    aoi_geojson: dict, window: tuple[str, str] | None, best_date: str, full_px: int
) -> dict | None:
    """
    Colour NDVI overlay for the results map: the emergence window (least-cloudy mosaic)
    when it exists, otherwise the best sowing-window scene. Fails soft (None).
    """
    import base64

    from agents.tools.geojson_utils import bounds_latlon, extract_geometry

    date_from, date_to = window if window else (best_date, best_date)
    label = f"NDVI · emergence window {date_from} – {date_to}" if window else f"NDVI · best scene {best_date}"
    try:
        png = process_png_ndvi_color(aoi_geojson, date_from, date_to, size_px=full_px)
        return {
            "png_b64": base64.b64encode(png).decode("ascii"),
            "bounds": bounds_latlon(extract_geometry(aoi_geojson)),
            "label": label,
        }
    except Exception as exc:
        _log.warning("NDVI overlay fetch failed: %s", exc)
        return None


def _aoi_metadata(aoi_geojson: dict, aoi_hash: str) -> dict:
    """Extract area, centroid, and vertex count from an AOI GeoJSON."""
    try:
        from agents.tools.geojson_utils import estimate_area_km2, extract_geometry, polygon_list

        geom = extract_geometry(aoi_geojson)
        area_km2 = estimate_area_km2(geom)
        outer_rings = [poly[0] for poly in polygon_list(geom)]
        coords = [pt for ring in outer_rings for pt in ring]
        vertex_count = sum(max(0, len(ring) - 1) for ring in outer_rings)
        lats = [c[1] for c in coords if len(c) >= 2]
        lons = [c[0] for c in coords if len(c) >= 2]
        centroid = {
            "lat": round((min(lats) + max(lats)) / 2, 5),
            "lon": round((min(lons) + max(lons)) / 2, 5),
        }
        return {
            "area_km2": round(area_km2, 4),
            "area_ha": round(area_km2 * 100, 2),
            "vertex_count": vertex_count,
            "centroid": centroid,
            "aoi_hash": aoi_hash,
        }
    except Exception as exc:
        _log.debug("AOI metadata extraction failed: %s", exc)
        return {
            "area_km2": None,
            "area_ha": None,
            "vertex_count": None,
            "centroid": None,
            "aoi_hash": aoi_hash,
        }


def _interpret_ndvi(mean: float) -> dict:
    """Map a composite NDVI mean to a health label, class, claim signal, and recommendation."""
    if mean >= NDVI_HEALTHY_THRESHOLD:
        return {
            "health_label": "Healthy Vegetation",
            "health_class": "healthy",
            "claim_signal": "Crop emergence evident — active vegetation growth detected in spectral data",
            "recommendation": (
                "Satellite evidence does not support a prevented-sowing claim. "
                "Field verification is recommended to confirm crop status."
            ),
        }
    if mean >= NDVI_MODERATE_THRESHOLD:
        return {
            "health_label": "Moderate Stress / Sparse Cover",
            "health_class": "moderate",
            "claim_signal": "Borderline vegetation signal — partial or stressed crop cover detected",
            "recommendation": (
                "Inconclusive spectral evidence. Field verification is required to "
                "determine actual sowing outcome before claim adjudication."
            ),
        }
    return {
        "health_label": "Severe Stress / Bare Soil",
        "health_class": "stressed",
        "claim_signal": "No crop emergence detected — bare or heavily stressed land surface",
        "recommendation": (
            "Satellite evidence is consistent with a prevented-sowing scenario. "
            "Claim is supported by spectral analysis subject to field confirmation."
        ),
    }


def _compute_confidence(best: dict, pooled_stats: dict | None, enable_llm: bool) -> dict:
    """
    Compute an overall confidence score from cloud clarity, temporal coverage,
    and optional AI validation.
    """
    cloud_score = best.get("cloud_score", 1.0)
    cloud_clarity = round(max(0.0, 1.0 - cloud_score), 3)

    passes = pooled_stats["passes"] if pooled_stats else 0
    total_pixels = pooled_stats["totalPixels"] if pooled_stats else 0
    temporal_coverage = round(min(1.0, passes / FULL_TEMPORAL_COVERAGE_PASSES), 3)

    llm_val = best.get("llm_validation") or {}
    ai_validated: bool | None = llm_val.get("is_valid") if enable_llm else None
    ai_confidence_raw = llm_val.get("confidence") if enable_llm else None
    ai_confidence = round(float(ai_confidence_raw), 3) if ai_confidence_raw is not None else None

    w = CONFIDENCE_WEIGHTS
    overall = cloud_clarity * w["cloud_clarity"] + temporal_coverage * w["temporal_coverage"]
    if ai_validated is not None:
        overall = overall * (1.0 - w["ai_validation"]) + (w["ai_validation"] if ai_validated else 0.0)
    overall = round(min(1.0, max(0.0, overall)), 3)

    if overall >= 0.70:
        label = "High"
    elif overall >= 0.40:
        label = "Medium"
    else:
        label = "Low"

    return {
        "overall": overall,
        "label": label,
        "cloud_clarity": cloud_clarity,
        "temporal_coverage": temporal_coverage,
        "passes": passes,
        "total_pixels": total_pixels,
        "ai_validated": ai_validated,
        "ai_confidence": ai_confidence,
    }


# ── Public API ─────────────────────────────────────────────────────────────────


def get_report_bundle_for_ui(
    aoi_geojson: dict,
    date_from: str,
    date_to: str,
    crop_type: str = "paddy",
) -> dict:
    """
    Full pipeline with optional LLM enhancements (feature-flagged).

    Returns a structured report dict containing:
    - All original fields (best_date, best_image, alternatives, ndvi_stats,
      aggregated_stats, pooled_stats, ai_narrative) — unchanged for UI compatibility
    - New structured fields: aoi_metadata, ndvi_interpretation, confidence,
      technical_summary, processing_metadata, generated_at
    """
    enable_llm = os.environ.get("ENABLE_LLM_VALIDATION", "false").lower() == "true"
    enable_narrative = os.environ.get("ENABLE_AI_NARRATIVE", "false").lower() == "true"

    generated_at = datetime.now(UTC).isoformat()
    aoi_hash = hashlib.md5(json.dumps(aoi_geojson, sort_keys=True).encode()).hexdigest()[:8]
    _log.info(
        "Pipeline start | AOI hash=%s date=%s–%s crop=%s llm=%s narrative=%s",
        aoi_hash,
        date_from,
        date_to,
        crop_type,
        enable_llm,
        enable_narrative,
    )

    # ── 1. Scene discovery & image ranking ────────────────────────────────────
    images = get_best3_truecolor_auto(
        aoi_geojson=aoi_geojson,
        date_from=date_from,
        date_to=date_to,
        **SCENE_SEARCH_PARAMS,
        enable_llm_validation=enable_llm,
    )

    if not images:
        raise RuntimeError("No satellite scenes found. Widen date range or increase cloud tolerance.")

    best = images[0]
    _log.info("Best scene: %s cloud_score=%.1f%%", best["date"], best["cloud_score"] * 100)

    # ── 2. NDVI computation ────────────────────────────────────────────────────
    aggregated_stats = ndvi_stats_range(aoi_geojson, date_from, date_to)

    stats: dict | None = None
    for interval_data in aggregated_stats.get("data", []):
        if interval_data.get("interval", {}).get("from", "").startswith(best["date"]):
            stats = {"data": [interval_data], "status": "OK"}
            break
    if stats is None:
        _log.debug("Best date %s not in aggregated range; fetching per-day stats", best["date"])
        stats = ndvi_stats_for_day(aoi_geojson, best["date"])

    # ── 3. Report assembly — compute all deterministic fields first ───────────
    pooled_stats = _compute_pooled_stats(aggregated_stats)
    _log.info("Pooled stats: %s", pooled_stats)

    aoi_meta = _aoi_metadata(aoi_geojson, aoi_hash)
    acquisition_dates = [img["date"] for img in images]

    ndvi_interp: dict = {}
    if pooled_stats and pooled_stats.get("mean") is not None:
        ndvi_interp = _interpret_ndvi(pooled_stats["mean"])
    elif (sd := safe_extract_stats(stats)) and sd.get("mean") is not None:
        ndvi_interp = _interpret_ndvi(float(sd["mean"]))

    confidence = _compute_confidence(best, pooled_stats, enable_llm)

    # ── 3b. Emergence window + historical baseline → deterministic verdict ────
    profile = get_crop_profile(crop_type)
    try:
        window, emergence_stats, emergence_pooled, baseline = _emergence_evidence(
            aoi_geojson, date_to, crop_type
        )
    except Exception as exc:
        _log.warning("Emergence evidence failed: %s", exc)
        window = emergence_window(date_to, crop_type)
        emergence_stats, emergence_pooled, baseline = None, None, None
    verdict = compute_verdict(emergence_pooled, baseline, profile, window)
    ndvi_overlay = _ndvi_overlay(aoi_geojson, window, best["date"], SCENE_SEARCH_PARAMS["full_px"])
    _log.info("Verdict: %s (%s)", verdict["code"], verdict["strength"])
    if ndvi_interp:
        # The sowing-window NDVI only describes field condition; the claim signal and
        # recommendation come from the emergence-window verdict.
        ndvi_interp["claim_signal"] = verdict["claim_signal"]
        ndvi_interp["recommendation"] = verdict["recommendation"]

    # ── 4. AI narrative (optional) — called last so it has full context ───────
    ai_assessment: dict = {}
    ai_narrative = ""
    if enable_narrative:
        try:
            from agents.tools.llm_narrative import generate_claim_narrative

            stats_data = safe_extract_stats(stats) or {}
            extra_imgs = [img["png_b64"] for img in images[1:] if img.get("png_b64")]
            ai_assessment = generate_claim_narrative(
                best["png_b64"],
                stats_data,
                best["date"],
                best["cloud_score"],
                extra_images_b64=extra_imgs,
                pooled_stats=pooled_stats,
                ndvi_interpretation=ndvi_interp,
                confidence=confidence,
                aoi_metadata=aoi_meta,
                crop_type=crop_type,
                date_from=date_from,
                date_to=date_to,
                acquisition_dates=acquisition_dates,
                cloud_cover=best.get("cloud_cover"),
                ai_validated=(best.get("llm_validation", {}).get("is_valid") if enable_llm else None),
                verdict=verdict,
            )
            ai_narrative = ai_assessment.get("executive_summary", "")
        except Exception as exc:
            _log.warning("Narrative generation failed: %s", exc)

    sp = SCENE_SEARCH_PARAMS
    stats_res_m = round(stats_resolution_m(extract_geometry(aoi_geojson)), 1)
    probe_workers = min(sp["probe_top_n"], int(os.environ.get("SH_PROBE_WORKERS", "6")))
    scl_classes_str = ",".join(str(c) for c in sorted(CLOUD_SCL))
    quality_weights_str = " + ".join(f"{k.split('_')[0]} {v:.0%}" for k, v in QUALITY_WEIGHTS.items())
    confidence_weights_str = " + ".join(f"{k.split('_')[0]} {v:.0%}" for k, v in CONFIDENCE_WEIGHTS.items())

    return {
        # ── Existing fields (UI-compatible, unchanged) ──────────────────────
        "date_from": date_from,
        "date_to": date_to,
        "crop_type": crop_type,
        "best_date": best["date"],
        "best_image": best,
        "alternatives": images[1:] if len(images) > 1 else [],
        "ndvi_stats": stats,
        "aggregated_stats": aggregated_stats,
        "pooled_stats": pooled_stats,
        "ai_narrative": ai_narrative,
        "ai_assessment": ai_assessment,
        # ── Claim verdict (emergence window + baseline) ─────────────────────
        "verdict": verdict,
        "crop_profile": dict(profile),
        "emergence": {
            "window": list(window) if window else None,
            "pooled_stats": emergence_pooled,
        },
        "baseline": baseline,
        "ndvi_overlay": ndvi_overlay,
        "ndvi_timeseries": {
            "sowing": ndvi_timeseries(aggregated_stats),
            "emergence": ndvi_timeseries(emergence_stats),
        },
        # ── New structured fields ────────────────────────────────────────────
        "generated_at": generated_at,
        "aoi_metadata": aoi_meta,
        "acquisition_dates": acquisition_dates,
        "ndvi_interpretation": ndvi_interp,
        "confidence": confidence,
        "technical_summary": {
            "data_source": "Copernicus Sentinel-2 L2A (processed via Sentinel Hub)",
            "statistics_method": (
                "Valid-pixel weighted pooled mean + pooled stDev across clear daily intervals"
            ),
            "spatial_resolution_m": stats_res_m,
            "band_formula": "NDVI = (NIR − RED) / (NIR + RED)",
            "cloud_masking": f"Scene Classification Layer (SCL) — classes {scl_classes_str} excluded",
            "image_validation": "Brightness threshold + optional Gemini (Google AI Studio)",
            "scenes_evaluated": len(images),
            "best_scene_cloud_score": round(best["cloud_score"], 4),
            "best_scene_cloud_cover": best.get("cloud_cover"),
        },
        "processing_metadata": {
            "keryos_version": _KERYOS_VERSION,
            "generated_at": generated_at,
            "enable_llm_validation": enable_llm,
            "enable_ai_narrative": enable_narrative,
            "aoi_hash": aoi_hash,
            # ── Reproducibility: all parameters that determine this output ──
            "pipeline_parameters": {
                "catalog_max_cloud_pct": sp["max_cloud"],
                "catalog_limit": sp["catalog_limit"],
                "probe_px": sp["probe_px"],
                "full_px": sp["full_px"],
                "probe_top_n": sp["probe_top_n"],
                "ndvi_resx_m": stats_res_m,
                "ndvi_resy_m": stats_res_m,
                "ndvi_percentiles": [10, 25, 50, 75, 90],
                "probe_workers": probe_workers,
                "full_fetch_workers": FULL_FETCH_WORKERS,
                "min_pass_valid_fraction": MIN_PASS_VALID_FRACTION,
            },
            "quality_thresholds": dict(HARD_REJECT_THRESHOLDS),
            "scoring_weights": dict(QUALITY_WEIGHTS),
            "confidence_weights": dict(CONFIDENCE_WEIGHTS),
            "ndvi_classification": {
                "healthy_threshold": NDVI_HEALTHY_THRESHOLD,
                "moderate_threshold": NDVI_MODERATE_THRESHOLD,
                "formula": "NDVI = (B08 − B04) / (B08 + B04)",
                "cloud_mask_scl_classes": sorted(CLOUD_SCL),
                "statistics_api_resolution_m": stats_res_m,
            },
            "pipeline_steps": [
                "AOI validation (coordinate bounds + area check)",
                f"Scene discovery (Sentinel Hub Catalog API, max_cloud < {sp['max_cloud']}%)",
                f"SCL cloud scoring — parallel probe phase "
                f"({sp['probe_px']}×{sp['probe_px']} px, {probe_workers} workers)",
                "Sort candidates by cloud_score ascending",
                f"Full-resolution truecolour fetch "
                f"({sp['full_px']}×{sp['full_px']} px, {FULL_FETCH_WORKERS} workers)",
                f"Brightness gate (mean luminance ≥ {HARD_REJECT_THRESHOLDS['min_brightness']:g})",
                "Image quality analysis (brightness, contrast, saturation, GRI, entropy)",
                f"Composite quality scoring ({quality_weights_str})",
                "Hard-reject filter (cloud/dark/sat/nodata thresholds)",
                *(["Gemini image validation (Google AI Studio)"] if enable_llm else []),
                f"SWIR false-colour fetch ({sp['full_px']}×{sp['full_px']} px)",
                "Sort scenes by composite_score descending",
                f"NDVI statistics — daily range (Statistics API, {stats_res_m:g} m/px, P1D intervals)",
                "Per-date NDVI extraction for best scene",
                f"Pooled composite statistics (valid-pixel weighted mean + pooled stDev; "
                f"pass = ≥ {MIN_PASS_VALID_FRACTION:.0%} clear pixels)",
                f"NDVI health classification (thresholds: {NDVI_HEALTHY_THRESHOLD:.2f} / "
                f"{NDVI_MODERATE_THRESHOLD:.2f})",
                f"Confidence scoring ({confidence_weights_str})",
                f"Emergence-window NDVI ({profile['label']}: +{profile['emergence_start_days']}–"
                f"{profile['emergence_end_days']} days after sowing window)",
                f"Historical baseline (same window, previous {_baseline_years()} seasons)",
                f"Deterministic verdict (emerged ≥ {profile['emerged_ndvi']:.2f}, "
                f"not emerged < {profile['not_emerged_ndvi']:.2f})",
                *(["Gemini narrative generation (Google AI Studio)"] if enable_narrative else []),
                "Report assembly + metadata embedding",
            ],
        },
    }
