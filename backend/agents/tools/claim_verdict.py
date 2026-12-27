"""
Deterministic prevented-sowing verdict.

Inputs are already-computed numbers (no I/O):
  * pooled NDVI for the crop's emergence window (after the sowing window closed)
  * a historical baseline: the same window in previous years
  * the crop profile thresholds (agents/tools/crop_profiles.py)

Output codes match the ADK ReportAgent schema: CLAIM_SUPPORTED, CLAIM_CONTRADICTED, INCONCLUSIVE.
"""

import math
import statistics
from typing import Any

from agents.tools.crop_profiles import CropProfile
from agents.tools.stats_utils import extract_interval_stats

SUPPORTED = "CLAIM_SUPPORTED"
CONTRADICTED = "CLAIM_CONTRADICTED"
INCONCLUSIVE = "INCONCLUSIVE"

_LABELS = {
    SUPPORTED: "Claim supported",
    CONTRADICTED: "Claim contradicted",
    INCONCLUSIVE: "Inconclusive",
}

# A crop "normally grows here" if the historical emergence-window NDVI reached the
# emerged threshold; the anomaly is "significant" beyond this many standard deviations.
_SIGNIFICANT_Z = 1.5
_MIN_STRONG_PASSES = 3


def ndvi_timeseries(aggregated_stats: dict | None) -> list[dict[str, Any]]:
    """Per-day [{date, mean, valid_fraction}] from a Statistics API range response (valid days only)."""
    out: list[dict[str, Any]] = []
    for interval in (aggregated_stats or {}).get("data", []) or []:
        s = extract_interval_stats(interval)
        if not s:
            continue
        try:
            mean = float(s.get("mean"))  # type: ignore[arg-type]
            total = float(s.get("sampleCount", 0))
            valid = total - float(s.get("noDataCount", 0) or 0)
        except (TypeError, ValueError):
            continue
        if math.isnan(mean) or total <= 0 or valid <= 0:
            continue
        day = str((interval.get("interval") or {}).get("from", ""))[:10]
        if day:
            out.append({"date": day, "mean": round(mean, 4), "valid_fraction": round(valid / total, 3)})
    out.sort(key=lambda r: r["date"])
    return out


def compute_baseline(per_year: list[dict[str, Any]], current_mean: float | None) -> dict[str, Any] | None:
    """
    Summarise previous seasons. per_year items: {"year", "mean" (float|None), "passes"}.

    Returns {"years", "per_year", "mean", "std", "anomaly", "z_score"} or None if no
    previous year produced a usable composite.
    """
    usable = [y for y in per_year if y.get("mean") is not None and (y.get("passes") or 0) > 0]
    if not usable:
        return None
    means = [float(y["mean"]) for y in usable]
    b_mean = statistics.fmean(means)
    b_std = statistics.stdev(means) if len(means) >= 2 else None
    anomaly = round(current_mean - b_mean, 4) if current_mean is not None else None
    z = None
    if anomaly is not None and b_std is not None and b_std > 0.01:
        z = round(anomaly / b_std, 2)
    return {
        "years": [y["year"] for y in usable],
        "per_year": per_year,
        "mean": round(b_mean, 4),
        "std": round(b_std, 4) if b_std is not None else None,
        "anomaly": anomaly,
        "z_score": z,
    }


def compute_verdict(
    emergence_pooled: dict | None,
    baseline: dict | None,
    profile: CropProfile,
    window: tuple[str, str] | None,
) -> dict[str, Any]:
    """
    Decide SUPPORTED / CONTRADICTED / INCONCLUSIVE for a prevented-sowing claim.

    Rules (thresholds from the crop profile):
      * no emergence window yet, or no clear observation in it  → INCONCLUSIVE
      * emergence NDVI ≥ emerged_ndvi                           → CONTRADICTED (crop present)
      * emergence NDVI < not_emerged_ndvi:
          - previous years were also bare in this window         → INCONCLUSIVE (land may not be cropped)
          - otherwise                                            → SUPPORTED
      * in between                                               → INCONCLUSIVE (borderline)
    Strength is "strong" only with ≥ 3 clear passes and a baseline that agrees.
    """
    crop = profile["label"]
    hi, lo = profile["emerged_ndvi"], profile["not_emerged_ndvi"]
    reasons: list[str] = []
    result: dict[str, Any] = {
        "emergence_window": list(window) if window else None,
        "emergence_mean": None,
        "emergence_passes": 0,
        "thresholds": {"emerged_ndvi": hi, "not_emerged_ndvi": lo},
        "baseline_mean": baseline.get("mean") if baseline else None,
        "z_score": baseline.get("z_score") if baseline else None,
    }

    def _finish(code: str, strength: str, signal: str, recommendation: str) -> dict[str, Any]:
        result.update(
            code=code,
            label=_LABELS[code],
            strength=strength,
            reasons=reasons,
            claim_signal=signal,
            recommendation=recommendation,
        )
        return result

    if window is None:
        reasons.append(
            f"The {crop.lower()} emergence window (from {profile['emergence_start_days']} days after the "
            "sowing window) has not started yet."
        )
        return _finish(
            INCONCLUSIVE,
            "n/a",
            "Too early in the season to observe crop emergence",
            "Re-run the verification after the emergence window has started.",
        )

    if not emergence_pooled or emergence_pooled.get("mean") is None:
        reasons.append(
            f"No cloud-free Sentinel-2 observation in the emergence window {window[0]} – {window[1]}."
        )
        return _finish(
            INCONCLUSIVE,
            "n/a",
            "No usable satellite observation after the sowing window",
            "Field verification is required; satellite evidence is unavailable for the emergence period.",
        )

    mean = float(emergence_pooled["mean"])
    passes = int(emergence_pooled.get("passes") or 0)
    result["emergence_mean"] = mean
    result["emergence_passes"] = passes
    reasons.append(
        f"Emergence-window ({window[0]} – {window[1]}) composite NDVI is {mean:.3f} "
        f"from {passes} clear pass{'es' if passes != 1 else ''}."
    )
    if emergence_pooled.get("low_coverage"):
        reasons.append("No emergence-window day was more than 30 % cloud-free; the composite is unreliable.")

    b_mean = baseline.get("mean") if baseline else None
    z = baseline.get("z_score") if baseline else None
    if b_mean is not None:
        yrs = ", ".join(str(y) for y in baseline["years"])  # type: ignore[index]
        z_txt = f", z = {z:+.2f}" if z is not None else ""
        reasons.append(f"Same window in previous seasons ({yrs}) averaged NDVI {b_mean:.3f}{z_txt}.")

    enough_passes = passes >= _MIN_STRONG_PASSES and not emergence_pooled.get("low_coverage")

    if mean >= hi:
        reasons.append(f"{mean:.3f} ≥ {hi:.2f}: a clear vegetation signal developed after the sowing window.")
        strength = "strong" if enough_passes else "moderate"
        return _finish(
            CONTRADICTED,
            strength,
            "Crop emergence evident after the sowing window",
            "Satellite evidence does not support a prevented-sowing claim. "
            "Field verification is recommended before rejecting the claim.",
        )

    if mean < lo:
        reasons.append(f"{mean:.3f} < {lo:.2f}: no crop signal developed after the sowing window.")
        if b_mean is not None and b_mean < lo:
            reasons.append(
                "Previous seasons were also bare in this window, so the land may not normally be cropped "
                "at this time of year."
            )
            return _finish(
                INCONCLUSIVE,
                "n/a",
                "No crop signal this season or in previous seasons",
                "Field verification is required to confirm the land is normally sown in this season.",
            )
        anomaly_ok = b_mean is not None and b_mean >= hi and (z is None or z <= -_SIGNIFICANT_Z)
        strength = "strong" if (enough_passes and anomaly_ok) else "moderate" if enough_passes else "weak"
        return _finish(
            SUPPORTED,
            strength,
            "No crop emergence detected after the sowing window",
            "Satellite evidence is consistent with a prevented-sowing scenario. "
            "Claim is supported by spectral analysis subject to field confirmation.",
        )

    reasons.append(f"{lo:.2f} ≤ {mean:.3f} < {hi:.2f}: borderline signal (sparse, late or stressed crop).")
    return _finish(
        INCONCLUSIVE,
        "n/a",
        "Borderline vegetation signal after the sowing window",
        "Inconclusive spectral evidence. Field verification is required before claim adjudication.",
    )
