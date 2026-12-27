"""Centralised user-facing error and status message strings."""

# --- Input validation ---
NO_AOI = "Please draw an AOI polygon on the map before generating a report."
NO_DATES = "Please select both a start date and an end date."
DATE_ORDER = "End date must be after start date."
DATE_FUTURE = "Date range cannot be in the future. Sentinel-2 data is only available for past dates."
DATE_RANGE_TOO_LONG = "Date range exceeds 365 days. Please narrow your sowing window."
DATE_RANGE_TOO_SHORT = "Date range must be at least 5 days to capture a Sentinel-2 overpass."

# --- AOI geometry errors ---
AOI_TOO_SMALL = (
    "AOI polygon is too small (< 0.01 km²). "
    "Zoom in on the map and draw a larger polygon covering at least 1 hectare."
)
AOI_TOO_LARGE = (
    "AOI polygon is too large (> 50 000 km²). "
    "Draw a smaller polygon focused on the specific field or farm block."
)
AOI_NOT_POLYGON = (
    "Please draw a closed polygon — not a point or line. "
    "Use the polygon tool in the top-left corner of the map."
)
AOI_INVALID_COORDS = (
    "Polygon coordinates are outside valid map bounds. Re-draw the polygon within the map area."
)

# --- API / network errors ---
TIMEOUT = "Sentinel Hub timed out — their servers are busy right now. Please wait 30 seconds and try again."
AUTH_FAILED = (
    "Authentication failed — check that SH_CLIENT_ID and SH_CLIENT_SECRET "
    "are set correctly in your environment."
)
INVALID_AOI = (
    "The API rejected the polygon geometry (HTTP 400). "
    "Try redrawing it slightly larger, avoiding self-intersections, "
    "or choosing a different location."
)
NO_SCENES = (
    "No cloud-free satellite scenes found for this AOI and date window. "
    "Try widening the date range, increasing the cloud-cover tolerance, "
    "or selecting a different season."
)
RATE_LIMITED = "Please wait {seconds}s before submitting another request."
GENERIC_ERROR = "An unexpected error occurred: {detail}"

# --- Stats / NDVI ---
NDVI_UNAVAILABLE = "NDVI statistics unavailable for this date."
NDVI_NO_PIXELS = (
    "No valid pixels for this date/location. "
    "The field may be water-covered, heavily cloud-shadowed, or outside the satellite swath."
)
NDVI_API_ERROR = "NDVI API error {status}: {detail}"
COMPOSITE_UNAVAILABLE = "Could not compute composite statistics for the requested date range."

# --- Pipeline phases shown during generation ---
PHASE_CATALOG = "🔍 Searching Sentinel-2 catalog for cloud-free scenes…"
PHASE_IMAGES = "📡 Fetching best satellite imagery (this may take 30–60 s)…"
PHASE_STATS = "📊 Computing NDVI statistics across all passes…"
PHASE_DONE = "✅ Report ready!"

# --- Claim verdict / emergence window ---
VERDICT_HEADING = "Claim Verdict"
VERDICT_EXPLAINER = (
    "NDVI is low during the sowing window even for a crop that was sown on time, so the verdict is "
    "based on the {crop} emergence window ({start} – {end}): {offset_from}–{offset_to} days after the "
    "sowing window, compared with the same window in previous seasons."
)
VERDICT_THRESHOLDS = (
    "Thresholds ({crop}, heuristic): crop present if NDVI ≥ {hi:.2f}; no crop signal if NDVI < {lo:.2f}."
)
VERDICT_DISCLAIMER = (
    "Satellite evidence supports, but does not replace, field verification before claim adjudication."
)
LOW_COVERAGE_NOTE = (
    "No day in this window was at least 30 % cloud-free; the composite is pooled from partially "
    "clouded observations and is less reliable."
)
TIMESERIES_HEADING = "NDVI Time Series"
TIMESERIES_CAPTION = (
    "Daily cloud-masked mean NDVI for each observation with valid pixels, in the sowing and emergence "
    "windows. The flat lines are the crop's heuristic thresholds and the previous seasons' "
    "emergence-window mean."
)
TIMESERIES_EMPTY = "No cloud-free daily observations to plot."

# --- AOI upload ---
UPLOAD_LABEL = "…or upload a field boundary"
UPLOAD_HELP = (
    "GeoJSON (.geojson / .json) or KML (.kml), up to 5 MB. Every polygon in the file is used "
    "together as one AOI. For several separate claims, use the Batch tab."
)
UPLOAD_OK = "Loaded {n} polygon(s) from {name}."
UPLOAD_FAILED = "Could not use the uploaded file: {detail}"

# --- Result map ---
RESULT_MAP_HEADING = "NDVI Map"
RESULT_MAP_CAPTION = (
    "{label}. Brown = bare soil, yellow = sparse cover, green = vegetation; clouds and cloud shadows "
    "are transparent. Toggle layers with the control at the top right."
)
OVERLAY_UNAVAILABLE = "The NDVI map overlay could not be fetched for this report."

# --- Batch ---
BATCH_HEADING = "Batch Claim Verification"
BATCH_INTRO = (
    "Upload a GeoJSON or KML file with one polygon per claim (at most {max_claims}). Optional "
    "feature properties: `claim_id`, `crop_type`, `sowing_start`, `sowing_end` (YYYY-MM-DD). Missing "
    "values use the sidebar settings. Claims are processed one at a time; expect about a minute each."
)
BATCH_UPLOAD_LABEL = "Claims file"
BATCH_FOUND = "{n} claim(s) found in {name}."
BATCH_RUN = "Verify all claims"
BATCH_PROGRESS = "Verifying claim {i} of {n}: {claim_id}"
BATCH_DONE = "Batch finished: {ok} verified, {failed} failed."
BATCH_DOWNLOAD = "Download summary CSV"
BATCH_DETAIL = "{claim_id} — {verdict}"
