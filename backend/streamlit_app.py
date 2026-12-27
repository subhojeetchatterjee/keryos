import hashlib
import json
import logging
import logging.config
import os
import time
import traceback
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import folium  # noqa: E402
import streamlit as st  # noqa: E402
from folium.plugins import Draw  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from agents.tools.aoi_upload import parse_aoi_file, to_feature_collection  # noqa: E402
from agents.tools.batch_runner import MAX_BATCH_CLAIMS, rows_to_csv, run_batch  # noqa: E402
from agents.tools.geojson_utils import extract_geometry, polygon_list, validate_aoi  # noqa: E402
from agents.tools.report_bundle import get_report_bundle_for_ui  # noqa: E402
from utils.messages import (  # noqa: E402
    AOI_INVALID_COORDS,
    AOI_NOT_POLYGON,
    AOI_TOO_LARGE,
    AOI_TOO_SMALL,
    AUTH_FAILED,
    BATCH_DONE,
    BATCH_FOUND,
    BATCH_HEADING,
    BATCH_INTRO,
    BATCH_PROGRESS,
    BATCH_RUN,
    BATCH_UPLOAD_LABEL,
    DATE_FUTURE,
    DATE_ORDER,
    DATE_RANGE_TOO_LONG,
    DATE_RANGE_TOO_SHORT,
    INVALID_AOI,
    NO_AOI,
    NO_DATES,
    PHASE_CATALOG,
    PHASE_DONE,
    PHASE_IMAGES,
    PHASE_STATS,
    RATE_LIMITED,
    TIMEOUT,
    UPLOAD_FAILED,
    UPLOAD_HELP,
    UPLOAD_LABEL,
    UPLOAD_OK,
)
from utils.ui_components import (  # noqa: E402
    inject_accessibility_css,
    render_ai_narrative,
    render_alternatives,
    render_architecture_tab,
    render_batch_results,
    render_best_scene,
    render_comparison_table,
    render_design_decisions,
    render_evaluation_framework,
    render_faq,
    render_future_work_tab,
    render_hero_header,
    render_latency,
    render_limitations_tab,
    render_methodology_tab,
    render_ndvi_section,
    render_ndvi_timeseries,
    render_pdf_buttons,
    render_pipeline_diagram,
    render_references_tab,
    render_reproducibility_panel,
    render_research_questions,
    render_result_map,
    render_system_status,
    render_verdict,
    render_visual_pipeline,
)

logging.basicConfig(
    level=logging.DEBUG if os.environ.get("DEBUG", "false").lower() == "true" else logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
_log = logging.getLogger(__name__)

_RATE_LIMIT_SECONDS = 10


def _validate_dates(date_from: date, date_to: date) -> str | None:
    """Return an error string if the date range is invalid, else None."""
    today = date.today()
    if date_from > date_to:
        return DATE_ORDER
    if date_from > today:
        return DATE_FUTURE
    if (date_to - date_from).days < 5:
        return DATE_RANGE_TOO_SHORT
    if (date_to - date_from).days > 365:
        return DATE_RANGE_TOO_LONG
    return None


def _classify_error(err: str) -> str:
    """Map a backend exception message to a user-facing error string."""
    el = err.lower()
    if "timed out" in el or "timeout" in el:
        return f"⏱️ {TIMEOUT}"
    if "401" in err or "auth" in el or "credentials" in el:
        return f"🔑 {AUTH_FAILED}"
    if "too small" in el:
        return f"📐 {AOI_TOO_SMALL}"
    if "too large" in el:
        return f"📐 {AOI_TOO_LARGE}"
    if "polygon" in el or "linestring" in el or "point" in el:
        return f"📐 {AOI_NOT_POLYGON}"
    if "longitude" in el or "latitude" in el or "out of range" in el:
        return f"🗺️ {AOI_INVALID_COORDS}"
    if "400" in err or "invalid aoi" in el:
        return f"📐 {INVALID_AOI}"
    return f"❌ Error generating report: {err}"


def main() -> None:
    # --- Session state initialisation ---
    for key, default in [("report", None), ("aoi_geojson", None), ("last_submit_time", 0.0)]:
        if key not in st.session_state:
            st.session_state[key] = default

    st.set_page_config(page_title="Keryos — Crop Verification", layout="wide", page_icon="🛰️")
    inject_accessibility_css()
    render_hero_header()

    # Initialise LLM flags before sidebar so render_system_status can read them
    enable_llm = False
    enable_narrative = False

    # --- Sidebar ---
    with st.sidebar:
        st.markdown('<span class="sb-label">Mission Parameters</span>', unsafe_allow_html=True)
        crop_type = st.selectbox("Crop Type", ["Paddy", "Wheat", "Cotton"])
        date_from = st.date_input("Sowing Window Start", value=datetime(2023, 7, 1))
        date_to = st.date_input("Sowing Window End", value=datetime(2023, 7, 31))

        st.markdown('<hr style="border-color:rgba(0,214,143,0.09);margin:1rem 0;">', unsafe_allow_html=True)
        st.markdown('<span class="sb-label">AI Features</span>', unsafe_allow_html=True)

        enable_llm = st.checkbox(
            "AI Image Validation",
            value=False,
            help="Uses Gemini via Google AI Studio to validate image quality",
        )
        enable_narrative = st.checkbox(
            "AI Narrative",
            value=False,
            help="Uses Gemini via Google AI Studio to write a professional assessment",
        )

        os.environ["ENABLE_LLM_VALIDATION"] = "true" if enable_llm else "false"
        os.environ["ENABLE_AI_NARRATIVE"] = "true" if enable_narrative else "false"

        if (enable_llm or enable_narrative) and not os.environ.get("GEMINI_API_KEY"):
            st.warning("GEMINI_API_KEY not set — AI features will fall back to deterministic mode.")

        st.markdown('<hr style="border-color:rgba(0,214,143,0.09);margin:1rem 0;">', unsafe_allow_html=True)
        render_faq()

    render_system_status(enable_llm, enable_narrative)

    # Narrow widget return types (date_input may return a tuple; selectbox may return None).
    crop_type = crop_type or "Paddy"
    if not isinstance(date_from, date) or not isinstance(date_to, date):
        st.error(f"❌ {NO_DATES}")
        st.stop()

    # --- Tabs ---
    tab_analysis, tab_batch, tab_methodology, tab_about = st.tabs(
        ["Analysis", "Batch", "Methodology", "About"]
    )

    with tab_analysis:
        _run_analysis_tab(enable_llm, enable_narrative, crop_type, date_from, date_to)

    with tab_batch:
        _run_batch_tab(crop_type, date_from, date_to)

    with tab_methodology:
        _run_methodology_tab()

    with tab_about:
        _run_about_tab()


def _run_analysis_tab(
    enable_llm: bool,
    enable_narrative: bool,
    crop_type: str,
    date_from: "date",
    date_to: "date",
) -> None:
    """All existing analysis logic — map, generate, results."""
    import streamlit as st  # already imported at module level; re-bind for clarity

    # --- Map ---
    st.markdown('<p class="k-head">Area of Interest</p>', unsafe_allow_html=True)
    st.caption(
        "Draw a polygon using the toolbar (top-left of the map). Minimum 1 hectare · Maximum 50 000 km²."
    )

    # Uploaded boundary (GeoJSON / KML) — handled once per new file, before the map is
    # built so the uploaded AOI can be drawn on it.
    upload = st.file_uploader(UPLOAD_LABEL, type=["geojson", "json", "kml"], help=UPLOAD_HELP)
    if upload is not None:
        upload_id = f"{upload.name}:{upload.size}"
        if upload_id != st.session_state.get("last_upload_id"):
            st.session_state["last_upload_id"] = upload_id
            try:
                features = parse_aoi_file(upload.name, upload.getvalue())
                uploaded_aoi = to_feature_collection(features)
                validate_aoi(uploaded_aoi)
                st.session_state["aoi_geojson"] = uploaded_aoi
                st.session_state["report"] = None
                st.success(UPLOAD_OK.format(n=len(features), name=upload.name))
            except ValueError as ve:
                st.error(f"📐 {UPLOAD_FAILED.format(detail=ve)}")

    current_aoi = st.session_state.get("aoi_geojson")
    if current_aoi:
        try:
            (s, w), (n, e) = _aoi_bounds(current_aoi)
            m = folium.Map()
            m.fit_bounds([[s, w], [n, e]])
        except ValueError:
            m = folium.Map(location=[22.9, 88.3], zoom_start=10)
        folium.GeoJson(
            current_aoi,
            name="Current AOI",
            style_function=lambda _f: {"color": "#00d68f", "weight": 2, "fillOpacity": 0.08},
        ).add_to(m)
    else:
        m = folium.Map(location=[22.9, 88.3], zoom_start=10)
    Draw(
        export=True,
        draw_options={
            "polygon": True,
            "rectangle": True,
            "circle": False,
            "circlemarker": False,
            "marker": False,
            "polyline": False,
        },
    ).add_to(m)
    map_data = st_folium(m, width=725, height=500, key="map")

    # Update AOI from last drawn shape
    aoi_geojson = None
    if map_data and map_data.get("last_active_drawing"):
        new_geom = map_data["last_active_drawing"].get("geometry")
        if new_geom:
            new_aoi = {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": new_geom, "properties": {}}],
            }
            # Compare with the last *drawn* shape, not the current AOI: the map keeps
            # returning the old drawing after a file upload, which must not override it.
            if new_aoi != st.session_state.get("last_drawn_aoi"):
                st.session_state["last_drawn_aoi"] = new_aoi
                st.session_state["aoi_geojson"] = new_aoi
                st.session_state["report"] = None
    aoi_geojson = st.session_state.get("aoi_geojson")

    # AOI indicator
    if aoi_geojson:
        try:
            n_verts: int | str = sum(
                max(0, len(poly[0]) - 1) for poly in polygon_list(extract_geometry(aoi_geojson))
            )
        except ValueError:
            n_verts = "?"
        aoi_hash = hashlib.md5(json.dumps(aoi_geojson, sort_keys=True).encode()).hexdigest()[:8]
        st.markdown(
            f'<div class="aoi-card">'
            f'<span class="aoi-dot"></span>'
            f'AOI Active &nbsp;<span class="aoi-sub">· {n_verts} vertices · hash {aoi_hash[:6]}'
            f" · draw a new polygon to replace</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("No AOI selected — draw a polygon on the map first.")

    # --- Generate button ---
    if st.button("🚀 Generate Verification Report", type="primary"):
        safe_aoi = st.session_state.get("aoi_geojson") or aoi_geojson

        # Rate limiting
        now = time.time()
        since_last = now - float(st.session_state.get("last_submit_time", 0))
        if since_last < _RATE_LIMIT_SECONDS:
            remaining = int(_RATE_LIMIT_SECONDS - since_last) + 1
            st.warning(f"⏳ {RATE_LIMITED.format(seconds=remaining)}")
            st.stop()

        # Input validation
        if not safe_aoi:
            st.error(f"❌ {NO_AOI}")
            st.stop()
        if not date_from or not date_to:
            st.error(f"❌ {NO_DATES}")
            st.stop()
        date_err = _validate_dates(date_from, date_to)
        if date_err:
            st.error(f"📅 {date_err}")
            st.stop()

        # AOI geometry validation (coordinate range + area check)
        try:
            validate_aoi(safe_aoi)
        except ValueError as ve:
            st.error(f"📐 {ve}")
            st.stop()

        st.session_state["last_submit_time"] = now

        # Pipeline with multi-step progress
        try:
            with st.status("🛰️ Generating verification report…", expanded=True) as status:
                st.write(PHASE_CATALOG)
                st.write(PHASE_IMAGES)
                st.write(PHASE_STATS)

                t_start = time.time()
                report = get_report_bundle_for_ui(
                    aoi_geojson=safe_aoi,
                    date_from=date_from.strftime("%Y-%m-%d"),
                    date_to=date_to.strftime("%Y-%m-%d"),
                    crop_type=crop_type,
                )
                elapsed = time.time() - t_start
                report["_elapsed_seconds"] = elapsed

                status.update(label=PHASE_DONE, state="complete", expanded=False)

            st.session_state["report"] = report
            st.success(f"✅ Report generated in {elapsed:.0f} s!")

        except Exception as exc:
            err = str(exc)
            _log.exception("Report generation failed")
            st.error(_classify_error(err))
            with st.expander("Debug Info"):
                st.code(traceback.format_exc())

    # --- Results display ---
    if st.session_state.get("report"):
        report = st.session_state["report"]

        st.markdown("---")
        st.markdown('<p class="k-head">Verification Results</p>', unsafe_allow_html=True)

        render_verdict(report)
        render_best_scene(report)
        render_ndvi_section(report)
        render_ndvi_timeseries(report)
        render_result_map(report, st.session_state.get("aoi_geojson"))
        render_ai_narrative(report)
        render_alternatives(report)

        elapsed = report.get("_elapsed_seconds")
        if elapsed:
            render_latency(elapsed)

        render_pdf_buttons(report, st.session_state.get("aoi_geojson"))


def _aoi_bounds(aoi_geojson: dict) -> list[list[float]]:
    from agents.tools.geojson_utils import bounds_latlon

    return bounds_latlon(extract_geometry(aoi_geojson))


def _run_batch_tab(crop_type: str, date_from: "date", date_to: "date") -> None:
    """Verify several claims from one GeoJSON / KML file."""
    st.markdown(f'<p class="k-head">{BATCH_HEADING}</p>', unsafe_allow_html=True)
    st.markdown(BATCH_INTRO.format(max_claims=MAX_BATCH_CLAIMS))
    upload = st.file_uploader(BATCH_UPLOAD_LABEL, type=["geojson", "json", "kml"], key="batch_upload")
    if upload is None:
        return
    try:
        features = parse_aoi_file(upload.name, upload.getvalue())
    except ValueError as ve:
        st.error(f"📐 {UPLOAD_FAILED.format(detail=ve)}")
        return
    st.info(BATCH_FOUND.format(n=len(features), name=upload.name))
    if len(features) > MAX_BATCH_CLAIMS:
        st.error(f"📐 {UPLOAD_FAILED.format(detail=f'more than {MAX_BATCH_CLAIMS} claims in the file')}")
        return

    batch_id = f"{upload.name}:{upload.size}:{crop_type}:{date_from}:{date_to}"
    if st.button(BATCH_RUN, type="primary"):
        now = time.time()
        since_last = now - float(st.session_state.get("last_submit_time", 0))
        if since_last < _RATE_LIMIT_SECONDS:
            st.warning(f"⏳ {RATE_LIMITED.format(seconds=int(_RATE_LIMIT_SECONDS - since_last) + 1)}")
            st.stop()
        st.session_state["last_submit_time"] = now
        progress = st.progress(0.0)

        def _on_progress(i: int, n: int, claim_id: str) -> None:
            progress.progress((i - 1) / n, text=BATCH_PROGRESS.format(i=i, n=n, claim_id=claim_id))

        rows = run_batch(
            features,
            crop_type,
            date_from,
            date_to,
            validate_dates=_validate_dates,
            on_progress=_on_progress,
        )
        progress.progress(1.0)
        st.session_state["batch_result"] = {"id": batch_id, "rows": rows, "csv": rows_to_csv(rows)}

    result = st.session_state.get("batch_result")
    if result and result.get("id") == batch_id:
        rows = result["rows"]
        failed = sum(1 for r in rows if r.get("report") is None)
        st.success(BATCH_DONE.format(ok=len(rows) - failed, failed=failed))
        render_batch_results(rows, result["csv"])


def _run_methodology_tab() -> None:
    """Methodology & Documentation tab."""
    import streamlit as st

    tab_rq, tab_m, tab_pipe, tab_eval, tab_dd, tab_lim, tab_future, tab_refs = st.tabs(
        [
            "Research Questions",
            "Methodology",
            "Pipeline",
            "Evaluation",
            "Design Decisions",
            "Limitations",
            "Future Work",
            "References",
        ]
    )

    with tab_rq:
        render_research_questions()

    with tab_m:
        render_methodology_tab()
        st.markdown("---")
        render_comparison_table()

    with tab_pipe:
        render_visual_pipeline()
        st.markdown("---")
        with st.expander("Text / ASCII version (for copy-paste into documents)"):
            render_pipeline_diagram()

    with tab_eval:
        render_evaluation_framework()

    with tab_dd:
        render_design_decisions()

    with tab_lim:
        render_limitations_tab()

    with tab_future:
        render_future_work_tab()

    with tab_refs:
        render_references_tab()


def _run_about_tab() -> None:
    """About / Architecture tab."""
    import streamlit as st

    render_architecture_tab()
    st.markdown("---")

    if st.session_state.get("report"):
        render_reproducibility_panel(st.session_state["report"])
    else:
        st.info(
            "Generate a report from the Analysis tab to see the full reproducibility "
            "record (all pipeline parameters and thresholds) for that specific run."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error(f"Application error: {exc}")
        with st.expander("Debug Info"):
            st.code(traceback.format_exc())
