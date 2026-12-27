"""Result sections and PDFs must render with the new report fields (no network)."""

import pytest
from streamlit.testing.v1 import AppTest

from tests.helpers import build_mock_report
from utils.pdf_generator import generate_appendix_pdf, generate_summary_pdf, generate_verification_pdf
from utils.ui_components import timeseries_rows


@pytest.fixture(scope="module")
def report() -> dict:
    return build_mock_report()


def _render_results(report: dict) -> None:
    import streamlit as st

    from utils.ui_components import (
        render_alternatives,
        render_best_scene,
        render_ndvi_section,
        render_ndvi_timeseries,
        render_verdict,
    )

    report = st.session_state["report"]
    render_verdict(report)
    render_best_scene(report)
    render_ndvi_section(report)
    render_ndvi_timeseries(report)
    render_alternatives(report)


def test_result_sections_render_without_exceptions(report):
    at = AppTest.from_function(_render_results)
    at.session_state["report"] = report
    at.run(timeout=30)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Claim supported" in text


def test_result_sections_render_for_old_reports_without_verdict(report):
    old = {k: v for k, v in report.items() if k not in ("verdict", "ndvi_timeseries", "baseline")}
    at = AppTest.from_function(_render_results)
    at.session_state["report"] = old
    at.run(timeout=30)
    assert not at.exception


def test_timeseries_rows_shape(report):
    rows = timeseries_rows(report)
    n = len(rows["Date"])
    assert n == 4  # 1 sowing + 3 emergence days
    assert all(len(col) == n for col in rows.values())
    assert rows["Previous-seasons mean"][0] == pytest.approx(0.6)


@pytest.mark.parametrize("gen", [generate_summary_pdf, generate_appendix_pdf])
def test_pdfs_build(report, gen):
    pdf = gen(report)
    assert pdf[:4] == b"%PDF" and len(pdf) > 1000


def test_full_pdf_builds(report):
    pdf = generate_verification_pdf(report, None)
    assert pdf[:4] == b"%PDF"


def _render_map_and_batch() -> None:
    import streamlit as st

    from agents.tools.batch_runner import rows_to_csv, summary_row
    from utils.ui_components import render_batch_results, render_result_map

    report = st.session_state["report"]
    render_result_map(report, None)
    rows = [
        {**summary_row({"claim_id": "A", "crop_type": "Paddy"}, report), "report": report},
        {**summary_row({"claim_id": "B"}, None, error="boom"), "report": None},
    ]
    render_batch_results(rows, rows_to_csv(rows))


def test_result_map_and_batch_results_render(report):
    assert report["ndvi_overlay"]["bounds"][0][0] < report["ndvi_overlay"]["bounds"][1][0]
    at = AppTest.from_function(_render_map_and_batch)
    at.session_state["report"] = report
    at.run(timeout=30)
    assert not at.exception
    assert len(at.get("expandable")) == 2


def test_full_app_renders_on_first_load(monkeypatch):
    """The whole Streamlit app must render with no AOI, no credentials and AI flags off."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file("streamlit_app.py", default_timeout=60)
    at.run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert {"Analysis", "Batch", "Methodology", "About"} <= set(labels)
    assert labels.index("Analysis") < labels.index("Batch") < labels.index("Methodology")
