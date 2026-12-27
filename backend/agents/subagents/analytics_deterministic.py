import json
from collections.abc import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.tools.claim_verdict import compute_verdict, ndvi_timeseries
from agents.tools.crop_profiles import get_crop_profile
from agents.tools.report_bundle import _compute_pooled_stats, _emergence_evidence
from agents.tools.sentinelhub_stats import ndvi_stats_range


class AnalyticsDeterministicAgent(BaseAgent):
    name: str = "AnalyticsDeterministicAgent"
    description: str = "Deterministically computes NDVI metrics and the claim verdict, no LLM."

    async def _run_async_impl(self, context: InvocationContext) -> AsyncGenerator[Event, None]:
        state = context.session.state
        analysis_spec_raw = state.get("analysis_spec")
        # geodata_result is used for metadata/notes in real flow
        state.get("geodata_result")

        if not analysis_spec_raw:
            err = json.dumps({"error": "Missing analysis_spec in state."})
            yield Event(author=self.name, actions=EventActions(state_delta={"metrics_result": err}))
            return

        # Parse analysis_spec
        if isinstance(analysis_spec_raw, str):
            spec = json.loads(analysis_spec_raw)
        else:
            spec = analysis_spec_raw

        aoi = spec["aoi_geojson"]
        d_start = spec["date_start"]
        d_end = spec["date_end"]

        try:
            # REAL calculation instead of mock_compute_timeseries
            stats = ndvi_stats_range(aoi, d_start, d_end)

            # Same deterministic evidence as the Streamlit report (pooled stats, emergence
            # window, baseline, verdict) so the ADK ReportAgent's verdict can be checked.
            crop = spec.get("crop_type", "paddy")
            pooled = _compute_pooled_stats(stats)
            window, _emergence_stats, emergence_pooled, baseline = _emergence_evidence(aoi, d_end, crop)
            verdict = compute_verdict(emergence_pooled, baseline, get_crop_profile(crop), window)
            metrics = {
                "source": "Sentinel Hub Statistics API",
                "sowing_window_pooled_stats": pooled,
                "emergence_pooled_stats": emergence_pooled,
                "baseline": baseline,
                "deterministic_verdict": verdict,
                "ndvi_timeseries": ndvi_timeseries(stats),
                "interpretation": (
                    "Sowing-window NDVI describes field condition only; the deterministic_verdict uses "
                    "the crop's emergence window compared with previous seasons."
                ),
            }

            metrics_result_json = json.dumps(metrics)
        except Exception as e:
            err = json.dumps({"error": f"NDVI stats calculation failed: {str(e)}"})
            yield Event(author=self.name, actions=EventActions(state_delta={"metrics_result": err}))
            return

        yield Event(
            author=self.name,
            actions=EventActions(state_delta={"metrics_result": metrics_result_json}),
        )


analytics_agent = AnalyticsDeterministicAgent()
