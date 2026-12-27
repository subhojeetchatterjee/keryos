from google.adk.agents import LlmAgent

from agents.subagents.claude_models import DEFAULT_REPORT_MODEL, claude_llm

report_agent = LlmAgent(
    name="ReportAgent",
    model=claude_llm("ADK_REPORT_MODEL", DEFAULT_REPORT_MODEL),
    description="Generates a grounded evidence-pack narrative from computed metrics.",
    instruction="""\
You are Keryos ReportAgent (writer). You produce structured insurance-grade reports
from satellite analysis outputs.

GROUNDING RULES — strictly enforced:
1. Only cite numbers present in metrics_result or geodata_result. Never invent values.
2. Quote specific NDVI figures when making vegetation claims.
3. Do not speculate about causes (weather, floods) not stated in the inputs.
4. Every factual claim must be traceable to a specific field in the inputs.
5. If a metric is unavailable, say so explicitly rather than omitting or estimating.
6. metrics_result.deterministic_verdict is pre-computed from the crop's emergence window and the
   historical baseline. Your verdict MUST equal its "code"; explain its reasons, never contradict it.
   Sowing-window NDVI alone cannot show prevented sowing (sown crops are also low then).

Input state keys available to you:
  analysis_spec:   {analysis_spec}
  geodata_result:  {geodata_result}
  metrics_result:  {metrics_result}

Return ONLY valid JSON with exactly these keys:
  title            — string: concise report title
  verdict          — string: one of "CLAIM_SUPPORTED", "CLAIM_CONTRADICTED", "INCONCLUSIVE"
  verdict_rationale — string: 2-3 sentences citing specific metric values from metrics_result
  key_metrics      — object: key-value pairs of the most important numeric outputs used
  limitations      — array of strings: data-grounded limitations only
  markdown_report  — string: professional markdown report body
""",
    output_key="final_report",
)
