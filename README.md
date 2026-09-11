## Project Overview
A Streamlit app for automated prevented-sowing claim verification using Sentinel-2 satellite imagery
and Google Cloud Vertex AI (Anthropic Claude). LLM features are optional and feature-flagged.

## Repository Layout
All runnable code lives in `backend/`. The repo root contains only CI config and `pyproject.toml`.
A virtualenv is embedded at `backend/` (bin/python, bin/streamlit, etc.) — activate or use full paths.

```
backend/
  streamlit_app.py                         ← Main Streamlit UI entry point (thin orchestrator)
  agents/
    agent.py                               ← ADK SequentialAgent: intake→geodata→analytics→report→verifier
    tools/
      best_images.py                       ← Parallel image selection + validation pipeline
      report_bundle.py                     ← Full pipeline orchestrator; emits report dict
      pipeline.py                          ← Thin wrapper: get_report_bundle() used by ADK subagents
      image_validator_llm.py               ← Claude 3 Haiku (Vertex AI) image validation
      image_score.py                       ← cloud_fraction_from_scl_png() — SCL-based cloud scoring
      llm_narrative.py                     ← Claude 3.5 Sonnet (Vertex AI) claim narrative
      sentinelhub_stats.py                 ← NDVI statistics (TTL-cached)
      sentinelhub_catalog.py               ← Scene catalog search (TTL-cached)
      sentinelhub_process.py               ← Process API: truecolor / SCL / SWIR PNGs
      sentinel_hub.py                      ← scene_search_s2_l2a for ADK subagents
      cdse_auth.py                         ← OAuth token (cached, retry)
      geojson_utils.py                     ← extract_geometry() + validate_aoi() (area/coord check)
      stats_utils.py                       ← safe_extract_stats() — single source of truth
      retry.py                             ← with_retry(): exponential back-off + jitter
      api_cache.py                         ← @ttl_cached() decorator for HTTP results
      env_config.py                        ← require_env() / get_env() secrets helper
    subagents/
      intake_deterministic.py              ← Parses user input → analysis_spec JSON (no LLM)
      geodata_deterministic.py             ← Fetches Sentinel-2 PNGs (no LLM)
      analytics_deterministic.py           ← Computes NDVI metrics (no LLM)
      report_llm.py                        ← ADK ReportAgent (vertex_ai/claude-3-5-sonnet@20241022)
      verifier_llm.py                      ← ADK VerifierAgent (vertex_ai/claude-3-haiku@20240307)
  utils/
    messages.py                            ← All user-facing error/status strings (centralised)
    ui_components.py                       ← Reusable Streamlit render functions
    pdf_generator.py                       ← generate_verification_pdf() + generate_summary_pdf()
  .streamlit/config.toml                   ← Streamlit theme + server config
```

## Commands
All commands run from `backend/` (CI uses `defaults: run: working-directory: backend`).

```bash
# Run the app
cd backend && streamlit run streamlit_app.py

# Lint
ruff check agents/ utils/ streamlit_app.py

# Format check (CI enforces this too)
ruff format --check agents/ utils/ streamlit_app.py

# Type check
mypy agents/tools/ utils/ streamlit_app.py --ignore-missing-imports

# Tests (SH_CLIENT_ID/SECRET must be set, even as dummies)
SH_CLIENT_ID=dummy SH_CLIENT_SECRET=dummy pytest --tb=short -q

# Single test file
SH_CLIENT_ID=dummy SH_CLIENT_SECRET=dummy pytest tests/test_foo.py -q

# Run ADK agent pipeline directly (requires Vertex AI credentials)
adk run agents/agent.py
```

## Tech Stack
- Frontend: Streamlit (`streamlit_app.py`) — rendered via `utils/ui_components.py`
- Backend: `agents/tools/` (Python modules)
- AI: **Google Cloud Vertex AI** (Anthropic Claude via `anthropic[vertex]`)
- Agent orchestration: Google ADK (`agents/agent.py`, `agents/subagents/`) — uses LiteLLM with `vertex_ai/` model prefix
- Satellite Data: Sentinel Hub Copernicus Data Space API (REST, OAuth via CDSE)
- PDF: `reportlab` (full report + 1-page summary)

## ADK Pipeline Architecture
`agents/agent.py` wires a `SequentialAgent` (KeryosTrustPipeline) that passes state through five subagents:
1. **IntakeDeterministicAgent** — normalises user input into `analysis_spec` JSON (session state key)
2. **GeoDataDeterministicAgent** — fetches Sentinel-2 truecolor + NDVI PNGs, writes `geodata_result`
3. **AnalyticsDeterministicAgent** — computes NDVI metrics from stats API, writes `metrics_result`
4. **ReportAgent** (LLM) — writes structured evidence summary JSON, reads all prior state keys
5. **VerifierAgent** (LLM) — audits for grounded claims and consistency

The Streamlit UI does **not** go through the ADK pipeline — it calls `get_report_bundle_for_ui()` from `report_bundle.py` directly.

## Critical Rules
- **NEVER break the existing working Streamlit UI** — `streamlit_app.py` must always render
- ALL LLM features are OPTIONAL via `ENABLE_LLM_VALIDATION` / `ENABLE_AI_NARRATIVE` env vars (default `false`)
- App must work 100% without Vertex AI credentials when LLM flags are off
- `is_image_valid()` (brightness check) always runs regardless of LLM toggle
- Fail open on all LLM / Vertex AI calls — if they error, pipeline continues with fallback
- `safe_extract_stats()` lives **only** in `agents/tools/stats_utils.py` — import from there, never duplicate
- All user-facing strings live in `utils/messages.py` — do not inline them in UI code
- All external HTTP calls go through `with_retry()` from `agents/tools/retry.py`
- Never log raw coordinates or secrets — use AOI hash; never log `SH_CLIENT_SECRET`

## Coding Conventions
- Use `logging.getLogger(__name__)` in every module — **no `print()` calls**
- Use `os.environ.get()` for optional config; `require_env()` from `env_config.py` for required secrets
- Type-annotate all public functions (`dict`, `str`, `list[dict]`, `dict | None`, etc.)
- No new dependencies without updating `requirements.txt` AND `pyproject.toml`
- Keep existing function signatures; add new params with defaults only
- All new API callers must use `@ttl_cached()` if results are reusable within a session

## resx / resy Semantics (CRITICAL — do not change)
`resx` and `resy` in the Sentinel Hub Statistics API are **metres-per-pixel**, NOT pixel counts.
Both `ndvi_stats_for_day()` and `ndvi_stats_range()` use `resx: 20, resy: 20` (Sentinel-2 native).
Changing this to a pixel count breaks the API with a resolution-limit error.

## Environment Variables
| Variable | Required | Description |
|---|---|---|
| `SH_CLIENT_ID` | Yes | Copernicus Data Space OAuth client ID |
| `SH_CLIENT_SECRET` | Yes | Copernicus Data Space OAuth client secret |
| `ANTHROPIC_VERTEX_PROJECT_ID` | LLM only | GCP project ID for Vertex AI |
| `CLOUD_ML_REGION` | LLM only | Vertex AI region (default: `us-east5`) |
| `VERTEX_NARRATIVE_MODEL_ID` | No | Override narrative model (default: `claude-3-5-sonnet@20241022`) |
| `VERTEX_VALIDATOR_MODEL_ID` | No | Override validator model (default: `claude-3-haiku@20240307`) |
| `ENABLE_LLM_VALIDATION` | No | `true` to enable Vertex AI image validation (default: `false`) |
| `ENABLE_AI_NARRATIVE` | No | `true` to enable Vertex AI narrative (default: `false`) |
| `DEBUG` | No | `true` to enable DEBUG-level logging (default: `false`) |
| `SH_PROBE_WORKERS` | No | ThreadPoolExecutor workers for parallel scene probing (default: `6`) |

## Key Design Decisions
- **Vertex AI LLM Integration**: Uses `anthropic.AnthropicVertex` SDK for image validation and narrative generation.
  Each LLM tool (`image_validator_llm.py`, `llm_narrative.py`) instantiates a fresh client with `ANTHROPIC_VERTEX_PROJECT_ID`
  and `CLOUD_ML_REGION` from environment. Model IDs are overridable via `VERTEX_VALIDATOR_MODEL_ID` / `VERTEX_NARRATIVE_MODEL_ID` env vars.
  All LLM calls fail open — errors are logged and the pipeline continues with fallback responses.
- **Pooled NDVI stats**: `_compute_pooled_stats()` in `report_bundle.py` computes weighted mean +
  pooled stDev across all 34 daily intervals to avoid `sampleCount=1` → stDev=0 problem.
  Result stored in `report["pooled_stats"]` and consumed by both UI and PDF.
- **Parallel image fetching**: `get_best3_truecolor_auto()` uses `ThreadPoolExecutor` for both
  the SCL probe phase and full-res fetch phase. Worker counts are capped and configurable.
- **Cloud scoring**: `image_score.py` decodes SCL PNGs (red channel stores `SCL/11`) to compute
  cloud fraction; classes 1, 3, 8, 9, 10 are treated as cloud-contaminated.
- **TTL caching**: catalog and NDVI stats results are cached in-process for 5–10 minutes to
  avoid redundant API calls when the same AOI/date is re-queried in a session.
- **AOI validation**: `validate_aoi()` checks coordinate bounds and area (0.01–50 000 km²)
  before any API call, with specific user-facing error messages.
- **Rate limiting**: 10-second session-state cooldown between report submissions.
- **ADK Agent Orchestration**: Google ADK subagents use LiteLLM with `vertex_ai/` model prefix
  to route requests through Vertex AI. Only the last two subagents (report, verifier) call LLMs;
  the first three are fully deterministic and require no credentials.

## Model Selection
The following Claude models are used via Google Cloud Vertex AI:
| Use Case | Model | Why |
|---|---|---|
| Image validation | `claude-3-haiku@20240307` | Fast, cost-effective for binary validation (valid/invalid satellite image) |
| Narrative generation | `claude-3-5-sonnet@20241022` | Stronger reasoning for nuanced insurance assessments and claim narrative |
| Report writing (ADK) | `claude-3-5-sonnet@20241022` | Structured JSON output with supporting evidence |
| Report verification (ADK) | `claude-3-haiku@20240307` | Auditing for grounded claims and consistency checks |

To upgrade models, update the defaults in `image_validator_llm.py` and `llm_narrative.py`, or use env vars:
- `VERTEX_VALIDATOR_MODEL_ID=claude-3-5-sonnet@20241022` (use Sonnet for stricter validation)
- `VERTEX_NARRATIVE_MODEL_ID=claude-opus-4-20250514` (use Opus for richer narratives)

## Vertex AI Setup
Requires:
1. **GCP Project** with Vertex AI enabled and `anthropic[vertex]` SDK installed
2. **Service Account** with `Vertex AI User` role (or equivalent permissions for Model Garden / Claude)
3. **Environment variables**: `ANTHROPIC_VERTEX_PROJECT_ID` and `CLOUD_ML_REGION`
4. **Authentication**: `gcloud auth application-default login` locally, or GCP service account credentials

The app degrades gracefully if Vertex AI is unavailable — LLM features toggle off, report generation continues with fallback responses.

## CI / Linting
- `pyproject.toml` — project metadata, ruff config (line-length 110, target py311), mypy config
- `.github/workflows/ci.yml` — 3 jobs (all run from `backend/`): lint+typecheck (ruff + mypy), py_compile, unit tests
- CI sets `SH_CLIENT_ID=dummy` / `SH_CLIENT_SECRET=dummy` for tests — mirror this locally
