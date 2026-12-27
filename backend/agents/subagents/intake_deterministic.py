import json
from collections.abc import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.events.event_actions import EventActions

from agents.tools.intake_spec import build_analysis_spec


def _get_user_text(ctx: InvocationContext) -> str:
    uc = getattr(ctx, "user_content", None)
    if uc and getattr(uc, "parts", None) and len(uc.parts) > 0:
        first = uc.parts[0]
        txt = getattr(first, "text", None)
        if isinstance(txt, str):
            return txt.strip()
    return ""


class IntakeDeterministicAgent(BaseAgent):
    name: str = "IntakeDeterministicAgent"
    description: str = "Deterministically builds analysis_spec JSON without calling an LLM."

    async def _run_async_impl(self, context: InvocationContext) -> AsyncGenerator[Event, None]:
        # Parse the user's message (JSON spec or GeoJSON); fall back to the sample AOI.
        analysis_spec = build_analysis_spec(_get_user_text(context))
        yield Event(
            author=self.name,
            actions=EventActions(state_delta={"analysis_spec": json.dumps(analysis_spec)}),
        )


intake_agent = IntakeDeterministicAgent()
