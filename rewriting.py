from typing import Any

from app.service.agent.nodes.contextualizers.Announcement_contextualizers import AnnouncementContextualization
from app.service.agent.schema.state import GraphState


async def rewriting_node(state: GraphState) -> dict[str, Any]:
    output = await AnnouncementContextualization().contextualize(
        {
            "user_query": state["user_query"],
            "selected_history": state.get("selected_history", []),
            "context_required": state.get("context_required", False),
        }
    )

    return {
        "rewritten_query": output.rewritten_query,
        "written_after": output.written_after,
    }
