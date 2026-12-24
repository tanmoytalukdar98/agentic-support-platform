from typing import Annotated, TypedDict, Optional
from langgraph.graph.message import add_messages


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    customer_id: str
    sentiment: str
    intent: str
    retrieved_context: str
    draft_response: str
    revision_count: int
    pending_action: Optional[dict]