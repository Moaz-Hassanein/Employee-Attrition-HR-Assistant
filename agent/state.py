from typing import Any
from typing_extensions import TypedDict
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    iteration_count: int
    selected_action: str
    tool_results: list[dict[str, Any]]
    iteration_logs: list[dict[str, Any]]
    pending_question: str | None
    final_answer: str | None