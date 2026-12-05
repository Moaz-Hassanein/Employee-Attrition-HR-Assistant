from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    iteration_count: int
    tool_results: list[dict]