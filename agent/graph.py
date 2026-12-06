from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from agent.state import AgentState
from agent.llm import llm
from agent.tools import TOOLS


llm_with_tools = llm.bind_tools(TOOLS)


def agent_node(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])

    return {
        "messages": [response],
        "iteration_count": state.get("iteration_count", 0) + 1
    }


tool_node = ToolNode(TOOLS)


def route_after_agent(state: AgentState):
    if state.get("iteration_count", 0) >= 5:
        return END

    return tools_condition(state)


builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        END: END
    }
)
builder.add_edge("tools", "agent")

graph = builder.compile()
