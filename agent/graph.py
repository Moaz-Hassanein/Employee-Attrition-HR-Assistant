import json

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.llm import llm
from agent.tools import TOOLS


decision_llm = llm.bind_tools(TOOLS)

tool_executor = ToolNode(TOOLS)


def decision_node(state: AgentState):
    system_prompt = SystemMessage(
        content=(
            "You are an HR assistant decision-making agent. "
            "Analyze the user's question and decide whether to call "
            "one of the available tools. Use tools when external HR "
            "knowledge, graph information, or attrition prediction is needed. "
            "Do not invent tool results. If no tool is needed, answer briefly."
        )
    )

    response = decision_llm.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages": [response]}


def route_decision(state: AgentState):
    last_message = state["messages"][-1]

    if state.get("iteration_count", 0) >= 5:
        return "generate"

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return "generate"


def tools_node(state: AgentState):
    result = tool_executor.invoke(state)

    tool_messages = result.get("messages", [])
    current_count = state.get("iteration_count", 0)

    collected_results = []

    for message in tool_messages:
        try:
            parsed = json.loads(message.content)
        except (json.JSONDecodeError, TypeError):
            parsed = {"content": message.content}

        collected_results.append({
            "tool_call_id": message.tool_call_id,
            "result": parsed
        })

    return {
        "messages": tool_messages,
        "iteration_count": current_count + len(tool_messages),
        "tool_results": state.get("tool_results", []) + collected_results
    }


def generation_node(state: AgentState):
    system_prompt = SystemMessage(
        content=(
            "You are an HR assistant. Generate a clear and helpful final answer "
            "using only the user's question and the provided tool results. "
            "Ground factual claims in retrieved information. "
            "Do not fabricate policies, graph data, or ML predictions. "
            "Mention uncertainty when information is missing. "
            "Never recommend using attrition predictions for employment decisions."
        )
    )

    user_messages = [
        message.content
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ]

    user_question = user_messages[-1] if user_messages else ""

    tool_context = json.dumps(
        state.get("tool_results", []),
        ensure_ascii=False,
        default=str
    )

    generation_input = HumanMessage(
        content=(
            f"User question:\n{user_question}\n\n"
            f"Tool results:\n{tool_context}\n\n"
            "Provide the final answer to the user."
        )
    )

    response = llm.invoke([system_prompt, generation_input])
    ######################
    print("\n=== GENERATION DEBUG ===")
    print("Content:", repr(response.content))
    print("Additional kwargs:", response.additional_kwargs)
    print("Response metadata:", response.response_metadata)
    print("========================\n")
    ######################
    return {"messages": [response]}


builder = StateGraph(AgentState)

builder.add_node("decision", decision_node)
builder.add_node("tools", tools_node)
builder.add_node("generate", generation_node)

builder.add_edge(START, "decision")

builder.add_conditional_edges(
    "decision",
    route_decision,
    {
        "tools": "tools",
        "generate": "generate"
    }
)

builder.add_edge("tools", "decision")
builder.add_edge("generate", END)

graph = builder.compile()
