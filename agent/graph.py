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
    iteration = state.get("iteration_count", 0) + 1

    system_prompt = SystemMessage(
        content=(
            "You are an HR assistant decision-making agent.\n"
            "Analyze the user's request and all previous tool results.\n\n"
            "Choose exactly one action:\n"
            "1. Call one or more available tools when information is needed.\n"
            "2. Ask the user for missing information.\n"
            "3. Finish when enough information is available.\n\n"
            "Rules:\n"
            "- Do not call tools unnecessarily.\n"
            "- Use previous tool results before selecting another action.\n"
            "- Never invent tool results or employee information.\n"
            "- If required information is missing, call the ask_user tool only when necessary.\n"
            "- Use ask_user to request missing information from the user.\n"
            "- Do not return ask_user instructions as JSON.\n"
            "- You must never exceed 5 iterations in total.\n"
            "- Before starting another iteration, check whether the iteration limit has been reached.\n"
            "- If the iteration limit is reached and the required information is still incomplete, stop and provide a final answer explaining that the information is insufficient for a prediction.\n"
            "- If the iteration limit is reached, do not call any more tools.\n"
            "- Never make an attrition prediction without all required employee features.\n"
            "- Otherwise, use available tools or finish the task."
        )
    )

    results_context = SystemMessage(
        content=(
            "Previous tool results in JSON format:\n"
            + json.dumps(
                state.get("tool_results", []),
                ensure_ascii=False,
                default=str
            )
        )
    )

    response = decision_llm.invoke(
        [system_prompt, results_context] + state["messages"]
    )

    tool_calls = getattr(response, "tool_calls", [])

    if tool_calls:
        action = "tools"
        pending_question = None
        tool_input = [
            {
                "tool": call["name"],
                "input": call["args"]
            }
            for call in tool_calls
        ]

    else:
        action = "generate"
        pending_question = None
        tool_input = None

        try:
            decision = json.loads(response.content)

            if decision.get("action") == "ask_user":
                action = "ask_user"
                pending_question = decision.get("question", "")

        except (json.JSONDecodeError, TypeError, AttributeError):
            pass

    log_entry = {
        "iteration": iteration,
        "action": action,
        "tool_input": tool_input,
        "tool_output": None
    }

    print(f"\n{'=' * 50}")
    print(f"ITERATION {iteration}")
    print(f"Selected action: {action}")
    print(f"Tool input: {tool_input}")
    print(f"{'=' * 50}")

    return {
        "messages": [response],
        "iteration_count": iteration,
        "selected_action": action,
        "pending_question": pending_question,
        "iteration_logs": state.get("iteration_logs", []) + [log_entry]
    }


def route_decision(state: AgentState):
    if state.get("iteration_count", 0) >= 5:
        return "generate"

    action = state.get("selected_action")

    if action == "tools":
        return "tools"

    if action == "ask_user":
        return "end"

    return "generate"


def tools_node(state: AgentState):
    result = tool_executor.invoke({
        "messages": state["messages"]
    })

    tool_messages = result.get("messages", [])
    collected_results = []
    pending_question = None

    for message in tool_messages:
        try:
            parsed = json.loads(message.content)
        except (json.JSONDecodeError, TypeError):
            parsed = {
                "status": "error",
                "message": str(message.content)
            }

        collected_results.append({
            "tool": message.name,
            "tool_call_id": message.tool_call_id,
            "result": parsed
        })

        if (
            message.name == "ask_user"
            and parsed.get("status") == "waiting_for_user"
        ):
            pending_question = parsed.get("question")

    tool_results = (
        state.get("tool_results", []) + collected_results
    )

    logs = list(state.get("iteration_logs", []))

    if logs:
        latest_log = dict(logs[-1])
        latest_log["tool_output"] = collected_results
        logs[-1] = latest_log

    selected_action = "ask_user" if pending_question else "tools"

    print("\nTool outputs:")
    print(json.dumps(
        collected_results,
        ensure_ascii=False,
        indent=2,
        default=str
    ))

    if pending_question:
        print(f"\nQuestion for user: {pending_question}")

    return {
        "messages": tool_messages,
        "tool_results": tool_results,
        "iteration_logs": logs,
        "selected_action": selected_action,
        "pending_question": pending_question
    }


def route_after_tools(state: AgentState):
    if state.get("iteration_count", 0) >= 5:
        return "generate"

    if state.get("selected_action") == "ask_user":
        return "ask_user"

    return "decision"

def generation_node(state: AgentState):
    system_prompt = SystemMessage(
        content=(
            "You are an HR assistant.\n"
            "Generate a clear and helpful final answer.\n"
            "Base factual claims on the user's question and tool results.\n"
            "Do not invent values, sources, policies, or predictions.\n"
            "Mention what remains unresolved if information is insufficient.\n"
            "If five iterations were used, summarize what was found "
            "and what is still unresolved.\n"
            "Never recommend using attrition predictions for "
            "employment decisions."
        )
    )

    user_messages = [
        message.content
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ]

    user_question = user_messages[0] if user_messages else ""

    tool_context = json.dumps(
        state.get("tool_results", []),
        ensure_ascii=False,
        indent=2,
        default=str
    )

    generation_input = HumanMessage(
        content=(
            f"User question:\n{user_question}\n\n"
            f"Number of iterations: {state.get('iteration_count', 0)}\n\n"
            f"Tool results:\n{tool_context}\n\n"
            "Provide the final answer."
        )
    )

    response = llm.invoke([
        system_prompt,
        generation_input
    ])

    print("\n=== GENERATION DEBUG ===")
    print("Content:", repr(response.content))
    print("Additional kwargs keys:", list(response.additional_kwargs.keys()))
    print(
        "Reasoning content length:",
        len(response.additional_kwargs.get("reasoning_content", "") or "")
    )
    print("Response metadata:", response.response_metadata)
    print("Usage metadata:", response.usage_metadata)
    print("========================\n")

    return {
        "messages": [response],
        "final_answer": response.content
    }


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
        "generate": "generate",
        "end": END
    }
)

builder.add_conditional_edges(
    "tools",
    route_after_tools,
    {
        "decision": "decision",
        "generate": "generate",
        "ask_user": END
    }
)

builder.add_edge("generate", END)

graph = builder.compile()