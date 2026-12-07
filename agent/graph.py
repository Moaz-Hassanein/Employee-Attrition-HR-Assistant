import json

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.tools import TOOLS

from utils.logger import get_logger

logger = get_logger("agent")

def build_graph(llm):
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

        if iteration >= 5 and action == "tools":
            action = "generate"
            log_entry["action"] = "generate"
            log_entry["tool_input"] = None
            log_entry["tool_output"] = {
                "status": "skipped",
                "reason": "Maximum iteration limit reached. Tool execution prevented."
            }

        print(f"\n{'=' * 50}")
        print(f"ITERATION {iteration}")

        logger.info("Iteration %s started", iteration)
        logger.info("Iteration %s | Selected action: %s", iteration, action)

        if tool_input and action == "tools":
            tool_names = ", ".join(item["tool"] for item in tool_input)
            print(f"Selected action: tools ({tool_names})")

            logger.info(
                "Iteration %s | Tool input:\n%s",
                iteration,
                json.dumps(
                    tool_input,
                    ensure_ascii=False,
                    indent=2,
                    default=str
                )
            )
        else:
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

    def prediction_required(state: AgentState):
        user_messages = [
            message.content.lower()
            for message in state.get("messages", [])
            if message.type == "human"
        ]

        prediction_keywords = [
            "attrition risk",
            "attrition prediction",
            "predict attrition",
            "predict employee attrition",
            "assess attrition risk",
            "turnover prediction"
        ]

        return any(
            keyword in message
            for message in user_messages
            for keyword in prediction_keywords
        )

    def ml_prediction_succeeded(state: AgentState):
        for item in state.get("tool_results", []):
            if item.get("tool") != "employee_attrition_prediction":
                continue

            result = item.get("result", {})
            status = result.get("status", "")

            if status in {"error", "missing_information", "failed"}:
                continue

            if status in {"success", "completed", "ok"}:
                return True

            if any(
                key in result
                for key in [
                    "prediction",
                    "risk",
                    "risk_score",
                    "attrition_probability"
                ]
            ):
                return True

        return False

    def route_decision(state: AgentState):
        iteration = state.get("iteration_count", 0)

        if iteration >= 5:
            return "generate"

        action = state.get("selected_action")

        if action == "tools":
            return "tools"

        if action == "ask_user":
            return "end"

        if (
            prediction_required(state)
            and not ml_prediction_succeeded(state)
        ):
            logger.warning(
                "Prediction requested but ML has not succeeded. "
                "Preventing premature finalization."
            )
            return "decision"

        return "generate"

    def tools_node(state: AgentState):
        result = tool_executor.invoke({
            "messages": state["messages"]
        })

        tool_messages = result.get("messages", [])

        logger.info(
            "Tools execution completed | Number of tools: %s",
            len(tool_messages)
        )

        for message in tool_messages:
            logger.info(
                "Tool executed | Name: %s | Status: %s",
                message.name,
                "success" if message.status != "error" else "error"
            )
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

            logger.info(
                "Tool output | Name: %s\n%s",
                message.name,
                json.dumps(
                    parsed,
                    ensure_ascii=False,
                    indent=2,
                    default=str
                )
            )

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
                "Review ALL user messages, not only the initial question.\n"
                "Identify employee features explicitly provided by the user "
                "throughout the conversation.\n"
                "Distinguish known features from missing features.\n"
                "Base factual claims on user messages and tool results.\n"
                "- Answer the user's actual question directly.\n"
                "- Do not introduce employee prediction requirements unless the user explicitly requests an individual attrition prediction.\n"
                "- Do not mention missing employee features or prediction status for general HR research questions.\n"
                "- Only discuss employee-specific prediction when the user's request requires it.\n"
                "Never invent employee values or predictions.\n"
                "Never generate an attrition prediction without all required features.\n"
                "If information is incomplete, list known and missing features "
                "and clearly state that no prediction was performed.\n"
                "Never recommend using attrition predictions for employment decisions."
            )
        )

        conversation = "\n\n".join(
            f"{message.type}: {message.content}"
            for message in state["messages"]
            if message.type in ("human", "tool")
        )

        tool_context = json.dumps(
            state.get("tool_results", []),
            ensure_ascii=False,
            indent=2,
            default=str
        )

        generation_input = HumanMessage(
            content=(
                f"Complete conversation:\n{conversation}\n\n"
                f"Iteration count: {state.get('iteration_count', 0)}\n\n"
                f"Tool results:\n{tool_context}\n\n"
                "Provide the final answer. Accurately distinguish known "
                "employee information from missing information."
            )
        )

        logger.info(
            "Final answer generation started | Iterations: %s",
            state.get("iteration_count", 0)
        )

        response = llm.invoke([
            system_prompt,
            generation_input
        ])

        final_answer = response.content

        if isinstance(final_answer, list):
            final_answer = "\n".join(
                block["text"]
                for block in final_answer
                if isinstance(block, dict) and block.get("type") == "text"
            )

        logger.info(
            "Final answer generated successfully | Characters: %s",
            len(final_answer)
        )

        return {
            "messages": [response],
            "final_answer": final_answer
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

    return builder.compile()
