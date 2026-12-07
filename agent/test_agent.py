
from langchain_core.messages import HumanMessage

from agent.llm import get_llm
from agent.graph import build_graph


def run_test(question: str, provider: str, model_name: str):
    llm = get_llm(provider, model_name)
    graph = build_graph(llm)

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "iteration_count": 0,
        "selected_action": "",
        "tool_results": [],
        "iteration_logs": [],
        "pending_question": None,
        "final_answer": None
    }

    print("\n" + "=" * 70)
    print(f"PROVIDER: {provider}")
    print(f"MODEL: {model_name}")
    print(f"USER QUESTION: {question}")
    print("=" * 70)

    try:
        result = graph.invoke(initial_state)

        while result.get("pending_question"):
            pending_question = result["pending_question"]

            print(f"\nAGENT: {pending_question}")
            user_answer = input("\nYOU: ").strip()

            if not user_answer:
                print("Please provide an answer.")
                continue

            result["messages"].append(
                HumanMessage(content=user_answer)
            )

            result["pending_question"] = None
            result["selected_action"] = ""

            result = graph.invoke(result)

        print("\nFINAL ANSWER:")
        print(result.get("final_answer"))

        print("\nITERATION LOGS:")
        for log in result.get("iteration_logs", []):
            print(log)

        print("\nTOTAL ITERATIONS:")
        print(result.get("iteration_count"))

    except Exception as exc:
        print(f"\nAGENT ERROR: {exc}")


if __name__ == "__main__":
    run_test(
        question = """
        I want to understand the attrition risk for an employee working as a
        Sales Representative in the Sales department.

        Identify the benefits available for this job role, and explain what
        HR research says about the factors influencing employee retention.

        Also, assess this employee's attrition risk using the ML prediction tool.
        Ask me for any missing employee information needed to make the prediction.
        """,
        provider="ollama",
        model_name="qwen3.5:4b"
    )
