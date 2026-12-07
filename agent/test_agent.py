
from langchain_core.messages import HumanMessage

from agent.graph import graph


def run_test(question: str):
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
    "What are the main factors that influence employee attrition, according to the HR research documents?"
    )
