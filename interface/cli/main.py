from langchain_core.messages import HumanMessage


from agent.llm import get_llm
from agent.graph import build_graph

import warnings

warnings.filterwarnings(
    "ignore",
    message="Model .* uses fixed sampling defaults.*",
    category=UserWarning
)

def create_initial_state(question: str):
    return {
        "messages": [HumanMessage(content=question)],
        "iteration_count": 0,
        "selected_action": "",
        "tool_results": [],
        "iteration_logs": [],
        "pending_question": None,
        "final_answer": None,
    }


def run_query(graph, question: str):
    result = graph.invoke(create_initial_state(question))

    while result.get("pending_question"):
        print(f"\nAGENT: {result['pending_question']}")

        user_answer = input("YOU: ").strip()

        if not user_answer:
            print("Please provide an answer.")
            continue

        result["messages"].append(HumanMessage(content=user_answer))
        result["pending_question"] = None
        result["selected_action"] = ""

        result = graph.invoke(result)

    print("\n" + "=" * 70)
    print("HR ASSISTANT:")
    print(result.get("final_answer") or "No final answer was generated.")
    print("=" * 70)


def main():
    print("=" * 70)
    print("EMPLOYEE ATTRITION HR ASSISTANT")
    print("=" * 70)

    print("\nSelect Provider:")
    print("1. Ollama")
    print("2. Gemini")

    provider_choice = input("Choice: ").strip()

    providers = {
        "1": "ollama",
        "2": "gemini",
    }

    provider = providers.get(provider_choice)

    if not provider:
        print("Invalid choice.")
        return

    models = {
        "ollama": {
            "1": "qwen3.5:4b",
        },
        "gemini": {
            "1": "gemini-3.5-flash-lite",
        },
    }

    print("\nSelect Model:")

    for key, model in models[provider].items():
        print(f"{key}. {model}")

    model_choice = input("Choice: ").strip()
    model_name = models[provider].get(model_choice)

    if not model_name:
        print("Invalid model choice.")
        return

    try:
        llm = get_llm(provider, model_name)
        graph = build_graph(llm)
    except Exception as exc:
        print(f"Failed to initialize agent: {exc}")
        return

    print("\nAgent is ready. Type 'exit' to quit.")

    while True:
        question = input("\nYOU: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            run_query(graph, question)
        except Exception as exc:
            print(f"\nAGENT ERROR: {exc}")


if __name__ == "__main__":
    main()
