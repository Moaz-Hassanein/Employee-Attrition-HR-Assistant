import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider == "ollama":
        return ChatOllama(
        model=os.getenv("OLLAMA_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=0,
        num_ctx=14000,
        num_predict=4096
    )

    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("OPENAI_MODEL")
        base_url = os.getenv("OPENAI_BASE_URL") or None

        if not api_key or not model:
            raise ValueError(
                "OPENAI_API_KEY and OPENAI_MODEL must be configured."
            )

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


llm = get_llm()


if __name__ == "__main__":
    response = llm.invoke("Say hello in one short sentence.")
    print(response.content)
