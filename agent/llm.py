import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def get_llm(provider: str, model_name: str):
    provider = provider.lower()

    if provider == "ollama":
        return ChatOllama(
            model=model_name,
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=0,
            num_ctx=14000,
            num_predict=4096
        )

    elif provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY must be configured in .env.")

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0
        )

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
