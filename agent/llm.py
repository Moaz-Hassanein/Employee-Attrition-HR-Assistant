import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
    temperature=0
)

if __name__ == "__main__":
    response = llm.invoke("Say hello in one short sentence.")
    print(response.content)