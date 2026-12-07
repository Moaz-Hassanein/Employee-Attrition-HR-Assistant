import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import warnings

from langchain_core.messages import HumanMessage, AIMessage

from agent.llm import get_llm
from agent.graph import build_graph

warnings.filterwarnings(
    "ignore",
    message="Model .* uses fixed sampling defaults.*",
    category=UserWarning
)


st.set_page_config(
    page_title="Employee Attrition HR Assistant",
    page_icon="🤖",
    layout="wide"
)


st.markdown("""
<style>
    .stApp {
        background-color: #151A17;
        color: #E5EAE6;
    }

    [data-testid="stHeader"] {
        background-color: #151A17;
    }

    [data-testid="stSidebar"] {
        background-color: #1B211D;
        border-right: 1px solid #303A32;
    }

    h1, h2, h3 {
        color: #2ECC71;
    }

    [data-testid="stChatMessage"] {
        background-color: #202923;
        border: 1px solid #35443A;
        border-radius: 16px;
        padding: 16px;
    }

    [data-testid="stChatInput"] {
        background-color: #202923;
        border: 1px solid #2ECC71;
        border-radius: 14px;
    }

    [data-testid="stChatInput"] textarea {
        color: #E5EAE6;
    }

    .stButton button {
        background-color: #2ECC71;
        color: #151A17;
        border: none;
        border-radius: 9px;
        font-weight: 600;
    }

    .stButton button:hover {
        background-color: #27AE60;
        color: #FFFFFF;
    }

    [data-baseweb="select"] > div {
        background-color: #202923;
        border-color: #35443A;
    }

    [data-baseweb="input"] input {
        background-color: #202923;
        color: #E5EAE6;
    }

    [data-testid="stMarkdownContainer"] p {
        color: #C8D2CA;
    }

    [data-testid="stSidebar"] label {
        color: #A9DFBF;
    }

    hr {
        border-color: #35443A;
    }
</style>
""", unsafe_allow_html=True)


st.title("🤖 Employee Attrition HR Assistant")
st.caption("Your AI-powered HR assistant")
st.divider()


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_state" not in st.session_state:
    st.session_state.agent_state = None

if "graph" not in st.session_state:
    st.session_state.graph = None

if "llm_config" not in st.session_state:
    st.session_state.llm_config = None


# Sidebar settings
with st.sidebar:
    st.header("⚙️ Settings")

    provider_options = {
        "Ollama": "ollama",
        "Gemini": "gemini"
    }

    provider_label = st.selectbox(
        "LLM Provider",
        list(provider_options.keys())
    )

    provider = provider_options[provider_label]

    models = {
        "ollama": ["qwen3.5:4b"],
        "gemini": ["gemini-3.5-flash-lite"]
    }

    model_name = st.selectbox(
        "Model",
        models[provider]
    )

    if st.button("Initialize Agent", use_container_width=True):
        try:
            with st.spinner("Initializing agent..."):
                llm = get_llm(provider, model_name)
                graph = build_graph(llm)

                st.session_state.graph = graph
                st.session_state.llm_config = (provider, model_name)
                st.session_state.agent_state = None
                st.session_state.messages = []

            st.success("Agent initialized successfully!")

        except Exception as exc:
            st.error(f"Failed to initialize agent: {exc}")

    st.divider()

    if st.session_state.graph is not None:
        st.success("Agent is ready")
        st.caption(f"Provider: {provider_label}")
        st.caption(f"Model: {model_name}")
    else:
        st.warning("Initialize the agent first.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_state = None
        st.rerun()


# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
prompt = st.chat_input(
    "Ask your HR question...",
    disabled=st.session_state.graph is None
)


if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                if st.session_state.agent_state is None:
                    state = {
                        "messages": [HumanMessage(content=prompt)],
                        "iteration_count": 0,
                        "selected_action": "",
                        "tool_results": [],
                        "iteration_logs": [],
                        "pending_question": None,
                        "final_answer": None
                    }

                else:
                    state = st.session_state.agent_state.copy()
                    state["messages"] = list(state["messages"])
                    state["messages"].append(
                        HumanMessage(content=prompt)
                    )
                    state["pending_question"] = None
                    state["selected_action"] = ""

                result = st.session_state.graph.invoke(state)

                st.session_state.agent_state = result

                if result.get("pending_question"):
                    answer = result["pending_question"]

                else:
                    answer = (
                        result.get("final_answer")
                        or "No final answer was generated."
                    )

                    st.session_state.agent_state = None

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as exc:
        error_message = f"Agent error: {exc}"

        with st.chat_message("assistant"):
            st.error(error_message)

        st.session_state.messages.append({
            "role": "assistant",
            "content": error_message
        })
