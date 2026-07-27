import json
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import config
from graph import build_graph
from state import RMSChatState

DATASET_PATH = Path("eval/eval_dataset.json")


def _save_to_dataset(question: str, answer: str, sources: list[str]) -> None:
    dataset = []
    if DATASET_PATH.exists() and DATASET_PATH.stat().st_size > 0:
        with open(DATASET_PATH, encoding="utf-8") as f:
            dataset = json.load(f)

    for item in dataset:
        if item["question"] == question:
            item["expected_answer"] = answer
            item["expected_sources"] = sources
            break
    else:
        dataset.append({
            "question": question,
            "expected_answer": answer,
            "expected_sources": sources,
        })

    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

st.set_page_config(page_title="RMS Chatbot", layout="centered")
st.title("RMS Chatbot")

st.markdown(
    """
    <style>
    [data-testid="stChatMessage"] {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_graph():
    return build_graph()


def _to_lc_messages(session_messages: list) -> list:
    """Convert Streamlit session messages to LangChain message objects."""
    return [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in session_messages
    ]


WELCOME_MESSAGE = (
    "Hello! I'm the **RMS Assistant**. I can help you with:\n\n"
    "- Setting up equipment groups and parameters\n"
    "- Creating RMS UI accounts and authorization\n"
    "- Mapping parameters, creating, and applying recipes\n"
    "- Simulating EIF download and validation\n\n"
    "What would you like to know?"
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

_, col_clear = st.columns([8, 1])
with col_clear:
    if st.button("Clear"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.markdown(f"- {source}")

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        state = RMSChatState(
            messages=_to_lc_messages(st.session_state.messages[:-1]),
            question=prompt,
            documents=[],
            answer="",
            route="",
        )

        response_placeholder = st.empty()
        full_response = ""
        sources = []

        response_placeholder.markdown("*Thinking...*")

        for mode, data in get_graph().stream(state, stream_mode=["messages", "values"]):
            if mode == "values":
                docs = data.get("documents", [])
                if docs:
                    sources = list({
                        doc.metadata.get("source", "unknown") for doc in docs
                    })
                if not full_response:
                    route = data.get("route", "")
                    if data.get("documents"):
                        response_placeholder.markdown("*Generating response...*")
                    elif route == "retrieve":
                        response_placeholder.markdown("*Searching manuals...*")
                    elif route == "direct":
                        response_placeholder.markdown("*Generating response...*")
            elif mode == "messages":
                chunk, metadata = data
                if metadata.get("langgraph_node") in config.STREAM_NODES:
                    if hasattr(chunk, "content") and chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")

        response_placeholder.markdown(full_response)

        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.markdown(f"- {source}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources,
        })

        if full_response:
            _save_to_dataset(prompt, full_response, sources)
