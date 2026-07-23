import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import config
from graph import build_graph
from state import RMSChatState

st.set_page_config(page_title="RMS Chatbot", layout="centered")
st.title("RMS Chatbot")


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


if "messages" not in st.session_state:
    st.session_state.messages = []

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

        for mode, data in get_graph().stream(state, stream_mode=["messages", "values"]):
            if mode == "messages":
                chunk, metadata = data
                if metadata.get("langgraph_node") in config.STREAM_NODES:
                    if hasattr(chunk, "content") and chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")
            elif mode == "values":
                docs = data.get("documents", [])
                if docs:
                    sources = list({
                        doc.metadata.get("source", "unknown") for doc in docs
                    })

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
