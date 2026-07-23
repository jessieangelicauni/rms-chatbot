import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from graph import build_graph
from state import RMSChatState

st.set_page_config(page_title="RMS Chatbot", layout="centered")
st.title("RMS Chatbot")


@st.cache_resource
def get_graph():
    return build_graph()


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
        graph = get_graph()

        lc_messages = []
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                lc_messages.append(HumanMessage(content=m["content"]))
            else:
                lc_messages.append(AIMessage(content=m["content"]))

        state = RMSChatState(
            messages=lc_messages,
            question=prompt,
            documents=[],
            answer="",
            route="",
        )

        response_placeholder = st.empty()
        full_response = ""
        sources = []

        for mode, data in graph.stream(state, stream_mode=["messages", "values"]):
            if mode == "messages":
                chunk, metadata = data
                # Only stream output from generation nodes — the router and grader
                # also emit LLM messages that must not appear in the chat UI.
                node = metadata.get("langgraph_node", "")
                if node in ("generate", "generate_direct"):
                    if hasattr(chunk, "content") and chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")
            elif mode == "values":
                docs = data.get("documents", [])
                if docs:
                    sources = list({
                        doc.metadata.get("source", "unknown")
                        for doc in docs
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
