import json

from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

from prompts import DIRECT_PROMPT, GRADER_PROMPT, RAG_PROMPT, ROUTER_PROMPT

COLLECTION_NAME = "rms_manuals"
CHROMA_PATH = "./chroma_db"
TOP_K = 4

_retriever = None


def get_llm(streaming: bool = False) -> ChatOllama:
    return ChatOllama(model="qwen2.5:7b", streaming=streaming)


def get_retriever():
    global _retriever
    if _retriever is None:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        db = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_PATH,
        )
        _retriever = db.as_retriever(search_kwargs={"k": TOP_K})
    return _retriever


def route_query(state: dict) -> dict:
    llm = get_llm()
    prompt_str = ROUTER_PROMPT.format(question=state["question"])
    response = llm.invoke(prompt_str)
    try:
        result = json.loads(response.content)
        route = result.get("route", "retrieve")
    except (json.JSONDecodeError, AttributeError):
        route = "retrieve"
    if route not in ("retrieve", "direct"):
        route = "retrieve"
    return {**state, "route": route}


def retrieve(state: dict) -> dict:
    retriever = get_retriever()
    docs = retriever.invoke(state["question"])
    return {**state, "documents": docs}


def grade_documents(state: dict) -> dict:
    llm = get_llm()
    relevant_docs = []
    for doc in state["documents"]:
        prompt_str = GRADER_PROMPT.format(
            question=state["question"],
            document=doc.page_content,
        )
        response = llm.invoke(prompt_str)
        try:
            result = json.loads(response.content)
            if result.get("relevant") == "yes":
                relevant_docs.append(doc)
        except (json.JSONDecodeError, AttributeError):
            relevant_docs.append(doc)
    return {**state, "documents": relevant_docs}


def _format_chat_history(messages: list) -> str:
    recent = messages[-6:] if len(messages) > 6 else messages
    lines = []
    for msg in recent:
        if isinstance(msg, HumanMessage):
            lines.append(f"Human: {msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content}")
    return "\n".join(lines)


def _format_context(documents: list) -> str:
    if not documents:
        return "No relevant context found."
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )


def generate(state: dict) -> dict:
    llm = get_llm(streaming=True)
    messages = RAG_PROMPT.format_messages(
        context=_format_context(state.get("documents", [])),
        chat_history=_format_chat_history(state.get("messages", [])),
        question=state["question"],
    )
    response = llm.invoke(messages)
    return {**state, "answer": response.content}


def generate_direct(state: dict) -> dict:
    llm = get_llm(streaming=True)
    messages = DIRECT_PROMPT.format_messages(
        chat_history=_format_chat_history(state.get("messages", [])),
        question=state["question"],
    )
    response = llm.invoke(messages)
    return {**state, "answer": response.content}
