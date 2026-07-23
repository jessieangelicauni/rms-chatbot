import json
import re
from functools import lru_cache

from langchain_community.vectorstores import Chroma
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config
from prompts import DIRECT_PROMPT, RAG_PROMPT, ROUTER_PROMPT
from state import RMSChatState


def get_llm(streaming: bool = False) -> ChatOllama:
    return ChatOllama(model=config.LLM_MODEL, streaming=streaming)


@lru_cache(maxsize=1)
def get_retriever():
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
    )
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": config.TOP_K, "fetch_k": config.MMR_FETCH_K},
    )


def _parse_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    return json.loads(cleaned)


def _get_recent_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    limit = config.CHAT_HISTORY_LIMIT
    return messages[-limit:] if len(messages) > limit else list(messages)


def _format_context(documents: list) -> str:
    if not documents:
        return "No relevant context found."
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )


def route_query(state: RMSChatState) -> dict:
    response = get_llm().invoke(ROUTER_PROMPT.format(question=state["question"]))
    try:
        result = _parse_json(response.content)
        route = result.get("route", "retrieve")
    except (json.JSONDecodeError, AttributeError, ValueError):
        route = "retrieve"
    if route not in ("retrieve", "direct"):
        route = "retrieve"
    return {"route": route}


def retrieve(state: RMSChatState) -> dict:
    docs = get_retriever().invoke(state["question"])
    return {"documents": docs}


def generate(state: RMSChatState) -> dict:
    messages = RAG_PROMPT.format_messages(
        context=_format_context(state.get("documents", [])),
        chat_history=_get_recent_messages(state.get("messages", [])),
        question=state["question"],
    )
    response = get_llm(streaming=True).invoke(messages)
    return {"answer": response.content}


def generate_direct(state: RMSChatState) -> dict:
    messages = DIRECT_PROMPT.format_messages(
        chat_history=_get_recent_messages(state.get("messages", [])),
        question=state["question"],
    )
    response = get_llm(streaming=True).invoke(messages)
    return {"answer": response.content}
