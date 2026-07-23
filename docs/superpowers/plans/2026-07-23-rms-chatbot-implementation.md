# RMS Chatbot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a LangGraph RAG chatbot that answers questions about RMS documentation using local qwen2.5:7b and a Streamlit UI.

**Architecture:** LangGraph stateful graph with five nodes — route_query → retrieve → grade_documents → generate (retrieval path) or route_query → generate_direct (conversational path). ChromaDB stores embeddings from DOCX manuals; document grading filters irrelevant chunks before generation.

**Tech Stack:** Python 3.11+, LangChain, LangGraph, ChatOllama (qwen2.5:7b), OllamaEmbeddings (nomic-embed-text), ChromaDB, Streamlit, DeepEval, pytest

---

## File Map

| File | Responsibility |
|---|---|
| `state.py` | `RMSChatState` TypedDict — shared between graph and nodes |
| `prompts.py` | All four prompt templates (router, grader, RAG generation, direct) |
| `ingest.py` | One-time DOCX → ChromaDB pipeline; run before first use and when docs added |
| `nodes.py` | Five node functions that read/write `RMSChatState` |
| `graph.py` | LangGraph graph wiring all nodes together; exports `build_graph()` |
| `app.py` | Streamlit UI — streaming chat, source attribution, session state |
| `tests/test_prompts.py` | Prompt template formatting tests |
| `tests/test_ingest.py` | Chunking and metadata tests (no Ollama needed) |
| `tests/test_nodes.py` | Node unit tests with mocked LLM |
| `tests/test_graph.py` | Graph integration tests with mocked LLM + retriever |
| `eval/golden_dataset.json` | 7 hand-crafted RMS QA pairs |
| `eval/run_eval.py` | DeepEval evaluation runner |

---

## Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `tests/__init__.py`
- Create: `data/manuals/.gitkeep`
- Create: `eval/.gitkeep`

- [ ] **Step 1: Create requirements.txt**

```
langchain>=0.3.0
langchain-community>=0.3.0
langchain-ollama>=0.2.0
langgraph>=0.2.0
chromadb>=0.5.0
docx2txt>=0.8
streamlit>=1.38.0
deepeval>=1.4.0
pytest>=8.0.0
```

- [ ] **Step 2: Create .gitignore**

```
chroma_db/
__pycache__/
*.pyc
.env
*.egg-info/
.pytest_cache/
```

- [ ] **Step 3: Create directory structure and empty init files**

```bash
mkdir -p tests data/manuals eval
touch tests/__init__.py data/manuals/.gitkeep eval/.gitkeep
```

- [ ] **Step 4: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: all packages install without error. If `docx2txt` fails on Windows, install `python-docx` as a fallback and swap the loader in Task 4.

- [ ] **Step 5: Confirm Ollama models are available**

```bash
ollama list
```

Expected output includes both `qwen2.5:7b` and `nomic-embed-text`. If missing, run:
```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

- [ ] **Step 6: Copy .docx manuals into data/manuals/**

Move all five RMS `.docx` files into `data/manuals/`. Confirm:
```bash
ls data/manuals/
```
Expected: 5 `.docx` files listed.

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt .gitignore tests/__init__.py data/manuals/.gitkeep eval/.gitkeep
git commit -m "chore: initial project scaffold"
```

---

## Task 2: State Definition

**Files:**
- Create: `state.py`

- [ ] **Step 1: Create state.py**

```python
from typing import TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document


class RMSChatState(TypedDict):
    messages: list[BaseMessage]
    question: str
    documents: list[Document]
    answer: str
    route: str
```

- [ ] **Step 2: Verify import works**

```bash
python -c "from state import RMSChatState; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add state.py
git commit -m "feat: add RMSChatState TypedDict"
```

---

## Task 3: Prompts Module

**Files:**
- Create: `prompts.py`
- Create: `tests/test_prompts.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_prompts.py
from prompts import ROUTER_PROMPT, GRADER_PROMPT, RAG_PROMPT, DIRECT_PROMPT


def test_router_prompt_includes_question():
    result = ROUTER_PROMPT.format(question="How do I create an EQP group?")
    assert "How do I create an EQP group?" in result


def test_grader_prompt_includes_question_and_document():
    result = GRADER_PROMPT.format(
        question="What is EIF?",
        document="EIF stands for Equipment Interface.",
    )
    assert "What is EIF?" in result
    assert "EIF stands for Equipment Interface." in result


def test_rag_prompt_includes_context_and_question():
    messages = RAG_PROMPT.format_messages(
        context="Step 1: Navigate to Equipment Groups.",
        chat_history="Human: Hello\nAssistant: Hi there",
        question="How do I create an EQP group?",
    )
    combined = " ".join(str(m.content) for m in messages)
    assert "Step 1: Navigate to Equipment Groups." in combined
    assert "How do I create an EQP group?" in combined


def test_direct_prompt_includes_question():
    messages = DIRECT_PROMPT.format_messages(
        chat_history="",
        question="Hello!",
    )
    combined = " ".join(str(m.content) for m in messages)
    assert "Hello!" in combined
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_prompts.py -v
```

Expected: `ModuleNotFoundError: No module named 'prompts'`

- [ ] **Step 3: Create prompts.py**

```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate


ROUTER_PROMPT = PromptTemplate.from_template(
    """You are a router for an RMS (Recipe Management System) assistant.
Classify the user's question:
- "retrieve": questions about RMS procedures, equipment groups, EIF, recipe parameters, simulator, or account setup
- "direct": greetings, thank-you messages, clarifying follow-ups that don't need new information

Question: {question}
Respond with JSON only: {{"route": "retrieve"}} or {{"route": "direct"}}"""
)

GRADER_PROMPT = PromptTemplate.from_template(
    """You are grading whether a document chunk is relevant to a question.
Be strict — only mark relevant if the chunk directly addresses the question.

Question: {question}
Document chunk: {document}
Respond with JSON only: {{"relevant": "yes"}} or {{"relevant": "no"}}"""
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant for the RMS (Recipe Management System).
Answer the user's question using ONLY the provided context from the RMS manuals.
If the context does not contain enough information to answer, say so clearly — do not guess or fabricate steps.

Be concise and structured. For procedural questions, use numbered steps.
Reference the source document when relevant (e.g., "According to the EIF manual...").

Context:
{context}

Chat History:
{chat_history}"""),
    ("human", "{question}"),
])

DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful RMS assistant. Respond naturally to the user's message.
If they seem to be asking about RMS features, gently redirect them to ask a specific question.

Chat History:
{chat_history}"""),
    ("human", "{question}"),
])
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_prompts.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add prompts.py tests/test_prompts.py
git commit -m "feat: add prompt templates for router, grader, RAG generation, and direct response"
```

---

## Task 4: Document Ingestion Pipeline

**Files:**
- Create: `ingest.py`
- Create: `tests/test_ingest.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ingest.py
from langchain_core.documents import Document
from ingest import split_documents, CHUNK_SIZE, CHUNK_OVERLAP


def test_split_documents_adds_required_metadata():
    docs = [Document(page_content="A" * 2000, metadata={"source": "/path/to/manual.docx"})]
    chunks = split_documents(docs)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "manual.docx"
        assert "chunk_index" in chunk.metadata
        assert "doc_id" in chunk.metadata


def test_split_documents_respects_chunk_size():
    long_text = "word " * 300
    docs = [Document(page_content=long_text, metadata={"source": "test.docx"})]
    chunks = split_documents(docs)
    for chunk in chunks:
        assert len(chunk.page_content) <= CHUNK_SIZE + CHUNK_OVERLAP


def test_split_documents_generates_unique_doc_ids():
    docs = [Document(page_content="A" * 2000, metadata={"source": "test.docx"})]
    chunks = split_documents(docs)
    ids = [c.metadata["doc_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_split_documents_strips_path_from_source():
    docs = [Document(
        page_content="content " * 50,
        metadata={"source": "C:\\Users\\user\\docs\\Manual - EQP Group.docx"},
    )]
    chunks = split_documents(docs)
    for chunk in chunks:
        assert chunk.metadata["source"] == "Manual - EQP Group.docx"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_ingest.py -v
```

Expected: `ModuleNotFoundError: No module named 'ingest'`

- [ ] **Step 3: Create ingest.py**

```python
import hashlib
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
COLLECTION_NAME = "rms_manuals"
CHROMA_PATH = "./chroma_db"


def load_documents(manuals_dir: str) -> list:
    docs = []
    for path in sorted(Path(manuals_dir).glob("*.docx")):
        loader = Docx2txtLoader(str(path))
        docs.extend(loader.load())
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["source"] = Path(source).name
        chunk.metadata["chunk_index"] = i
        chunk.metadata["doc_id"] = hashlib.md5(
            f"{Path(source).name}_{i}".encode()
        ).hexdigest()
    return chunks


def ingest(manuals_dir: str = "./data/manuals") -> None:
    print(f"Loading documents from {manuals_dir}...")
    docs = load_documents(manuals_dir)
    if not docs:
        print("No .docx files found.")
        return
    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )

    existing_ids = set(db.get()["ids"])
    new_chunks = [c for c in chunks if c.metadata["doc_id"] not in existing_ids]

    if not new_chunks:
        print("No new documents to ingest.")
        return

    db.add_documents(
        documents=new_chunks,
        ids=[c.metadata["doc_id"] for c in new_chunks],
    )
    print(f"Ingested {len(new_chunks)} new chunks.")


if __name__ == "__main__":
    ingest()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_ingest.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Run ingestion against real manuals**

```bash
python ingest.py
```

Expected output:
```
Loading documents from ./data/manuals...
Split into NNN chunks.
Ingested NNN new chunks.
```

Confirm `chroma_db/` directory was created.

- [ ] **Step 6: Commit**

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: add document ingestion pipeline with incremental ChromaDB updates"
```

---

## Task 5: Graph Nodes

**Files:**
- Create: `nodes.py`
- Create: `tests/test_nodes.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_nodes.py
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from nodes import (
    route_query, grade_documents, generate, generate_direct,
    _format_chat_history, _format_context,
)


def make_state(**kwargs):
    defaults = {
        "messages": [],
        "question": "How do I create an EQP group?",
        "documents": [],
        "answer": "",
        "route": "",
    }
    return {**defaults, **kwargs}


def llm_response(content: str):
    mock = MagicMock()
    mock.content = content
    return mock


@patch("nodes.get_llm")
def test_route_query_retrieve(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "retrieve"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state(question="How do I map a parameter?"))
    assert result["route"] == "retrieve"


@patch("nodes.get_llm")
def test_route_query_direct(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "direct"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state(question="Hello!"))
    assert result["route"] == "direct"


@patch("nodes.get_llm")
def test_route_query_defaults_to_retrieve_on_bad_json(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("not json")
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state())
    assert result["route"] == "retrieve"


@patch("nodes.get_llm")
def test_route_query_defaults_to_retrieve_on_unknown_value(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"route": "unknown_value"}')
    mock_get_llm.return_value = mock_llm
    result = route_query(make_state())
    assert result["route"] == "retrieve"


@patch("nodes.get_llm")
def test_grade_documents_keeps_relevant(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        llm_response('{"relevant": "yes"}'),
        llm_response('{"relevant": "no"}'),
    ]
    mock_get_llm.return_value = mock_llm
    docs = [
        Document(page_content="relevant content", metadata={}),
        Document(page_content="irrelevant content", metadata={}),
    ]
    result = grade_documents(make_state(documents=docs))
    assert len(result["documents"]) == 1
    assert result["documents"][0].page_content == "relevant content"


@patch("nodes.get_llm")
def test_grade_documents_empty_when_all_irrelevant(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response('{"relevant": "no"}')
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="irrelevant", metadata={})]
    result = grade_documents(make_state(documents=docs))
    assert result["documents"] == []


@patch("nodes.get_llm")
def test_grade_documents_keeps_doc_on_bad_json(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("bad json")
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="content", metadata={})]
    result = grade_documents(make_state(documents=docs))
    assert len(result["documents"]) == 1


def test_format_chat_history_truncates_to_last_6():
    messages = [HumanMessage(content=f"q{i}") for i in range(10)]
    result = _format_chat_history(messages)
    assert "q9" in result
    assert "q4" in result
    assert "q3" not in result
    assert "q0" not in result


def test_format_chat_history_formats_roles():
    messages = [HumanMessage(content="hi"), AIMessage(content="hello")]
    result = _format_chat_history(messages)
    assert "Human: hi" in result
    assert "Assistant: hello" in result


def test_format_context_no_docs():
    result = _format_context([])
    assert "No relevant context found" in result


def test_format_context_includes_source_and_content():
    docs = [Document(page_content="step 1", metadata={"source": "eqp.docx"})]
    result = _format_context(docs)
    assert "eqp.docx" in result
    assert "step 1" in result


@patch("nodes.get_llm")
def test_generate_returns_answer(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("Here are the steps.")
    mock_get_llm.return_value = mock_llm
    docs = [Document(page_content="step 1", metadata={"source": "manual.docx"})]
    result = generate(make_state(documents=docs))
    assert result["answer"] == "Here are the steps."


@patch("nodes.get_llm")
def test_generate_direct_returns_answer(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = llm_response("Hello! How can I help?")
    mock_get_llm.return_value = mock_llm
    result = generate_direct(make_state(question="Hello!"))
    assert result["answer"] == "Hello! How can I help?"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_nodes.py -v
```

Expected: `ModuleNotFoundError: No module named 'nodes'`

- [ ] **Step 3: Create nodes.py**

```python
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_nodes.py -v
```

Expected: `14 passed`

- [ ] **Step 5: Commit**

```bash
git add nodes.py tests/test_nodes.py
git commit -m "feat: add LangGraph node implementations with mocked-LLM tests"
```

---

## Task 6: LangGraph Graph

**Files:**
- Create: `graph.py`
- Create: `tests/test_graph.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_graph.py
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from graph import build_graph
from state import RMSChatState


def initial_state(question: str) -> RMSChatState:
    return RMSChatState(
        messages=[HumanMessage(content=question)],
        question=question,
        documents=[],
        answer="",
        route="",
    )


@patch("nodes.get_llm")
@patch("nodes.get_retriever")
def test_graph_retrieval_path_end_to_end(mock_get_retriever, mock_get_llm):
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="EQP group steps", metadata={"source": "manual.docx"})
    ]
    mock_get_retriever.return_value = mock_retriever

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "retrieve"}'),
        MagicMock(content='{"relevant": "yes"}'),
        MagicMock(content="To create an EQP group, follow these steps..."),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("How do I create an EQP group?"))

    assert result["route"] == "retrieve"
    assert len(result["documents"]) == 1
    assert result["answer"] == "To create an EQP group, follow these steps..."


@patch("nodes.get_llm")
def test_graph_direct_path_end_to_end(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "direct"}'),
        MagicMock(content="Hello! How can I help you with RMS?"),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("Hello!"))

    assert result["route"] == "direct"
    assert result["documents"] == []
    assert result["answer"] == "Hello! How can I help you with RMS?"


@patch("nodes.get_llm")
@patch("nodes.get_retriever")
def test_graph_generates_with_empty_docs_when_all_graded_irrelevant(mock_get_retriever, mock_get_llm):
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="unrelated content", metadata={"source": "manual.docx"})
    ]
    mock_get_retriever.return_value = mock_retriever

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        MagicMock(content='{"route": "retrieve"}'),
        MagicMock(content='{"relevant": "no"}'),
        MagicMock(content="I don't have enough information in the manuals to answer that."),
    ]
    mock_get_llm.return_value = mock_llm

    graph = build_graph()
    result = graph.invoke(initial_state("What is the weather today?"))

    assert result["documents"] == []
    assert "don't have enough information" in result["answer"]
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_graph.py -v
```

Expected: `ModuleNotFoundError: No module named 'graph'`

- [ ] **Step 3: Create graph.py**

```python
from langgraph.graph import END, StateGraph

from nodes import generate, generate_direct, grade_documents, retrieve, route_query
from state import RMSChatState


def _decide_route(state: RMSChatState) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(RMSChatState)

    graph.add_node("route_query", route_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("generate", generate)
    graph.add_node("generate_direct", generate_direct)

    graph.set_entry_point("route_query")

    graph.add_conditional_edges(
        "route_query",
        _decide_route,
        {
            "retrieve": "retrieve",
            "direct": "generate_direct",
        },
    )

    graph.add_edge("retrieve", "grade_documents")
    graph.add_edge("grade_documents", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("generate_direct", END)

    return graph.compile()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_graph.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Run full test suite**

```bash
pytest tests/ -v
```

Expected: all tests pass (prompts + ingest + nodes + graph).

- [ ] **Step 6: Commit**

```bash
git add graph.py tests/test_graph.py
git commit -m "feat: add LangGraph graph wiring route/retrieve/grade/generate nodes"
```

---

## Task 7: Streamlit UI

**Files:**
- Create: `app.py`

- [ ] **Step 1: Create app.py**

```python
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

        for event in graph.stream(state, stream_mode=["messages", "values"]):
            if "messages" in event:
                chunk, _ = event["messages"]
                if hasattr(chunk, "content") and chunk.content:
                    full_response += chunk.content
                    response_placeholder.markdown(full_response + "▌")
            if "values" in event:
                docs = event["values"].get("documents", [])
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
```

- [ ] **Step 2: Launch and manually verify the app**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in a browser. Run through this checklist:

1. Send "Hello!" → expect a conversational reply with no Sources expander
2. Send "How do I create an equipment group?" → expect a numbered-step answer with Sources expander showing the manual filename
3. Send "What is EIF?" → expect an answer grounded in the EIF manual
4. Send a completely off-topic question (e.g., "What is the capital of France?") → expect an "I don't have enough information" response
5. Click **Clear** → chat resets to empty
6. Verify tokens stream in (text appears progressively, not all at once)

- [ ] **Step 2b: Streaming fallback if multi-mode doesn't work**

`stream_mode=["messages", "values"]` requires LangGraph ≥ 0.2.28. If the app crashes with a `ValueError` about stream modes, replace the streaming loop in `app.py` with the simpler invoke approach:

```python
with st.spinner("Thinking..."):
    result = graph.invoke(state)

answer = result["answer"]
sources = list({
    doc.metadata.get("source", "unknown")
    for doc in result.get("documents", [])
})
st.markdown(answer)
if sources:
    with st.expander("Sources"):
        for source in sources:
            st.markdown(f"- {source}")
```

Confirm your LangGraph version first: `pip show langgraph`. Upgrade with `pip install --upgrade langgraph` to restore streaming.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: add Streamlit chat UI with token streaming and source attribution"
```

---

## Task 8: Evaluation Setup

**Files:**
- Create: `eval/golden_dataset.json`
- Create: `eval/run_eval.py`

- [ ] **Step 1: Create eval/golden_dataset.json**

```json
[
  {
    "question": "How do I create an equipment group in RMS?",
    "expected_answer": "To create an equipment group in RMS, navigate to the Equipment Groups section, click New, enter the group name and description, add equipment members, and save."
  },
  {
    "question": "What is EIF in the context of RMS?",
    "expected_answer": "EIF stands for Equipment Interface. It handles communication between RMS and physical equipment, translating recipe parameters into equipment-readable commands."
  },
  {
    "question": "How do I simulate an EIF download in the RMS Simulator?",
    "expected_answer": "Open the RMS Simulator, select the target equipment group, choose a recipe, and trigger the EIF download simulation to verify parameter mapping."
  },
  {
    "question": "What steps are needed to create an RMS UI account?",
    "expected_answer": "An administrator navigates to user management in RMS, creates a new user record, assigns a role and equipment group access, then saves the account."
  },
  {
    "question": "How do I map parameters when creating a recipe?",
    "expected_answer": "In RMS, open the recipe, navigate to the parameter mapping section, link each recipe parameter to the corresponding equipment parameter, then validate and save."
  },
  {
    "question": "How do I apply a recipe to equipment?",
    "expected_answer": "After creating a recipe in RMS, select the target equipment group, assign the recipe, and confirm the application to push the parameter set to the equipment."
  },
  {
    "question": "What is EIF validation and how do I run it in the simulator?",
    "expected_answer": "EIF validation checks that the parameter mapping between RMS and equipment is correct. In the RMS Simulator, select the equipment and recipe, then run EIF validation to check for errors."
  }
]
```

- [ ] **Step 2: Create eval/run_eval.py**

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from graph import build_graph
from state import RMSChatState


def run_graph(question: str, graph) -> tuple[str, list[str]]:
    state = RMSChatState(
        messages=[],
        question=question,
        documents=[],
        answer="",
        route="",
    )
    result = graph.invoke(state)
    answer = result["answer"]
    context = [doc.page_content for doc in result.get("documents", [])]
    return answer, context


def main():
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path) as f:
        dataset = json.load(f)

    graph = build_graph()

    rms_correctness = GEval(
        name="RMS Correctness",
        criteria=(
            "The answer correctly describes RMS procedures as they would appear "
            "in official RMS manuals. Procedure steps are in the correct order "
            "and no steps are fabricated."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.80,
    )

    metrics = [
        FaithfulnessMetric(threshold=0.85),
        AnswerRelevancyMetric(threshold=0.80),
        ContextualPrecisionMetric(threshold=0.75),
        ContextualRecallMetric(threshold=0.75),
        HallucinationMetric(threshold=0.15),
        rms_correctness,
    ]

    test_cases = []
    for item in dataset:
        answer, context = run_graph(item["question"], graph)
        test_cases.append(
            LLMTestCase(
                input=item["question"],
                actual_output=answer,
                expected_output=item["expected_answer"],
                retrieval_context=context,
                context=context,
            )
        )

    evaluate(test_cases, metrics)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2b: Expand golden_dataset.json to 20–30 QA pairs**

The 7 entries above are starting templates. Open each of the five manuals in `data/manuals/` and add 3–5 more QA pairs per manual covering specific steps, field names, error conditions, and edge cases you find in the actual document text. Accurate `expected_answer` values are what make the eval meaningful — copy exact procedure language from the manuals rather than paraphrasing.

- [ ] **Step 3: Verify eval runner loads without error**

```bash
python -c "import eval.run_eval; print('OK')"
```

Expected: `OK` (no import errors; does not invoke the graph)

- [ ] **Step 4: Commit**

```bash
git add eval/golden_dataset.json eval/run_eval.py
git commit -m "feat: add DeepEval evaluation with golden dataset and 6 metrics"
```

---

## Running Evaluations

After all tasks are complete, run the full eval suite:

```bash
python eval/run_eval.py
```

DeepEval will print a table of scores per metric per test case. Target scores:

| Metric | Target |
|---|---|
| Faithfulness | ≥ 0.85 |
| Answer Relevancy | ≥ 0.80 |
| Contextual Precision | ≥ 0.75 |
| Contextual Recall | ≥ 0.75 |
| Hallucination | ≤ 0.15 |
| RMS Correctness (G-Eval) | ≥ 0.80 |

If scores fall below target, tune in this order: chunk size → top-k → prompt wording → grader strictness.

## Adding New Documents

When new `.docx` manuals are added to `data/manuals/`:

```bash
python ingest.py
```

The incremental ID check ensures only new chunks are embedded. No graph or app changes needed.
