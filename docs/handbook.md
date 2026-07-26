# RMS Chatbot — Module Handbook

This handbook walks through every file in the project, line by line, in plain language. Real code is quoted throughout.

---

## 1. `config.py` — The Settings File

Think of this as the single control panel for the whole project. Instead of scattering magic numbers and model names across every file, they all live here. Changing one line here changes behavior everywhere.

```python
LLM_MODEL = "qwen2.5:7b"
```
The name of the AI model that answers questions. `qwen2.5:7b` means the Qwen 2.5 model with 7 billion parameters, running locally via Ollama.

```python
EMBED_MODEL = "nomic-embed-text"
```
A different, smaller model used only for converting text into numbers (called *embeddings*) so that similar texts can be found by math. It does not generate answers — it just understands meaning.

```python
COLLECTION_NAME = "rms_manuals"
```
The name of the bucket inside ChromaDB where all the embedded manual text is stored.

```python
CHROMA_PATH = "./chroma_db"
```
The folder on disk where ChromaDB saves its data. If this folder doesn't exist yet, ChromaDB creates it on first use.

```python
MANUALS_DIR = "./data/manuals"
```
Where the `.docx` manual files are kept. The ingestion script reads from here.

```python
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
```
When a manual is cut into pieces (chunks), each piece is at most 1500 characters long. The 200-character overlap means consecutive chunks share 200 characters at their edges so important sentences don't get split in half.

```python
TOP_K = 8
MMR_FETCH_K = 20
```
When searching the database, retrieve the top 8 most relevant chunks to pass to the AI. `MMR_FETCH_K = 20` means the retriever first fetches 20 candidates internally, then uses a diversity algorithm (MMR — Maximal Marginal Relevance) to pick the best 8. This avoids returning 8 nearly-identical chunks.

```python
CHAT_HISTORY_LIMIT = 6
```
Only the last 6 messages are passed as context to the AI. This keeps prompts from growing too long.

```python
STREAM_NODES = frozenset({"generate", "generate_direct"})
```
A set of node names whose output should be streamed word by word to the user. `frozenset` means this set can never be accidentally changed at runtime.

---

## 2. `state.py` — The Shared Data Container

This file defines the "clipboard" that gets passed between every step in the chatbot's thinking process.

```python
from typing import TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
```
Imports Python's typed dictionary tool, plus LangChain's types for messages and documents.

```python
class RMSChatState(TypedDict):
    messages: list[BaseMessage]
    question: str
    documents: list[Document]
    answer: str
    route: str
```
This class is a strict dictionary template with five fields:

- **`messages`** — The full conversation history (what the human and AI have said so far).
- **`question`** — The current question the user just typed.
- **`documents`** — The relevant manual chunks retrieved from ChromaDB.
- **`answer`** — The final text the AI generates.
- **`route`** — A decision value: either `"retrieve"` (look up the manuals) or `"direct"` (reply conversationally without searching).

Every node in the graph receives this state and returns a partial update to it.

---

## 3. `prompts.py` — The AI's Instruction Scripts

This file defines exactly what you say to the AI before it answers. Think of each prompt as a job briefing given to a worker.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
```
Imports three prompt-building tools from LangChain.

---

### `ROUTER_PROMPT`

```python
ROUTER_PROMPT = PromptTemplate.from_template(
    """You are a router for an RMS (Recipe Management System) assistant.
Classify the user's question:
- "retrieve": questions about RMS procedures, equipment groups, EIF, recipe parameters, simulator, or account setup
- "direct": greetings, thank-you messages, clarifying follow-ups that don't need new information

Question: {question}
Respond with JSON only: {{"route": "retrieve"}} or {{"route": "direct"}}"""
)
```
This prompt is sent to the AI to decide *what kind* of question it received. The `{question}` placeholder gets replaced with the actual user question at runtime. The double braces `{{` and `}}` are how you write a literal `{` or `}` inside a Python f-string-style template. The AI must respond with either `{"route": "retrieve"}` or `{"route": "direct"}` — pure JSON, nothing else, so the code can parse it cleanly.

---

### `RAG_PROMPT`

```python
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant for the RMS (Recipe Management System).
Answer the user's question using the provided context from the RMS manuals.
If the context does not contain the specific information needed, respond with:
"I don't have enough information in the loaded manuals to answer this precisely."
Do NOT ask the user to find or provide documents — the system handles retrieval automatically.
Do NOT fabricate steps that are not in the context.

Be concise and structured. For procedural questions, use numbered steps.
Reference the source document when relevant (e.g., "According to the RMS UI Account manual...").

Context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])
```
This is the prompt used when the system has fetched manual chunks. It has three parts:

- The **system message**: sets the AI's role and strict rules. `{context}` is filled with the retrieved manual text.
- **`MessagesPlaceholder`**: inserts the recent conversation history at this spot. `optional=True` means it's fine if there's no history yet.
- The **human message**: the user's actual question.

The strict rule "Do NOT fabricate steps" prevents hallucination — the AI must only use what's in the context.

---

### `DIRECT_PROMPT`

```python
DIRECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful RMS assistant. Respond naturally to the user's message.
If they seem to be asking about RMS features, gently redirect them to ask a specific question."""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])
```
Used when the AI decides the question is conversational (e.g., "Hello!" or "Thanks!"). No manual context is needed. The system message is short — just be friendly and nudge the user toward RMS-specific questions if they seem to be drifting.

---

## 4. `ingest.py` — Loading Manuals into the Database

This script runs once (or whenever new manuals are added) to read the `.docx` files and store them in ChromaDB so the chatbot can search them.

```python
import hashlib
import sys
import types

if "sentence_transformers" not in sys.modules:
    sys.modules["sentence_transformers"] = types.ModuleType("sentence_transformers")
```
A workaround for a broken library on this machine. `sentence_transformers` is installed but its dependency (`torch`) has a broken DLL. Before any LangChain import loads it, the code replaces it with a fake empty module so the crash never happens. `sys.modules` is Python's registry of all loaded packages.

```python
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
```
Imports the tools needed: a Word document reader, the ChromaDB wrapper, the embedding model, the text splitter, and the project's config.

---

### `load_documents()`

```python
def load_documents(manuals_dir: str = config.MANUALS_DIR) -> list:
    docs = []
    for path in sorted(Path(manuals_dir).glob("*.docx")):
        docs.extend(Docx2txtLoader(str(path)).load())
    return docs
```
Finds every `.docx` file in the manuals folder in alphabetical order (`sorted`). For each file, `Docx2txtLoader` reads it and converts it to a list of LangChain `Document` objects. `docs.extend(...)` adds all those documents to the growing list. Returns the full list of all loaded documents.

---

### `split_documents()`

```python
def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
```
Creates a splitter that cuts text into chunks of up to 1500 characters. It tries to split at paragraph breaks (`\n\n`) first, then line breaks (`\n`), then sentence ends (`. `), then spaces, and finally anywhere as a last resort. This preserves natural reading units as much as possible.

```python
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["source"] = Path(source).name
        chunk.metadata["chunk_index"] = i
        chunk.metadata["doc_id"] = hashlib.md5(
            f"{Path(source).name}_{chunk.page_content}".encode()
        ).hexdigest()
    return chunks
```
After splitting, each chunk gets three extra pieces of metadata stamped on it:

- **`source`**: stripped down to just the filename (e.g., `Manual - EIF.docx` instead of the full path).
- **`chunk_index`**: its position number in the full list.
- **`doc_id`**: an MD5 fingerprint of the filename + content. This unique ID prevents the same chunk from being stored twice.

---

### `ingest()`

```python
def ingest(manuals_dir: str = config.MANUALS_DIR) -> None:
    print(f"Loading documents from {manuals_dir}...")
    docs = load_documents(manuals_dir)
    if not docs:
        print("No .docx files found.")
        return
```
Loads all documents. If the folder is empty, it prints a message and exits early.

```python
    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
    )
```
Splits the documents, then connects to (or creates) the ChromaDB database. The database uses `nomic-embed-text` to convert text to numbers.

```python
    existing_ids = set(db.get()["ids"])
    new_chunks = [c for c in chunks if c.metadata["doc_id"] not in existing_ids]
```
Checks what's already in the database. Only processes chunks whose `doc_id` isn't there yet — this makes ingestion *incremental*: safe to re-run without duplicating data.

```python
    db.add_documents(
        documents=new_chunks,
        ids=[c.metadata["doc_id"] for c in new_chunks],
    )
    print(f"Ingested {len(new_chunks)} new chunks.")
```
Adds only the new chunks. ChromaDB uses `nomic-embed-text` to embed them and stores both the text and the vector.

```python
if __name__ == "__main__":
    ingest()
```
Allows running this file directly: `python ingest.py`.

---

## 5. `nodes.py` — The Brain's Individual Steps

Each function here is one node in the LangGraph — a discrete step in the chatbot's thinking process.

```python
import json
import re
from functools import lru_cache
```
`lru_cache` is a decorator that remembers the result of a function call so it doesn't repeat expensive work.

```python
from langchain_community.vectorstores import Chroma
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config
from prompts import DIRECT_PROMPT, RAG_PROMPT, ROUTER_PROMPT
from state import RMSChatState
```
Imports ChromaDB, message types, the Ollama chat model and embeddings, plus the project's own config, prompts, and state.

---

### `get_llm()`

```python
def get_llm(streaming: bool = False) -> ChatOllama:
    return ChatOllama(model=config.LLM_MODEL, streaming=streaming)
```
Creates a connection to the local `qwen2.5:7b` model. When `streaming=True`, the model sends its response token by token (for the typing effect in the UI). When `streaming=False`, it waits and returns the full response at once.

---

### `get_retriever()`

```python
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
```
Opens the ChromaDB database and returns a retriever object. `@lru_cache(maxsize=1)` means this expensive setup only happens once — every subsequent call gets the already-built retriever instantly. `search_type="mmr"` enables the diversity-aware search described in `config.py`.

---

### `_parse_json()`

```python
def _parse_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    return json.loads(cleaned)
```
A helper that strips away markdown code fences (the AI sometimes wraps JSON in ` ```json ... ``` `) before parsing. This makes JSON parsing robust even if the model adds extra formatting.

---

### `_get_recent_messages()`

```python
def _get_recent_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    limit = config.CHAT_HISTORY_LIMIT
    return messages[-limit:] if len(messages) > limit else list(messages)
```
Returns only the last 6 messages. If there are fewer than 6, returns all of them. This prevents the prompt from growing too long over a long conversation.

---

### `_format_context()`

```python
def _format_context(documents: list) -> str:
    if not documents:
        return "No relevant context found."
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )
```
Converts the list of retrieved document chunks into a single readable string for the AI. Each chunk is labelled with its source filename. If no documents were retrieved, returns a clear fallback message so the AI knows not to guess.

---

### `route_query()` — Node 1

```python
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
```
Asks the AI to classify the question. The AI's response is parsed as JSON. If parsing fails for any reason, or if the AI returns an unexpected value, it defaults to `"retrieve"` — the safer choice. Returns only the `route` field to update in the state.

---

### `retrieve()` — Node 2

```python
def retrieve(state: RMSChatState) -> dict:
    docs = get_retriever().invoke(state["question"])
    return {"documents": docs}
```
Searches ChromaDB for the most relevant manual chunks. The retriever takes the question text, converts it to an embedding using `nomic-embed-text`, finds the 8 closest chunks in the database, and returns them. Updates the `documents` field in state.

---

### `generate()` — Node 3

```python
def generate(state: RMSChatState) -> dict:
    messages = RAG_PROMPT.format_messages(
        context=_format_context(state.get("documents", [])),
        chat_history=_get_recent_messages(state.get("messages", [])),
        question=state["question"],
    )
    response = get_llm(streaming=True).invoke(messages)
    return {"answer": response.content}
```
Used when the question needed manual retrieval. Fills the `RAG_PROMPT` template with the retrieved context, the recent conversation history, and the question. Calls the AI with streaming enabled (so the UI shows the typing effect), then stores the AI's text in the `answer` field.

---

### `generate_direct()` — Node 4

```python
def generate_direct(state: RMSChatState) -> dict:
    messages = DIRECT_PROMPT.format_messages(
        chat_history=_get_recent_messages(state.get("messages", [])),
        question=state["question"],
    )
    response = get_llm(streaming=True).invoke(messages)
    return {"answer": response.content}
```
Used for conversational replies (greetings, thanks). Same structure as `generate()` but uses the simpler `DIRECT_PROMPT` with no context.

---

## 6. `graph.py` — The Wiring Diagram

This file connects all the nodes into a flow.

```python
from langgraph.graph import END, StateGraph

from nodes import generate, generate_direct, retrieve, route_query
from state import RMSChatState
```
Imports LangGraph's graph builder and the `END` marker, then imports all four node functions and the state type.

```python
def _decide_route(state: RMSChatState) -> str:
    return state["route"]
```
A tiny helper that reads the `route` value from state. LangGraph uses this to decide which branch to take after `route_query`.

```python
def build_graph():
    graph = StateGraph(RMSChatState)
```
Creates a new state machine that uses `RMSChatState` as its shared data.

```python
    graph.add_node("route_query", route_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("generate_direct", generate_direct)
```
Registers each node function under a string name.

```python
    graph.set_entry_point("route_query")
```
Declares that every conversation starts at `route_query`.

```python
    graph.add_conditional_edges(
        "route_query",
        _decide_route,
        {
            "retrieve": "retrieve",
            "direct": "generate_direct",
        },
    )
```
After `route_query` runs, call `_decide_route` to read `state["route"]`. If it's `"retrieve"`, go to the `retrieve` node. If it's `"direct"`, skip to `generate_direct`.

```python
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("generate_direct", END)
```
Fixed edges: after `retrieve` always run `generate`. After either `generate` or `generate_direct`, the conversation is done (`END`).

```python
    return graph.compile()
```
Locks the graph into a runnable object. After this, no more nodes or edges can be added.

The full flow looks like this:

```
route_query → [retrieve] → generate → END
            ↘ generate_direct → END
```

---

## 7. `app.py` — The Chat Interface

This is the Streamlit web application the user actually sees.

```python
import json
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

import config
from graph import build_graph
from state import RMSChatState
```
Imports Streamlit (the UI framework), message types, and the project's own modules.

```python
DATASET_PATH = Path("eval/golden_dataset.json")
```
Path to the eval dataset. Used by `_save_to_dataset` to record live conversations.

---

### `_save_to_dataset()`

```python
def _save_to_dataset(question: str, answer: str, sources: list[str]) -> None:
    dataset = []
    if DATASET_PATH.exists():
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
```
Every time the chatbot answers a question, this function saves it to the eval dataset. If the same question already exists, it updates it. If it's new, it appends it. The `for...else` pattern in Python means: "if the loop finished without hitting `break`, run the `else` block" — used here to detect whether the question was found.

---

### Page setup

```python
st.set_page_config(page_title="RMS Chatbot", layout="centered")
st.title("RMS Chatbot")
```
Sets the browser tab title and displays the page heading.

```python
st.markdown("""
    <style>
    [data-testid="stChatMessage"] {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    </style>
    """, unsafe_allow_html=True)
```
Injects a small CSS fix to control the padding inside chat bubbles. `unsafe_allow_html=True` is required for Streamlit to accept raw HTML/CSS.

---

### `get_graph()`

```python
@st.cache_resource
def get_graph():
    return build_graph()
```
Builds the LangGraph once and caches it for the entire Streamlit session. Without `@st.cache_resource`, the graph would be rebuilt from scratch on every user interaction.

---

### `_to_lc_messages()`

```python
def _to_lc_messages(session_messages: list) -> list:
    return [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in session_messages
    ]
```
Converts Streamlit's simple `{"role": "user", "content": "..."}` dictionaries into LangChain's typed message objects (`HumanMessage` / `AIMessage`) that the graph understands.

---

### Welcome message and session state

```python
WELCOME_MESSAGE = (
    "Hello! I'm the **RMS Assistant**. I can help you with:..."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]
```
On first load (when `messages` doesn't exist in session yet), initialize with the welcome message. Streamlit re-runs this entire file on every interaction — `st.session_state` is how you persist data across re-runs.

---

### Clear button

```python
_, col_clear = st.columns([8, 1])
with col_clear:
    if st.button("Clear"):
        st.session_state.messages = []
        st.rerun()
```
Creates a narrow column on the right for a "Clear" button. Clicking it wipes all messages and forces a page re-run from scratch.

---

### Rendering past messages

```python
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.markdown(f"- {source}")
```
Loops through every stored message and renders it as a chat bubble. If a message has sources attached, it shows a collapsible "Sources" panel underneath.

---

### Handling new user input

```python
if prompt := st.chat_input("Ask a question..."):
```
The `:=` "walrus operator" both captures the user's typed text into `prompt` and evaluates to `True` if they typed something. Nothing below runs if the user hasn't sent anything.

```python
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
```
Immediately saves and displays the user's message.

```python
    with st.chat_message("assistant"):
        state = RMSChatState(
            messages=_to_lc_messages(st.session_state.messages[:-1]),
            question=prompt,
            documents=[],
            answer="",
            route="",
        )
```
Creates the initial state for this turn. `messages[:-1]` passes everything *except* the message just sent (the graph handles the current question separately via the `question` field).

```python
        response_placeholder = st.empty()
        full_response = ""
        sources = []
        response_placeholder.markdown("*Thinking...*")
```
Creates an empty placeholder element that will be updated in real time. Starts with "Thinking..." as a loading indicator.

```python
        for mode, data in get_graph().stream(state, stream_mode=["messages", "values"]):
```
Runs the graph in streaming mode. Each iteration yields either a `"messages"` event (a token arriving from the AI) or a `"values"` event (a full state snapshot after a node completes).

```python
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
```
When a full state update arrives, capture the source filenames. Also update the loading message to reflect what the graph is currently doing ("Searching manuals..." vs "Generating response...").

```python
            elif mode == "messages":
                chunk, metadata = data
                if metadata.get("langgraph_node") in config.STREAM_NODES:
                    if hasattr(chunk, "content") and chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")
```
When a token arrives, only display it if it came from a generate node (not the router). Appends the token to `full_response` and updates the placeholder immediately. The `▌` character simulates a blinking cursor.

```python
        response_placeholder.markdown(full_response)

        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.markdown(f"- {source}")
```
When streaming is done, replace the placeholder with the final clean response and show the sources expander.

```python
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources,
        })

        if full_response:
            _save_to_dataset(prompt, full_response, sources)
```
Saves the assistant's response to session state for display on the next re-run, and records it to the eval dataset file.

---

## 8. `conftest.py` — Test Environment Fix

```python
import sys
import types

if "sentence_transformers" not in sys.modules:
    sys.modules["sentence_transformers"] = types.ModuleType("sentence_transformers")
```
Pytest automatically loads `conftest.py` before any test runs. This file does the same broken-DLL workaround as `ingest.py`, but globally for the test session. Without this, any test that imports a LangChain module would crash before the test even starts.

---

## 9. `eval/run_eval.py` — The Quality Checker

This script evaluates how well the chatbot is performing. It runs every question through the live graph and scores the answers.

### File-level constants

```python
LOG_PATH = Path(__file__).parent / "eval_log.jsonl"
DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
```
`Path(__file__).parent` means "the folder this script lives in" (`eval/`). So these paths always point to `eval/eval_log.jsonl` and `eval/eval_dataset.json` regardless of where you run the script from.

```python
THRESHOLD = {
    "recall_at_k": 0.80,
    "mrr": 0.70,
    "answer_relevancy": 0.80,
    "faithfulness": 0.70,
}
```
The minimum scores each metric must reach to be considered passing.

---

### `OllamaJudge`

```python
class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self):
        self._model = ChatOllama(model=config.LLM_MODEL)
```
Creates a wrapper that lets DeepEval use our local `qwen2.5:7b` model as a judge instead of an external API. DeepEval requires you to subclass `DeepEvalBaseLLM` and implement specific methods.

```python
    def load_model(self):
        return self._model
```
Returns the underlying model object when DeepEval asks for it.

```python
    def generate(self, prompt: str) -> str:
        return self._model.invoke(prompt).content
```
Synchronous (normal) generation: send a prompt, get a string back.

```python
    async def a_generate(self, prompt: str) -> str:
        response = await self._model.ainvoke(prompt)
        return response.content
```
Asynchronous generation: same thing but usable with Python's `async/await` for parallel calls.

```python
    def get_model_name(self) -> str:
        return config.LLM_MODEL
```
Returns the model name string so DeepEval can label results.

---

### `run_graph()`

```python
def run_graph(question: str, graph) -> dict:
    state = RMSChatState(
        messages=[], question=question, documents=[], answer="", route=""
    )
    result = graph.invoke(state)
    docs = result.get("documents", [])
    seen: dict[str, bool] = {}
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        if src not in seen:
            seen[src] = True
    return {
        "question": question,
        "answer": result["answer"],
        "context_chunks": [doc.page_content for doc in docs],
        "retrieved_sources": list(seen),
    }
```
Runs one question through the graph with an empty conversation history (each eval question is standalone). Collects the answer and retrieved documents. The `seen` dictionary deduplicates source filenames while preserving the order they were first encountered — important for MRR scoring which is rank-sensitive.

---

### `evaluate_retrieval()`

```python
def evaluate_retrieval(dataset: list, graph_results: list) -> dict | None:
    items = [
        (item, gr)
        for item, gr in zip(dataset, graph_results)
        if item.get("expected_sources")
    ]
    if not items:
        return None
```
Pairs each dataset question with its graph result, but only keeps pairs where the dataset entry has an `expected_sources` field. If none do, returns `None` (skip this layer).

```python
    recall_scores, mrr_scores = [], []
    for item, gr in items:
        expected = set(item["expected_sources"])
        retrieved = gr["retrieved_sources"]
        recall_scores.append(len(expected & set(retrieved)) / len(expected))
```
**Recall@K**: "Of the sources we expected to find, what fraction did we actually retrieve?" `expected & set(retrieved)` is set intersection — sources that appear in both lists.

```python
        rr = next(
            (1.0 / (i + 1) for i, src in enumerate(retrieved) if src in expected),
            0.0,
        )
        mrr_scores.append(rr)
```
**MRR (Mean Reciprocal Rank)**: "How high up in the list was the first correct source?" If the correct source is first, score = 1.0. If second, score = 0.5. If third, score = 0.33. If not found at all, score = 0.0.

```python
    n = len(items)
    return {
        "recall_at_k": round(sum(recall_scores) / n, 4),
        "mrr": round(sum(mrr_scores) / n, 4),
        "n": n,
    }
```
Averages both scores across all evaluated questions. `round(..., 4)` keeps 4 decimal places.

---

### `evaluate_deepeval()`

```python
def evaluate_deepeval(graph_results: list, judge: OllamaJudge) -> tuple[float, float]:
    if not graph_results:
        return 0.0, 0.0
```
Guard against an empty dataset — without this, dividing by zero would crash.

```python
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase
```
These imports are inside the function (lazy imports) so the tests can patch them cleanly.

```python
    relevancy_metric = AnswerRelevancyMetric(
        threshold=THRESHOLD["answer_relevancy"], model=judge
    )
    faithfulness_metric = FaithfulnessMetric(
        threshold=THRESHOLD["faithfulness"], model=judge
    )
```
Creates two metric objects, both using our local `OllamaJudge`. Each metric internally prompts the judge AI to score the answer.

```python
    for i, gr in enumerate(graph_results, 1):
        test_case = LLMTestCase(
            input=gr["question"],
            actual_output=gr["answer"],
            retrieval_context=gr["context_chunks"],
        )
        relevancy_metric.measure(test_case)
        faithfulness_metric.measure(test_case)
        relevancy_scores.append(relevancy_metric.score)
        faithfulness_scores.append(faithfulness_metric.score)
```
For each question, creates a test case and runs both metrics. **Relevancy** asks: "Does the answer actually address the question?" **Faithfulness** asks: "Does the answer only use information from the retrieved context, or did it make things up?"

```python
    return (
        round(sum(relevancy_scores) / len(relevancy_scores), 4),
        round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
    )
```
Returns the average of each metric across all questions.

---

### Helper functions

```python
def _pass(value: float, key: str) -> bool:
    return value >= THRESHOLD[key]
```
Returns `True` if a score meets its threshold.

```python
def _status(value: float, key: str) -> str:
    return "PASS" if _pass(value, key) else "FAIL"
```
Returns the text label.

```python
def _row(label: str, value: float, key: str) -> str:
    return (
        f"  [{_status(value, key)}]  {label:<35} {value:.3f}"
        f"  (>= {THRESHOLD[key]})"
    )
```
Formats a single result row for the console. `{label:<35}` left-aligns the label in a 35-character column. `{value:.3f}` shows 3 decimal places.

```python
def _append_log(entry: dict) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
```
Appends one JSON line to `eval_log.jsonl`. `"a"` mode never overwrites — it always adds to the end. `ensure_ascii=False` allows non-English characters to be stored as-is.

```python
def _print_log_history() -> None:
    if not LOG_PATH.exists():
        return
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return
    ...
    for line in lines:
        e = json.loads(line)
        ...
```
If there are previous eval runs logged, prints a comparison table. Each line in the `.jsonl` file is one JSON object representing one past run.

---

### `main()`

```python
def main() -> None:
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)
```
Loads all eval questions from `eval_dataset.json`.

```python
    graph = build_graph()
    graph_results = []
    for i, item in enumerate(dataset, 1):
        print(f"  [{i}/{len(dataset)}] {item['question'][:60]}")
        graph_results.append(run_graph(item["question"], graph))
```
Builds the graph once, then runs every question through it. Collects all results into a list.

```python
    log_entry: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(dataset),
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "top_k": config.TOP_K,
        "thresholds": THRESHOLD,
    }
```
Starts building the log record for this run with metadata.

```python
    ret = evaluate_retrieval(dataset, graph_results)
    ...
    judge = OllamaJudge()
    answer_relevancy, faithfulness = evaluate_deepeval(graph_results, judge)
```
Runs all three evaluation layers in sequence.

```python
    layer1_pass = log_entry["retrieval"] is None or (
        log_entry["retrieval"]["recall_pass"] and log_entry["retrieval"]["mrr_pass"]
    )
    log_entry["overall_pass"] = (
        layer1_pass
        and log_entry["answer_relevancy_pass"]
        and log_entry["faithfulness_pass"]
    )
```
Overall PASS requires all active layers to pass. Layer 1 is treated as passing if it was skipped (no `expected_sources` in dataset) — skipping is not failing.

```python
if __name__ == "__main__":
    main()
```
Allows running directly: `python eval/run_eval.py`.

---

## How Everything Connects

```
User types a question in app.py
    │
    ▼
graph.py builds the flow:
    route_query (nodes.py) — classify question
    │
    ├─ "retrieve" → retrieve (nodes.py) — search ChromaDB
    │               ↓
    │               generate (nodes.py) — answer using manual context
    │
    └─ "direct"  → generate_direct (nodes.py) — conversational reply
    │
    ▼
app.py streams the answer back to the user

Separately:
    python ingest.py          → reads data/manuals/*.docx → stores in ChromaDB
    python eval/run_eval.py   → runs all questions → scores the chatbot
```
