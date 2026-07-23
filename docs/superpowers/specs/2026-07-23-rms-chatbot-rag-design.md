# RMS Chatbot RAG System — Design Spec

**Date:** 2026-07-23  
**Stack:** LangChain · LangGraph · qwen2.5:7b (Ollama) · ChromaDB · Streamlit  
**Scope:** Retrieval-Augmented Generation chatbot for Recipe Management System documentation

---

## 1. Architecture Overview

The system is a LangGraph stateful graph (Option B: Agentic RAG with Query Routing). Every user message flows through a router that decides whether retrieval is needed before generation.

```
User Message
     │
     ▼
[route_query] ──── direct ────► [generate_direct]
     │                                  │
  retrieve                              │
     │                                  │
     ▼                                  │
[retrieve]                              │
     │                                  │
     ▼                                  │
[grade_documents]                       │
     │                                  │
  relevant docs                         │
     │                                  │
     ▼                                  │
[generate]                              │
     │                                  │
     └──────────────────────────────────┘
                      │
                      ▼
               Answer + Sources
```

### State Schema

```python
class RMSChatState(TypedDict):
    messages: list[BaseMessage]   # full chat history (Streamlit display)
    question: str                 # current user question
    documents: list[Document]     # retrieved + graded chunks
    answer: str                   # final generated response
    route: str                    # "retrieve" | "direct"
```

### Graph Nodes

| Node | Responsibility |
|---|---|
| `route_query` | LLM classifier — "retrieve" for RMS questions, "direct" for greetings/follow-ups |
| `retrieve` | ChromaDB similarity search, top-k=4 chunks |
| `grade_documents` | Per-chunk LLM relevance scorer; filters irrelevant chunks before generation |
| `generate` | RAG generation with retrieved context + last 3 turns of chat history |
| `generate_direct` | Conversational response with no retrieval (greetings, clarifications) |

All nodes use `qwen2.5:7b` via `ChatOllama`. Router and grader use JSON-mode structured output for predictable latency. Generation uses streaming.

**Grader fallback:** If `grade_documents` filters out all retrieved chunks (zero relevant docs), the graph routes directly to `generate` with an empty context list. The RAG generation prompt instructs the LLM to respond with "I don't have enough information in the manuals to answer that" rather than fabricating an answer.

### File Structure

```
rms-chatbot/
├── app.py              # Streamlit UI
├── graph.py            # LangGraph graph definition
├── nodes.py            # Node implementations
├── prompts.py          # All prompt templates
├── ingest.py           # One-time ingestion script
├── chroma_db/          # Persisted vector store (gitignored)
├── data/
│   └── manuals/        # .docx source files
└── eval/
    ├── golden_dataset.json
    └── run_eval.py
```

---

## 2. Document Ingestion Pipeline

Ingestion runs once at setup and re-runs incrementally when new `.docx` files are added. It is a standalone script (`ingest.py`), not part of the LangGraph graph.

```
.docx files
     │
     ▼
[Docx2txtLoader]                  # per-file, preserves paragraph structure
     │
     ▼
[RecursiveCharacterTextSplitter]
  chunk_size=800
  chunk_overlap=100
  separators=["\n\n", "\n", ". ", " "]
     │
     ▼
[Metadata tagging]                # source filename, chunk index
     │
     ▼
[OllamaEmbeddings: nomic-embed-text]   # local, no external API
     │
     ▼
[ChromaDB]                        # persistent, ./chroma_db/, collection: rms_manuals
```

**Chunking rationale:** 800 characters (~200 tokens) captures multi-paragraph RMS procedures while keeping each chunk well within the 7B model's effective attention window. 100-character overlap prevents procedure steps from being severed at chunk boundaries.

**Incremental updates:** Document IDs are hashed from `filename + chunk_index`. Re-running `ingest.py` skips existing IDs and only embeds new chunks.

**ChromaDB over FAISS:** Persistent across restarts without re-ingestion, supports metadata filtering by source document, handles incremental additions without a full rebuild.

---

## 3. Prompting Strategy

### Router Prompt

```
You are a router for an RMS (Recipe Management System) assistant.
Classify the user's question:
- "retrieve": questions about RMS procedures, equipment groups, EIF,
  recipe parameters, simulator, or account setup
- "direct": greetings, thank-you messages, clarifying follow-ups
  that don't need new information

Question: {question}
Respond with JSON: {"route": "retrieve" or "direct"}
```

### Document Grader Prompt

```
You are grading whether a document chunk is relevant to a question.
Be strict — only mark relevant if the chunk directly addresses the question.

Question: {question}
Document chunk: {document}
Respond with JSON: {"relevant": "yes" or "no"}
```

### RAG Generation Prompt (main system prompt)

```
You are a helpful assistant for the RMS (Recipe Management System).
Answer the user's question using ONLY the provided context from the RMS manuals.
If the context does not contain enough information to answer, say so clearly
— do not guess or fabricate steps.

Be concise and structured. For procedural questions, use numbered steps.
Reference the source document when relevant (e.g., "According to the EIF manual...").

Context:
{context}

Chat History:
{chat_history}

Question: {question}
```

### Direct Response Prompt

```
You are a helpful RMS assistant. Respond naturally to the user's message.
If they seem to be asking about RMS features, gently redirect them to ask
a specific question.

Chat History: {chat_history}
Message: {question}
```

### Chat History Handling

- Full history lives in `RMSChatState.messages` for Streamlit display
- Only the last 6 messages (3 turns) are injected into LLM prompts, formatted as `Human`/`Assistant` pairs
- This keeps token count controlled for qwen2.5:7b without losing conversational context

---

## 4. Streamlit UI

Single-file (`app.py`), streaming chat interface.

```
┌─────────────────────────────────────────┐
│  RMS Chatbot                    [Clear] │
├─────────────────────────────────────────┤
│                                         │
│  [Assistant] Hello! Ask me anything     │
│  about the RMS system.                  │
│                                         │
│  [User] How do I create an EQP group?  │
│                                         │
│  [Assistant] To create an equipment     │
│  group, follow these steps...           │
│  ▸ Source: EQP Group Manual, chunk 3   │
│                                         │
├─────────────────────────────────────────┤
│  Ask a question...          [Send]      │
└─────────────────────────────────────────┘
```

**Behaviors:**

- Chat history in `st.session_state.messages`, persists across Streamlit reruns within the session
- Each assistant response includes a collapsible **Sources** expander listing retrieved chunk source filenames
- Streaming via `ChatOllama` + `st.write_stream()` — tokens appear in real time, masking local model latency
- **Clear** button resets `st.session_state` including LangGraph state
- Graph initialized once at module load via `@st.cache_resource` to avoid rebuilding on every rerun
- Single-user, local tool — no authentication or multi-user session isolation

---

## 5. Evaluation

### Framework: DeepEval

DeepEval is used over RAGAS for three reasons:
1. **G-Eval** supports custom domain-specific criteria (RMS procedural correctness)
2. **Hallucination metric** directly catches fabricated RMS steps — critical for a 7B model
3. **pytest integration** fits a standard engineering workflow

### Metrics and Targets

| Metric | Description | Target |
|---|---|---|
| Faithfulness | Answer claims supported by retrieved context only | ≥ 0.85 |
| Answer Relevancy | Answer addresses the question asked | ≥ 0.80 |
| Contextual Precision | Retrieved chunks ranked by relevance (signal-to-noise) | ≥ 0.75 |
| Contextual Recall | Retrieved context contains the information needed | ≥ 0.75 |
| Hallucination | Answer does not contain fabricated information | ≤ 0.15 |
| G-Eval (RMS correctness) | Procedure steps are accurate per source manuals | ≥ 0.80 |

### Latency Target

- p95 end-to-end response ≤ 8 seconds on the retrieval path (route → retrieve → grade → generate)
- Logged per request in `st.session_state` for spot-checking

### Golden Dataset

- 20–30 hand-crafted QA pairs covering all 5 manuals
- Question types: procedural ("How do I map a parameter?"), factual ("What fields are required in EIF?"), edge cases ("What happens if EIF validation fails?")
- Stored at `eval/golden_dataset.json`

### When to Run

Manually before: adding new documents, changing prompts, or changing chunk/retrieval parameters. Not wired into CI (local-only project).

---

## 6. Dependencies

```
langchain
langchain-community
langchain-ollama
langgraph
chromadb
docx2txt
streamlit
deepeval
```

Ollama models required locally:
- `qwen2.5:7b` — LLM for all nodes
- `nomic-embed-text` — embeddings
