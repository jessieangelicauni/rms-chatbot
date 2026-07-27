# Ingest Reconciliation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `ingest.py` reconcile the Chroma DB against the current state of `data/manuals/` on every run — replacing chunks for changed content, purging chunks for deleted files, and leaving unchanged content alone.

**Architecture:** Two new pure-ish functions (`reconcile_source`, `purge_deleted_sources`) that take a `db` object as a parameter and diff chunk ids by source, plus a rewritten `ingest()` orchestrator that groups chunks by source, calls both functions, and guards against wiping the collection when `data/manuals/` is empty.

**Tech Stack:** Python, LangChain (`langchain_community.vectorstores.Chroma`), pytest. No new dependencies.

## Global Constraints

- No new third-party dependencies — use only what `ingest.py` and `tests/test_ingest.py` already import.
- Tests must not require a live Ollama server or real ChromaDB persistence — use the `FakeChromaDB` test double and `monkeypatch`, consistent with the existing test file's style (pure-function tests, no live services).
- `load_documents(manuals_dir)` and `split_documents(docs)` signatures and behavior are unchanged (spec: "Out of Scope").
- The `doc_id` hashing scheme (`md5(source + content)`) is unchanged (spec: "Out of Scope").

---

## Reference: current `ingest.py` (before this plan)

```python
import hashlib
import sys
import types
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def load_documents(manuals_dir: str = config.MANUALS_DIR) -> list:
    docs = []
    for path in sorted(Path(manuals_dir).glob("*.docx")):
        docs.extend(Docx2txtLoader(str(path)).load())
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["source"] = Path(source).name
        chunk.metadata["chunk_index"] = i
        chunk.metadata["doc_id"] = hashlib.md5(
            f"{Path(source).name}_{chunk.page_content}".encode()
        ).hexdigest()
    return chunks


def ingest(manuals_dir: str = config.MANUALS_DIR) -> None:
    print(f"Loading documents from {manuals_dir}...")
    docs = load_documents(manuals_dir)
    if not docs:
        print("No .docx files found.")
        return

    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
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

`load_documents` and `split_documents` are untouched by this plan. `ingest()` is fully rewritten across Task 3. `import sys` / `import types` are dead leftovers from a removed workaround and are dropped in Task 3 since that task already rewrites the import block.

---

### Task 1: `reconcile_source()` — per-source chunk diffing

**Files:**
- Modify: `ingest.py` (add function after `split_documents`, before `ingest`)
- Modify: `tests/test_ingest.py` (add `FakeChromaDB` test double + tests)

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `reconcile_source(db, source_name: str, source_chunks: list[Document]) -> tuple[int, int]` — returns `(added_count, deleted_count)`. Relies on `db.get(where=...)` returning `{"ids": [...], "metadatas": [...]}`, `db.delete(ids=...)`, and `db.add_documents(documents=..., ids=...)`. Used by Task 3.
- Also produces the `FakeChromaDB` test double in `tests/test_ingest.py`, reused by Task 2 and Task 3's tests.

- [ ] **Step 1: Write the failing tests**

Add to the top of `tests/test_ingest.py` (after the existing imports) a minimal in-memory stand-in for the subset of the Chroma API `ingest.py` uses, plus tests for `reconcile_source`:

```python
class FakeChromaDB:
    """In-memory stand-in for the Chroma API surface ingest.py depends on."""

    def __init__(self, initial=None):
        self._store = dict(initial) if initial else {}

    def get(self, where=None):
        ids = []
        metadatas = []
        for doc_id, meta in self._store.items():
            if where is None or all(meta.get(k) == v for k, v in where.items()):
                ids.append(doc_id)
                metadatas.append(meta)
        return {"ids": ids, "metadatas": metadatas}

    def delete(self, ids=None, where=None):
        if ids is not None:
            target_ids = ids
        elif where is not None:
            target_ids = self.get(where=where)["ids"]
        else:
            target_ids = list(self._store.keys())
        for doc_id in target_ids:
            self._store.pop(doc_id, None)

    def add_documents(self, documents, ids):
        for doc_id, doc in zip(ids, documents):
            self._store[doc_id] = dict(doc.metadata)


def _chunk(doc_id, source, content="content"):
    return Document(page_content=content, metadata={"source": source, "doc_id": doc_id})


def test_reconcile_source_adds_chunks_when_db_empty():
    from ingest import reconcile_source

    db = FakeChromaDB()
    chunks = [_chunk("id1", "manual.docx"), _chunk("id2", "manual.docx")]

    added, deleted = reconcile_source(db, "manual.docx", chunks)

    assert added == 2
    assert deleted == 0
    assert set(db.get()["ids"]) == {"id1", "id2"}


def test_reconcile_source_no_op_when_unchanged():
    from ingest import reconcile_source

    db = FakeChromaDB({"id1": {"source": "manual.docx"}})
    chunks = [_chunk("id1", "manual.docx")]

    added, deleted = reconcile_source(db, "manual.docx", chunks)

    assert added == 0
    assert deleted == 0
    assert set(db.get()["ids"]) == {"id1"}


def test_reconcile_source_replaces_changed_chunks():
    from ingest import reconcile_source

    db = FakeChromaDB({
        "old1": {"source": "manual.docx"},
        "old2": {"source": "manual.docx"},
    })
    chunks = [_chunk("new1", "manual.docx")]

    added, deleted = reconcile_source(db, "manual.docx", chunks)

    assert added == 1
    assert deleted == 2
    assert set(db.get()["ids"]) == {"new1"}


def test_reconcile_source_ignores_other_sources():
    from ingest import reconcile_source

    db = FakeChromaDB({"other1": {"source": "other.docx"}})
    chunks = [_chunk("id1", "manual.docx")]

    added, deleted = reconcile_source(db, "manual.docx", chunks)

    assert added == 1
    assert deleted == 0
    assert set(db.get()["ids"]) == {"other1", "id1"}
```

Note: `Document` is already imported at the top of `tests/test_ingest.py` (`from langchain_core.documents import Document`) — no new import needed for that.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingest.py -k reconcile_source -v`
Expected: FAIL — `ImportError: cannot import name 'reconcile_source' from 'ingest'`

- [ ] **Step 3: Implement `reconcile_source`**

In `ingest.py`, add this function directly after `split_documents` and before `ingest`:

```python
def reconcile_source(db, source_name: str, source_chunks: list) -> tuple:
    existing_ids = set(db.get(where={"source": source_name})["ids"])
    new_ids = {c.metadata["doc_id"] for c in source_chunks}

    to_delete = existing_ids - new_ids
    to_add = [c for c in source_chunks if c.metadata["doc_id"] not in existing_ids]

    if to_delete:
        db.delete(ids=list(to_delete))
    if to_add:
        db.add_documents(
            documents=to_add,
            ids=[c.metadata["doc_id"] for c in to_add],
        )

    return (len(to_add), len(to_delete))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingest.py -k reconcile_source -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: add reconcile_source for per-source chunk diffing"
```

---

### Task 2: `purge_deleted_sources()` — remove chunks for deleted files

**Files:**
- Modify: `ingest.py` (add function after `reconcile_source`, before `ingest`)
- Modify: `tests/test_ingest.py` (add tests; reuses `FakeChromaDB` from Task 1)

**Interfaces:**
- Consumes: `FakeChromaDB` test double from Task 1 (test-only).
- Produces: `purge_deleted_sources(db, current_sources: set) -> int` — returns count of chunks deleted. Used by Task 3.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_ingest.py`:

```python
def test_purge_deleted_sources_removes_chunks_for_missing_source():
    from ingest import purge_deleted_sources

    db = FakeChromaDB({
        "id1": {"source": "old.docx"},
        "id2": {"source": "old.docx"},
        "id3": {"source": "kept.docx"},
    })

    deleted = purge_deleted_sources(db, current_sources={"kept.docx"})

    assert deleted == 2
    assert set(db.get()["ids"]) == {"id3"}


def test_purge_deleted_sources_no_op_when_all_sources_present():
    from ingest import purge_deleted_sources

    db = FakeChromaDB({"id1": {"source": "kept.docx"}})

    deleted = purge_deleted_sources(db, current_sources={"kept.docx"})

    assert deleted == 0
    assert set(db.get()["ids"]) == {"id1"}


def test_purge_deleted_sources_handles_empty_db():
    from ingest import purge_deleted_sources

    db = FakeChromaDB()

    deleted = purge_deleted_sources(db, current_sources={"kept.docx"})

    assert deleted == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingest.py -k purge_deleted_sources -v`
Expected: FAIL — `ImportError: cannot import name 'purge_deleted_sources' from 'ingest'`

- [ ] **Step 3: Implement `purge_deleted_sources`**

In `ingest.py`, add this function directly after `reconcile_source` and before `ingest`:

```python
def purge_deleted_sources(db, current_sources: set) -> int:
    all_metadatas = db.get()["metadatas"]
    db_sources = {m["source"] for m in all_metadatas if "source" in m}
    stale_sources = db_sources - current_sources

    deleted = 0
    for source_name in stale_sources:
        stale_ids = db.get(where={"source": source_name})["ids"]
        if stale_ids:
            db.delete(where={"source": source_name})
            deleted += len(stale_ids)
    return deleted
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingest.py -k purge_deleted_sources -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: add purge_deleted_sources to clean up chunks for removed files"
```

---

### Task 3: Rewire `ingest()` to reconcile instead of add-only

**Files:**
- Modify: `ingest.py:1-11` (imports), `ingest.py` (full `ingest()` function)
- Modify: `tests/test_ingest.py` (add orchestration tests)

**Interfaces:**
- Consumes: `reconcile_source(db, source_name, source_chunks) -> (added, deleted)` from Task 1; `purge_deleted_sources(db, current_sources) -> deleted` from Task 2; `FakeChromaDB` from Task 1.
- Produces: the final `ingest(manuals_dir=config.MANUALS_DIR) -> None` used at the CLI (`python ingest.py`) and by nothing else in the codebase.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_ingest.py`:

```python
def test_ingest_reconciles_changed_content_and_purges_deleted_files(monkeypatch, tmp_path):
    import ingest

    (tmp_path / "manual.docx").write_bytes(b"")
    (tmp_path / "new.docx").write_bytes(b"")

    def fake_load_documents(manuals_dir):
        return [
            Document(
                page_content="fresh content " * 5,
                metadata={"source": str(tmp_path / "manual.docx")},
            ),
            Document(
                page_content="new file content " * 5,
                metadata={"source": str(tmp_path / "new.docx")},
            ),
        ]

    monkeypatch.setattr(ingest, "load_documents", fake_load_documents)

    seeded_db = FakeChromaDB({
        "stale-id": {"source": "manual.docx"},
        "gone-id": {"source": "gone.docx"},
    })
    monkeypatch.setattr(ingest, "Chroma", lambda **kwargs: seeded_db)
    monkeypatch.setattr(ingest, "OllamaEmbeddings", lambda **kwargs: object())

    ingest.ingest(manuals_dir=str(tmp_path))

    remaining_sources = {meta["source"] for meta in seeded_db.get()["metadatas"]}
    assert "gone.docx" not in remaining_sources
    assert "stale-id" not in seeded_db._store
    assert "manual.docx" in remaining_sources
    assert "new.docx" in remaining_sources


def test_ingest_does_not_touch_db_when_manuals_dir_is_empty(monkeypatch, tmp_path, capsys):
    import ingest

    def fail_if_called(**kwargs):
        raise AssertionError("Chroma should not be constructed when manuals_dir is empty")

    monkeypatch.setattr(ingest, "Chroma", fail_if_called)

    ingest.ingest(manuals_dir=str(tmp_path))

    captured = capsys.readouterr()
    assert "No .docx files found" in captured.out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ingest.py -k "test_ingest_reconciles or test_ingest_does_not_touch_db" -v`
Expected: `test_ingest_reconciles_changed_content_and_purges_deleted_files` FAILS (current `ingest()` never deletes anything, so `"gone.docx"` stays in `remaining_sources` and `"stale-id"` stays in `seeded_db._store`). `test_ingest_does_not_touch_db_when_manuals_dir_is_empty` may already PASS — the current guard checks `docs` after `load_documents`, which happens to also avoid constructing `Chroma` on an empty directory. That's fine; it will still be exercised correctly once Step 3 changes the guard's basis.

- [ ] **Step 3: Rewrite imports and `ingest()`**

In `ingest.py`, replace lines 1-11 (the import block) with:

```python
import hashlib
from collections import defaultdict
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
```

(`sys` and `types` are dropped — they were only used by a workaround stub that no longer exists in this file.)

Then replace the entire `ingest()` function with:

```python
def ingest(manuals_dir: str = config.MANUALS_DIR) -> None:
    print(f"Loading documents from {manuals_dir}...")

    current_sources = {p.name for p in Path(manuals_dir).glob("*.docx")}
    if not current_sources:
        print("No .docx files found.")
        return

    docs = load_documents(manuals_dir)
    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    chunks_by_source = defaultdict(list)
    for chunk in chunks:
        chunks_by_source[chunk.metadata["source"]].append(chunk)

    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PATH,
    )

    purged = purge_deleted_sources(db, current_sources)

    total_added = 0
    total_deleted = 0
    for source_name in current_sources:
        added, deleted = reconcile_source(db, source_name, chunks_by_source.get(source_name, []))
        total_added += added
        total_deleted += deleted

    print(f"Added {total_added} chunks, removed {total_deleted + purged} stale chunks.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ingest.py -v`
Expected: PASS (all tests in the file, including the pre-existing `split_documents` tests and all tests added in Tasks 1-3)

- [ ] **Step 5: Commit**

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: rewire ingest() to reconcile chunks instead of add-only"
```

---

## Self-Review Notes

- **Spec coverage:** "Content changes" handled by `reconcile_source` (Task 1); "File deletions" handled by `purge_deleted_sources` (Task 2); data flow order (guard → purge → reconcile → summary print) implemented in `ingest()` (Task 3); safety guard implemented as the `current_sources` empty-check before any DB object is created (Task 3). All four required test scenarios (unchanged, changed, deleted file, empty directory) are covered.
- **No placeholders:** every step has complete, runnable code; no "add error handling" or "similar to Task N" shorthand.
- **Type/name consistency:** `reconcile_source(db, source_name, source_chunks) -> (int, int)` and `purge_deleted_sources(db, current_sources) -> int` are defined once in Task 1/2 and used with matching names and argument order in Task 3.
