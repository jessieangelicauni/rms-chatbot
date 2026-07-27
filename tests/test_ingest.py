from langchain_core.documents import Document

import config
from ingest import split_documents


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
        assert len(chunk.page_content) <= config.CHUNK_SIZE + config.CHUNK_OVERLAP


def test_split_documents_generates_unique_doc_ids():
    docs = [Document(
        page_content="This is a test document with varied content. " * 50,
        metadata={"source": "test.docx"},
    )]
    chunks1 = split_documents(docs)
    chunks2 = split_documents(docs)
    for c1, c2 in zip(chunks1, chunks2):
        assert c1.metadata["doc_id"] == c2.metadata["doc_id"]


def test_split_documents_strips_path_from_source():
    docs = [Document(
        page_content="content " * 50,
        metadata={"source": "C:\\Users\\user\\docs\\Manual - EQP Group.docx"},
    )]
    chunks = split_documents(docs)
    for chunk in chunks:
        assert chunk.metadata["source"] == "Manual - EQP Group.docx"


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
