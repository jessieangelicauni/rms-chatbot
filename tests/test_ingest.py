from langchain_core.documents import Document

import config
from ingest import split_documents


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
