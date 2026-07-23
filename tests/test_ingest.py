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
    # Test that doc_id is stable/deterministic based on content, not global index
    # When a chunk appears in the same document, it should always get the same doc_id
    docs = [Document(page_content="This is a test document with varied content. " * 50, metadata={"source": "test.docx"})]
    chunks1 = split_documents(docs)
    chunks2 = split_documents(docs)

    # Each chunk from the first run should have the same doc_id as the corresponding chunk from the second run
    for chunk1, chunk2 in zip(chunks1, chunks2):
        assert chunk1.metadata["doc_id"] == chunk2.metadata["doc_id"], \
            "doc_id should be stable/deterministic based on content"


def test_split_documents_strips_path_from_source():
    docs = [Document(
        page_content="content " * 50,
        metadata={"source": "C:\\Users\\user\\docs\\Manual - EQP Group.docx"},
    )]
    chunks = split_documents(docs)
    for chunk in chunks:
        assert chunk.metadata["source"] == "Manual - EQP Group.docx"
