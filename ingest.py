"""Document ingestion pipeline for RMS Chatbot RAG system.

This module loads .docx manuals, splits them into chunks, and stores them in
ChromaDB for retrieval-augmented generation.

Note: sentence_transformers is stubbed in sys.modules before importing
langchain_text_splitters because the installed version of sentence_transformers
triggers a broken torch DLL on this machine. We only use
RecursiveCharacterTextSplitter (which does not need sentence_transformers).
"""

import hashlib
import sys
import types

# Stub sentence_transformers so langchain_text_splitters can be imported
# without triggering a torch DLL failure on this machine.
if "sentence_transformers" not in sys.modules:
    sys.modules["sentence_transformers"] = types.ModuleType("sentence_transformers")

from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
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
