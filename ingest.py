import hashlib
from collections import defaultdict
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


if __name__ == "__main__":
    ingest()
