# Ingest Reconciliation — Content-Aware Chunk Cleanup

**Date:** 2026-07-27
**Status:** Approved

## Problem

`ingest.py` derives each chunk's Chroma document id as `md5(source_filename + chunk_content)` (`ingest.py:32-34`). Ingest then adds any chunk whose id isn't already in the collection (`ingest.py:55-56`), but never deletes anything.

Two consequences:

1. **Content changes.** When a manual's content is edited, re-chunking produces different content strings, so the new chunks get new ids. The old chunks — same source file, stale content — are never recognized as superseded and remain in the DB permanently. Retrieval can then surface both the old and new versions of the same procedure, which is confusing or contradictory to the RAG pipeline.
2. **File deletions.** When a `.docx` is removed from `data/manuals/`, its previously-ingested chunks are never removed either, since nothing in `ingest()` compares the DB's contents against the current directory listing.

## Goal

Ingest reconciles the DB against the current state of `data/manuals/` on every run: chunks for changed content are replaced, chunks for removed files are purged, and chunks for unchanged content are left untouched (no unnecessary re-embedding).

## Architecture

### Data Flow

```
load_documents(manuals_dir)
        ↓
split_documents(docs)  → chunks tagged with source, chunk_index, doc_id
        ↓
group chunks by metadata["source"]
        ↓
current_sources = {p.name for p in manuals_dir glob "*.docx"}
        ↓
guard: if current_sources is empty → warn, stop (no purge, no add)
        ↓
purge_deleted_sources(db, current_sources)
   — deletes all chunks whose source is in the DB but not in current_sources
        ↓
for each source in current_sources present in the freshly split chunks:
    reconcile_source(db, source_name, source_chunks)
        ↓
print summary: chunks added, chunks removed
```

### `purge_deleted_sources(db, current_sources: set[str]) -> int`

- Reads the distinct `source` values present in the DB (`db.get(include=["metadatas"])`).
- For each DB source not in `current_sources`, deletes all its chunks: `db.delete(where={"source": name})`.
- Returns the count of chunks deleted, for the summary line.

### `reconcile_source(db, source_name: str, source_chunks: list[Document]) -> tuple[int, int]`

- Fetches existing chunk ids for this source only: `db.get(where={"source": source_name})["ids"]`.
- Computes `new_ids` from `source_chunks` (already has `doc_id` in metadata from `split_documents`).
- `to_delete = existing_ids - new_ids` → stale chunks from old content, removed via `db.delete(ids=...)`.
- `to_add = new_ids - existing_ids` → new or changed chunks, added via `db.add_documents(...)`.
- Chunks whose id is unchanged are touched by neither call — no re-embedding of unchanged content.
- Returns `(len(to_add), len(to_delete))`.

### `ingest()` orchestration

Becomes the caller of the above, replacing the current flat "diff against whole-collection ids, add-only" block (`ingest.py:55-65`). `load_documents` and `split_documents` are unchanged.

## Safety Guard

If `Path(manuals_dir).glob("*.docx")` yields zero files, `ingest()` prints a warning and returns before calling `purge_deleted_sources` or doing anything else. An empty or misconfigured `MANUALS_DIR` (bad path, unmounted drive, accidental move) must never be interpreted as "all manuals were deleted" and wipe the collection.

## Error Handling

No new failure modes beyond what `ingest()` already has (Ollama embedding calls, Chroma I/O). `db.delete` and `db.get` are calls into the same Chroma client already used for `add_documents`; no new error handling is introduced beyond the empty-directory guard above.

## Testing

New unit tests in `tests/test_ingest.py` for `purge_deleted_sources` and `reconcile_source`, using a small fake object exposing `.get()`, `.delete()`, `.add_documents()` (no real Chroma/Ollama dependency, consistent with existing tests which only exercise the pure `split_documents` function):

- Unchanged source (same ids in DB and in fresh split) → no add, no delete.
- Changed source (fresh split produces a different id set) → old ids deleted, new ids added, matching ids untouched.
- Deleted file (source present in DB, absent from `current_sources`) → all its chunks purged.
- Empty `manuals_dir` → guard trips, `purge_deleted_sources` is never called, DB untouched.

## Out of Scope

- File renames (a renamed source is treated as delete-old + add-new; not specially detected).
- Any change to the `doc_id` hashing scheme itself.
- Any change to `load_documents` or `split_documents`.
