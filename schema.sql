-- Schema for bible.db. ingestion.connect() replaces {dim} with the embedding dimension,
-- so this file is not runnable as-is in the sqlite3 CLI.

-- WAL speeds up the build only; build_database() switches the finished file back to DELETE
-- so a read-only app can open it from a folder it cannot write to.
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- 0. Build settings the app must reuse at query time (embedding model, dimension, prefixes).
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 1. Canonical verses (source of truth for exact quotes and citations)
CREATE TABLE IF NOT EXISTS verses (
    id TEXT PRIMARY KEY,              -- e.g. "verse:kjv_psalms_23_1"
    translation TEXT NOT NULL,
    book TEXT NOT NULL,
    book_order INTEGER NOT NULL,
    chapter INTEGER NOT NULL,
    verse_num INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE(translation, book, chapter, verse_num)
);

-- 2. Sliding-window passage chunks (4 verses, stride 2)
CREATE TABLE IF NOT EXISTS passage_chunks (
    chunk_id INTEGER PRIMARY KEY,
    translation TEXT NOT NULL,
    book TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    start_verse INTEGER NOT NULL,
    end_verse INTEGER NOT NULL,
    reference TEXT NOT NULL,          -- e.g. "Psalms 23:1-4"
    text TEXT NOT NULL,
    verse_ids_json TEXT NOT NULL      -- JSON array of verse IDs
);

-- 3. Vector index managed via sqlite-vec (dimension must match the embedding model)
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[{dim}] distance_metric=cosine
);

-- 4. Lexical keyword / phrase search index via FTS5
CREATE VIRTUAL TABLE IF NOT EXISTS verses_fts USING fts5(
    verse_id UNINDEXED,
    reference,
    text
);

-- 5. Directed cross-reference graph edges (votes rank them for LIMIT-N expansion)
CREATE TABLE IF NOT EXISTS cross_refs (
    source_verse_id TEXT NOT NULL REFERENCES verses(id),
    target_verse_id TEXT NOT NULL REFERENCES verses(id),
    source TEXT NOT NULL DEFAULT 'TSK',
    raw_ref TEXT,
    votes INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source_verse_id, target_verse_id, source)
);

CREATE INDEX IF NOT EXISTS idx_xref_source ON cross_refs(source_verse_id, votes DESC);