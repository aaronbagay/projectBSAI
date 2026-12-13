# System Architecture & Design Document
**Project:** AI-Enabled Thematic Bible Study PWA

---

## 1. Architectural Overview
The system separates **offline data preparation** (chunking, embedding, and building the SQLite artifact on a workstation) from **lightweight online serving** (a stateless Python container mounted to a persistent SQLite volume behind an HTTPS reverse proxy).

```text
+-------------------------------------------------------------------+
|                   Client Browser / Installed PWA                  |
|  - Service Worker (Cache-First static shell, Network-First API)   |
|  - IndexedDB (Personal study notes, bookmarks, recent queries)    |
|  - Jinja2 HTML + HTMX partial swaps (hx-post / hx-get)            |
+---------------------------------+---------------------------------+
                                  | HTTPS (TLS Termination)
                                  v
+-------------------------------------------------------------------+
|               Reverse Proxy (Caddy / Nginx)                       |
|  - Automatic HTTPS certificates                                   |
|  - Basic Auth / Rate Limiting on AI endpoints                     |
+---------------------------------+---------------------------------+
                                  | HTTP (Internal Docker Network)
                                  v
+-------------------------------------------------------------------+
|            Docker Container: Python FastAPI Service               |
|  - Lifespan-managed SQLite reader + async httpx client            |
|  - Hybrid Retriever: sqlite-vec KNN + FTS5 BM25 + RRF Fusion      |
|  - 1-Hop Cross-Reference Expander + Citation Verifier             |
+----------------+----------------------------------+---------------+
                 | Read-Only / WAL                  | Async HTTPS
                 v                                  v
+---------------------------------+  +------------------------------+
| Persistent Volume: /data/       |  | External Inference APIs      |
| - bible.db (SQLite + sqlite-vec |  | - Embedding Endpoint         |
|   + FTS5 + cross_refs)          |  | - Chat Completion Endpoint   |
+---------------------------------+  +------------------------------+
```

---

## 2. Database Design (`schema.sql`)
All canonical text, sliding-window passage chunks, vector indexes, full-text indexes, and cross-reference edges reside in a single SQLite file.

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- 1. Canonical verses (source of truth for exact quotes and citations)
CREATE TABLE IF NOT EXISTS verses (
    id TEXT PRIMARY KEY,              -- e.g. "kjv_psalms_23_1"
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
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    translation TEXT NOT NULL,
    book TEXT NOT NULL,
    chapter INTEGER NOT NULL,
    start_verse INTEGER NOT NULL,
    end_verse INTEGER NOT NULL,
    reference TEXT NOT NULL,          -- e.g. "Psalms 23:1-4"
    text TEXT NOT NULL,
    verse_ids_json TEXT NOT NULL      -- JSON array of verse IDs
);

-- 3. Vector index managed via sqlite-vec (dimension must match embedding model)
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[768] distance_metric=cosine
);

-- 4. Lexical keyword / phrase search index via FTS5
CREATE VIRTUAL TABLE IF NOT EXISTS verses_fts USING fts5(
    verse_id UNINDEXED,
    reference,
    text
);

-- 5. Directed cross-reference graph edges
CREATE TABLE IF NOT EXISTS cross_refs (
    source_verse_id TEXT NOT NULL REFERENCES verses(id),
    target_verse_id TEXT NOT NULL REFERENCES verses(id),
    source TEXT NOT NULL DEFAULT 'TSK',
    raw_ref TEXT,
    PRIMARY KEY (source_verse_id, target_verse_id, source)
);

CREATE INDEX IF NOT EXISTS idx_xref_source ON cross_refs(source_verse_id);
```

---

## 3. Retrieval & Synthesis Pipeline
1. **Query Embedding:** The user's theme query is sent asynchronously (`httpx.AsyncClient`) to the configured embedding endpoint using the exact same model and vector dimension used during ingestion.
2. **Hybrid Candidate Retrieval (SQLite via `asyncio.to_thread`):**
   * **Semantic Leg:** Query `vec_chunks` using KNN cosine distance (`k = 15`) and join `passage_chunks`.
   * **Lexical Leg:** Query `verses_fts` (`MATCH`) for exact term hits (important for theological terms, names, or specific phrasing).
   * **Fusion:** Combine ranked lists via **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
3. **1-Hop Cross-Reference Expansion:** Extract constituent `verse_ids` from the top fused chunks, query `cross_refs` (`LIMIT 5` per seed verse), and append unseen target verses labeled with their originating citation.
4. **Grounded LLM Synthesis:** Format the top 6–8 passages into a numbered context block and send to the chat LLM with `temperature = 0.2`.
5. **Post-Generation Citation Validation:** Extract all `[Book Chapter:Verse]` references in the model's response and verify each against the retrieved passage map before rendering HTML.

---

## 4. Application Module Layout
```text
bible-study-pwa/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── schema.sql
├── scripts/
│   └── ingest.py                # Offline JSON + cross-ref -> SQLite builder
├── app/
│   ├── main.py                  # FastAPI routes, lifespan, /health
│   ├── config.py                # Pydantic settings from env vars
│   ├── db.py                    # SQLite + sqlite-vec helper queries
│   ├── retrieval.py             # Hybrid search, RRF, cross-ref expansion, LLM
│   ├── templates/
│   │   ├── base.html            # Shell, manifest/SW registration, CSS vars
│   │   ├── index.html           # Search form, study workspace, notes drawer
│   │   └── partials/
│   │       ├── results.html     # AI summary + verbatim passage cards
│   │       └── xrefs.html       # Inline cross-reference list
│   └── static/
│       ├── styles.css
│       ├── app.js               # IndexedDB notes/bookmarks + SW registration
│       ├── manifest.webmanifest
│       ├── sw.js
│       └── icons/
└── data/
    └── bible.db                 # Mounted persistent SQLite database
```

---

## 5. PWA Caching & Storage Design
* **Service Worker (`sw.js`):**
  * `install`: Pre-caches `/`, `/static/styles.css`, `/static/app.js`, `/static/manifest.webmanifest`, and app icons under a versioned cache key (e.g., `bible-pwa-v1`).
  * `activate`: Deletes stale cache buckets from prior versions.
  * `fetch`: Applies **Cache-First** to `/static/*` assets and **Network-First** (with a graceful offline HTML fragment fallback) to `/search` and `/xrefs/*`.
* **Client Persistence (`IndexedDB`):** Stores `bookmarks` (`verse_id`, `reference`, `text`, `created_at`) and `notes` (`id`, `theme`, `content`, `linked_refs`, `updated_at`) locally on the user's device.