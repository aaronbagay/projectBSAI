# Phased Implementation Checklist
**Project:** AI-Enabled Thematic Bible Study PWA

---

## Phase 1: Offline Ingestion & SQLite Database Build
- [x] Create project directory structure (`app/`, `scripts/`, `data/`).
- [x] Write `schema.sql` defining `verses`, `passage_chunks`, `vec_chunks` (`sqlite-vec`), `verses_fts` (`FTS5`), and `cross_refs`.
- [x] Implement `scripts/ingest.py` supporting nested book JSON (`Psalms.json` structure) and flat full-Bible JSON datasets.
- [x] Implement the 4-verse sliding-window chunker (`window=4, step=2`) with chapter boundary enforcement and tail coverage.
- [x] Implement the cross-reference parser (semicolon splitting, book alias map, single verses, same-chapter ranges, cross-chapter ranges, chapter-only caps).
- [ ] Generate embeddings via API/Ollama and build `data/bible.db`.
- [ ] Run sanity SQL checks confirming row counts, `vec_chunks` KNN queries, `verses_fts` searches, and `cross_refs` joins.

## Phase 2: FastAPI + Jinja2 + HTMX Core Application
- [ ] Create `app/config.py` using environment variables for API keys, model names, and `/data/bible.db` path.
- [ ] Implement `app/db.py` with WAL mode, `busy_timeout`, `sqlite-vec` extension loading, KNN search, `FTS5` search, and cross-reference lookup helpers.
- [ ] Implement `app/retrieval.py` combining KNN + `FTS5` via Reciprocal Rank Fusion (RRF), 1-hop cross-reference expansion, async LLM synthesis (`httpx.AsyncClient`), and bracketed citation verification.
- [ ] Build `app/main.py` using FastAPI's `lifespan` manager, `asyncio.to_thread` wrappers for SQLite reads, and a `/health` endpoint.
- [ ] Create Jinja2 templates (`base.html`, `index.html`, `partials/results.html`, `partials/xrefs.html`) and clean responsive CSS (`static/styles.css`).
- [ ] Verify end-to-end thematic queries locally on sample themes (*"grief"*, *"self-control"*).

## Phase 3: Progressive Web App (PWA) & Offline Study Notes
- [ ] Create `app/static/manifest.webmanifest` with app metadata, `display: standalone`, theme colors, and `192x192` + `512x512` PNG icons.
- [ ] Implement `app/static/sw.js` with versioned **Cache-First** caching for `/static/*` shell assets and **Network-First** fallback handling for `/search` and `/xrefs/*`.
- [ ] Implement `app/static/app.js` to register the service worker and provide `IndexedDB` storage for personal bookmarks and study notes.
- [ ] Audit PWA installability and offline shell behavior in browser DevTools (Application $\rightarrow$ Manifest & Service Workers).

## Phase 4: Dockerization & Small CPU VPS Deployment
- [ ] Write a multi-stage `Dockerfile` using `python:3.12-slim`, pinned `requirements.txt`, and a non-root runtime user.
- [ ] Write `docker-compose.yml` mounting `./data:/data`, passing `.env` secrets, configuring `/health` healthcheck, and setting container memory limits (`mem_limit: 512m`).
- [ ] Configure Caddy or Nginx reverse proxy in front of the container for automatic HTTPS and Basic Auth / rate limiting on `/search`.
- [ ] Run the 12-query benchmark evaluation suite against the live container and verify citation accuracy.
- [ ] Schedule automated off-VPS backups of `data/bible.db`.