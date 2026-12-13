# Software Requirements Specification (SRS)
**Project:** AI-Enabled Thematic Bible Study Progressive Web App (PWA)  
**Target Environment:** Docker Container on a Small CPU-Only VPS  
**Tech Stack:** Python (FastAPI, Jinja2, HTMX), SQLite (`sqlite-vec` + `FTS5`), Vanilla CSS/JS (Service Worker + IndexedDB)

---

## 1. Purpose & Scope
This document specifies the functional and non-functional requirements for a self-hosted, installable Progressive Web App (PWA) designed for personal thematic Bible study. Users can query abstract or concrete themes (e.g., *"grief"*, *"self-control"*, *"trust in trouble"*), inspect verbatim Scripture passages alongside cross-references, and receive grounded AI thematic synthesis without theological hallucination.

## 2. User Personas & Usage Model
* **Primary User:** Individual researcher/student running a personal instance on a cloud VPS, accessing the app via mobile or desktop browsers as an installed PWA.
* **Interaction Pattern:** Natural-language theme queries, inline cross-reference expansion, and local bookmarking/note-taking that persists across offline sessions.

## 3. Functional Requirements

### FR-1: Thematic Search & AI Synthesis
* **FR-1.1:** The system shall accept a free-text thematic query or study question from the web UI.
* **FR-1.2:** The retrieval layer shall combine semantic vector search (`sqlite-vec`) and lexical keyword search (`FTS5`) over sliding-window Scripture chunks.
* **FR-1.3:** The retrieval layer shall expand 1-hop cross-references from top matching verses and deduplicate overlapping passages.
* **FR-1.4:** The LLM synthesis step shall generate a structured thematic summary strictly grounded in the retrieved passages, citing exact book, chapter, and verse references.

### FR-2: Verbatim Scripture Integrity
* **FR-2.1:** All verse cards displayed in the UI must render the exact text stored in the canonical `verses` table.
* **FR-2.2:** Any Scripture quoted by the LLM must match the retrieved context verbatim; fabricated or uncited references shall be flagged or stripped by post-generation validation.

### FR-3: Interactive Cross-Reference Exploration
* **FR-3.1:** Each returned passage card shall expose an action to inspect linked cross-references.
* **FR-3.2:** Selecting a cross-reference trigger shall fetch and render linked target verses inline via HTMX partial HTML swaps without a full-page reload.

### FR-4: Progressive Web App (PWA) & Offline Study Notes
* **FR-4.1:** The web application shall provide a valid `manifest.webmanifest` (`name`, `short_name`, `start_url`, `display: standalone`, `192x192` and `512x512` icons) and register a service worker over HTTPS.
* **FR-4.2:** Static shell assets (HTML shell, CSS, icons, manifest) shall be cached for offline availability.
* **FR-4.3:** Dynamic thematic AI queries shall follow a Network-First strategy and display a clear offline fallback state when connectivity is unavailable.
* **FR-4.4:** Personal bookmarks, saved themes, and study notes shall persist client-side in `IndexedDB`.

### FR-5: Offline Data Ingestion Pipeline
* **FR-5.1:** A standalone Python CLI ingestion script shall parse both nested single-book JSON files (`{"book": "...", "chapters": [...]}`) and flat full-Bible JSON datasets.
* **FR-5.2:** The ingestion script shall support importing external cross-reference datasets (e.g., Treasury of Scripture Knowledge), resolving book abbreviations, semicolon-delimited lists, single verses, same-chapter ranges, cross-chapter ranges, and chapter-only references.
* **FR-5.3:** The pipeline shall output a self-contained SQLite `.db` file ready to mount into the production Docker container.

## 4. Non-Functional Requirements

### NFR-1: Small CPU VPS Footprint
* The Docker container shall operate reliably within **512 MB – 1 GB RAM** on a single or dual vCPU VPS by offloading heavy embedding and chat LLM inference to external API endpoints and precomputing embeddings offline.

### NFR-2: Responsiveness & Timeouts
* Database lookups (`sqlite-vec` + `FTS5` + `cross_refs`) shall complete in **< 150 ms** on a full-Bible corpus.
* External embedding and LLM requests shall enforce explicit connect/read timeouts and surface clean error alerts in the UI if an upstream provider times out.

### NFR-3: Security & Cost Protection
* AI synthesis routes (`/ask`, `/search`) shall require authentication (e.g., Basic Auth via reverse proxy or bearer/session token) and rate limiting to prevent unauthorized API spend.
* All API keys and configuration parameters shall be supplied via runtime environment variables—never hardcoded in source code or Docker images.