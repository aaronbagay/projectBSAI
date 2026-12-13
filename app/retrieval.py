"""
Hybrid retrieval + RRF fusion (verse-level identity) + Ollama synthesis
+ deterministic citation verification.

Design choices (confirmed with you):
- Fusion identity: verse_id (semantic chunks are expanded to constituent
  verse_ids; each verse takes the rank of its best-ranked chunk).
- Ollama for both embedding and chat; non-streaming.
- Failures surface as `UpstreamError`; the route layer maps them to 502.
"""

from __future__ import annotations

import asyncio
import re
import json
from dataclasses import dataclass, field
from typing import Iterable

import httpx

from app import db
from app.config import settings


# ---------------------------------------------------------------------------
# Prompts (verbatim from ai_prompting_evaluation_spec.md §2)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a careful Bible study assistant. Answer using ONLY the numbered \
Scripture passages provided in the user message.

Strict Rules:
1. Quote Scripture verbatim using exact book, chapter, and verse citations \
in brackets, such as [Psalms 34:18].
2. Never invent verses, cite references not present in the provided passages, \
or alter wording inside quotation marks.
3. Organize relevant passages clearly by sub-theme when multiple aspects of \
a topic appear.
4. When cross-referenced passages are included, briefly explain how they \
connect to the primary passages.
5. If none of the provided passages clearly address the query, say so directly.
"""

USER_PROMPT_TEMPLATE = """\
Study Theme or Question: {theme_query}

Retrieved Scripture Passages:
{numbered_context_blocks}

Instructions:
Summarize what these passages teach about the theme above. Group related \
passages under concise headings, quote key lines accurately with \
[Book Chapter:Verse] citations, and note meaningful cross-reference connections.
"""


# ---------------------------------------------------------------------------
# Result shapes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerseHit:
    verse_id: str
    book: str
    book_order: int
    chapter: int
    verse_num: int
    reference: str
    text: str
    score: float


@dataclass(frozen=True)
class XrefHit:
    source_reference: str  # reference of the seed verse it expanded from
    verse_id: str
    reference: str
    text: str
    source: str  # e.g. "TSK"


@dataclass(frozen=True)
class CitationCheck:
    raw: str                        # e.g. "[Psalms 34:18]"
    valid: bool
    matched_verse_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SearchResult:
    query: str
    passages: list[VerseHit]
    xrefs: list[XrefHit]
    summary: str
    citations: list[CitationCheck]


class UpstreamError(Exception):
    """Raised when Ollama (embed or chat) fails or times out."""

    def __init__(self, service: str, detail: str) -> None:
        super().__init__(f"{service}: {detail}")
        self.service = service
        self.detail = detail


# ---------------------------------------------------------------------------
# Ollama clients (non-streaming)
# ---------------------------------------------------------------------------
def _describe(exc: Exception) -> str:
    """httpx timeouts have an empty str(), so always include the exception class."""
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


async def _embed(client: httpx.AsyncClient, query: str) -> list[float]:
    url = f"{settings.embedding_api_url.rstrip('/')}/api/embed"
    try:
        resp = await client.post(
            url,
            json={"model": settings.embedding_model, "input": [query]},
            # First argument is the default for write/pool; httpx.Timeout rejects a
            # call that sets only connect and read.
            timeout=httpx.Timeout(
                settings.embedding_read_timeout,
                connect=settings.embedding_connect_timeout,
            ),
        )
        resp.raise_for_status()
        return resp.json()["embeddings"][0]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise UpstreamError("embedding", _describe(exc)) from exc


async def _chat(client: httpx.AsyncClient, system: str, user: str) -> str:
    url = f"{settings.chat_api_url.rstrip('/')}/api/chat"
    try:
        resp = await client.post(
            url,
            json={
                "model": settings.chat_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {
                    "temperature": settings.llm_temperature,
                    "num_predict": settings.llm_max_tokens,
                },
            },
            timeout=httpx.Timeout(
                settings.chat_read_timeout,
                connect=settings.chat_connect_timeout,
            ),
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise UpstreamError("chat", _describe(exc)) from exc


# ---------------------------------------------------------------------------
# RRF fusion (verse-level)
# ---------------------------------------------------------------------------
def _sanitize_fts(query: str) -> str:
    """Collapse to a safe OR-query over alphanumeric tokens.

    Each token is double-quoted so FTS5 treats it as a plain term: unquoted, an apostrophe
    ("God's") or an operator word typed in capitals ("NOT") is an FTS5 syntax error.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", query)
    return " OR ".join(f'"{t}"' for t in tokens)


def _fuse(
    semantic_ranks: dict[str, int],
    lexical_ranks: dict[str, int],
    k: int,
) -> dict[str, float]:
    """Standard RRF over two verse-level ranked lists."""
    scores: dict[str, float] = {}
    for vid in semantic_ranks.keys() | lexical_ranks.keys():
        s = 0.0
        if vid in semantic_ranks:
            s += 1.0 / (k + semantic_ranks[vid])
        if vid in lexical_ranks:
            s += 1.0 / (k + lexical_ranks[vid])
        scores[vid] = s
    return scores


def _retrieve_top_verses(
    qvec: list[float],
    raw_query: str,
) -> list[VerseHit]:
    """
    Blocking: runs KNN + FTS, fuses at verse level, returns top verses
    ordered by fused score (descending).
    """
    # -- Semantic leg: chunks -> verse ranks (best chunk rank per verse)
    semantic_ranks: dict[str, int] = {}
    for rank, row in enumerate(db.knn_chunks(qvec, settings.knn_k), start=1):
        try:
            verse_ids = json.loads(row["verse_ids_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(verse_ids, list):
            continue
        for vid in verse_ids:
            if isinstance(vid, str) and vid not in semantic_ranks:
                semantic_ranks[vid] = rank

    # -- Lexical leg: verse ranks directly from FTS
    lexical_ranks: dict[str, int] = {
        row["verse_id"]: rank
        for rank, row in enumerate(
            db.fts_verses(_sanitize_fts(raw_query), settings.knn_k), start=1
        )
    }

    # -- Fusion
    fused = _fuse(semantic_ranks, lexical_ranks, settings.rrf_k)
    ordered_ids = sorted(fused, key=lambda v: fused[v], reverse=True)

    # -- Hydrate
    hydrated = db.verses_by_ids(ordered_ids[: settings.top_context_passages])
    hits: list[VerseHit] = []
    for vid in ordered_ids[: settings.top_context_passages]:
        row = hydrated.get(vid)
        if row is None:
            continue
        hits.append(
            VerseHit(
                verse_id=row["id"],
                book=row["book"],
                book_order=row["book_order"],
                chapter=row["chapter"],
                verse_num=row["verse_num"],
                reference=row["reference"],
                text=row["text"],
                score=fused[vid],
            )
        )
    return hits


_MAX_TOTAL_XREFS = 15  # pragmatic cap to keep prompt size bounded


def _expand_xrefs(primaries: list[VerseHit]) -> list[XrefHit]:
    primary_ids = {v.verse_id for v in primaries}
    seen: set[str] = set()
    out: list[XrefHit] = []
    for seed in primaries:
        for row in db.xrefs_for_verse(seed.verse_id, settings.xref_limit_per_seed):
            tid = row["target_verse_id"]
            if tid in primary_ids or tid in seen:
                continue
            seen.add(tid)
            out.append(
                XrefHit(
                    source_reference=seed.reference,
                    verse_id=tid,
                    reference=row["reference"],
                    text=row["text"],
                    source=row["source"],
                )
            )
            if len(out) >= _MAX_TOTAL_XREFS:
                return out
    return out


# ---------------------------------------------------------------------------
# Context formatting for the LLM
# ---------------------------------------------------------------------------
def _group_consecutive(verses: list[VerseHit]) -> list[list[VerseHit]]:
    if not verses:
        return []
    ordered = sorted(verses, key=lambda v: (v.book_order, v.chapter, v.verse_num))
    groups: list[list[VerseHit]] = [[ordered[0]]]
    for v in ordered[1:]:
        last = groups[-1][-1]
        if (
            v.book == last.book
            and v.chapter == last.chapter
            and v.verse_num == last.verse_num + 1
        ):
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def _format_context(primaries: list[VerseHit], xrefs: list[XrefHit]) -> str:
    lines: list[str] = []
    for i, group in enumerate(_group_consecutive(primaries), start=1):
        first, last = group[0], group[-1]
        if len(group) == 1:
            ref = first.reference
        else:
            ref = f"{first.book} {first.chapter}:{first.verse_num}-{last.verse_num}"
        text = " ".join(v.text for v in group)
        lines.append(f'{i}. {ref}\n"{text}"')

    if xrefs:
        lines.append("")
        lines.append("Cross-References (linked from primary passages above):")
        for x in xrefs:
            lines.append(
                f'- From {x.source_reference} → {x.reference} '
                f'({x.source}): "{x.text}"'
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Citation verification (deterministic)
# ---------------------------------------------------------------------------
_CITATION_RE = re.compile(r"\[([1-3]?\s?[A-Za-z\s]+?\s+\d+:\d+(?:-\d+)?)\]")
_CITATION_PARTS_RE = re.compile(
    r"^([1-3]?\s?[A-Za-z\s]+?)\s+(\d+):(\d+)(?:-(\d+))?$"
)

# Common book aliases → canonical lowercase (full name).
# NOTE: This is the same mapping the ingestion pipeline uses
# (data_ingestion_normalization_spec.md §4). Extract to a shared module
# (e.g. app/books.py) once ingest.py is stabilised.
_BOOK_ALIASES: dict[str, str] = {
    "ps": "psalms", "psa": "psalms", "psalm": "psalms",
    "gen": "genesis", "ex": "exodus", "exod": "exodus",
    "lev": "leviticus", "num": "numbers", "deut": "deuteronomy",
    "josh": "joshua", "judg": "judges",
    "1 sam": "1 samuel", "2 sam": "2 samuel",
    "1 kgs": "1 kings", "2 kgs": "2 kings",
    "1 chr": "1 chronicles", "2 chr": "2 chronicles",
    "neh": "nehemiah", "prov": "proverbs", "eccl": "ecclesiastes",
    "isa": "isaiah", "jer": "jeremiah", "lam": "lamentations",
    "ezek": "ezekiel", "dan": "daniel", "hos": "hosea",
    "obad": "obadiah", "hab": "habakkuk", "zeph": "zephaniah",
    "hag": "haggai", "zech": "zechariah", "mal": "malachi",
    "matt": "matthew", "mk": "mark", "lk": "luke", "jn": "john",
    "rom": "romans", "1 cor": "1 corinthians", "2 cor": "2 corinthians",
    "gal": "galatians", "eph": "ephesians", "phil": "philippians",
    "col": "colossians", "1 thess": "1 thessalonians",
    "2 thess": "2 thessalonians", "1 tim": "1 timothy",
    "2 tim": "2 timothy", "tit": "titus", "heb": "hebrews",
    "jas": "james", "1 pet": "1 peter", "2 pet": "2 peter",
    "1 jn": "1 john", "2 jn": "2 john", "3 jn": "3 john",
    "jud": "jude", "rev": "revelation",
}


def _normalize_book(name: str) -> str:
    name = name.lower().replace(".", "").strip()
    name = re.sub(r"^([1-3])\s*", r"\1 ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return _BOOK_ALIASES.get(name, name)


def _verify_citations(
    summary: str,
    primaries: list[VerseHit],
    xrefs: list[XrefHit],
) -> list[CitationCheck]:
    # Build (book_lower, chapter, verse_num) -> verse_id lookup
    lookup: dict[tuple[str, int, int], str] = {}
    for v in primaries:
        lookup[(v.book.lower(), v.chapter, v.verse_num)] = v.verse_id
    for x in xrefs:
        # XrefHit stores only reference; parse from its components
        m = _CITATION_PARTS_RE.match(x.reference)
        if not m:
            continue
        book = _normalize_book(m.group(1))
        lookup[(book, int(m.group(2)), int(m.group(3)))] = x.verse_id

    out: list[CitationCheck] = []
    for raw, inner in _CITATION_RE.findall_with_groups() if False else [
        (m.group(0), m.group(1)) for m in _CITATION_RE.finditer(summary)
    ]:
        parts = _CITATION_PARTS_RE.match(inner.strip())
        if not parts:
            out.append(CitationCheck(raw=raw, valid=False))
            continue
        book = _normalize_book(parts.group(1))
        chapter = int(parts.group(2))
        start = int(parts.group(3))
        end = int(parts.group(4)) if parts.group(4) else start

        matched: list[str] = []
        valid = True
        for vnum in range(start, end + 1):
            vid = lookup.get((book, chapter, vnum))
            if vid is None:
                valid = False
                break
            matched.append(vid)
        out.append(
            CitationCheck(
                raw=raw,
                valid=valid,
                matched_verse_ids=tuple(matched) if valid else (),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Public orchestration
# ---------------------------------------------------------------------------
async def thematic_search(
    client: httpx.AsyncClient,
    query: str,
) -> SearchResult:
    # 1. Embed
    qvec = await _embed(client, query)

    # 2. Hybrid retrieval (blocking, off the loop)
    primaries = await asyncio.to_thread(_retrieve_top_verses, qvec, query)

    # 3. 1-hop xref expansion (blocking)
    xrefs = await asyncio.to_thread(_expand_xrefs, primaries) if primaries else []

    # 4. Grounded synthesis
    context = _format_context(primaries, xrefs)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        theme_query=query, numbered_context_blocks=context
    )
    summary = await _chat(client, SYSTEM_PROMPT, user_prompt)

    # 5. Citation verification
    citations = _verify_citations(summary, primaries, xrefs)

    return SearchResult(
        query=query,
        passages=primaries,
        xrefs=xrefs,
        summary=summary,
        citations=citations,
    )


async def fetch_xrefs(client: httpx.AsyncClient, verse_id: str) -> list[XrefHit]:
    """Public helper for the /xrefs/{verse_id} route."""
    del client  # unused; kept for signature symmetry
    rows = await asyncio.to_thread(
        db.xrefs_for_verse, verse_id, settings.xref_limit_per_seed * 3
    )
    return [
        XrefHit(
            source_reference="",  # route doesn't know the seed reference; template fills in
            verse_id=r["target_verse_id"],
            reference=r["reference"],
            text=r["text"],
            source=r["source"],
        )
        for r in rows
    ]