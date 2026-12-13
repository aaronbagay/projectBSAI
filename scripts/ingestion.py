"""Offline build of the Bible study database (Phase 1).

Reads Bible JSON (+ optional OpenBible cross-references), chunks it, embeds the chunks
through an OpenAI-compatible /embeddings endpoint (Ollama exposes one at /v1), and writes a
self-contained SQLite file (verses, chunks, sqlite-vec index, FTS5, cross-references).

    python ingestion.py build --out data/bible.db --xrefs cross_references.txt Psalms.json
    python ingestion.py verify data/bible.db

Embedding settings come from environment variables (see EmbeddingConfig.from_env).
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import sqlite3
import struct
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx


class IngestionError(RuntimeError):
    """Raised for bad input data or a failed build step."""


CANON_BOOKS: list[str] = [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra",
    "Nehemiah", "Esther", "Job", "Psalms", "Proverbs", "Ecclesiastes", "Song of Solomon",
    "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos",
    "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah",
    "Malachi", "Matthew", "Mark", "Luke", "John", "Acts", "Romans", "1 Corinthians",
    "2 Corinthians", "Galatians", "Ephesians", "Philippians", "Colossians",
    "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus", "Philemon",
    "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John", "Jude",
    "Revelation",
]
BOOK_ORDER: dict[str, int] = {name.lower(): i for i, name in enumerate(CANON_BOOKS, start=1)}
BOOK_DISPLAY: dict[str, str] = {name.lower(): name for name in CANON_BOOKS}


BOOK_ALIASES : dict[str, str] = {
    # Pentateuch
    "gen": "genesis",
    "ge": "genesis",
    "gn": "genesis",
    "ex": "exodus",
    "exod": "exodus",
    "exo": "exodus",
    "lev": "leviticus",
    "le": "leviticus",
    "lv": "leviticus",
    "num": "numbers",
    "nu": "numbers",
    "nm": "numbers",
    "nb": "numbers",
    "deut": "deuteronomy",
    "dt": "deuteronomy",
    # Historical
    "josh": "joshua",
    "jos": "joshua",
    "judg": "judges",
    "jdg": "judges",
    "jg": "judges",
    "ruth": "ruth",
    "ru": "ruth",
    "1 sam": "1 samuel",
    "1sa": "1 samuel",
    "1 sm": "1 samuel",
    "2 sam": "2 samuel",
    "2sa": "2 samuel",
    "2 sm": "2 samuel",
    "1 kgs": "1 kings",
    "1ki": "1 kings",
    "1 kings": "1 kings",
    "2 kgs": "2 kings",
    "2ki": "2 kings",
    "2 kings": "2 kings",
    "1 chr": "1 chronicles",
    "1ch": "1 chronicles",
    "2 chr": "2 chronicles",
    "2ch": "2 chronicles",
    "ezr": "ezra",
    "neh": "nehemiah",
    "est": "esther",
    "esth": "esther",
    # Wisdom & Poetry
    "job": "job",
    "ps": "psalms",
    "psa": "psalms",
    "psalm": "psalms",
    "psalms": "psalms",
    "pss": "psalms",
    "prov": "proverbs",
    "pr": "proverbs",
    "prv": "proverbs",
    "eccl": "ecclesiastes",
    "ec": "ecclesiastes",
    "ecc": "ecclesiastes",
    "song": "song of solomon",
    "sos": "song of solomon",
    "sng": "song of solomon",
    "song of songs": "song of solomon",
    # Major Prophets
    "isa": "isaiah",
    "is": "isaiah",
    "jer": "jeremiah",
    "je": "jeremiah",
    "lam": "lamentations",
    "la": "lamentations",
    "ezek": "ezekiel",
    "eze": "ezekiel",
    "ezk": "ezekiel",
    "dan": "daniel",
    "da": "daniel",
    "dn": "daniel",
    # Minor Prophets
    "hos": "hosea",
    "ho": "hosea",
    "joel": "joel",
    "jl": "joel",
    "amos": "amos",
    "am": "amos",
    "obad": "obadiah",
    "ob": "obadiah",
    "jonah": "jonah",
    "jnh": "jonah",
    "mic": "micah",
    "mi": "micah",
    "nah": "nahum",
    "na": "nahum",
    "hab": "habakkuk",
    "hb": "habakkuk",
    "zeph": "zephaniah",
    "zep": "zephaniah",
    "hag": "haggai",
    "hg": "haggai",
    "zech": "zechariah",
    "zec": "zechariah",
    "mal": "malachi",
    "ml": "malachi",
    # Gospels & Acts
    "matt": "matthew",
    "mt": "matthew",
    "mat": "matthew",
    "mark": "mark",
    "mk": "mark",
    "mrk": "mark",
    "luke": "luke",
    "lk": "luke",
    "luk": "luke",
    "john": "john",
    "jn": "john",
    "jhn": "john",
    "acts": "acts",
    "ac": "acts",
    # Pauline Epistles
    "rom": "romans",
    "ro": "romans",
    "rm": "romans",
    "1 cor": "1 corinthians",
    "1co": "1 corinthians",
    "2 cor": "2 corinthians",
    "2co": "2 corinthians",
    "gal": "galatians",
    "ga": "galatians",
    "eph": "ephesians",
    "ep": "ephesians",
    "phil": "philippians",
    "php": "philippians",
    "pp": "philippians",
    "col": "colossians",
    "co": "colossians",
    "1 thess": "1 thessalonians",
    "1th": "1 thessalonians",
    "2 thess": "2 thessalonians",
    "2th": "2 thessalonians",
    "1 tim": "1 timothy",
    "1ti": "1 timothy",
    "2 tim": "2 timothy",
    "2ti": "2 timothy",
    "titus": "titus",
    "tit": "titus",
    "phlm": "philemon",
    "phm": "philemon",
    # General Epistles & Revelation
    "heb": "hebrews",
    "jas": "james",
    "jm": "james",
    "1 pet": "1 peter",
    "1pe": "1 peter",
    "1pt": "1 peter",
    "2 pet": "2 peter",
    "2pe": "2 peter",
    "2pt": "2 peter",
    "1 john": "1 john",
    "1jn": "1 john",
    "2 john": "2 john",
    "2jn": "2 john",
    "3 john": "3 john",
    "3jn": "3 john",
    "jude": "jude",
    "jud": "jude",
    "rev": "revelation",
    "re": "revelation",
    "rv": "revelation",
}

# Captures:
#   book: optional leading digit + space/no-space + letters (e.g., "1 Cor", "1Cor", "Matt", "Song of Solomon")
#   start_ch: starting chapter number
#   start_v: optional starting verse number
#   end_part: optional range suffix after '-', '–', or '—'
REF_PATTERN = re.compile(
    r"^\s*(?P<book>(?:[1-3]\s*)?[A-Za-z][A-Za-z.\s]*?)\s+(?P<start_ch>\d+)(?::(?P<start_v>\d+))?(?:\s*[-–—]\s*(?P<end_part>\d+(?::\d+)?))?\s*$"
)


@dataclass
class VerseRecord:
    translation: str
    book: str
    book_order: int
    chapter: int
    verse_num: int
    text: str
    cross_refs: list[str]

    @property
    def record_id(self) -> str:
        slug = f"{self.translation}_{self.book}_{self.chapter}_{self.verse_num}".lower().replace(" ", "_")
        return f"verse:{slug}"

    @property
    def ref_label(self) -> str:
        return f"{self.book} {self.chapter}:{self.verse_num}"


def _clean_book_key(name: str) -> str:
    """Lowercase, drop periods, and give leading book numbers exactly one space ("1Sa" -> "1 sa")."""
    cleaned = re.sub(r"\.", "", name.strip().lower())
    cleaned = re.sub(r"^([1-3])\s*([a-z])", r"\1 \2", cleaned)
    return re.sub(r"\s+", " ", cleaned)


# Alias keys must go through the same cleaning as lookups. Without this, keys such as "1sa",
# "1ki" or "1jn" could never match, because lookups turn "1Sa" into "1 sa" first.
_CLEAN_ALIASES: dict[str, str] = {_clean_book_key(k): v for k, v in BOOK_ALIASES.items()}


def normalized_book_name(name: str, aliases: dict[str, str] | None = None) -> str:
    """Canonical lowercase book name, e.g. "1Sa." -> "1 samuel". Custom `aliases` need cleaned keys."""
    alias_map = aliases if aliases is not None else _CLEAN_ALIASES
    cleaned_name = _clean_book_key(name)
    return alias_map.get(cleaned_name, cleaned_name)


def build_reference_indexes(
        verses: list[VerseRecord],
        aliases: dict[str, str] | None = None,
) -> tuple[
    dict[tuple[str, int, int], str],
    dict[str, dict[int, list[str]]],
]:
    """
    Returns:
        - exact_map: (canonical_book, chapter, verse_num) -> verse record_id
        - book_chapters_map: canonical_book -> {chapter_num : [ordered verse record_ids]}
    """

    exact_map: dict[tuple[str, int, int], str] = {}
    book_chapters_map: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))

    for v in sorted(verses, key=lambda x: (x.book_order, x.chapter, x.verse_num)):
        b_canon = normalized_book_name(v.book, aliases)
        exact_map[(b_canon, v.chapter, v.verse_num)] = v.record_id
        book_chapters_map[b_canon][v.chapter].append(v.record_id)

    return exact_map, book_chapters_map


def resolve_cross_reference(
        raw_ref: str,
        exact_map: dict[tuple[str, int, int], str],
        book_chapters_map: dict[str, dict[int, list[str]]],
        aliases: dict[str, str] | None = None,
        max_chapter_targets: int = 25,
) -> list[str]:
    """
    Resolves a cross-reference string to a list of verse record_ids.

    Args:
        raw_ref: The raw cross-reference string (e.g., "John 3:16", "1 Cor 13:4-7").
        exact_map: Mapping of (canonical_book, chapter, verse_num) -> verse record_id.
        book_chapters_map: Mapping of canonical_book -> {chapter_num : [ordered verse record_ids]}.
        aliases: Optional mapping of book aliases to canonical names.
        max_chapter_targets: Cap on the chapters a range may span, and on the verses returned
            for a chapter-only reference such as "Psalm 119".

    Returns:
        A list of verse record_ids corresponding to the resolved references.
    """
    match = REF_PATTERN.match(raw_ref)
    if not match:
        return []

    book = normalized_book_name(match.group("book"), aliases)
    start_ch = int(match.group("start_ch"))
    start_v = int(match.group("start_v")) if match.group("start_v") else None
    end_part = match.group("end_part")

    resolved_verses: list[str] = []

    if end_part:
        # Range reference
        if ":" in end_part:
            end_ch, end_v = map(int, end_part.split(":"))
        elif start_v is None:
            end_ch, end_v = int(end_part), None  # chapter range: "Psalm 23-24"
        else:
            end_ch, end_v = start_ch, int(end_part)  # verse range: "John 3:16-18"

        for ch in range(start_ch, min(end_ch + 1, start_ch + max_chapter_targets)):
            verses_in_chapter = book_chapters_map.get(book, {}).get(ch, [])
            if not verses_in_chapter:
                continue

            start_index = 0
            if ch == start_ch and start_v is not None:
                start_id = exact_map.get((book, ch, start_v))
                if start_id is None:
                    continue  # the range starts at a verse this text does not have
                start_index = verses_in_chapter.index(start_id)

            end_index = len(verses_in_chapter)
            if ch == end_ch and end_v is not None:
                end_id = exact_map.get((book, ch, end_v))
                if end_id is not None:  # a missing end verse clamps to the end of the chapter
                    end_index = verses_in_chapter.index(end_id) + 1  # the end verse is inclusive

            resolved_verses.extend(verses_in_chapter[start_index:end_index])
    elif start_v is not None:
        verse_id = exact_map.get((book, start_ch, start_v))
        if verse_id:
            resolved_verses.append(verse_id)
    else:
        # Chapter-only reference: the chapter's verses, capped to limit graph fan-out
        resolved_verses.extend(book_chapters_map.get(book, {}).get(start_ch, [])[:max_chapter_targets])

    return resolved_verses


def build_sliding_chunks(
        verses: list[VerseRecord], window_size: int = 4, step: int = 2
) -> list[dict[str, Any]]:
    """
    Group verses into overlapping windows so context can be preserved for embeddings.
    """
    if window_size < 1 or step < 1:
        raise ValueError("window_size and step must both be at least 1")

    by_chapter: dict[tuple[str, str, int], list[VerseRecord]] = {}
    for v in sorted(verses, key=lambda x: (x.translation, x.book_order, x.chapter, x.verse_num)):
        by_chapter.setdefault((v.translation, v.book, v.chapter), []).append(v)

    chunks: list[dict[str, Any]] = []
    for (_translation, book, chapter), ch_verses in by_chapter.items():
        if len(ch_verses) <= window_size:
            windows = [ch_verses]
        else:
            windows = [
                ch_verses[i:i + window_size]
                for i in range(0, len(ch_verses) - window_size + 1, step)
            ]
            # Tail coverage: add one last window only if the strided ones stopped short of the
            # final verse (checking this directly avoids duplicates when step > 2).
            if windows[-1][-1] is not ch_verses[-1]:
                windows.append(ch_verses[-window_size:])
        for win in windows:
            start_verse = win[0].verse_num
            end_verse = win[-1].verse_num
            ref = (
                f"{book} {chapter}:{start_verse}"
                if start_verse == end_verse
                else f"{book} {chapter}:{start_verse}-{end_verse}"
            )
            chunks.append({
                "translation": win[0].translation,
                "book": book,
                "chapter": chapter,
                "start_verse": start_verse,
                "end_verse": end_verse,
                "ref": ref,
                "text": " ".join(v.text.strip() for v in win),
                "verse_ids": [v.record_id for v in win],
            })
    
    return chunks


# ---------------------------------------------------------------------------
# Loading Bible JSON: Format A (nested single book) and Format B (flat list)
# ---------------------------------------------------------------------------

def _canonical_book(name: str, source: str) -> tuple[str, int]:
    """Return (display name, canon order); raise for anything outside the 66-book canon."""
    key = normalized_book_name(name)
    if key not in BOOK_ORDER:
        raise IngestionError(f"{source}: unknown book {name!r} (not in the 66-book Protestant canon)")
    return BOOK_DISPLAY[key], BOOK_ORDER[key]


def load_verses(path: str | Path, translation: str = "KJV") -> list[VerseRecord]:
    """Parse one JSON file (either supported format) into VerseRecords, validating as it goes."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise IngestionError(f"{path}: cannot read JSON: {exc}") from exc

    rows: list[tuple[Any, Any, Any, Any, list[str], str]] = []  # book, chapter, verse, text, xrefs, translation
    try:
        if isinstance(data, dict) and "chapters" in data:  # Format A
            for ch in data["chapters"]:
                for v in ch["verses"]:
                    rows.append((data["book"], ch["chapter"], v["verse"], v["text"], [], translation))
        elif isinstance(data, list):  # Format B
            for r in data:
                rows.append((r["book"], r["chapter"], r["verse"], r["text"],
                             list(r.get("cross_refs") or []), r.get("translation", translation)))
        else:
            raise IngestionError(f"{path}: expected an object with 'chapters' or a list of verse records")
    except (KeyError, TypeError, AttributeError) as exc:
        raise IngestionError(f"{path}: malformed record ({type(exc).__name__}: {exc})") from exc

    records: list[VerseRecord] = []
    seen: set[str] = set()
    for book, chapter, verse, text, xrefs, trans in rows:
        display, order = _canonical_book(str(book), str(path))
        try:
            ch_num, v_num = int(chapter), int(verse)
        except (TypeError, ValueError) as exc:
            raise IngestionError(f"{path}: bad chapter/verse {chapter!r}:{verse!r} in {display}") from exc
        if ch_num < 1 or v_num < 1:
            raise IngestionError(f"{path}: chapter and verse numbers start at 1 ({display} {ch_num}:{v_num})")
        text = str(text).strip()
        if not text:
            raise IngestionError(f"{path}: empty text at {display} {ch_num}:{v_num}")
        record = VerseRecord(str(trans), display, order, ch_num, v_num, text, xrefs)
        if record.record_id in seen:
            raise IngestionError(f"{path}: duplicate verse {record.ref_label}")
        seen.add(record.record_id)
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Cross-references: embedded (Format B) and OpenBible's cross-references file
# ---------------------------------------------------------------------------

Edge = tuple[str, str, str, str, int]  # source verse id, target verse id, source label, raw ref, votes

_OPENBIBLE_REF = re.compile(r"^(?P<book>[1-3]?[A-Za-z]+)\.(?P<ch>\d+)\.(?P<v>\d+)$")


def openbible_ref_to_text(raw: str) -> str | None:
    """Convert OpenBible's "Prov.8.22-Prov.8.30" to resolver syntax ("Prov 8:22-8:30").

    Returns None for shapes the resolver cannot express, such as a range that crosses books.
    """
    parts = raw.strip().split("-")
    matches = [_OPENBIBLE_REF.match(p) for p in parts]
    if len(parts) > 2 or not all(matches):
        return None
    first = matches[0]
    text = f"{first['book']} {first['ch']}:{first['v']}"
    if len(matches) == 2:
        last = matches[1]
        if last["book"] != first["book"]:
            return None
        text += f"-{last['ch']}:{last['v']}"
    return text


def parse_openbible_tsv(path: str | Path) -> tuple[list[tuple[str, str, int]], int]:
    """Read OpenBible's file into (from, to, votes) rows plus a count of malformed lines.

    The header line and '#' comment lines are skipped silently.
    """
    rows: list[tuple[str, str, int]] = []
    malformed = 0
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#") or line.startswith("From Verse"):
                continue
            cols = line.split("\t")
            try:
                rows.append((cols[0].strip(), cols[1].strip(), int(cols[2])))
            except (IndexError, ValueError):
                malformed += 1
    return rows, malformed


@dataclass
class XrefStats:
    edges: int = 0
    source_not_loaded: int = 0   # expected when only some books are loaded
    target_not_loaded: int = 0   # expected when only some books are loaded
    target_missing: int = 0      # book is loaded but the verse is not (numbering differences)
    unsupported: int = 0         # unparseable, cross-book range, or a source that is not one verse
    below_min_votes: int = 0
    self_loops: int = 0
    malformed_lines: int = 0
    samples: list[str] = field(default_factory=list)  # first few references worth a look


def _ref_book(ref_text: str, aliases: dict[str, str] | None) -> str | None:
    match = REF_PATTERN.match(ref_text)
    return normalized_book_name(match.group("book"), aliases) if match else None


def collect_cross_refs(
        verses: list[VerseRecord],
        *,
        external_rows: list[tuple[str, str, int]] | None = None,
        min_votes: int = 1,
        aliases: dict[str, str] | None = None,
        max_chapter_targets: int = 25,
) -> tuple[list[Edge], XrefStats]:
    """Resolve embedded and external cross-references into deduplicated graph edges.

    Edges whose endpoints are not both in `verses` are dropped and counted in the stats.
    `min_votes` applies to external rows only; duplicates keep their highest vote count.
    """
    stats = XrefStats()
    exact_map, chapters = build_reference_indexes(verses, aliases)
    best: dict[tuple[str, str, str], Edge] = {}

    def resolve(text: str) -> list[str]:
        return resolve_cross_reference(text, exact_map, chapters, aliases, max_chapter_targets)

    def note(message: str) -> None:
        if len(stats.samples) < 10:
            stats.samples.append(message)

    def add(source_id: str, target_id: str, label: str, raw: str, votes: int) -> None:
        if source_id == target_id:
            stats.self_loops += 1
            return
        key = (source_id, target_id, label)
        old = best.get(key)
        if old is None or votes > old[4]:
            best[key] = (source_id, target_id, label, raw, votes)

    def count_unresolved_target(text: str) -> None:
        book = _ref_book(text, aliases)
        if book is None:
            stats.unsupported += 1
            note(f"unparseable: {text}")
        elif book not in chapters:
            stats.target_not_loaded += 1
        else:
            stats.target_missing += 1
            note(f"verse not in text: {text}")

    # Embedded refs (Format B): one string may hold several, separated by ";"
    for v in verses:
        for raw in v.cross_refs:
            for part in (p.strip() for p in raw.split(";")):
                if not part:
                    continue
                targets = resolve(part)
                if not targets:
                    count_unresolved_target(part)
                for target_id in targets:
                    add(v.record_id, target_id, "embedded", part, 0)

    for source_raw, target_raw, votes in external_rows or []:
        if votes < min_votes:
            stats.below_min_votes += 1
            continue
        source_text, target_text = openbible_ref_to_text(source_raw), openbible_ref_to_text(target_raw)
        if source_text is None or target_text is None:
            stats.unsupported += 1
            note(f"unsupported shape: {source_raw} -> {target_raw}")
            continue
        if _ref_book(source_text, aliases) not in chapters:
            stats.source_not_loaded += 1
            continue
        source_ids = resolve(source_text)
        if len(source_ids) != 1:
            stats.unsupported += 1
            note(f"source is not a loaded single verse: {source_raw}")
            continue
        targets = resolve(target_text)
        if not targets:
            count_unresolved_target(target_text)
        for target_id in targets:
            add(source_ids[0], target_id, "openbible", target_raw, votes)

    stats.edges = len(best)
    return list(best.values()), stats


# ---------------------------------------------------------------------------
# SQLite connection
# ---------------------------------------------------------------------------

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(db_path: str | Path, dim: int | None = None) -> sqlite3.Connection:
    """Open `db_path` with sqlite-vec loaded. Pass `dim` to also create any missing tables."""
    import sqlite_vec

    conn = sqlite3.connect(db_path)
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except (AttributeError, sqlite3.OperationalError) as exc:
        conn.close()
        raise IngestionError(
            "cannot load the sqlite-vec extension; this Python's sqlite3 may be built without "
            "extension loading support"
        ) from exc
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    if dim is not None:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8").replace("{dim}", str(int(dim))))
    return conn


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingConfig:
    """Settings for an OpenAI-compatible embeddings endpoint (Ollama serves one under /v1)."""
    base_url: str = "http://localhost:11434/v1"
    model: str = "nomic-embed-text"
    dim: int = 768
    api_key: str | None = None
    batch_size: int = 32
    doc_prefix: str = ""     # e.g. "search_document: " for nomic-embed-text
    query_prefix: str = ""   # stored in meta for the app; not used during ingestion
    timeout: float = 60.0
    retries: int = 4

    @classmethod
    def from_env(cls, env: Any = None) -> "EmbeddingConfig":
        """EMBED_BASE_URL, EMBED_MODEL, EMBED_DIM, EMBED_API_KEY, EMBED_BATCH_SIZE,
        EMBED_DOC_PREFIX, EMBED_QUERY_PREFIX, EMBED_TIMEOUT, EMBED_RETRIES."""
        env = os.environ if env is None else env
        d = cls()
        return cls(
            base_url=env.get("EMBED_BASE_URL", d.base_url),
            model=env.get("EMBED_MODEL", d.model),
            dim=int(env.get("EMBED_DIM", d.dim)),
            api_key=env.get("EMBED_API_KEY") or None,
            batch_size=int(env.get("EMBED_BATCH_SIZE", d.batch_size)),
            doc_prefix=env.get("EMBED_DOC_PREFIX", d.doc_prefix),
            query_prefix=env.get("EMBED_QUERY_PREFIX", d.query_prefix),
            timeout=float(env.get("EMBED_TIMEOUT", d.timeout)),
            retries=int(env.get("EMBED_RETRIES", d.retries)),
        )


class EmbeddingError(IngestionError):
    """The embedding endpoint failed or returned unusable vectors."""


class EmbeddingClient:
    """Async client for POST {base_url}/embeddings with retry and backoff."""

    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(
            self,
            cfg: EmbeddingConfig,
            *,
            transport: httpx.AsyncBaseTransport | None = None,
            sleep: Callable[[float], Any] = asyncio.sleep,
    ):
        self.cfg = cfg
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(cfg.timeout, connect=10.0),
            transport=transport,
        )
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._http.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch. Connection errors, timeouts, 429 and 5xx are retried; other 4xx are not."""
        last_error = "no attempt made"
        for attempt in range(self.cfg.retries + 1):
            try:
                resp = await self._http.post("embeddings", json={"model": self.cfg.model, "input": texts})
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code in self.RETRY_STATUS:
                    last_error = f"HTTP {resp.status_code}"
                elif resp.is_success:
                    return self._parse(resp, len(texts))
                else:
                    raise EmbeddingError(
                        f"embedding request rejected: HTTP {resp.status_code}: {resp.text[:200]}")
            if attempt < self.cfg.retries:
                await self._sleep(min(2 ** attempt, 30))
        raise EmbeddingError(f"embedding request failed after {self.cfg.retries + 1} attempts ({last_error})")

    def _parse(self, resp: httpx.Response, expected: int) -> list[list[float]]:
        try:
            data = resp.json()["data"]
            if all("index" in d for d in data):
                data = sorted(data, key=lambda d: d["index"])
            vectors = [d["embedding"] for d in data]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"unexpected embedding response shape: {exc}") from exc
        if len(vectors) != expected:
            raise EmbeddingError(f"asked for {expected} embeddings, got {len(vectors)}")
        for vec in vectors:
            if len(vec) != self.cfg.dim:
                raise EmbeddingError(
                    f"model returned {len(vec)}-dimensional vectors but EMBED_DIM is {self.cfg.dim}")
        return vectors


def vector_to_blob(vec: list[float]) -> bytes:
    """float32 little-endian, the layout sqlite-vec stores and expects."""
    return struct.pack(f"<{len(vec)}f", *vec)


def embedding_cache_key(cfg: EmbeddingConfig, text: str) -> str:
    return hashlib.sha256(f"{cfg.model}\x00{cfg.dim}\x00{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    """On-disk store of finished embeddings so an interrupted build resumes instead of restarting."""

    def __init__(self, path: str | Path):
        self._conn = sqlite3.connect(path)
        self._conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        self._conn.commit()

    def get(self, key: str) -> bytes | None:
        row = self._conn.execute("SELECT vec FROM emb WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put_many(self, items: list[tuple[str, bytes]]) -> None:
        with self._conn:
            self._conn.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", items)

    def close(self) -> None:
        self._conn.close()


async def embed_chunks(
        chunks: list[dict[str, Any]],
        cfg: EmbeddingConfig,
        cache: EmbeddingCache,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        progress: Callable[[int, int], None] | None = None,
) -> list[bytes]:
    """Embed each chunk's text (prefixed with cfg.doc_prefix); returns float32 blobs in chunk order.

    Each finished batch is committed to `cache`, so re-running after a failure only embeds what is left.
    """
    if cfg.batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    texts = [cfg.doc_prefix + c["text"] for c in chunks]
    keys = [embedding_cache_key(cfg, t) for t in texts]
    todo: dict[str, str] = {}
    for key, text in zip(keys, texts):
        if key not in todo and cache.get(key) is None:
            todo[key] = text

    pending = list(todo.items())
    client = EmbeddingClient(cfg, transport=transport)
    try:
        for i in range(0, len(pending), cfg.batch_size):
            batch = pending[i:i + cfg.batch_size]
            vectors = await client.embed([text for _, text in batch])
            cache.put_many([(key, vector_to_blob(vec)) for (key, _), vec in zip(batch, vectors)])
            if progress:
                progress(i + len(batch), len(pending))
    finally:
        await client.aclose()

    blobs = [cache.get(key) for key in keys]
    if any(b is None for b in blobs):
        raise IngestionError("embedding cache is missing vectors after embedding")
    return blobs  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Build and verify
# ---------------------------------------------------------------------------

def _write_database(
        conn: sqlite3.Connection,
        cfg: EmbeddingConfig,
        verses: list[VerseRecord],
        chunks: list[dict[str, Any]],
        blobs: list[bytes],
        edges: list[Edge],
        meta: dict[str, str],
) -> None:
    """Insert everything in one transaction: it all lands or none of it does."""
    with conn:
        conn.executemany(
            "INSERT INTO verses(id, translation, book, book_order, chapter, verse_num, text) "
            "VALUES (?,?,?,?,?,?,?)",
            [(v.record_id, v.translation, v.book, v.book_order, v.chapter, v.verse_num, v.text)
             for v in verses])
        conn.executemany(
            "INSERT INTO verses_fts(verse_id, reference, text) VALUES (?,?,?)",
            [(v.record_id, v.ref_label, v.text) for v in verses])
        conn.executemany(
            "INSERT INTO passage_chunks(chunk_id, translation, book, chapter, start_verse, end_verse, "
            "reference, text, verse_ids_json) VALUES (?,?,?,?,?,?,?,?,?)",
            [(i, c["translation"], c["book"], c["chapter"], c["start_verse"], c["end_verse"],
              c["ref"], c["text"], json.dumps(c["verse_ids"])) for i, c in enumerate(chunks, start=1)])
        conn.executemany(
            "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
            [(i, blob) for i, blob in enumerate(blobs, start=1)])
        conn.executemany(
            "INSERT INTO cross_refs(source_verse_id, target_verse_id, source, raw_ref, votes) "
            "VALUES (?,?,?,?,?)", edges)
        conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", sorted(meta.items()))


def sanity_check(conn: sqlite3.Connection) -> dict[str, Any]:
    """Row counts, index round-trips and integrity checks; raises IngestionError listing every failure."""
    tables = ("verses", "passage_chunks", "vec_chunks", "verses_fts", "cross_refs")
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    problems: list[str] = []

    if counts["verses"] == 0:
        problems.append("no verses")
    if counts["vec_chunks"] != counts["passage_chunks"]:
        problems.append(f"{counts['vec_chunks']} vectors for {counts['passage_chunks']} chunks")
    if counts["verses_fts"] != counts["verses"]:
        problems.append(f"{counts['verses_fts']} FTS rows for {counts['verses']} verses")
    if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        problems.append("PRAGMA integrity_check failed")
    if conn.execute("PRAGMA foreign_key_check").fetchall():
        problems.append("cross_refs point at verses that do not exist")

    # KNN round-trip: a stored vector must find itself first
    row = conn.execute("SELECT chunk_id, embedding FROM vec_chunks ORDER BY chunk_id LIMIT 1").fetchone()
    if row:
        hit = conn.execute(
            "SELECT chunk_id, distance FROM vec_chunks WHERE embedding MATCH ? AND k = 1", (row[1],)).fetchone()
        if hit is None or hit[0] != row[0] or hit[1] > 1e-3:
            problems.append(f"vector KNN did not return chunk {row[0]} for its own embedding: {hit}")

    # FTS round-trip: a word from the first verse must find that verse
    verse = conn.execute("SELECT id, text FROM verses ORDER BY book_order, chapter, verse_num LIMIT 1").fetchone()
    word = re.search(r"[A-Za-z]{3,}", verse[1]) if verse else None
    if word and not conn.execute(
            "SELECT 1 FROM verses_fts WHERE verses_fts MATCH ? AND verse_id = ?",
            (f'"{word.group(0)}"', verse[0])).fetchone():
        problems.append(f"FTS5 could not find {word.group(0)!r} in {verse[0]}")

    if problems:
        raise IngestionError("sanity check failed: " + "; ".join(problems))
    return counts


def build_database(
        db_path: str | Path,
        verse_files: list[str | Path],
        *,
        cfg: EmbeddingConfig | None = None,
        translation: str = "KJV",
        xref_file: str | Path | None = None,
        min_votes: int = 1,
        cache_path: str | Path | None = None,
        window: int = 4,
        step: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
        progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Build a complete database from scratch and atomically swap it into place.

    Everything that can fail (parsing, embedding) happens before any database file is touched,
    and the new file only replaces `db_path` after it passes sanity_check, so a crash or error
    never damages an existing database. Stop the app before replacing a database it has open.
    """
    cfg = cfg or EmbeddingConfig.from_env()
    db_path = Path(db_path)

    verses: list[VerseRecord] = []
    for f in verse_files:
        verses.extend(load_verses(f, translation))
    if not verses:
        raise IngestionError("no verses loaded")
    if len({v.record_id for v in verses}) != len(verses):
        raise IngestionError("the same verse appears in more than one input file")
    chunks = build_sliding_chunks(verses, window, step)

    rows, malformed = parse_openbible_tsv(xref_file) if xref_file else ([], 0)
    if xref_file and not rows:
        raise IngestionError(
            f"{xref_file}: no cross-reference rows could be read ({malformed} malformed lines); "
            "expected tab-separated columns: From Verse, To Verse, Votes")
    edges, xstats = collect_cross_refs(verses, external_rows=rows, min_votes=min_votes)
    xstats.malformed_lines = malformed

    db_path.parent.mkdir(parents=True, exist_ok=True)
    cache = EmbeddingCache(cache_path or f"{db_path}.embcache")
    try:
        blobs = asyncio.run(embed_chunks(chunks, cfg, cache, transport=transport, progress=progress))
    finally:
        cache.close()

    meta = {
        "translation": translation,
        "embed_model": cfg.model,
        "embed_dim": str(cfg.dim),
        "embed_doc_prefix": cfg.doc_prefix,
        "embed_query_prefix": cfg.query_prefix,
        "chunk_window": str(window),
        "chunk_step": str(step),
    }
    tmp = db_path.with_name(db_path.name + ".tmp")
    leftovers = [tmp, Path(f"{tmp}-wal"), Path(f"{tmp}-shm")]
    for stale in leftovers:
        stale.unlink(missing_ok=True)

    conn = connect(tmp, cfg.dim)
    try:
        _write_database(conn, cfg, verses, chunks, blobs, edges, meta)
        counts = sanity_check(conn)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        # WAL helped the build, but the shipped file must open read-only from a folder the app's
        # user cannot write to: a WAL database needs a -shm file next to it, a DELETE-mode one doesn't.
        conn.execute("PRAGMA journal_mode = DELETE")
    except BaseException:
        conn.close()
        for stale in leftovers:
            stale.unlink(missing_ok=True)
        raise
    conn.close()

    # A stale WAL from the old file must never be replayed onto the new one.
    for stale in (Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        stale.unlink(missing_ok=True)
    os.replace(tmp, db_path)
    return {"counts": counts, "cross_refs": asdict(xstats)}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _print_progress(done: int, total: int) -> None:
    print(f"  embedded {done}/{total} chunks", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify the Bible study database.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="build bible.db from Bible JSON files")
    build.add_argument("inputs", nargs="+", help="Bible JSON files (nested single-book or flat format)")
    build.add_argument("--out", required=True, help="database file to write")
    build.add_argument("--translation", default="KJV")
    build.add_argument("--xrefs", help="OpenBible cross_references.txt")
    build.add_argument("--min-votes", type=int, default=1, help="drop OpenBible edges below this vote count")
    build.add_argument("--cache", help="embedding cache file (default: <out>.embcache)")
    build.add_argument("--window", type=int, default=4)
    build.add_argument("--step", type=int, default=2)

    verify = sub.add_parser("verify", help="run sanity checks on an existing database")
    verify.add_argument("db")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            report: dict[str, Any] = build_database(
                args.out, args.inputs, translation=args.translation, xref_file=args.xrefs,
                min_votes=args.min_votes, cache_path=args.cache, window=args.window, step=args.step,
                progress=_print_progress)
        else:
            if not Path(args.db).is_file():
                raise IngestionError(f"{args.db}: no such file")
            conn = connect(args.db)
            try:
                report = {"counts": sanity_check(conn), "meta": dict(conn.execute("SELECT key, value FROM meta"))}
            finally:
                conn.close()
    except (IngestionError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())