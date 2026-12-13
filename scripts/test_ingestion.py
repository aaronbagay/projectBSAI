"""Formal tests for ingestion.py. Run: pytest -q

No network or model is needed: embeddings come from a fake endpoint that turns text into a
hashed bag-of-words vector, so texts sharing words are close under cosine distance.
The real-data tests read sample/Psalms.json and sample/Genesis.json next to this file;
set PSALMS=/path or GENESIS=/path to use other copies. Missing files skip those tests.
"""
import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
from collections import Counter
from pathlib import Path

import httpx
import pytest

import ingestion as ing

DIM = 64
SAMPLES = Path(__file__).parent / "sample"
PSALMS = Path(os.environ.get("PSALMS", SAMPLES / "Psalms.json"))
GENESIS = Path(os.environ.get("GENESIS", SAMPLES / "Genesis.json"))


# ---------------------------------------------------------------- helpers

def vr(book, ch, n, text=None):
    return ing.VerseRecord("KJV", book, ing.BOOK_ORDER[book.lower()], ch, n,
                           text or f"text {book} {ch}:{n}", [])


def vid(book, ch, n):
    return f"verse:kjv_{book.lower().replace(' ', '_')}_{ch}_{n}"


def fake_vec(text, dim=DIM):
    v = [1e-3] * dim
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    return v


class FakeEndpoint:
    """OpenAI-compatible /embeddings stand-in that records every request."""

    def __init__(self, dim=DIM, statuses=None, raise_first=0, drop_one=False):
        self.dim, self.raise_first, self.drop_one = dim, raise_first, drop_one
        self.statuses = list(statuses or [])  # HTTP status per call; once empty, 200
        self.requests = []

    @property
    def batches(self):
        return [len(json.loads(r.content)["input"]) for r in self.requests]

    def handler(self, request):
        self.requests.append(request)
        if len(self.requests) <= self.raise_first:
            raise httpx.ConnectError("refused", request=request)
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            return httpx.Response(status, text="nope")
        texts = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": fake_vec(t, self.dim)} for i, t in enumerate(texts)]
        if self.drop_one:
            data = data[:-1]
        return httpx.Response(200, json={"data": data[::-1]})  # reversed: client must sort by index

    def transport(self):
        return httpx.MockTransport(self.handler)


def cfg(**kw):
    base = dict(base_url="http://fake/v1", model="fake", dim=DIM, batch_size=4, retries=0)
    base.update(kw)
    return ing.EmbeddingConfig(**base)


def run_embed(config, texts, endpoint, delays=None):
    async def fake_sleep(seconds):
        if delays is not None:
            delays.append(seconds)

    async def go():
        client = ing.EmbeddingClient(config, transport=endpoint.transport(), sleep=fake_sleep)
        try:
            return await client.embed(texts)
        finally:
            await client.aclose()

    return asyncio.run(go())


def verse(n, text):
    return {"verse": str(n), "text": text}


FIXTURE = {"book": "Psalms", "chapters": [
    {"chapter": "23", "verses": [
        verse(1, "The shepherd is mine and I shall not want"),
        verse(2, "He makes me lie down in green pastures beside still waters"),
        verse(3, "He restores my soul and guides me in paths of righteousness"),
        verse(4, "Though I walk through the valley of deep shadow I fear no evil"),
        verse(5, "You prepare a table before me in the presence of enemies"),
        verse(6, "Goodness and mercy shall follow me all my days")]},
    {"chapter": "34", "verses": [
        verse(1, "I will bless the Lord at all times his praise shall continually be in my mouth"),
        verse(2, "My soul makes its boast in the Lord let the humble hear and be glad"),
        verse(3, "Magnify the Lord with me and let us exalt his name together"),
        verse(4, "I sought the Lord and he answered me and delivered me from all my fears"),
        verse(5, "The Lord is near to the brokenhearted and saves the crushed in spirit"),
        verse(6, "weeping sorrow grief mourning comfort for the broken heart")]},
    {"chapter": "117", "verses": [
        verse(1, "O praise the Lord all you nations"),
        verse(2, "For his merciful kindness is great toward us")]},
]}  # 14 verses -> chunks: 23:1-4, 23:3-6, 34:1-4, 34:3-6, 117:1-2

TSV = (
    "From Verse\tTo Verse\tVotes\t#www.openbible.info CC-BY 2025-01-01\n"
    "Ps.23.1\tPs.34.1\t5\n"
    "Ps.23.1\tPs.34.3-Ps.34.4\t30\n"
    "Ps.23.1\tJohn.10.11\t50\n"
    "Ps.23.2\tPs.34.1\t-2\n"
)


def build(tmp_path, endpoint, *, fixture=FIXTURE, xrefs=True, **kw):
    src = tmp_path / "Psalms.json"
    src.write_text(json.dumps(fixture))
    tsv = None
    if xrefs:
        tsv = tmp_path / "cross_references.txt"
        tsv.write_text(TSV)
    db = tmp_path / "out" / "bible.db"
    kw.setdefault("cfg", cfg())
    report = ing.build_database(db, [src], xref_file=tsv, transport=endpoint.transport(), **kw)
    return db, report


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- book names and aliases

@pytest.mark.parametrize("raw,expected", [
    ("1Sa", "1 samuel"), ("1 Sa", "1 samuel"), ("1Sam", "1 samuel"), ("1 Sam.", "1 samuel"),
    ("2Kgs", "2 kings"), ("1Jn", "1 john"), ("3 John", "3 john"), ("Ps.", "psalms"),
    ("Psalm", "psalms"), ("Song of Songs", "song of solomon"), ("Phlm", "philemon"),
    ("Rev", "revelation"),
])
def test_book_aliases(raw, expected):
    assert ing.normalized_book_name(raw) == expected


def test_canon_is_66_books_in_order():
    assert len(ing.CANON_BOOKS) == 66
    assert ing.BOOK_ORDER["genesis"] == 1 and ing.BOOK_ORDER["malachi"] == 39
    assert ing.BOOK_ORDER["matthew"] == 40 and ing.BOOK_ORDER["revelation"] == 66


def test_every_alias_targets_a_canon_book():
    assert set(ing.BOOK_ALIASES.values()) <= set(ing.BOOK_ORDER)


def test_openbible_style_abbreviations_all_resolve():
    codes = ("Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh Esth Job Ps "
             "Prov Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos Obad Jonah Mic Nah Hab Zeph Hag Zech "
             "Mal Matt Mark Luke John Acts Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim "
             "Titus Phlm Heb Jas 1Pet 2Pet 1John 2John 3John Jude Rev").split()
    assert len(codes) == 66
    resolved = {ing.normalized_book_name(c) for c in codes}
    assert resolved == set(ing.BOOK_ORDER)  # all 66, none missing, none colliding


# ---------------------------------------------------------------- reference resolver

@pytest.fixture
def resolve():
    verses = ([vr("Romans", 8, n) for n in range(26, 36)]
              + [vr("Matthew", 5, n) for n in range(1, 5)] + [vr("Matthew", 6, n) for n in range(1, 6)]
              + [vr("Psalms", c, n) for c in (23, 24) for n in range(1, 4)]
              + [vr("Psalms", 119, n) for n in range(1, 31)])
    exact, chapters = ing.build_reference_indexes(verses)

    def go(ref, **kw):
        ids = ing.resolve_cross_reference(ref, exact, chapters, **kw)
        return [tuple(map(int, i.rsplit("_", 2)[1:])) for i in ids]

    return go


def test_single_verse(resolve):
    assert resolve("Romans 8:28") == [(8, 28)]


def test_same_chapter_range_includes_the_end_verse(resolve):
    assert resolve("Romans 8:28-30") == [(8, 28), (8, 29), (8, 30)]
    assert resolve("Rom 8:28-30") == [(8, 28), (8, 29), (8, 30)]


def test_cross_chapter_range(resolve):
    assert resolve("Matthew 5:1-6:4") == [(5, 1), (5, 2), (5, 3), (5, 4), (6, 1), (6, 2), (6, 3), (6, 4)]


def test_chapter_only_reference(resolve):
    assert resolve("Psalm 23") == [(23, 1), (23, 2), (23, 3)]


def test_chapter_range_without_verses(resolve):
    assert resolve("Psalm 23-24") == [(23, 1), (23, 2), (23, 3), (24, 1), (24, 2), (24, 3)]


def test_chapter_only_reference_is_capped(resolve):
    assert len(resolve("Psalm 119")) == 25
    assert len(resolve("Psalm 119", max_chapter_targets=5)) == 5


def test_missing_verses_never_raise(resolve):
    assert resolve("Romans 8:99") == []
    assert resolve("Romans 8:99-100") == []
    assert resolve("Romans 8:20-28") == []                              # range starts before the text
    assert resolve("Romans 8:33-40") == [(8, 33), (8, 34), (8, 35)]     # end clamps to chapter end


def test_unknown_unparseable_and_unloaded_refs_return_nothing(resolve):
    assert resolve("Nope 1:1") == []
    assert resolve("garbage") == []
    assert resolve("1 Cor 13") == []


# ---------------------------------------------------------------- sliding-window chunks

def windows(n, w=4, s=2):
    chunks = ing.build_sliding_chunks([vr("Psalms", 9, i) for i in range(1, n + 1)], w, s)
    return [(c["start_verse"], c["end_verse"]) for c in chunks]


def test_even_chapter_windows():
    assert windows(10) == [(1, 4), (3, 6), (5, 8), (7, 10)]


def test_odd_chapter_gets_tail_window():
    assert windows(9) == [(1, 4), (3, 6), (5, 8), (6, 9)]


def test_short_chapters_are_one_chunk():
    assert windows(4) == [(1, 4)] and windows(2) == [(1, 2)] and windows(1) == [(1, 1)]


def test_step_three_does_not_duplicate_the_tail():
    assert windows(10, 4, 3) == [(1, 4), (4, 7), (7, 10)]


def test_reference_format():
    one = ing.build_sliding_chunks([vr("Obadiah", 1, 1)])[0]
    two = ing.build_sliding_chunks([vr("Psalms", 117, 1), vr("Psalms", 117, 2)])[0]
    assert one["ref"] == "Obadiah 1:1" and two["ref"] == "Psalms 117:1-2"


@pytest.mark.parametrize("w,s", [(4, 2), (4, 3), (3, 1), (5, 5), (1, 1)])
def test_every_verse_covered_no_duplicates_no_chapter_crossing(w, s):
    for n in range(1, 61):
        verses = [vr("Psalms", c, i) for c in (1, 2) for i in range(1, n + 1)]
        chunks = ing.build_sliding_chunks(verses, w, s)
        covered = {i for c in chunks for i in c["verse_ids"]}
        assert covered == {v.record_id for v in verses}, (n, w, s)
        assert len({c["ref"] for c in chunks}) == len(chunks), (n, w, s)
        assert all(len(c["verse_ids"]) <= w for c in chunks)
        assert all(len({i.rsplit("_", 2)[1] for i in c["verse_ids"]}) == 1 for c in chunks)


def test_chunks_follow_canon_order_whatever_the_input_order():
    verses = [vr("Romans", 1, 1), vr("Genesis", 1, 1), vr("Psalms", 1, 1)]
    assert [c["book"] for c in ing.build_sliding_chunks(verses)] == ["Genesis", "Psalms", "Romans"]


def test_bad_window_parameters_are_rejected():
    with pytest.raises(ValueError):
        ing.build_sliding_chunks([vr("Psalms", 1, 1)], 0, 2)
    with pytest.raises(ValueError):
        ing.build_sliding_chunks([vr("Psalms", 1, 1)], 4, 0)


# ---------------------------------------------------------------- loading JSON

def write_json(tmp_path, obj, name="in.json"):
    path = tmp_path / name
    path.write_text(json.dumps(obj))
    return path


def test_load_nested_single_book(tmp_path):
    obj = {"book": "Psalms", "chapters": [{"chapter": "1", "verses": [verse(1, "  padded  "), verse(2, "b")]}]}
    verses = ing.load_verses(write_json(tmp_path, obj))
    assert [(v.book, v.book_order, v.chapter, v.verse_num, v.text, v.translation) for v in verses] == [
        ("Psalms", 19, 1, 1, "padded", "KJV"), ("Psalms", 19, 1, 2, "b", "KJV")]


def test_load_flat_format_keeps_cross_refs_and_normalizes_book(tmp_path):
    obj = [{"book": "Ps", "book_order": 999, "chapter": 23, "verse": 1, "text": "x", "cross_refs": ["John 1:1"]}]
    (v,) = ing.load_verses(write_json(tmp_path, obj), translation="WEB")
    assert (v.book, v.book_order, v.translation, v.cross_refs) == ("Psalms", 19, "WEB", ["John 1:1"])


@pytest.mark.parametrize("obj,message", [
    ({"book": "Tobit", "chapters": [{"chapter": "1", "verses": [verse(1, "x")]}]}, "unknown book"),
    ({"book": "Psalms", "chapters": [{"chapter": "1", "verses": [verse(1, "x"), verse(1, "y")]}]}, "duplicate"),
    ({"book": "Psalms", "chapters": [{"chapter": "1", "verses": [verse(1, "   ")]}]}, "empty text"),
    ({"book": "Psalms", "chapters": [{"chapter": "one", "verses": [verse(1, "x")]}]}, "bad chapter"),
    ({"book": "Psalms", "chapters": [{"chapter": "0", "verses": [verse(1, "x")]}]}, "start at 1"),
    ({"book": "Psalms", "chapters": [{"chapter": "1"}]}, "malformed"),
    ({"unexpected": True}, "expected"),
])
def test_bad_input_is_rejected_with_a_clear_error(tmp_path, obj, message):
    with pytest.raises(ing.IngestionError, match=message):
        ing.load_verses(write_json(tmp_path, obj))


def test_invalid_json_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    with pytest.raises(ing.IngestionError, match="cannot read JSON"):
        ing.load_verses(path)


# ---------------------------------------------------------------- cross-references

@pytest.mark.parametrize("raw,expected", [
    ("Gen.1.1", "Gen 1:1"),
    ("Prov.8.22-Prov.8.30", "Prov 8:22-8:30"),
    ("1Sam.2.3", "1Sam 2:3"),
    ("Gen.1.1-Exod.2.3", None),         # range across books
    ("Ps.1.1-Ps.1.2-Ps.1.3", None),
    ("junk", None),
])
def test_openbible_ref_conversion(raw, expected):
    assert ing.openbible_ref_to_text(raw) == expected


def test_parse_tsv_skips_header_comments_blanks_and_counts_malformed(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text(TSV + "\n#comment\nGen.1.1\tPs.1.1\tabc\nGen.1.1\n")
    rows, malformed = ing.parse_openbible_tsv(path)
    assert rows == [("Ps.23.1", "Ps.34.1", 5), ("Ps.23.1", "Ps.34.3-Ps.34.4", 30),
                    ("Ps.23.1", "John.10.11", 50), ("Ps.23.2", "Ps.34.1", -2)]
    assert malformed == 2


@pytest.fixture
def small():
    return ([vr("Psalms", 23, n) for n in range(1, 7)] + [vr("Psalms", 34, n) for n in range(1, 7)]
            + [vr("John", 3, 16)])


def test_external_edges_dedupe_filter_and_classify(small):
    rows = [
        ("Ps.23.1", "Ps.34.1-Ps.34.3", 10),   # range -> 3 edges
        ("Ps.23.1", "Ps.34.2", 25),            # duplicate edge: highest votes win
        ("Ps.23.2", "Ps.34.1", -3),            # downvoted
        ("Ps.23.3", "Ps.23.3", 5),             # self loop
        ("Gen.1.1", "Ps.23.1", 9),             # source book not loaded
        ("Ps.23.4", "Rev.1.1", 9),             # target book not loaded
        ("Ps.23.5", "Ps.34.99", 4),            # target verse missing
        ("Ps.23.6", "Ps.34.1-John.3.16", 4),   # cross-book range
        ("Ps.34.1", "John.3.16", 7),           # valid cross-book edge
    ]
    edges, stats = ing.collect_cross_refs(small, external_rows=rows)
    by_pair = {(s, t): votes for s, t, _label, _raw, votes in edges}
    assert by_pair == {
        (vid("Psalms", 23, 1), vid("Psalms", 34, 1)): 10,
        (vid("Psalms", 23, 1), vid("Psalms", 34, 2)): 25,
        (vid("Psalms", 23, 1), vid("Psalms", 34, 3)): 10,
        (vid("Psalms", 34, 1), vid("John", 3, 16)): 7,
    }
    assert {e[2] for e in edges} == {"openbible"}
    assert (stats.edges, stats.below_min_votes, stats.self_loops, stats.source_not_loaded,
            stats.target_not_loaded, stats.target_missing, stats.unsupported) == (4, 1, 1, 1, 1, 1, 1)
    assert any("Ps 34:99" in s for s in stats.samples)


def test_min_votes_threshold(small):
    rows = [("Ps.23.1", "Ps.34.1", 2), ("Ps.23.1", "Ps.34.2", 3)]
    edges, stats = ing.collect_cross_refs(small, external_rows=rows, min_votes=3)
    assert [e[1] for e in edges] == [vid("Psalms", 34, 2)] and stats.below_min_votes == 1


def test_embedded_refs_split_on_semicolons(small):
    small[0].cross_refs = ["Ps 34:1-2; John 3:16;", "", "Ps 23:1"]
    edges, stats = ing.collect_cross_refs(small)
    assert sorted(e[1] for e in edges) == sorted([vid("Psalms", 34, 1), vid("Psalms", 34, 2), vid("John", 3, 16)])
    assert {e[2] for e in edges} == {"embedded"} and stats.self_loops == 1


# ---------------------------------------------------------------- embedding client

def test_request_shape_and_auth_header():
    ep = FakeEndpoint()
    run_embed(cfg(api_key="secret"), ["a b"], ep)
    (req,) = ep.requests
    assert str(req.url) == "http://fake/v1/embeddings"
    assert req.headers["authorization"] == "Bearer secret"
    assert json.loads(req.content) == {"model": "fake", "input": ["a b"]}


def test_no_auth_header_without_key():
    ep = FakeEndpoint()
    run_embed(cfg(), ["a"], ep)
    assert "authorization" not in ep.requests[0].headers


def test_results_are_matched_to_inputs_by_index():
    ep = FakeEndpoint()  # replies in reverse order
    texts = ["grief weeping", "shepherd pasture", "praise nations"]
    assert run_embed(cfg(), texts, ep) == [fake_vec(t) for t in texts]


def test_retries_5xx_with_exponential_backoff_then_succeeds():
    ep, delays = FakeEndpoint(statuses=[503, 429]), []
    run_embed(cfg(retries=3), ["a"], ep, delays)
    assert len(ep.requests) == 3 and delays == [1, 2]


def test_retries_connection_errors():
    ep = FakeEndpoint(raise_first=2)
    run_embed(cfg(retries=3), ["a"], ep, [])
    assert len(ep.requests) == 3


def test_gives_up_after_the_configured_attempts():
    ep = FakeEndpoint(statuses=[500, 500, 500, 500])
    with pytest.raises(ing.EmbeddingError, match="after 3 attempts"):
        run_embed(cfg(retries=2), ["a"], ep, [])
    assert len(ep.requests) == 3


def test_client_errors_are_not_retried():
    ep = FakeEndpoint(statuses=[401])
    with pytest.raises(ing.EmbeddingError, match="HTTP 401"):
        run_embed(cfg(retries=3), ["a"], ep, [])
    assert len(ep.requests) == 1


def test_wrong_dimension_is_an_error():
    with pytest.raises(ing.EmbeddingError, match="dimensional"):
        run_embed(cfg(dim=DIM + 1), ["a"], FakeEndpoint())


def test_missing_vectors_are_an_error():
    with pytest.raises(ing.EmbeddingError, match="got 1"):
        run_embed(cfg(), ["a", "b"], FakeEndpoint(drop_one=True))


def test_config_from_env_and_defaults():
    d = ing.EmbeddingConfig.from_env({})
    assert (d.model, d.dim, d.base_url, d.api_key) == ("nomic-embed-text", 768, "http://localhost:11434/v1", None)
    e = ing.EmbeddingConfig.from_env({"EMBED_MODEL": "m", "EMBED_DIM": "384", "EMBED_API_KEY": "k",
                                      "EMBED_DOC_PREFIX": "search_document: "})
    assert (e.model, e.dim, e.api_key, e.doc_prefix) == ("m", 384, "k", "search_document: ")


def test_vector_blob_is_little_endian_float32():
    blob = ing.vector_to_blob([1.0, -2.5])
    assert len(blob) == 8 and struct.unpack("<2f", blob) == (1.0, -2.5)


# ---------------------------------------------------------------- batching and cache

def chunks_of(n):
    return [{"text": f"chunk number {i} words{i}"} for i in range(n)]


def embed_all(chunks, config, endpoint, cache_file):
    cache = ing.EmbeddingCache(cache_file)
    try:
        return asyncio.run(ing.embed_chunks(chunks, config, cache, transport=endpoint.transport()))
    finally:
        cache.close()


def test_chunks_are_sent_in_batches_and_returned_in_order(tmp_path):
    ep, chunks = FakeEndpoint(), chunks_of(10)
    blobs = embed_all(chunks, cfg(), ep, tmp_path / "c.db")
    assert ep.batches == [4, 4, 2]
    assert blobs == [ing.vector_to_blob(fake_vec(c["text"])) for c in chunks]


def test_second_run_uses_the_cache_and_makes_no_requests(tmp_path):
    embed_all(chunks_of(10), cfg(), FakeEndpoint(), tmp_path / "c.db")
    again = FakeEndpoint()
    embed_all(chunks_of(10), cfg(), again, tmp_path / "c.db")
    assert again.requests == []


def test_failed_run_resumes_from_the_last_finished_batch(tmp_path):
    with pytest.raises(ing.EmbeddingError):
        embed_all(chunks_of(10), cfg(), FakeEndpoint(statuses=[200, 500]), tmp_path / "c.db")
    resumed = FakeEndpoint()
    embed_all(chunks_of(10), cfg(), resumed, tmp_path / "c.db")
    assert resumed.batches == [4, 2]  # the first 4 chunks were already saved


def test_identical_texts_are_embedded_once(tmp_path):
    ep = FakeEndpoint()
    embed_all([{"text": "same words"}] * 6, cfg(), ep, tmp_path / "c.db")
    assert ep.batches == [1]


def test_doc_prefix_is_sent_and_changes_the_cache_key(tmp_path):
    ep = FakeEndpoint()
    embed_all([{"text": "grief"}], cfg(doc_prefix="search_document: "), ep, tmp_path / "c.db")
    assert json.loads(ep.requests[0].content)["input"] == ["search_document: grief"]
    other = FakeEndpoint()
    embed_all([{"text": "grief"}], cfg(), other, tmp_path / "c.db")  # no prefix -> not a cache hit
    assert other.batches == [1]


def test_cache_does_not_mix_models(tmp_path):
    embed_all([{"text": "grief"}], cfg(model="a"), FakeEndpoint(), tmp_path / "c.db")
    other = FakeEndpoint()
    embed_all([{"text": "grief"}], cfg(model="b"), other, tmp_path / "c.db")
    assert other.batches == [1]


# ---------------------------------------------------------------- whole build

def test_build_produces_a_complete_consistent_database(tmp_path):
    db, report = build(tmp_path, FakeEndpoint())
    assert report["counts"] == {"verses": 14, "passage_chunks": 5, "vec_chunks": 5, "verses_fts": 14, "cross_refs": 3}
    assert report["cross_refs"]["edges"] == 3 and report["cross_refs"]["below_min_votes"] == 1
    assert report["cross_refs"]["target_not_loaded"] == 1
    conn = ing.connect(db)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta"))
        assert meta["embed_model"] == "fake" and meta["embed_dim"] == str(DIM) and meta["chunk_window"] == "4"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        ids = json.loads(conn.execute("SELECT verse_ids_json FROM passage_chunks WHERE reference = 'Psalms 23:1-4'")
                         .fetchone()[0])
        assert ids == [vid("Psalms", 23, n) for n in range(1, 5)]
    finally:
        conn.close()


def test_semantic_search_finds_the_matching_passage(tmp_path):
    db, _ = build(tmp_path, FakeEndpoint())
    conn = ing.connect(db)
    try:
        query = ing.vector_to_blob(fake_vec("weeping sorrow grief mourning"))
        top = conn.execute("SELECT chunk_id FROM vec_chunks WHERE embedding MATCH ? AND k = 3 "
                           "ORDER BY distance", (query,)).fetchall()
        reference = conn.execute("SELECT reference FROM passage_chunks WHERE chunk_id = ?", (top[0][0],)).fetchone()[0]
        assert reference == "Psalms 34:3-6"
    finally:
        conn.close()


def test_keyword_search_and_ranked_cross_reference_expansion(tmp_path):
    db, _ = build(tmp_path, FakeEndpoint())
    conn = ing.connect(db)
    try:
        hits = [r[0] for r in conn.execute("SELECT verse_id FROM verses_fts WHERE verses_fts MATCH 'shepherd'")]
        assert hits == [vid("Psalms", 23, 1)]
        ranked = [r[0] for r in conn.execute(
            "SELECT target_verse_id FROM cross_refs WHERE source_verse_id = ? ORDER BY votes DESC, target_verse_id",
            (vid("Psalms", 23, 1),))]
        assert ranked == [vid("Psalms", 34, 3), vid("Psalms", 34, 4), vid("Psalms", 34, 1)]
    finally:
        conn.close()


def test_build_leaves_only_the_database_and_cache(tmp_path):
    db, _ = build(tmp_path, FakeEndpoint())
    assert sorted(p.name for p in db.parent.iterdir()) == ["bible.db", "bible.db.embcache"]


def test_rebuilding_is_repeatable_and_reuses_the_cache(tmp_path):
    first_db, first = build(tmp_path, FakeEndpoint())
    again = FakeEndpoint()
    _, second = build(tmp_path, again)
    assert again.requests == [] and first["counts"] == second["counts"]


def test_failed_embedding_leaves_the_existing_database_untouched(tmp_path):
    db, _ = build(tmp_path, FakeEndpoint())
    before = sha(db)
    changed = json.loads(json.dumps(FIXTURE))
    changed["chapters"][0]["verses"][0]["text"] += " plus new words"
    with pytest.raises(ing.EmbeddingError):
        build(tmp_path, FakeEndpoint(statuses=[500]), fixture=changed)
    assert sha(db) == before
    assert [p.name for p in db.parent.glob("*.tmp*")] == []


def test_failed_sanity_check_discards_the_new_file_and_keeps_the_old(tmp_path, monkeypatch):
    db, _ = build(tmp_path, FakeEndpoint())
    before = sha(db)

    def broken(_conn):
        raise ing.IngestionError("sanity check failed: forced")

    monkeypatch.setattr(ing, "sanity_check", broken)
    with pytest.raises(ing.IngestionError, match="forced"):
        build(tmp_path, FakeEndpoint())
    assert sha(db) == before
    assert [p.name for p in db.parent.glob("*.tmp*")] == []


def test_same_verse_in_two_files_is_rejected(tmp_path):
    src = write_json(tmp_path, FIXTURE, "a.json")
    with pytest.raises(ing.IngestionError, match="more than one"):
        ing.build_database(tmp_path / "b.db", [src, src], cfg=cfg(), transport=FakeEndpoint().transport())


def test_unreadable_cross_reference_file_fails_instead_of_yielding_zero_edges(tmp_path):
    src = write_json(tmp_path, FIXTURE)
    bad = tmp_path / "xrefs.csv"
    bad.write_text("from,to,votes\nPs 23:1,Ps 34:1,5\n")
    with pytest.raises(ing.IngestionError, match="no cross-reference rows"):
        ing.build_database(tmp_path / "b.db", [src], cfg=cfg(), xref_file=bad,
                           transport=FakeEndpoint().transport())
    assert not (tmp_path / "b.db").exists()


def test_no_inputs_is_rejected(tmp_path):
    with pytest.raises(ing.IngestionError, match="no verses"):
        ing.build_database(tmp_path / "b.db", [], cfg=cfg(), transport=FakeEndpoint().transport())


# ---------------------------------------------------------------- sanity checks have teeth

def corrupt(tmp_path, statement):
    db, _ = build(tmp_path, FakeEndpoint())
    conn = ing.connect(db)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(statement)
    conn.commit()
    return conn


def test_sanity_detects_a_missing_vector(tmp_path):
    conn = corrupt(tmp_path, "DELETE FROM vec_chunks WHERE chunk_id = 2")
    with pytest.raises(ing.IngestionError, match="vectors for"):
        ing.sanity_check(conn)


def test_sanity_detects_a_missing_fts_row(tmp_path):
    conn = corrupt(tmp_path, f"DELETE FROM verses_fts WHERE verse_id = '{vid('Psalms', 23, 1)}'")
    with pytest.raises(ing.IngestionError, match="FTS"):
        ing.sanity_check(conn)


def test_sanity_detects_an_orphaned_cross_reference(tmp_path):
    conn = corrupt(tmp_path, "INSERT INTO cross_refs VALUES ('verse:kjv_psalms_23_1', 'verse:nope', 'x', NULL, 1)")
    with pytest.raises(ing.IngestionError, match="do not exist"):
        ing.sanity_check(conn)


# ---------------------------------------------------------------- command line

def test_cli_verify_ok_and_missing_file(tmp_path, capsys):
    db, _ = build(tmp_path, FakeEndpoint())
    assert ing.main(["verify", str(db)]) == 0
    assert '"verses": 14' in capsys.readouterr().out
    assert ing.main(["verify", str(tmp_path / "missing.db")]) == 1
    assert "no such file" in capsys.readouterr().err


def test_cli_build_reports_bad_input_without_a_traceback(tmp_path, capsys):
    assert ing.main(["build", "--out", str(tmp_path / "x.db"), str(tmp_path / "missing.json")]) == 1
    assert capsys.readouterr().err.startswith("error:")


# ---------------------------------------------------------------- real KJV files

def real_book(path, verses, chapters):
    return pytest.param(path, verses, chapters, id=path.stem,
                        marks=pytest.mark.skipif(not path.exists(), reason=f"{path.name} not available"))


REAL_BOOKS = [real_book(PSALMS, 2461, 150), real_book(GENESIS, 1533, 50)]
needs_both = pytest.mark.skipif(not (PSALMS.exists() and GENESIS.exists()), reason="sample files not available")


def expected_chunks(verses):
    """Independent of build_sliding_chunks: windows of 4, stride 2, plus a tail window when needed."""
    per_chapter = Counter((v.book, v.chapter) for v in verses)
    return sum(1 if n <= 4 else math.ceil((n - 4) / 2) + 1 for n in per_chapter.values())


@pytest.mark.parametrize("path,n_verses,n_chapters", REAL_BOOKS)
def test_real_file_loads_completely(path, n_verses, n_chapters):
    verses = ing.load_verses(path)
    assert len(verses) == n_verses
    assert {v.chapter for v in verses} == set(range(1, n_chapters + 1))
    assert len({v.book for v in verses}) == 1
    assert all(v.text and v.text == v.text.strip() for v in verses)


@pytest.mark.parametrize("path,n_verses,n_chapters", REAL_BOOKS)
def test_real_file_chunk_count_matches_an_independent_formula(path, n_verses, n_chapters):
    verses = ing.load_verses(path)
    chunks = ing.build_sliding_chunks(verses)
    assert len(chunks) == expected_chunks(verses)
    assert {i for c in chunks for i in c["verse_ids"]} == {v.record_id for v in verses}


@pytest.mark.parametrize("path,n_verses,n_chapters", REAL_BOOKS)
def test_real_file_full_build_passes_every_check(tmp_path, path, n_verses, n_chapters):
    verses = ing.load_verses(path)
    report = ing.build_database(tmp_path / "bible.db", [path], cfg=cfg(batch_size=32),
                                transport=FakeEndpoint().transport())
    assert report["counts"]["verses"] == n_verses
    assert report["counts"]["passage_chunks"] == report["counts"]["vec_chunks"] == expected_chunks(verses)


REAL_TSV = (
    "From Verse\tTo Verse\tVotes\t#www.openbible.info CC-BY 2025-01-01\n"
    "Gen.1.1\tPs.33.6\t100\n"
    "Ps.33.6\tGen.1.1\t50\n"
    "Ps.1.1\tGen.1.30-Gen.2.2\t9\n"          # range that crosses a chapter boundary
    "Gen.1.1\tJohn.1.1\t80\n"                  # John is not loaded
)


@needs_both
def test_two_books_build_in_canon_order_with_cross_book_edges_and_verbatim_text(tmp_path):
    tsv = tmp_path / "x.txt"
    tsv.write_text(REAL_TSV)
    db = tmp_path / "bible.db"
    # Psalms is listed first on purpose: ordering must come from the canon, not argument order
    report = ing.build_database(db, [PSALMS, GENESIS], cfg=cfg(batch_size=32), xref_file=tsv,
                                transport=FakeEndpoint().transport())
    verses = ing.load_verses(PSALMS) + ing.load_verses(GENESIS)
    assert report["counts"]["verses"] == 3994
    assert report["counts"]["passage_chunks"] == expected_chunks(verses)
    assert report["cross_refs"]["edges"] == 6 and report["cross_refs"]["target_not_loaded"] == 1

    conn = ing.connect(db)
    try:
        books = conn.execute("SELECT book, book_order, COUNT(*) FROM verses GROUP BY book ORDER BY book_order").fetchall()
        assert books == [("Genesis", 1, 1533), ("Psalms", 19, 2461)]
        refs = [r[0] for r in conn.execute("SELECT reference FROM passage_chunks ORDER BY chunk_id")]
        assert (refs[0], refs[-1]) == ("Genesis 1:1-4", "Psalms 150:3-6")

        edges = set(conn.execute("SELECT source_verse_id, target_verse_id FROM cross_refs"))
        assert (vid("Genesis", 1, 1), vid("Psalms", 33, 6)) in edges
        assert (vid("Psalms", 33, 6), vid("Genesis", 1, 1)) in edges
        crossing = {t for s, t in edges if s == vid("Psalms", 1, 1)}
        assert crossing == {vid("Genesis", *x) for x in [(1, 30), (1, 31), (2, 1), (2, 2)]}

        # FR-2.1: the stored text is exactly what is in the files
        assert dict(conn.execute("SELECT id, text FROM verses")) == {v.record_id: v.text for v in verses}
        hit = conn.execute("SELECT verse_id FROM verses_fts WHERE verses_fts MATCH 'shepherd' AND "
                           "reference = 'Psalms 23:1'").fetchone()
        assert hit == (vid("Psalms", 23, 1),)
    finally:
        conn.close()