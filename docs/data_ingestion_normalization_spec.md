# Data Ingestion & Normalization Specification
**Project:** AI-Enabled Thematic Bible Study PWA

---

## 1. Purpose
Define deterministic rules for parsing public-domain Bible JSON files, constructing overlapping sliding-window chunks, normalizing external cross-reference citations, and generating the portable `bible.db` SQLite artifact.

---

## 2. Supported Input Formats

### Format A: Nested Single-Book JSON (e.g., `Psalms.json`)
```json
{
  "book": "Psalms",
  "chapters": [
    {
      "chapter": "1",
      "verses": [
        { "verse": "1", "text": "Blessed is the man..." }
      ]
    }
  ]
}
```
* **Normalization Rules:**
  * Read `book` from top-level `"book"`.
  * Map `book` to canonical `book_order` (`1`–`66`).
  * Cast string `"chapter"` and `"verse"` values to `int`.
  * Strip leading/trailing whitespace from `"text"`.

### Format B: Flat Full-Bible JSON
```json
[
  {
    "book": "Genesis",
    "book_order": 1,
    "chapter": 1,
    "verse": 1,
    "text": "In the beginning...",
    "cross_refs": ["John 1:1", "Heb 11:3"]
  }
]
```

---

## 3. Sliding-Window Chunking Specification
Embedding single verses in isolation loses pronoun and narrative context. Chunks are built per chapter using a sliding window:

* **Window Size (`W`):** `4` verses
* **Stride (`S`):** `2` verses (50% overlap)
* **Chapter Boundary Rule:** Windows never cross chapter boundaries.
* **Short Chapter Rule:** If a chapter has $\le 4$ verses (e.g., Psalm 117), emit a single chunk containing all verses in that chapter.
* **Tail Coverage Rule:** If `len(chapter_verses) > 4` and the final strided window does not include the last verse of the chapter, append one final window `chapter_verses[-4:]` so closing verses are never omitted.
* **Reference Formatting:**
  * Single-verse chunk: `"{book} {chapter}:{start_verse}"`
  * Multi-verse chunk: `"{book} {chapter}:{start_verse}-{end_verse}"`

---

## 4. Cross-Reference Resolution Specification
When ingesting cross-references (either embedded in JSON or joined from an external TSV/JSON dataset such as Treasury of Scripture Knowledge):

1. **Multi-Reference Splitting:** Split raw strings on `;` and trim whitespace, discarding empty tokens.
2. **Book Alias Normalization:** Strip periods, insert a space after leading book numbers (`"1Cor"` $\rightarrow$ `"1 cor"`), lowercase, and map standard abbreviations (`"Ps"`, `"Rom"`, `"Matt"`, `"1 Cor"`, `"Rev"`) to canonical book names (`"psalms"`, `"romans"`, `"matthew"`, `"1 corinthians"`, `"revelation"`).
3. **Supported Reference Shapes:**
   * **Single verse:** `"John 1:1"` $\rightarrow$ `["john_1_1"]`
   * **Same-chapter range:** `"Romans 8:28-30"` $\rightarrow$ `["romans_8_28", "romans_8_29", "romans_8_30"]`
   * **Cross-chapter range:** `"Matthew 5:1-6:4"` $\rightarrow$ all verses from `5:1` through end of chapter 5, plus `6:1` through `6:4`.
   * **Chapter-only reference:** `"Psalm 23"` $\rightarrow$ verses in chapter 23 (capped at `max_chapter_targets = 25` to prevent excessive graph fan-out).
4. **Self-Loop & Duplicate Prevention:** Skip edges where `target_verse_id == source_verse_id` and deduplicate `(source_verse_id, target_verse_id, source)` pairs.

---

## 5. Embedding Consistency Contract
* Every `passage_chunk.text` is embedded in batches (e.g., `batch_size = 32`) and written as `float32` vectors into `vec_chunks`.
* The model name and vector dimensionality (e.g., `nomic-embed-text`, `768` dimensions) must be recorded in deployment configuration so query-time embeddings always match the stored vector space.