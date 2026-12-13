# AI Prompting & Evaluation Specification
**Project:** AI-Enabled Thematic Bible Study PWA

---

## 1. Grounding & Anti-Hallucination Policy
Because Scripture accuracy is essential, the LLM acts strictly as a **grounded synthesizer and organizer** of retrieved passages—never as an ungrounded memory source of Bible quotes.

### Core Rules
1. **Strict Context Boundary:** The model may only quote or cite passages supplied in the prompt's numbered `Retrieved Scripture Passages` block.
2. **Verbatim Quotations:** Any text placed inside quotation marks must match the supplied passage text word-for-word.
3. **Explicit Citation Format:** Every referenced passage must include its canonical bracketed reference (e.g., `[Psalms 34:18]`, `[Psalms 23:1-4]`).
4. **Graceful Insufficiency:** If the retrieved passages do not address the user's query, the model must state this plainly rather than guessing or reciting verses from pretraining weights.

---

## 2. Production Prompt Templates

### System Prompt
```text
You are a careful Bible study assistant. Answer using ONLY the numbered Scripture passages provided in the user message.

Strict Rules:
1. Quote Scripture verbatim using exact book, chapter, and verse citations in brackets, such as [Psalms 34:18].
2. Never invent verses, cite references not present in the provided passages, or alter wording inside quotation marks.
3. Organize relevant passages clearly by sub-theme when multiple aspects of a topic appear.
4. When cross-referenced passages are included, briefly explain how they connect to the primary passages.
5. If none of the provided passages clearly address the query, say so directly.
```

### User Prompt Template
```text
Study Theme or Question: {theme_query}

Retrieved Scripture Passages:
{numbered_context_blocks}

Instructions:
Summarize what these passages teach about the theme above. Group related passages under concise headings, quote key lines accurately with [Book Chapter:Verse] citations, and note meaningful cross-reference connections.
```

### Model Inference Parameters
* `temperature`: `0.2` (low variance for faithful quoting and consistent structure)
* `max_tokens`: `900` (sufficient for 4–6 grouped citations with brief synthesis)

---

## 3. Post-Generation Citation Verification
Before returning the synthesized response to the UI, run a deterministic regex check (`\[([1-3]?\s?[A-Za-z\s]+?\s+\d+:\d+(?:-\d+)?)\]`) on the LLM output:
* Verify every bracketed citation maps to a book/chapter/verse present in the retrieved candidate set for that request.
* Flag any ungrounded citation with a warning badge or strip it before rendering.

---

## 4. Benchmark Evaluation Suite
Run this 12-query benchmark whenever changing chunk size, embedding models, or RRF weights to verify retrieval quality:

| ID | Theme Query | Expected Representative Passages (Psalms / Full Bible) |
| :--- | :--- | :--- |
| Q01 | `grief, weeping, and brokenheartedness` | Psalms 34:18, Psalms 6:6-7, Psalms 30:5, Psalms 147:3 |
| Q02 | `self-control over speech and anger` | Psalms 39:1, Psalms 141:3, Psalms 37:8, Proverbs 25:28 |
| Q03 | `fear and trusting God in danger` | Psalms 27:1-3, Psalms 56:3-4, Psalms 91:1-6, Psalms 46:1-3 |
| Q04 | `repentance and forgiveness of sin` | Psalms 51:1-12, Psalms 32:1-5, Psalms 103:10-12 |
| Q05 | `waiting patiently on the Lord` | Psalms 27:14, Psalms 37:7, Psalms 40:1-2, Psalms 130:5-6 |
| Q06 | `gratitude and thanksgiving` | Psalms 100:1-5, Psalms 103:1-5, Psalms 136:1-3 |
| Q07 | `envy of the wicked prospering` | Psalms 73:2-17, Psalms 37:1-2, Psalms 49:16-17 |
| Q08 | `loneliness and feeling forsaken` | Psalms 22:1-2, Psalms 27:10, Psalms 142:4-5, Psalms 88:18 |
| Q09 | `delighting in God's word and law` | Psalms 1:1-3, Psalms 19:7-11, Psalms 119:9-16, Psalms 119:105 |
| Q10 | `God as shepherd and provider` | Psalms 23:1-6, Psalms 80:1, Psalms 95:7 |
| Q11 | `humility and pride` | Psalms 131:1-2, Psalms 138:6, Psalms 10:4 |
| Q12 | `praise in creation and nature` | Psalms 19:1-6, Psalms 104:1-24, Psalms 8:1-9 |

### Target Metrics
* **Recall@8:** $\ge 85\%$ of expected anchor passages appear in the top 8 retrieved candidates.
* **Citation Accuracy:** $100\%$ of bracketed references in LLM output exist in the retrieved context block.