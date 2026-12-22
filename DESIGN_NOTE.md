# Design Note — KLH Academic Rules Assistant

## 1. Objective & Knowledge Boundary

The **KLH Academic Rules Assistant** is a local, single-source Retrieval-Augmented Generation (RAG) application built to answer student questions about Koneru Lakshmaiah Education Foundation (KLEF) B.Tech. AI & Data Science regulations (`Problem 1 KLH_Document.pdf`, 28 PDF pages, printed pages 2–29). Every response is restricted exclusively to text extracted from that official PDF; no external APIs, web search, databases, or hard-coded answers are used.

---

## 2. PDF Extraction & Heading Preservation

Using **PyMuPDF (`pymupdf`)**, the document is parsed page by page with full layout metadata:

- **Exact PDF page tracking:** Every block records its 1-indexed PDF page number alongside the printed header page number (which is offset by +1 relative to PDF page index).
- **Boilerplate removal:** Repeating running headers/footers (`Y25: B.Tech. - Artificial Intelligence and Data Science`, `Koneru Lakshmaiah Education Foundation (Deemed to be University)`) are stripped so they do not pollute TF-IDF term weights.
- **Automatic heading detection:** Inspection of span styling revealed that chapter titles are styled in navy (`#00008b`, larger font) and section headings in orange-red (`#ff4500`), while subheadings are bold. Extracting headings from span color/weight/size yields all **42 official sections** dynamically without hard-coding section names.
- **Selectable tables & image flags:** Selectable-text tables (e.g., the College of Engineering pass percentage table on PDF p. 12) are converted into pipe-delimited rows via `page.find_tables()`. Pages containing embedded image objects (`page.get_images()`) are flagged (`has_embedded_images=True`), identifying PDF pages **4** (degree combination matrix) and **15** (Absolute/Relative Grading tables).

---

## 3. Structure-Aware Overlapping Chunking

Each chunk belongs strictly to **one PDF page** so citations always map unambiguously to a single page and section heading. Sections spanning multiple pages (e.g., *Branch Transfer* on pp. 9–10, *Malpractice penalty policy* on pp. 20–21) retain the same heading across pages and are jointly retrieved via Top-K search.

- **General prose & policies:** Split on sentence/line boundaries with target length `900` characters and `180` characters of trailing overlap to keep multi-sentence rules and conditions intact.
- **FAQs (pp. 27–28):** Split at `Q:` boundaries so each question-answer pair stays an atomic unit.
- **Terminology (pp. 22–26):** Grouped at paragraph boundaries without splitting definitions mid-entry.
- **Heading-enriched search text:** Each chunk's indexed `search_text` prepends its section and subsection headings, enabling queries matching titles (e.g., *revaluation*, *betterment*, *summer term*) to rank accurately.
- **Result:** 157 citation-ready chunks persisted in `data/rag_index.json` with SHA-256 invalidation.

---

## 4. Hybrid Retrieval & Relevance Gating

To handle both exact regulation codes (`85%`, `5.25`, `DT`, `CGPA`, `COE`) and natural student paraphrasing (*"cheat in an exam"* → *malpractice*, *"switch branch"* → *branch transfer*), the retriever combines:

1. **Word-level TF-IDF cosine similarity** (`ngram_range=(1, 2)`, `sublinear_tf=True`, English stopwords) evaluated on both the raw query and a conservatively expanded synonym query.
2. **Character n-gram TF-IDF cosine similarity** (`char_wb`, 3–5 grams) computed on **content words** (preventing boilerplate starters like *"what happens if"* from inflating unrelated FAQ scores).
3. **Content-term match bonus** rewarding exact and stem-matched non-generic terms from the query.

Combined score: `0.64 × word_blend + 0.24 × char_sim + keyword_bonus`.

A **three-part relevance gate** blocks unrelated or unsupported queries before invoking the LLM:
1. Combined score ≥ `0.17` (configurable in sidebar).
2. Genuine word-level TF-IDF signal (raw word score ≥ `0.10`, or expanded word score ≥ `0.12` with ≥ 2 matched content terms).
3. At least one real content-term match (excluding generic English/academic filler words).

---

## 5. Prompt Design, Grounding & Citations

When retrieval passes the gate, the top-K excerpts are formatted with exact metadata (`[PDF p. X, Document Page: Y | Section: ... > ...]`) plus any embedded-image disclaimer, and sent to **Ollama** (`/api/chat`, `temperature=0.0`) with a strict system prompt requiring:

- Answers grounded **only** in the provided excerpts.
- Zero invention of percentages, dates, marks, credits, fees, exceptions, or policies.
- Inline citations in the exact format `[PDF p. X, Section: <heading>]`.
- Exact fallback refusal when evidence is insufficient or off-topic:
  `"I could not find sufficient information about this in the KLH regulations document."`

Post-generation, if the model emits the refusal message, the UI normalizes the output and suppresses citation badges so no misleading sources are displayed. Below every grounded answer, the Streamlit app renders structured citation badges and an expandable evidence inspector displaying exact chunk text and score breakdowns.

---

## 6. Known Limitations & Future Improvements

- **Image-embedded tables (PDF pp. 4 & 15):** PyMuPDF extracts text layers only; the Absolute/Relative Grading tables on PDF p. 15 and the Degree Combination Matrix on PDF p. 4 are embedded images. The app transparently flags these pages rather than guessing values. A future version could add offline OCR (`tesseract`) or local vision-LLM extraction for table cells.
- **Lexical vs. dense embeddings:** TF-IDF + synonym expansion is fast, deterministic, and dependency-light, but cannot match arbitrary semantic paraphrases outside the synonym map. Adding a small local embedding model (e.g., `nomic-embed-text` via Ollama or `sentence-transformers`) could further boost recall.
- **Local model speed/quality:** With only `llava:7b` and `moondream:latest` pre-installed (vision-language models), inference is slower than a compact text-instruct model such as `llama3.2:3b` or `qwen2.5:3b`.
- **Minor internal PDF inconsistencies:** The source PDF itself lists recommended semester load as *"22–24 credits"* on PDF p. 5 and *"20 to 24 credits"* in the FAQ on PDF p. 28; grounding preserves what the retrieved pages actually state.
