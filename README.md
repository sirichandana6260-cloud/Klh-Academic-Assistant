# KLH Academic Assistant

**AI-Powered Academic Regulations Assistant** — a clean, university-style web portal for querying the official KLH academic regulations PDF using **Python**, **Streamlit**, **PyMuPDF**, **scikit-learn TF-IDF + cosine similarity**, and the **Groq API** (`qwen/qwen3.8-27b` default, with optional local Ollama support).

> **Single Source of Truth:** All answers are grounded exclusively in the official KLH regulations PDF inside this project folder (`KLH_Document.pdf` or matching `*KLH_Document*.pdf` — in this folder, `Problem 1 KLH_Document.pdf`). The original PDF is never modified.

---

## Features

- **Page-preserving PDF extraction** with PyMuPDF (`pymupdf`), keeping exact 1-indexed PDF page numbers and document page numbers while stripping repeating headers/footers.
- **Layout-aware heading detection** using PDF font color, weight, and size metadata to automatically identify all 42 official section headings without hard-coding them.
- **Structure-aware overlapping chunking** (157 chunks across 28 PDF pages) that never merges content across different PDF pages, keeping FAQ Q&As and Terminology entries intact.
- **Hybrid lexical retrieval** combining:
  - Word-level TF-IDF (unigrams + bigrams, sublinear TF)
  - Character n-gram TF-IDF (`char_wb`, 3–5 grams) on content terms
  - Conservative academic synonym expansion (e.g., *cheating* → *malpractice*, *switch branch* → *branch transfer*)
  - Content-term match bonus + strict relevance threshold gate
- **Strict hallucination guardrails**: answers only from retrieved excerpts, cites `[PDF p. X, Section: ...]`, and returns `"I could not find sufficient information about this in the KLH regulations document."` when evidence is missing or the query is unrelated.
- **Embedded-image awareness**: detects pages containing non-text image tables (PDF pages 4 and 15) and warns both the LLM and user rather than guessing table values.
- **Local SHA-256 cached index** (`data/rag_index.json`) for instant startup and automatic rebuild if the PDF changes.
- **Polished university-themed Streamlit UI** with chat history, example questions derived from the PDF, citation badges, expandable evidence viewer, live Ollama status, model selector, retrieval controls, and Clear Chat button.

---

## Architecture

```text
Problem 1 KLH_Document.pdf (28 pages, read-only)
        │
        ▼
  PyMuPDF Extraction (page-by-page + font/color headings + selectable tables + image flags)
        │
        ▼
  Structure-Aware Chunking (single-page chunks, ~900 chars, ~180 char overlap, FAQ/Terminology aware)
        │
        ▼
  Local Index Cache (data/rag_index.json, keyed by SHA-256)
        │
        ▼
  Hybrid TF-IDF Retrieval (word 1–2 gram + char 3–5 gram + cosine similarity + synonym expansion)
        │
        ├── Below Relevance Threshold ──► Exact Refusal Message (no LLM call)
        │
        └── Above Threshold ──► Grounded Prompt + Top-K Excerpts ──► Local Ollama (/api/chat, temp=0.0)
                                                                            │
                                                                            ▼
                                                Answer + Citation Badges + Expandable Evidence View
```

---

## Project Structure

```text
academic-rules-assistant/
├── app.py                        # Complete RAG pipeline + Streamlit web interface
├── requirements.txt              # Python dependencies
├── README.md                     # Setup, architecture, run commands, troubleshooting
├── DESIGN_NOTE.md                # One-page technical design note
├── Problem 1 KLH_Document.pdf    # Official source PDF (read-only, unmodified)
├── data/
│   └── rag_index.json            # Auto-generated local chunk/metadata cache
└── tests/
    └── test_rag.py               # Automated tests (extraction, chunking, retrieval, safety)
```

---

## Setup & Installation (macOS)

### 1. Navigate to the project folder

```bash
cd /Users/sirichandana6260gmail.com/Desktop/academic-rules-assistant
```

### 2. Create & activate a virtual environment (Python 3.12 recommended)

If `.venv` already exists, just activate it:

```bash
source .venv/bin/activate
```

To recreate it from scratch:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure the Groq API Key

Create `.streamlit/secrets.toml` (already listed in `.gitignore` so it is never committed):

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

The app reads the key securely via `st.secrets["GROQ_API_KEY"]` and never exposes it in source code or logs.

**Configured Groq models** (selectable in the sidebar):
- **`qwen/qwen3.8-27b`** (default — fast, crisp `[PDF p. X, Section: ...]` citations)
- `openai/gpt-oss-120b`
- `openai/gpt-oss-20b`

No local Ollama server is required. (Ollama code remains available purely as an optional local fallback if called programmatically with `provider="ollama"`.)

---

## Running the Application

```bash
cd /Users/sirichandana6260gmail.com/Desktop/academic-rules-assistant
source .venv/bin/activate
streamlit run app.py
```

Open your browser at:

- **Local URL:** `http://localhost:8501`

---

## Running the Automated Tests

```bash
cd /Users/sirichandana6260gmail.com/Desktop/academic-rules-assistant
source .venv/bin/activate
pytest -v tests/test_rag.py
```

The test suite covers:
- PDF discovery & missing-PDF error handling
- Page-by-page extraction, heading detection, boilerplate removal, and embedded-image flagging
- Single-page chunking & overlap preservation
- Dynamic retrieval accuracy across official topics and paraphrased queries
- Empty question validation
- Rejection of unrelated questions before calling the LLM
- Exact refusal normalization for absent topics
- Unavailable Ollama server error handling
- Citation preservation & system-prompt grounding checks
- SHA-256 index cache round-trip and invalidation

---

## Troubleshooting

| Issue | Solution |
| --- | --- |
| `KLH_Document.pdf was not found` | Place `KLH_Document.pdf` (or `*KLH_Document*.pdf`) inside this project folder and click **Rebuild PDF Index**. |
| `Cannot connect to Ollama at http://localhost:11434` | Start Ollama with `ollama serve` (or launch the Ollama macOS app). |
| Slow LLM responses | Pull a smaller text-only model such as `ollama pull llama3.2:3b` and choose it in the sidebar. |
| PDF page 15 grading table values missing | Pages 4 and 15 embed tables as images rather than selectable text. The app flags these pages explicitly so the LLM does not guess missing values. |
| Index seems stale after swapping PDF | Click **Rebuild PDF Index** in the sidebar (automatic rebuild also triggers whenever the PDF's SHA-256 changes). |
| Port `8501` already in use | Run `streamlit run app.py --server.port 8502`. |
