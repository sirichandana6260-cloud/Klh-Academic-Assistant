"""KLH Academic Rules Assistant.

A local, strictly grounded Retrieval-Augmented Generation (RAG) web application
built with Streamlit, PyMuPDF, scikit-learn TF-IDF cosine similarity, and Groq API
(with optional local Ollama support).

The ONLY allowed knowledge source is the official KLH regulations PDF located in
the project directory (`KLH_Document.pdf` or matching `*KLH_Document*.pdf`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

APP_TITLE = "KLH Academic Assistant"
APP_SUBTITLE = "AI-Powered Academic Regulations Assistant"

INSUFFICIENT_EVIDENCE_MSG = (
    "I could not find sufficient information about this in the KLH regulations document."
)

DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_TOP_K = 5
MAX_DISPLAY_CITATIONS = 2
DEFAULT_RELEVANCE_THRESHOLD = 0.17
MIN_RAW_WORD_SCORE = 0.10

BASE_DIR = Path(__file__).resolve().parent
INDEX_CACHE_PATH = BASE_DIR / "data" / "rag_index.json"

# Generic academic/query filler words excluded when checking whether a query's
# specific topic actually appears in the PDF.
GENERIC_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "both", "but",
    "by", "can", "could", "did", "do", "does", "doing", "done", "each", "few",
    "for", "from", "get", "give", "given", "got", "had", "has", "have", "he",
    "help", "her", "him", "his", "how", "if", "in", "into", "is", "it", "its",
    "just", "know", "like", "make", "made", "many", "may", "me", "might", "more",
    "most", "much", "must", "my", "need", "no", "not", "now", "of", "on", "only",
    "or", "other", "our", "out", "over", "own", "please", "same", "shall", "she",
    "should", "show", "so", "some", "such", "take", "taken", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "up", "us", "use", "used", "using",
    "very", "want", "was", "way", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "whose", "why", "will", "with", "would", "write",
    "you", "your", "about", "also", "list", "explain", "describe", "mean",
    "means", "define", "student", "students", "klh", "klef", "university",
    "college", "rule", "rules", "policy", "policies", "regulation", "regulations",
    "guideline", "guidelines", "academic", "academics", "required", "require",
    "requirement", "requirements", "allowed", "allow", "possible", "happen",
    "happens", "according", "document", "pdf", "section", "page",
}

# Lightweight, conservative retrieval-only synonym expansion to bridge common
# student phrasing with official document terminology.
QUERY_EXPANSIONS: Dict[str, List[str]] = {
    "absent": ["absence", "missed", "make-up"],
    "absence": ["absent", "missed", "make-up"],
    "miss": ["missed", "absence", "make-up"],
    "missed": ["miss", "absence", "make-up"],
    "fail": ["failed", "f grade", "supplementary", "backlog"],
    "failed": ["fail", "f grade", "supplementary", "backlog"],
    "failing": ["fail", "f grade", "supplementary", "backlog"],
    "backlogs": ["backlog", "f grade", "detained", "summer"],
    "cheat": ["malpractice", "copying", "unauthorized"],
    "cheating": ["malpractice", "copying", "unauthorized"],
    "copy": ["copying", "malpractice", "plagiarism"],
    "copying": ["malpractice", "plagiarism", "unauthorized"],
    "switch": ["change", "transfer"],
    "switching": ["change", "transfer"],
    "change": ["transfer"],
    "branch": ["branch transfer", "change of branch"],
    "branches": ["branch", "transfer"],
    "leave": ["withdrawal", "drop"],
    "drop": ["withdrawal", "add/drop"],
    "withdraw": ["withdrawal", "drop"],
    "honours": ["honors"],
    "counselor": ["counsellor", "mentor"],
    "counselling": ["counselling", "counseling", "mentor"],
    "counseling": ["counselling", "mentor"],
    "advisor": ["mentor", "counsellor"],
    "graduate": ["award of degree", "minimum cgpa"],
    "graduating": ["award of degree", "minimum cgpa"],
    "graduation": ["award of degree", "minimum cgpa"],
    "prerequisite": ["pre-requisite", "precedence"],
    "prerequisites": ["pre-requisite", "precedence"],
    "prereq": ["pre-requisite", "precedence"],
    "prereqs": ["pre-requisite", "precedence"],
    "exam": ["examination", "sem-end", "semester end"],
    "exams": ["examination", "examinations", "sem-end"],
    "test": ["examination", "assessment"],
    "tests": ["examination", "assessment"],
    "reval": ["revaluation", "re-evaluate"],
    "recheck": ["revaluation", "re-evaluate"],
    "re-evaluation": ["revaluation", "re-evaluate"],
    "shortage": ["shortfall", "condonation", "detained", "dt"],
    "detain": ["detained", "dt", "detention"],
    "detention": ["detained", "dt"],
    "pass": ["passing", "minimum requirement"],
    "passing": ["pass", "minimum requirement"],
    "marks": ["mark", "weightage", "percent", "evaluation"],
    "score": ["marks", "percent", "evaluation"],
    "grade": ["grades", "grading", "cgpa"],
    "grades": ["grade", "grading", "cgpa"],
    "sports": ["athlete", "representation"],
    "medal": ["medals", "gold", "silver", "convocation"],
    "medals": ["medal", "gold", "silver", "convocation"],
    "improve": ["betterment", "re-register"],
    "improvement": ["betterment", "re-register"],
    "mooc": ["moocs"],
    "reregister": ["re-register", "re-registration"],
    "reregistration": ["re-registration", "re-register"],
    "makeup": ["make-up"],
    "summer": ["summer term"],
}

# Example questions derived strictly from confirmed sections of the KLH PDF.
EXAMPLE_QUESTIONS = [
    "What is the minimum attendance requirement for course promotion?",
    "What happens if my attendance falls below 75%?",
    "What are the eligibility rules for branch transfer?",
    "What are the penalties for plagiarism?",
    "What are the penalties for exam malpractice?",
    "How many credits are required for Honors or a Minor degree?",
    "What is the maximum credit load in a regular semester and summer term?",
    "What is the minimum CGPA and time limit to graduate with a B.Tech. degree?",
]

SYSTEM_PROMPT = f"""You are the KLH Academic Rules Assistant.
Your ONLY knowledge source is the official KLH regulations document excerpts provided in the user message.

Follow these strict rules WITHOUT exception:
1. Answer using ONLY facts explicitly stated in the provided retrieved excerpts. Even a brief one-sentence rule (for example, stating that a policy is "only course-based" or "not applicable") IS a direct answer and MUST be reported clearly with its citation.
2. NEVER invent, guess, extrapolate, or use outside/general university knowledge for rules, attendance percentages, dates, marks, credits, CGPA thresholds, fines, fees, exceptions, or policies.
3. For every factual claim, cite the PDF page number and section heading in this format: [PDF p. X, Section: <heading>]. Copy page numbers and section headings EXACTLY from the provided excerpt metadata. Never fabricate citations.
4. ONLY if NONE of the retrieved excerpts contain facts that answer the user's question (or the question is unrelated to KLH regulations), respond with EXACTLY this sentence and nothing else:
{INSUFFICIENT_EVIDENCE_MSG}
5. If an excerpt notes that the page contains embedded image table(s) whose values were not extracted as text, explicitly state that those table values could not be read from text extraction rather than guessing any table values.
6. Be concise, accurate, and clear. Prefer bullet points when listing multiple conditions, rules, or steps. Do not add disclaimers or filler when answering clearly supported questions.
"""

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class PageData:
    page_number: int  # 1-indexed actual PDF page number
    printed_page: Optional[str]
    text: str
    blocks: List[Dict[str, Any]]
    headings: List[str]
    has_embedded_images: bool
    image_count: int


@dataclass
class Chunk:
    chunk_id: str
    page_number: int
    printed_page: Optional[str]
    section: str
    subsection: str
    text: str
    search_text: str
    has_embedded_images: bool = False
    char_count: int = 0


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    word_score: float
    raw_word_score: float
    char_score: float
    keyword_bonus: float
    matched_terms: List[str] = field(default_factory=list)


@dataclass
class AssistantResponse:
    question: str
    answer: str
    sufficient: bool
    results: List[RetrievalResult]
    citations: List[Dict[str, Any]]
    model_used: Optional[str] = None
    error: Optional[str] = None
    error_kind: Optional[str] = None
    retry_after: Optional[str] = None
    retrieval_time_ms: float = 0.0
    llm_time_ms: float = 0.0


# ---------------------------------------------------------------------------
# PDF discovery and extraction
# ---------------------------------------------------------------------------


def find_pdf_path(base_dir: Optional[Path] = None) -> Path:
    """Locate the official KLH regulations PDF inside the project folder.

    Prefers exact `KLH_Document.pdf`; falls back to any PDF matching
    `*KLH_Document*.pdf` (case-insensitive) such as `Problem 1 KLH_Document.pdf`.
    Raises FileNotFoundError if no matching PDF exists.
    """
    folder = Path(base_dir) if base_dir is not None else BASE_DIR
    if not folder.exists():
        raise FileNotFoundError(f"Project folder not found: {folder}")

    exact = folder / "KLH_Document.pdf"
    if exact.is_file():
        return exact

    matches = sorted(
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".pdf"
        and "klh_document" in p.name.lower()
    )
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"KLH_Document.pdf was not found in {folder}. "
        "Please place the official KLH regulations PDF in this folder."
    )


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _clean_text(text: str) -> str:
    """Normalize whitespace, soft hyphens, ligatures, and broken line wraps."""
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    # Fix line-break hyphenation where word was split across lines
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1-\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _is_boilerplate_line(line: str) -> bool:
    """Detect repeating document running headers/footers."""
    stripped = line.strip()
    if not stripped:
        return True
    low = stripped.lower()
    if low.startswith("y25: b.tech.") and "artificial intelligence" in low:
        return True
    if "koneru lakshmaiah education foundation" in low and "deemed to be university" in low:
        return True
    return False


def _color_is_heading(color_int: int) -> bool:
    """Return True if a PyMuPDF RGB integer color is distinctly non-black/non-gray."""
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    # Ignore near-black and neutral gray
    if max(r, g, b) - min(r, g, b) < 40:
        return False
    return True


def _format_table_markdown(rows: List[List[Optional[str]]]) -> str:
    """Convert extracted table cells into a compact readable text block."""
    cleaned_rows: List[List[str]] = []
    for row in rows:
        vals = [
            re.sub(r"\s+", " ", (cell or "").replace("\n", " ")).strip()
            for cell in row
        ]
        if any(vals):
            cleaned_rows.append(vals)
    if not cleaned_rows:
        return ""
    lines = [" | ".join(r) for r in cleaned_rows]
    return "\n".join(lines)


def _rect_overlaps_any(bbox: Tuple[float, float, float, float], rects: List[pymupdf.Rect]) -> bool:
    r = pymupdf.Rect(bbox)
    center = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
    for t_rect in rects:
        if t_rect.contains(center):
            return True
    return False


def extract_pdf_pages(pdf_path: Path) -> List[PageData]:
    """Extract text, layout-aware headings, tables, and image metadata page by page.

    Preserves the actual 1-indexed PDF page number for every extracted block.
    """
    if not Path(pdf_path).is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    pages: List[PageData] = []

    try:
        for idx, page in enumerate(doc):
            page_num = idx + 1
            page_height = page.rect.height
            images = page.get_images(full=False)
            image_count = len(images)
            has_embedded_images = image_count > 0

            # Detect selectable-text tables using PyMuPDF
            table_rects: List[pymupdf.Rect] = []
            table_items: List[Tuple[float, str]] = []
            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    t_rows = tbl.extract()
                    t_text = _format_table_markdown(t_rows)
                    if t_text and len(t_rows) >= 2:
                        rect = pymupdf.Rect(tbl.bbox)
                        table_rects.append(rect)
                        table_items.append((rect.y0, t_text))
            except Exception:
                # Gracefully continue with plain block extraction if table finder fails
                table_rects = []
                table_items = []

            printed_page: Optional[str] = None
            raw_items: List[Tuple[float, Dict[str, Any]]] = []
            headings: List[str] = []

            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox", (0, 0, 0, 0))
                if table_rects and _rect_overlaps_any(bbox, table_rects):
                    continue

                block_lines_info: List[Dict[str, Any]] = []
                for line in block.get("lines", []):
                    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                    if not spans:
                        continue
                    line_text = "".join(s["text"] for s in line["spans"]).strip()
                    line_text = re.sub(r"\s+", " ", line_text)
                    if not line_text:
                        continue

                    # Detect printed page number in top header area
                    y0 = line["bbox"][1]
                    if y0 < page_height * 0.08 and re.fullmatch(r"\d{1,3}", line_text):
                        printed_page = line_text
                        continue
                    if _is_boilerplate_line(line_text):
                        continue

                    colored = any(_color_is_heading(s.get("color", 0)) for s in spans)
                    all_bold = all(
                        (s.get("flags", 0) & 16) != 0
                        or "bold" in s.get("font", "").lower()
                        for s in spans
                    )
                    max_size = max(s.get("size", 9.0) for s in spans)
                    primary_color = next(
                        (s.get("color", 0) for s in spans if _color_is_heading(s.get("color", 0))),
                        0,
                    )
                    block_lines_info.append(
                        {
                            "text": line_text,
                            "y0": y0,
                            "colored": colored,
                            "all_bold": all_bold,
                            "max_size": max_size,
                            "color": primary_color,
                        }
                    )

                if not block_lines_info:
                    continue

                # Check if lines are major headings, colored section headings, or bold subheadings
                current_para: List[str] = []
                para_y = block_lines_info[0]["y0"]
                para_bold = False

                def flush_para() -> None:
                    nonlocal current_para, para_bold
                    if current_para:
                        joined = _clean_text("\n".join(current_para))
                        if joined and joined != "•":
                            # Clean standalone bullet artifact lines
                            raw_items.append(
                                (
                                    para_y,
                                    {
                                        "kind": "bold_subheading"
                                        if (
                                            para_bold
                                            and len(joined) <= 85
                                            and (
                                                joined.endswith(":")
                                                or (
                                                    len(current_para) == 1
                                                    and not joined.endswith(".")
                                                )
                                            )
                                        )
                                        else "text",
                                        "text": joined,
                                    },
                                )
                            )
                    current_para = []
                    para_bold = False

                for li in block_lines_info:
                    txt = li["text"].strip()
                    if txt == "•":
                        continue
                    if li["colored"] and len(txt) <= 120:
                        flush_para()
                        headings.append(txt)
                        raw_items.append(
                            (
                                li["y0"],
                                {
                                    "kind": "major_heading"
                                    if li["max_size"] >= 10.5
                                    else "section_heading",
                                    "text": txt,
                                },
                            )
                        )
                    elif (
                        li["all_bold"]
                        and len(txt) <= 75
                        and (txt.endswith(":") or (not txt.endswith(".") and not txt.startswith("Q:")))
                        and not re.match(r"^(Clause\s+\d+|Penalty:|Entry:|Exit:|PEO|PO\d|PSO\d)", txt)
                    ):
                        flush_para()
                        raw_items.append(
                            (li["y0"], {"kind": "bold_subheading", "text": txt.rstrip(":")})
                        )
                    else:
                        if not current_para:
                            para_y = li["y0"]
                            para_bold = li["all_bold"]
                        current_para.append(txt)
                flush_para()

            # Insert extracted tables at their vertical position
            for ty, t_text in table_items:
                raw_items.append((ty, {"kind": "table", "text": t_text}))

            raw_items.sort(key=lambda item: item[0])
            blocks = [item[1] for item in raw_items]

            full_text = "\n\n".join(b["text"] for b in blocks if b["text"].strip())
            pages.append(
                PageData(
                    page_number=page_num,
                    printed_page=printed_page,
                    text=full_text,
                    blocks=blocks,
                    headings=headings,
                    has_embedded_images=has_embedded_images,
                    image_count=image_count,
                )
            )
    finally:
        doc.close()

    return pages


# ---------------------------------------------------------------------------
# Structure-aware overlapping chunking
# ---------------------------------------------------------------------------


def _split_faq_entries(text: str) -> List[str]:
    """Split FAQ block text into individual Q/A entries."""
    parts = re.split(r"(?=\bQ\s*:)", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Split text on sentence/newline boundaries with overlapping trailing context."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Split into natural sentences/lines first
    units = re.split(r"(?<=[.!?])\s+|\n+", text)
    units = [u.strip() for u in units if u.strip()]

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for unit in units:
        u_len = len(unit)
        if current and current_len + u_len + 1 > max_chars:
            chunks.append(" ".join(current))
            # Build overlap from trailing units
            overlap_buf: List[str] = []
            ov_len = 0
            for prev in reversed(current):
                if ov_len + len(prev) > overlap_chars and overlap_buf:
                    break
                overlap_buf.insert(0, prev)
                ov_len += len(prev) + 1
            current = overlap_buf
            current_len = sum(len(x) + 1 for x in current)

        # Handle unusually long single sentence safely
        if u_len > max_chars:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            start = 0
            step = max(max_chars - overlap_chars, 200)
            while start < u_len:
                end = min(start + max_chars, u_len)
                chunks.append(unit[start:end].strip())
                if end == u_len:
                    break
                start += step
        else:
            current.append(unit)
            current_len += u_len + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_pages(
    pages: List[PageData],
    max_chars: int = 900,
    overlap_chars: int = 180,
) -> List[Chunk]:
    """Convert extracted PDF pages into overlapping, citation-safe chunks.

    Each chunk belongs to strictly ONE PDF page so every citation maps to an
    exact PDF page number and section heading.
    """
    chunks: List[Chunk] = []
    active_section = "General Regulations"
    active_subsection = ""
    chunk_counter = 0

    def emit(
        page: PageData,
        section: str,
        subsection: str,
        body: str,
    ) -> None:
        nonlocal chunk_counter
        body = _clean_text(body)
        if len(body) < 15:
            return
        chunk_counter += 1
        header_parts = [section]
        if subsection and subsection.lower() != section.lower():
            header_parts.append(subsection)
        heading_ctx = " - ".join(header_parts)
        search_text = f"{heading_ctx}\n{heading_ctx}\n{body}"
        chunks.append(
            Chunk(
                chunk_id=f"p{page.page_number}_c{chunk_counter}",
                page_number=page.page_number,
                printed_page=page.printed_page,
                section=section,
                subsection=subsection,
                text=body,
                search_text=search_text,
                has_embedded_images=page.has_embedded_images,
                char_count=len(body),
            )
        )

    for page in pages:
        sec_blocks: List[Tuple[str, str, List[str]]] = []
        current_sec = active_section
        current_sub = active_subsection if page.blocks and page.blocks[0]["kind"] not in ("major_heading", "section_heading") else ""
        buf: List[str] = []

        def flush_sec_buf() -> None:
            nonlocal buf
            if buf:
                sec_blocks.append((current_sec, current_sub, list(buf)))
                buf = []

        for blk in page.blocks:
            kind = blk["kind"]
            text = blk["text"].strip()
            if not text:
                continue

            if kind in ("major_heading", "section_heading"):
                flush_sec_buf()
                current_sec = text
                current_sub = ""
                active_section = text
                active_subsection = ""
            elif kind == "bold_subheading":
                flush_sec_buf()
                current_sub = text
                active_subsection = text
            elif kind == "table":
                flush_sec_buf()
                sec_blocks.append((current_sec, current_sub or "Table", [text]))
            else:
                buf.append(text)

        flush_sec_buf()

        for sec, sub, parts in sec_blocks:
            combined = "\n".join(parts)

            # FAQ-specific splitting keeps each Q&A pair intact
            if "faq" in sec.lower() and re.search(r"\bQ\s*:", combined):
                # Also handle split FAQ paragraphs across sequential blocks
                qa_entries = _split_faq_entries(combined)
                for qa in qa_entries:
                    if len(qa) > max_chars:
                        for piece in _split_with_overlap(qa, max_chars, overlap_chars):
                            emit(page, sec, sub, piece)
                    else:
                        emit(page, sec, sub, qa)
                continue

            # Terminology glossary: keep each term paragraph intact where possible
            if "terminology" in sec.lower():
                term_buf: List[str] = []
                term_len = 0
                for p in parts:
                    if term_buf and term_len + len(p) + 1 > max_chars:
                        emit(page, sec, sub, "\n\n".join(term_buf))
                        term_buf = []
                        term_len = 0
                    if len(p) > max_chars:
                        if term_buf:
                            emit(page, sec, sub, "\n\n".join(term_buf))
                            term_buf = []
                            term_len = 0
                        for piece in _split_with_overlap(p, max_chars, overlap_chars):
                            emit(page, sec, sub, piece)
                    else:
                        term_buf.append(p)
                        term_len += len(p) + 1
                if term_buf:
                    emit(page, sec, sub, "\n\n".join(term_buf))
                continue

            # General policy/prose sections: group paragraphs up to max_chars with overlap
            para_text = "\n".join(parts)
            # If subsection has a heading label, include it softly on first piece for readability
            if len(para_text) <= max_chars:
                emit(page, sec, sub, para_text)
            else:
                pieces = _split_with_overlap(para_text, max_chars, overlap_chars)
                for piece in pieces:
                    emit(page, sec, sub, piece)

    return chunks


# ---------------------------------------------------------------------------
# Local TF-IDF + char n-gram retrieval index
# ---------------------------------------------------------------------------


def _tokenize_terms(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-\.%+]*", text.lower())


def _expand_query(question: str) -> str:
    """Append conservative academic synonyms to improve retrieval recall."""
    tokens = _tokenize_terms(question)
    extras: List[str] = []
    seen = set(tokens)
    for tok in tokens:
        for syn in QUERY_EXPANSIONS.get(tok, []):
            if syn not in seen:
                extras.append(syn)
                seen.add(syn)
    if not extras:
        return question
    return f"{question} " + " ".join(extras)


def _specific_query_terms(question: str) -> List[str]:
    """Return meaningful non-generic content words from the user question."""
    tokens = _tokenize_terms(question)
    short_academic = {"po", "co", "dt", "ab", "a+", "b+", "o", "f", "p", "c", "b", "a"}
    return [
        t
        for t in tokens
        if t not in GENERIC_WORDS
        and (len(t) >= 3 or any(ch.isdigit() for ch in t) or t in short_academic)
    ]


class LocalRAGIndex:
    """Searchable local index combining word TF-IDF and char n-gram cosine similarity."""

    def __init__(
        self,
        chunks: List[Chunk],
        pdf_name: str,
        pdf_sha256: str,
        page_count: int,
        image_pages: Optional[List[int]] = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build RAG index from an empty chunk list.")

        self.chunks = chunks
        self.pdf_name = pdf_name
        self.pdf_sha256 = pdf_sha256
        self.page_count = page_count
        self.image_pages = sorted(image_pages or [])

        corpus = [c.search_text for c in chunks]
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-\.%+]*\b",
        )
        self.word_matrix = self.word_vectorizer.fit_transform(corpus)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)

        # Precompute lowercased token text per chunk for fast match checks
        self._chunk_text_low = [
            f"{c.section} {c.subsection} {c.text}".lower() for c in chunks
        ]
        self._chunk_tokens = [set(_tokenize_terms(t)) for t in self._chunk_text_low]

    @property
    def sections(self) -> List[str]:
        seen: List[str] = []
        s = set()
        for c in self.chunks:
            if c.section not in s:
                s.add(c.section)
                seen.append(c.section)
        return seen

    def to_cache_dict(self) -> Dict[str, Any]:
        return {
            "pdf_name": self.pdf_name,
            "pdf_sha256": self.pdf_sha256,
            "page_count": self.page_count,
            "image_pages": self.image_pages,
            "chunks": [asdict(c) for c in self.chunks],
        }

    def save(self, cache_path: Path = INDEX_CACHE_PATH) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(self.to_cache_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load_from_cache(
        cls, cache_path: Path, expected_sha256: str
    ) -> Optional["LocalRAGIndex"]:
        if not cache_path.is_file():
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("pdf_sha256") != expected_sha256:
                return None
            chunks = [Chunk(**c) for c in data.get("chunks", [])]
            if not chunks:
                return None
            return cls(
                chunks=chunks,
                pdf_name=data.get("pdf_name", "KLH_Document.pdf"),
                pdf_sha256=data["pdf_sha256"],
                page_count=data.get("page_count", 0),
                image_pages=data.get("image_pages", []),
            )
        except Exception:
            return None

    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        min_raw_word_score: float = MIN_RAW_WORD_SCORE,
    ) -> Tuple[List[RetrievalResult], bool]:
        """Retrieve the top-K most relevant chunks and report if evidence passes threshold."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return [], False

        expanded_q = _expand_query(cleaned_q)

        # Raw and expanded word-level TF-IDF cosine similarities
        raw_word_vec = self.word_vectorizer.transform([cleaned_q])
        exp_word_vec = self.word_vectorizer.transform([expanded_q])
        raw_word_sims = cosine_similarity(raw_word_vec, self.word_matrix).ravel()
        exp_word_sims = cosine_similarity(exp_word_vec, self.word_matrix).ravel()

        spec_terms = _specific_query_terms(cleaned_q)
        expanded_terms = set(_tokenize_terms(expanded_q)) - GENERIC_WORDS
        expanded_content_terms = [
            t for t in expanded_terms if len(t) >= 3 or any(ch.isdigit() for ch in t)
        ]

        # Character n-gram similarity runs on content words (+ synonyms) so boilerplate
        # question starters like "what happens if" cannot inflate FAQ similarity.
        char_query = " ".join(spec_terms + expanded_content_terms) if spec_terms else cleaned_q
        char_vec = self.char_vectorizer.transform([char_query])
        char_sims = cosine_similarity(char_vec, self.char_matrix).ravel()

        # Combine scores across chunks
        combined_results: List[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            r_word = float(raw_word_sims[idx])
            e_word = float(exp_word_sims[idx])
            c_sim = float(char_sims[idx])

            chunk_toks = self._chunk_tokens[idx]

            matched_spec: List[str] = []
            for t in spec_terms:
                if t in chunk_toks or (
                    len(t) >= 5
                    and any(ct.startswith(t[:5]) for ct in chunk_toks)
                ):
                    matched_spec.append(t)

            matched_expanded = [
                t for t in expanded_content_terms if t in chunk_toks
            ]

            # Bonus rewards real content-term matches (exact first, then synonyms)
            if spec_terms:
                spec_ratio = len(matched_spec) / len(spec_terms)
            else:
                spec_ratio = 0.0
            syn_bonus = min(0.08, 0.03 * len(matched_expanded)) if (matched_expanded and e_word >= 0.12) else 0.0
            kw_bonus = min(0.12, 0.12 * spec_ratio) + syn_bonus

            matched_display = list(dict.fromkeys(matched_spec + sorted(matched_expanded)))[:8]

            # Favor expanded word similarity when synonyms clearly bridge phrasing
            word_blend = 0.35 * r_word + 0.65 * max(r_word, e_word)
            score = 0.64 * word_blend + 0.24 * c_sim + kw_bonus

            combined_results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    word_score=word_blend,
                    raw_word_score=r_word,
                    char_score=c_sim,
                    keyword_bonus=kw_bonus,
                    matched_terms=matched_display,
                )
            )

        combined_results.sort(key=lambda r: r.score, reverse=True)
        top_results = combined_results[: max(1, top_k)]
        best = top_results[0]

        # Strict relevance gate to reject off-topic / absent questions cleanly:
        # 1. Best combined score must clear relevance_threshold.
        # 2. Best raw or expanded word similarity must show genuine lexical signal
        #    (so random character n-gram collisions cannot pass).
        # 3. At least one content word (or strong synonym match) must hit.
        has_word_signal = (
            best.raw_word_score >= min_raw_word_score
            or (best.word_score >= min_raw_word_score + 0.02 and len(best.matched_terms) >= 2)
        )
        has_specific_signal = (len(spec_terms) == 0 and best.raw_word_score >= 0.20) or (
            len(best.matched_terms) > 0
        )

        sufficient = bool(
            best.score >= relevance_threshold
            and has_word_signal
            and has_specific_signal
        )

        return top_results, sufficient


def build_or_load_index(
    pdf_path: Optional[Path] = None,
    cache_path: Path = INDEX_CACHE_PATH,
    force_rebuild: bool = False,
) -> LocalRAGIndex:
    """Build the local TF-IDF index from the KLH PDF, caching by SHA-256 hash."""
    resolved_pdf = Path(pdf_path) if pdf_path is not None else find_pdf_path()
    if not resolved_pdf.is_file():
        raise FileNotFoundError(f"PDF file not found: {resolved_pdf}")

    sha256 = compute_file_sha256(resolved_pdf)
    if not force_rebuild:
        cached = LocalRAGIndex.load_from_cache(cache_path, sha256)
        if cached is not None:
            return cached

    pages = extract_pdf_pages(resolved_pdf)
    chunks = chunk_pages(pages)
    image_pages = [p.page_number for p in pages if p.has_embedded_images]

    index = LocalRAGIndex(
        chunks=chunks,
        pdf_name=resolved_pdf.name,
        pdf_sha256=sha256,
        page_count=len(pages),
        image_pages=image_pages,
    )
    index.save(cache_path)
    return index


# ---------------------------------------------------------------------------
# Groq API client (primary hosted LLM)
# ---------------------------------------------------------------------------


def _sanitize_error_message(message: str, api_key: Optional[str]) -> str:
    """Ensure API key values never appear in surfaced error strings or logs."""
    safe = str(message)
    if api_key and len(api_key) >= 8:
        safe = safe.replace(api_key, "[REDACTED]")
    return safe


def get_groq_api_key() -> Optional[str]:
    """Read GROQ_API_KEY securely from Streamlit secrets (st.secrets["GROQ_API_KEY"])."""
    try:
        import streamlit as st

        raw_key = st.secrets["GROQ_API_KEY"]
        key = str(raw_key).strip()
        return key or None
    except Exception:
        return None


def check_groq_status() -> Dict[str, Any]:
    """Verify the Groq SDK is installed and GROQ_API_KEY is configured in st.secrets."""
    try:
        import groq as _groq_pkg  # noqa: F401
    except ImportError:
        return {
            "available": False,
            "models": [],
            "default_model": None,
            "error": (
                "The official `groq` Python package is not installed. "
                "Run `pip install -r requirements.txt` and restart the app."
            ),
        }

    api_key = get_groq_api_key()
    if not api_key:
        return {
            "available": False,
            "models": [],
            "default_model": None,
            "error": (
                "Missing `GROQ_API_KEY` in `.streamlit/secrets.toml`. "
                'Add `GROQ_API_KEY = "your_key_here"` to `.streamlit/secrets.toml` and refresh.'
            ),
        }

    return {
        "available": True,
        "models": list(GROQ_MODELS),
        "default_model": DEFAULT_GROQ_MODEL,
        "error": None,
    }


class GroqRateLimitError(RuntimeError):
    """Raised on Groq HTTP 429 / RateLimitError with an optional wait hint."""

    def __init__(self, message: str, retry_after: Optional[str] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _extract_retry_after(exc: Any) -> Optional[str]:
    """Safely extract a human-friendly retry wait hint from a 429 exception."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    lower_headers = {str(k).lower(): str(v).strip() for k, v in dict(headers).items()}
    raw_val = (
        lower_headers.get("retry-after")
        or lower_headers.get("x-ratelimit-reset-requests")
        or lower_headers.get("x-ratelimit-reset-tokens")
    )
    if not raw_val:
        return None

    # Plain numeric seconds (e.g., "12" or "8.5")
    try:
        secs = float(raw_val)
        if 0 < secs <= 3600:
            rounded = max(1, int(round(secs)))
            return f"about {rounded} second" + ("" if rounded == 1 else "s")
    except ValueError:
        pass

    # Short Go-style duration (e.g., "12.4s", "1m5s", "350ms")
    if re.fullmatch(r"\d+(\.\d+)?ms", raw_val):
        return "a few seconds"
    m_sec = re.fullmatch(r"(\d+)(?:\.\d+)?s", raw_val)
    if m_sec:
        secs = max(1, min(int(m_sec.group(1)), 3600))
        return f"about {secs} second" + ("" if secs == 1 else "s")
    m_min = re.fullmatch(r"(\d+)m(?:(\d+)(?:\.\d+)?s)?", raw_val)
    if m_min:
        mins = min(int(m_min.group(1)), 60)
        rem = int(m_min.group(2)) if m_min.group(2) else 0
        if mins == 0 and rem > 0:
            return f"about {rem} second" + ("" if rem == 1 else "s")
        if rem > 0:
            return f"about {mins} minute" + ("" if mins == 1 else "s") + f" {rem} seconds"
        return f"about {mins} minute" + ("" if mins == 1 else "s")
    return None


def _build_rate_limit_message(retry_after: Optional[str]) -> str:
    """Return a short, user-friendly rate-limit notice without leaking internals."""
    wait_hint = retry_after if retry_after else "a short moment"
    return (
        f"The AI service has temporarily reached its usage limit. "
        f"Please wait {wait_hint} and ask again. "
        f"Your question and chat history have been kept."
    )


def query_groq(
    model: str,
    question: str,
    results: List[RetrievalResult],
    api_key: Optional[str] = None,
    timeout: float = 60.0,
) -> str:
    """Generate a strictly grounded answer using the official Groq Python SDK."""
    resolved_key = (api_key or get_groq_api_key() or "").strip()
    if not resolved_key:
        raise RuntimeError(
            "Missing `GROQ_API_KEY` in `.streamlit/secrets.toml`. "
            "Add your Groq API key there and try again."
        )

    chosen_model = (model or DEFAULT_GROQ_MODEL).strip()

    try:
        from groq import (
            APIConnectionError,
            APITimeoutError,
            AuthenticationError,
            Groq,
            NotFoundError,
            RateLimitError,
        )
    except ImportError as exc:
        raise RuntimeError(
            "The official `groq` Python SDK is not installed. Run `pip install groq`."
        ) from exc

    try:
        # Disable SDK silent retry loops so HTTP 429 is surfaced cleanly once.
        client = Groq(api_key=resolved_key, timeout=timeout, max_retries=0)
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_context_prompt(question, results)},
            ],
            temperature=0.0,
            max_tokens=1024,
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq authentication failed. Verify that `GROQ_API_KEY` in `.streamlit/secrets.toml` is valid."
        ) from exc
    except RateLimitError as exc:
        retry_after = _extract_retry_after(exc)
        raise GroqRateLimitError(
            _build_rate_limit_message(retry_after),
            retry_after=retry_after,
        ) from exc
    except NotFoundError as exc:
        raise RuntimeError(
            f"Groq model `{chosen_model}` is unavailable on your account. Select another model in the sidebar."
        ) from exc
    except APITimeoutError as exc:
        raise RuntimeError(
            f"Groq API request timed out after {int(timeout)}s. Please try again."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not reach the Groq API. Check your internet connection and try again."
        ) from exc
    except Exception as exc:
        if getattr(exc, "status_code", None) == 429:
            retry_after = _extract_retry_after(exc)
            raise GroqRateLimitError(
                _build_rate_limit_message(retry_after),
                retry_after=retry_after,
            ) from exc
        raise RuntimeError(
            f"Groq API error: {_sanitize_error_message(str(exc), resolved_key)}"
        ) from exc

    choices = getattr(completion, "choices", None) or []
    if not choices:
        raise RuntimeError(f"Groq model `{chosen_model}` returned no response choices.")
    content = (getattr(choices[0].message, "content", None) or "").strip()
    if not content:
        raise RuntimeError(f"Groq model `{chosen_model}` returned an empty response.")
    return content


# ---------------------------------------------------------------------------
# Ollama client (optional local fallback)
# ---------------------------------------------------------------------------


def _rank_model_name(name: str) -> Tuple[int, str]:
    """Prefer dedicated text/instruct LLMs over vision-only models; among vision
    models prefer stronger general-purpose ones (e.g. llava:7b over moondream)."""
    low = name.lower()
    vision_hints = ("moondream", "llava", "bakllava", "minicpm-v", "qwen-vl")
    text_preferred = ("llama3", "qwen2.5", "qwen3", "gemma", "mistral", "phi", "deepseek")
    if any(k in low for k in text_preferred) and not any(v in low for v in vision_hints):
        return (0, low)
    if "llava" in low:
        return (1, low)
    if "moondream" in low:
        return (3, low)
    return (2, low)


def check_ollama_status(base_url: str = OLLAMA_BASE_URL, timeout: float = 3.0) -> Dict[str, Any]:
    """Check whether Ollama is reachable and return installed model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        models.sort(key=_rank_model_name)
        return {
            "available": True,
            "models": models,
            "default_model": models[0] if models else None,
            "error": None,
        }
    except requests.exceptions.ConnectionError:
        return {
            "available": False,
            "models": [],
            "default_model": None,
            "error": f"Cannot connect to Ollama at {base_url}. Make sure Ollama is running (`ollama serve`).",
        }
    except requests.exceptions.Timeout:
        return {
            "available": False,
            "models": [],
            "default_model": None,
            "error": f"Ollama timed out at {base_url}.",
        }
    except Exception as exc:
        return {
            "available": False,
            "models": [],
            "default_model": None,
            "error": f"Ollama check failed: {exc}",
        }


def build_context_prompt(question: str, results: List[RetrievalResult]) -> str:
    """Format retrieved chunks and metadata into a strictly grounded LLM user prompt."""
    blocks: List[str] = []
    for i, res in enumerate(results, start=1):
        c = res.chunk
        printed = f", Document Page: {c.printed_page}" if c.printed_page else ""
        sub = f" > {c.subsection}" if c.subsection else ""
        img_note = (
            "\n[NOTE: This PDF page contains embedded image(s)/table image(s) whose cell values may not appear in the extracted text below.]"
            if c.has_embedded_images
            else ""
        )
        blocks.append(
            f"--- Excerpt {i} [PDF p. {c.page_number}{printed} | Section: {c.section}{sub}] ---"
            f"{img_note}\n{c.text}"
        )

    context = "\n\n".join(blocks)
    return (
        "Answer the QUESTION below using ONLY the RETRIEVED EXCERPTS.\n"
        "Cite [PDF p. X, Section: ...] for each fact.\n"
        "If an excerpt directly states the policy (even briefly, or saying something is not applicable), answer directly with that fact and citation.\n"
        f"If none of the excerpts answer the question, reply with: {INSUFFICIENT_EVIDENCE_MSG}\n\n"
        f"RETRIEVED EXCERPTS:\n{context}\n\n"
        f"QUESTION: {question.strip()}\n\n"
        "ANSWER:"
    )


def query_ollama(
    model: str,
    question: str,
    results: List[RetrievalResult],
    base_url: str = OLLAMA_BASE_URL,
    timeout: float = 120.0,
) -> str:
    """Send grounded prompt to the local Ollama chat endpoint."""
    if not model:
        raise RuntimeError(
            "No Ollama model is selected or installed. "
            "Pull a model with `ollama pull llama3.2:3b` (recommended) or select an installed model."
        )

    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_context_prompt(question, results)},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 512,
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Ollama is unavailable at {base_url}. Start it with `ollama serve` and try again."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Ollama model `{model}` timed out after {int(timeout)}s. "
            "Try a smaller/faster text model like `llama3.2:3b`."
        ) from exc

    if resp.status_code != 200:
        raise RuntimeError(
            f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    data = resp.json()
    content = (data.get("message") or {}).get("content", "").strip()
    if not content:
        raise RuntimeError(f"Ollama model `{model}` returned an empty response.")
    return content


def _build_citations(
    results: List[RetrievalResult],
    max_citations: int = MAX_DISPLAY_CITATIONS,
    min_score: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Return at most `max_citations` distinct, highest-scoring relevant sources.

    Ranks passages by retrieval relevance score descending, excludes passages
    below `min_score`, and deduplicates by PDF page + section/subsection.
    """
    if not results or max_citations <= 0:
        return []

    ranked = sorted(results, key=lambda r: r.score, reverse=True)
    citations: List[Dict[str, Any]] = []
    seen = set()
    for res in ranked:
        if res.score < min_score:
            continue
        c = res.chunk
        sec_key = re.sub(r"\s+", " ", (c.section or "").strip().lower())
        sub_key = re.sub(r"\s+", " ", (c.subsection or "").strip().lower())
        key = (c.page_number, sec_key, sub_key)
        if key in seen:
            continue
        seen.add(key)
        raw_printed = str(c.printed_page).strip() if c.printed_page is not None else ""
        citations.append(
            {
                "page_number": c.page_number,
                "printed_page": raw_printed or None,
                "section": (c.section or "").strip(),
                "subsection": (c.subsection or "").strip(),
                "score": round(res.score, 3),
                "has_embedded_images": c.has_embedded_images,
                "chunk_id": c.chunk_id,
            }
        )
        if len(citations) >= max_citations:
            break
    return citations


def answer_question(
    index: LocalRAGIndex,
    question: str,
    model: Optional[str] = None,
    top_k: int = DEFAULT_TOP_K,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    base_url: str = OLLAMA_BASE_URL,
    llm_fn: Optional[Callable[[str, str, List[RetrievalResult]], str]] = None,
    provider: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> AssistantResponse:
    """Run the full end-to-end RAG pipeline for a single user question.

    Uses the hosted Groq API by default. Passing a custom `base_url` or
    `provider="ollama"` routes generation to a local Ollama server instead.
    """
    import time

    cleaned = (question or "").strip()
    if not cleaned:
        return AssistantResponse(
            question="",
            answer="Please enter a question about KLH academic regulations.",
            sufficient=False,
            results=[],
            citations=[],
            error="Empty question.",
        )

    t0 = time.perf_counter()
    results, sufficient = index.retrieve(
        cleaned,
        top_k=top_k,
        relevance_threshold=relevance_threshold,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    # Strict relevance gate: refuse safely without invoking the LLM
    if not sufficient:
        return AssistantResponse(
            question=cleaned,
            answer=INSUFFICIENT_EVIDENCE_MSG,
            sufficient=False,
            results=results,
            citations=[],
            model_used=None,
            retrieval_time_ms=round(retrieval_ms, 1),
        )

    citations = _build_citations(
        results,
        max_citations=MAX_DISPLAY_CITATIONS,
        min_score=relevance_threshold,
    )

    # Resolve provider: custom base_url implies explicit Ollama usage for compatibility
    resolved_provider = (
        provider
        if provider is not None
        else ("ollama" if base_url != OLLAMA_BASE_URL else DEFAULT_LLM_PROVIDER)
    ).lower()

    # Resolve LLM caller
    t1 = time.perf_counter()
    try:
        if llm_fn is not None:
            answer_text = llm_fn(model or "custom", cleaned, results)
            chosen_model = model or "custom"
        elif resolved_provider == "groq":
            chosen_model = (model or DEFAULT_GROQ_MODEL).strip()
            answer_text = query_groq(
                model=chosen_model,
                question=cleaned,
                results=results,
                api_key=groq_api_key,
            )
        else:
            chosen_model = model
            if not chosen_model:
                status = check_ollama_status(base_url=base_url)
                if not status["available"]:
                    return AssistantResponse(
                        question=cleaned,
                        answer="",
                        sufficient=False,
                        results=results,
                        citations=[],
                        error=status["error"],
                        error_kind="general",
                        retrieval_time_ms=round(retrieval_ms, 1),
                    )
                chosen_model = status["default_model"]
                if not chosen_model:
                    return AssistantResponse(
                        question=cleaned,
                        answer="",
                        sufficient=False,
                        results=results,
                        citations=[],
                        error=(
                            "Ollama is running, but no models are installed. "
                            "Run `ollama pull llama3.2:3b` to install a fast local text model."
                        ),
                        error_kind="general",
                        retrieval_time_ms=round(retrieval_ms, 1),
                    )
            answer_text = query_ollama(
                model=chosen_model,
                question=cleaned,
                results=results,
                base_url=base_url,
            )
    except GroqRateLimitError as exc:
        return AssistantResponse(
            question=cleaned,
            answer="",
            sufficient=False,
            results=results,
            citations=[],
            model_used=model or DEFAULT_GROQ_MODEL,
            error=str(exc),
            error_kind="rate_limit",
            retry_after=exc.retry_after,
            retrieval_time_ms=round(retrieval_ms, 1),
        )
    except Exception as exc:
        return AssistantResponse(
            question=cleaned,
            answer="",
            sufficient=False,
            results=results,
            citations=[],
            model_used=model or (DEFAULT_GROQ_MODEL if resolved_provider == "groq" else None),
            error=_sanitize_error_message(str(exc), groq_api_key or get_groq_api_key()),
            error_kind="rate_limit" if getattr(exc, "status_code", None) == 429 else "general",
            retrieval_time_ms=round(retrieval_ms, 1),
        )

    llm_ms = (time.perf_counter() - t1) * 1000.0

    # Normalize refusal: catch exact or slightly paraphrased "insufficient information"
    # refusals so spurious citation badges are never attached to a refusal.
    ans_low = answer_text.lower()
    is_refusal = (
        INSUFFICIENT_EVIDENCE_MSG.lower().rstrip(".") in ans_low
        or (
            "could not find sufficient information" in ans_low
            and "klh regulations document" in ans_low
        )
    )
    if is_refusal:
        answer_text = INSUFFICIENT_EVIDENCE_MSG
        citations = []

    return AssistantResponse(
        question=cleaned,
        answer=answer_text,
        sufficient=not is_refusal,
        results=results,
        citations=citations,
        model_used=chosen_model,
        retrieval_time_ms=round(retrieval_ms, 1),
        llm_time_ms=round(llm_ms, 1),
    )


# ---------------------------------------------------------------------------
# KLH Academic Assistant — University Portal Streamlit Interface
# ---------------------------------------------------------------------------

PORTAL_NAME = "KLH Academic Assistant"
PORTAL_SUBTITLE = "AI-Powered Academic Regulations Assistant"
HERO_HEADING = "Your Academic Rules. Simplified."
HERO_SUPPORTING = (
    "Find answers about attendance, grading, assessment, and academic "
    "regulations using the KLH regulations document."
)

NAV_ITEMS = ["Home", "Academic Rules", "Ask AI", "About"]

# Four concise suggested questions confirmed in the official KLH PDF.
SUGGESTED_QUESTIONS = [
    "What is the minimum attendance requirement for course promotion?",
    "What happens if my attendance falls below 75%?",
    "What are the eligibility rules for branch transfer?",
    "What are the penalties for plagiarism?",
]

# Academic topic navigation cards (navigation aids only — clicking triggers live RAG retrieval).
TOPIC_CARDS = [
    {
        "title": "Attendance and Condonation",
        "pages": "PDF pp. 11–12",
        "summary": "Minimum 85% requirement, medical emergency condonation, and documentation timelines.",
        "query": "What is the minimum attendance requirement and medical condonation policy?",
        "icon": "clock",
    },
    {
        "title": "Grading and Assessment",
        "pages": "PDF pp. 12–15",
        "summary": "Semester-In (60%) and SEE (40%) weightage, pass criteria, and grading process.",
        "query": "How are assessment weightage, pass percentages, and grading structured?",
        "icon": "file-text",
    },
    {
        "title": "Promotion Rules",
        "pages": "PDF pp. 12, 18",
        "summary": "Course-based promotion policy, DT detention status, and re-registration rules.",
        "query": "What is the course-based promotion and detention policy for B.Tech students?",
        "icon": "arrow-up",
    },
    {
        "title": "Attendance Waivers",
        "pages": "PDF pp. 11–12",
        "summary": "Academic excellence waiver (CGPA/SGPA 9.00+) and sports representation exemptions.",
        "query": "Who is eligible for an attendance waiver or sports attendance exemption?",
        "icon": "shield",
    },
]


def _compact_html(raw: str) -> str:
    """Strip indentation and blank lines so CommonMark never renders HTML/SVG as code."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def _render_html(st_mod: Any, raw: str) -> None:
    """Render trusted HTML/SVG safely without Markdown indented-code-block escaping."""
    st_mod.markdown(_compact_html(raw), unsafe_allow_html=True)


def _esc(text: Any) -> str:
    """Escape dynamic text for safe HTML interpolation."""
    import html as _html

    return _html.escape(str(text), quote=True)


def _svg_icon(name: str, size: int = 16, stroke: str = "currentColor") -> str:
    """Return crisp monochrome inline SVG icons with consistent stroke weight."""
    paths = {
        "clock": '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/>',
        "file-text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/>',
        "arrow-up": '<circle cx="12" cy="12" r="9"/><polyline points="8.5 12 12 8.5 15.5 12"/><line x1="12" y1="16" x2="12" y2="8.5"/>',
        "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
        "alert": '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
        "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
        "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
        "search": '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
        "check": '<polyline points="20 6 9 17 4 12"/>',
    }
    body = paths.get(name, paths["file-text"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def _find_logo_asset(base_dir: Path) -> Optional[Path]:
    """Return a verified KLH logo image in the project folder if one exists.

    Never invents or redraws an official university logo.
    """
    candidates = ("klh_logo.png", "klh_logo.jpg", "klh_logo.jpeg", "klh_logo.svg", "logo.png", "logo.svg")
    for name in candidates:
        p = base_dir / name
        if p.is_file():
            return p
        p_assets = base_dir / "assets" / name
        if p_assets.is_file():
            return p_assets
    return None


def _logo_markup(base_dir: Path) -> str:
    """Display the verified logo asset when available; otherwise a clean typographic wordmark."""
    import base64

    logo_path = _find_logo_asset(base_dir)
    if logo_path is not None:
        ext = logo_path.suffix.lower().lstrip(".")
        mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        return (
            f'<img src="data:{mime};base64,{b64}" alt="KLH University logo" '
            f'style="height:46px;width:auto;object-fit:contain;display:block;"/>'
        )
    return (
        '<div class="klh-wordmark">'
        '<span class="klh-wordmark-mark">KLH</span>'
        '<span class="klh-wordmark-sep" aria-hidden="true"></span>'
        '<span class="klh-wordmark-text">'
        '<span class="klh-wordmark-name">Academic Assistant</span>'
        '<span class="klh-wordmark-sub">AI-Powered Academic Regulations Assistant</span>'
        '</span>'
        '</div>'
    )


def _inject_custom_css() -> None:
    import streamlit as st

    _render_html(
        st,
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Source+Serif+4:wght@600;700&display=swap');

        :root {
            --klh-crimson: #a3122a;
            --klh-burgundy: #6e0c1b;
            --klh-burgundy-soft: #f9eff1;
            --klh-gold: #c59b27;
            --klh-gold-soft: #fbf6e8;
            --klh-bg: #faf8f5;
            --klh-surface: #ffffff;
            --klh-surface-tint: #f5f1ea;
            --klh-border: #e5dfd5;
            --klh-border-strong: #d4cbc0;
            --klh-text: #1f1d1a;
            --klh-text-secondary: #4e4942;
            --klh-text-muted: #756e66;
            --font-serif: 'Source Serif 4', Georgia, 'Times New Roman', serif;
            --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        /* ---- Clean Light University Canvas ---- */
        html, body, [class*="css"] {
            font-family: var(--font-sans);
            color: var(--klh-text);
        }

        .stApp {
            background: var(--klh-bg) !important;
            color: var(--klh-text) !important;
            overflow-x: clip !important;
        }

        header[data-testid="stHeader"] {
            background: #ffffff !important;
            border-bottom: none !important;
            min-height: 0 !important;
            height: 2.4rem !important;
        }
        [data-testid="stToolbar"] button {
            color: var(--klh-text-secondary) !important;
        }
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }

        .main .block-container,
        [data-testid="stMainBlockContainer"] {
            max-width: 1160px !important;
            padding-top: 2.55rem !important;
            padding-bottom: 6.8rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
        }

        /* ---- Sidebar (Academic Service Console) ---- */
        section[data-testid="stSidebar"] {
            background: #ffffff !important;
            border-right: 1px solid var(--klh-border) !important;
        }
        section[data-testid="stSidebar"] h3 {
            font-family: var(--font-sans) !important;
            font-size: 0.74rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.09em !important;
            text-transform: uppercase !important;
            color: var(--klh-burgundy) !important;
            margin-top: 1.15rem !important;
            margin-bottom: 0.45rem !important;
            padding-bottom: 0.25rem !important;
            border-bottom: 2px solid var(--klh-gold) !important;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label {
            color: var(--klh-text-secondary) !important;
        }

        /* ---- University Header Band ---- */
        .klh-gold-bar {
            height: 4px;
            width: 100%;
            background: linear-gradient(90deg, var(--klh-burgundy) 0%, var(--klh-crimson) 36%, var(--klh-gold) 70%, var(--klh-burgundy) 100%);
            border-radius: 3px 3px 0 0;
        }

        .st-key-klh_top_header {
            background: #ffffff !important;
            width: 100vw !important;
            max-width: 100vw !important;
            margin-left: calc(50% - 50vw) !important;
            margin-right: calc(50% - 50vw) !important;
            margin-top: 0 !important;
            border-left: none !important;
            border-right: none !important;
            border-top: 3px solid var(--klh-gold) !important;
            border-bottom: 3px solid var(--klh-gold) !important;
            border-radius: 0 !important;
            padding: 0.78rem max(1.5rem, calc(50vw - 580px)) 0.74rem max(1.5rem, calc(50vw - 580px)) !important;
            margin-bottom: 1.65rem !important;
            box-shadow: 0 2px 12px rgba(31, 29, 26, 0.06) !important;
        }

        .klh-wordmark {
            display: inline-flex;
            align-items: center;
            gap: 0.85rem;
            padding: 0.08rem 0;
        }
        .klh-wordmark-mark {
            font-family: var(--font-serif);
            font-size: 1.95rem;
            font-weight: 700;
            letter-spacing: 0.045em;
            color: var(--klh-crimson);
            line-height: 1;
        }
        .klh-wordmark-sep {
            width: 2.5px;
            height: 38px;
            background: var(--klh-gold);
            display: inline-block;
            flex-shrink: 0;
        }
        .klh-wordmark-text {
            display: flex;
            flex-direction: column;
            line-height: 1.2;
        }
        .klh-wordmark-name {
            font-family: var(--font-serif);
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--klh-text);
        }
        .klh-wordmark-sub {
            font-size: 0.73rem;
            color: var(--klh-text-muted);
            letter-spacing: 0.02em;
            margin-top: 1px;
        }

        /* Header Navigation Buttons — strictly scoped to top header only */
        .st-key-klh_top_header .stButton > button {
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            color: var(--klh-text) !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.45rem !important;
            white-space: nowrap !important;
        }
        .st-key-klh_top_header .stButton > button:hover {
            color: var(--klh-crimson) !important;
            border-bottom-color: var(--klh-gold) !important;
            background: transparent !important;
        }

        /* Header CTA button */
        .st-key-klh_top_header .stButton > button[kind="primary"] {
            background: var(--klh-crimson) !important;
            color: #ffffff !important;
            border: 1px solid var(--klh-crimson) !important;
            border-radius: 6px !important;
            padding: 0.44rem 0.85rem !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 6px rgba(163, 18, 42, 0.22) !important;
        }
        .st-key-klh_top_header .stButton > button[kind="primary"]:hover {
            background: var(--klh-burgundy) !important;
            border-color: var(--klh-burgundy) !important;
            color: #ffffff !important;
        }

        /* ---- Intro Section (Clean Typographic University Banner) ---- */
        .klh-intro {
            background: #ffffff;
            border: 1px solid var(--klh-border);
            border-left: 5px solid var(--klh-crimson);
            border-radius: 8px;
            padding: 1.55rem 1.85rem 1.4rem 1.85rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(31, 29, 26, 0.04);
        }
        .klh-intro-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: var(--klh-burgundy);
            margin-bottom: 0.5rem;
            display: inline-block;
            border-bottom: 2px solid var(--klh-gold);
            padding-bottom: 0.15rem;
        }
        .klh-intro-title {
            font-family: var(--font-serif);
            font-size: clamp(1.9rem, 3.2vw, 2.55rem);
            font-weight: 700;
            color: var(--klh-text);
            line-height: 1.16;
            margin: 0.2rem 0 0.55rem 0;
            letter-spacing: -0.01em;
        }
        .klh-intro-text {
            font-size: 1rem;
            line-height: 1.62;
            color: var(--klh-text-secondary);
            max-width: 720px;
            margin: 0 0 0.9rem 0;
        }
        .klh-status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            align-items: center;
        }
        .klh-status-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            font-family: var(--font-mono);
            font-size: 0.73rem;
            padding: 0.24rem 0.62rem;
            border-radius: 5px;
            background: var(--klh-bg);
            border: 1px solid var(--klh-border);
            color: var(--klh-text-secondary);
        }
        .klh-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }
        .klh-dot-ok { background: #1d7a46; }
        .klh-dot-warn { background: #b47b0e; }
        .klh-dot-err { background: var(--klh-crimson); }

        /* ---- Main Question Form Panel ---- */
        div[data-testid="stForm"]:has(.klh-ask-form-marker) {
            background: #ffffff !important;
            border: 1px solid var(--klh-border-strong) !important;
            border-top: 3px solid var(--klh-crimson) !important;
            border-radius: 8px !important;
            padding: 1.05rem 1.15rem 0.9rem 1.15rem !important;
            margin-bottom: 0.85rem !important;
            box-shadow: 0 3px 12px rgba(31, 29, 26, 0.05) !important;
        }
        .klh-form-label {
            font-family: var(--font-serif);
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--klh-burgundy);
            margin-bottom: 0.45rem;
        }
        div[data-testid="stForm"]:has(.klh-ask-form-marker) input[type="text"] {
            background: var(--klh-bg) !important;
            border: 1px solid var(--klh-border-strong) !important;
            border-radius: 6px !important;
            color: var(--klh-text) !important;
            font-size: 0.96rem !important;
            height: 46px !important;
            padding: 0.65rem 0.9rem !important;
        }
        div[data-testid="stForm"]:has(.klh-ask-form-marker) input[type="text"]:focus {
            border-color: var(--klh-crimson) !important;
            box-shadow: 0 0 0 2px rgba(163, 18, 42, 0.14) !important;
            background: #ffffff !important;
        }
        div[data-testid="stForm"]:has(.klh-ask-form-marker) [data-testid="stFormSubmitButton"] > button {
            background: var(--klh-crimson) !important;
            color: #ffffff !important;
            border: 1px solid var(--klh-crimson) !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            height: 46px !important;
            font-size: 0.95rem !important;
        }
        div[data-testid="stForm"]:has(.klh-ask-form-marker) [data-testid="stFormSubmitButton"] > button:hover {
            background: var(--klh-burgundy) !important;
            border-color: var(--klh-burgundy) !important;
        }

        /* ---- General Buttons ---- */
        .stButton > button,
        [data-testid="stBaseButton-secondary"] {
            border-radius: 6px !important;
            font-weight: 500 !important;
            border: 1px solid var(--klh-border-strong) !important;
            background: #ffffff !important;
            color: var(--klh-text) !important;
            box-shadow: 0 1px 2px rgba(31, 29, 26, 0.04) !important;
            transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
        }
        .stButton > button:hover {
            border-color: var(--klh-crimson) !important;
            color: var(--klh-crimson) !important;
            background: var(--klh-burgundy-soft) !important;
        }
        .stButton > button[kind="primary"] {
            background: var(--klh-crimson) !important;
            border-color: var(--klh-crimson) !important;
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: var(--klh-burgundy) !important;
            border-color: var(--klh-burgundy) !important;
            color: #ffffff !important;
        }
        .stButton > button:focus-visible {
            outline: 2px solid var(--klh-gold) !important;
            outline-offset: 2px !important;
        }

        /* ---- Section Headings ---- */
        .klh-section-heading {
            font-family: var(--font-serif);
            font-size: 1.28rem;
            font-weight: 700;
            color: var(--klh-text);
            margin: 1.35rem 0 0.7rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 2px solid var(--klh-border);
            position: relative;
        }
        .klh-section-heading::after {
            content: "";
            position: absolute;
            left: 0;
            bottom: -2px;
            width: 72px;
            height: 2px;
            background: var(--klh-gold);
        }
        .klh-small-kicker {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--klh-text-muted);
            margin: 0.25rem 0 0.45rem 0;
        }

        /* ---- Academic Topic Navigation Cards (Text-only, No Images) ---- */
        [class*="st-key-klh_topic_card_"] {
            background: #ffffff;
            border: 1px solid var(--klh-border);
            border-top: 3px solid var(--klh-burgundy);
            border-radius: 7px;
            padding: 0.95rem 1rem 0.75rem 1rem;
            height: 100%;
            box-shadow: 0 2px 8px rgba(31, 29, 26, 0.035);
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [class*="st-key-klh_topic_card_"]:hover {
            border-top-color: var(--klh-gold);
            border-color: var(--klh-border-strong);
            box-shadow: 0 4px 14px rgba(110, 12, 27, 0.08);
        }
        .klh-topic-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }
        .klh-topic-page {
            font-family: var(--font-mono);
            font-size: 0.68rem;
            color: var(--klh-burgundy);
            background: var(--klh-gold-soft);
            border: 1px solid rgba(197, 155, 39, 0.38);
            border-radius: 4px;
            padding: 0.1rem 0.42rem;
        }
        .klh-topic-title {
            font-family: var(--font-serif);
            font-size: 1rem;
            font-weight: 700;
            color: var(--klh-text);
            margin-bottom: 0.3rem;
            line-height: 1.3;
        }
        .klh-topic-desc {
            font-size: 0.84rem;
            line-height: 1.5;
            color: var(--klh-text-secondary);
            margin-bottom: 0.65rem;
            min-height: 3.7rem;
        }

        /* ---- Chat Conversation Styling ---- */
        .klh-chat-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            padding: 0.5rem 0 0.6rem 0;
            border-bottom: 1px solid var(--klh-border);
            margin-bottom: 0.75rem;
        }
        .klh-chat-bar-title {
            font-family: var(--font-serif);
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--klh-burgundy);
        }
        .klh-chat-meta {
            font-family: var(--font-mono);
            font-size: 0.73rem;
            color: var(--klh-text-muted);
        }

        div[data-testid="stChatMessage"] {
            background: transparent !important;
            border: none !important;
            padding: 0.45rem 0 !important;
        }
        div[data-testid="stChatMessageAvatarUser"],
        div[data-testid="stChatMessageAvatarAssistant"] {
            display: none !important;
        }

        div[data-testid="stChatMessage"]:has(.klh-role-user) [data-testid="stChatMessageContent"] {
            background: var(--klh-surface-tint) !important;
            border: 1px solid var(--klh-border-strong) !important;
            border-left: 4px solid var(--klh-burgundy) !important;
            border-radius: 7px !important;
            padding: 0.85rem 1.12rem !important;
            max-width: 84% !important;
            margin-left: auto !important;
        }
        div[data-testid="stChatMessage"]:has(.klh-role-assistant) [data-testid="stChatMessageContent"] {
            background: #ffffff !important;
            border: 1px solid var(--klh-border) !important;
            border-left: 4px solid var(--klh-crimson) !important;
            border-radius: 7px !important;
            padding: 1.15rem 1.38rem !important;
            width: 100% !important;
            box-shadow: 0 2px 10px rgba(31, 29, 26, 0.045) !important;
        }
        .klh-msg-kicker {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.32rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .klh-msg-kicker-user {
            color: var(--klh-burgundy);
            justify-content: flex-end;
        }
        .klh-msg-kicker-ai {
            color: var(--klh-crimson);
            border-bottom: 1px solid var(--klh-border);
            padding-bottom: 0.32rem;
            margin-bottom: 0.55rem;
        }
        .klh-msg-badge {
            font-family: var(--font-mono);
            font-size: 0.66rem;
            font-weight: 600;
            padding: 0.1rem 0.48rem;
            border-radius: 4px;
            letter-spacing: 0.03em;
        }
        .klh-badge-ok { background: #e8f5ee; color: #166534; border: 1px solid #bbf7d0; }
        .klh-badge-warn { background: var(--klh-gold-soft); color: #8a5e08; border: 1px solid #ead39c; }
        .klh-badge-err { background: var(--klh-burgundy-soft); color: var(--klh-burgundy); border: 1px solid #e6bfc6; }

        div[data-testid="stChatMessage"]:has(.klh-role-assistant) [data-testid="stMarkdownContainer"] p,
        div[data-testid="stChatMessage"]:has(.klh-role-assistant) [data-testid="stMarkdownContainer"] li {
            color: var(--klh-text) !important;
            font-size: 0.96rem !important;
            line-height: 1.68 !important;
        }
        div[data-testid="stChatMessage"]:has(.klh-role-assistant) [data-testid="stMarkdownContainer"] ul li::marker {
            color: var(--klh-crimson);
        }

        /* ---- Source Citations ---- */
        .klh-cite-heading {
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--klh-text-muted);
            margin: 0.9rem 0 0.38rem 0;
        }
        .klh-citation-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.46rem;
            margin-bottom: 0.35rem;
        }
        .klh-citation {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: var(--klh-gold-soft);
            border: 1px solid #e5cfa0;
            border-left: 3px solid var(--klh-gold);
            border-radius: 5px;
            padding: 0.24rem 0.58rem;
            font-family: var(--font-mono);
            font-size: 0.73rem;
            color: var(--klh-text);
        }
        .klh-citation-page {
            font-weight: 700;
            color: var(--klh-burgundy);
        }

        /* ---- Status / Refusal / Error Notices ---- */
        .klh-notice {
            display: flex;
            align-items: flex-start;
            gap: 0.68rem;
            border-radius: 6px;
            padding: 0.82rem 0.95rem;
            margin: 0.2rem 0 0.35rem 0;
        }
        .klh-notice-warn {
            background: var(--klh-gold-soft);
            border: 1px solid #e5cfa0;
            border-left: 4px solid var(--klh-gold);
            color: #4f3a08;
        }
        .klh-notice-err {
            background: var(--klh-burgundy-soft);
            border: 1px solid #e3b9c1;
            border-left: 4px solid var(--klh-crimson);
            color: #5b0a17;
        }
        .klh-notice-title {
            font-weight: 700;
            font-size: 0.88rem;
            margin-bottom: 0.15rem;
        }
        .klh-notice-body {
            font-size: 0.9rem;
            line-height: 1.5;
        }

        /* ---- Evidence Expander ---- */
        div[data-testid="stExpander"] {
            background: var(--klh-bg) !important;
            border: 1px solid var(--klh-border) !important;
            border-radius: 6px !important;
            margin-top: 0.55rem !important;
        }
        div[data-testid="stExpander"] summary {
            font-size: 0.78rem !important;
            font-weight: 500 !important;
            color: var(--klh-text-muted) !important;
        }
        div[data-testid="stExpander"] summary:hover {
            color: var(--klh-burgundy) !important;
        }
        .klh-evidence-meta {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--klh-text-muted);
            margin-bottom: 0.28rem;
            line-height: 1.5;
        }
        .klh-evidence-meta strong {
            color: var(--klh-burgundy);
        }
        .klh-evidence-box {
            background: #ffffff;
            border: 1px solid var(--klh-border);
            border-left: 3px solid var(--klh-gold);
            border-radius: 5px;
            padding: 0.68rem 0.85rem;
            font-size: 0.86rem;
            line-height: 1.54;
            margin-bottom: 0.68rem;
            white-space: pre-wrap;
            color: var(--klh-text);
        }
        .klh-img-note {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: #7c5206;
            background: var(--klh-gold-soft);
            border: 1px solid #e5cfa0;
            border-radius: 4px;
            padding: 0.24rem 0.52rem;
            margin-bottom: 0.35rem;
            display: inline-block;
        }
        .klh-meta-line {
            font-family: var(--font-mono);
            font-size: 0.71rem;
            color: var(--klh-text-muted);
            margin-top: 0.45rem;
        }

        /* ---- Directory / About Cards ---- */
        .klh-card {
            background: #ffffff;
            border: 1px solid var(--klh-border);
            border-radius: 7px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 6px rgba(31, 29, 26, 0.03);
        }
        .klh-card-title {
            font-family: var(--font-serif);
            font-size: 1.04rem;
            font-weight: 700;
            color: var(--klh-burgundy);
            margin-bottom: 0.25rem;
        }
        .klh-card-body {
            font-size: 0.9rem;
            line-height: 1.58;
            color: var(--klh-text-secondary);
        }
        .klh-sidebar-card {
            background: var(--klh-bg);
            border: 1px solid var(--klh-border);
            border-left: 3px solid var(--klh-crimson);
            border-radius: 6px;
            padding: 0.72rem 0.85rem;
            margin-bottom: 0.65rem;
            font-size: 0.82rem;
            line-height: 1.52;
            color: var(--klh-text-secondary);
        }
        .klh-sidebar-card strong {
            color: var(--klh-text);
        }
        .klh-sidebar-card code {
            font-family: var(--font-mono);
            font-size: 0.73rem;
            color: var(--klh-burgundy);
            background: var(--klh-burgundy-soft);
            padding: 0.05rem 0.28rem;
            border-radius: 3px;
        }

        /* ---- Fixed Bottom Viewport Chat Input ---- */
        div[data-testid="stBottom"] {
            position: sticky !important;
            bottom: 0 !important;
            z-index: 40 !important;
            background: rgba(250, 248, 245, 0.96) !important;
            backdrop-filter: blur(8px);
            border-top: 1px solid var(--klh-border) !important;
            box-shadow: 0 -4px 16px rgba(31, 29, 26, 0.05) !important;
            padding-top: 0.45rem !important;
            padding-bottom: 0.75rem !important;
        }
        div[data-testid="stBottom"] > div,
        div[data-testid="stBottomBlockContainer"] {
            background: transparent !important;
            max-width: 1160px !important;
            padding-top: 0.15rem !important;
            padding-bottom: 0.15rem !important;
        }
        div[data-testid="stChatInput"] {
            background: #ffffff !important;
            border: 1px solid var(--klh-border-strong) !important;
            border-top: 2px solid var(--klh-crimson) !important;
            border-radius: 8px !important;
            box-shadow: 0 3px 14px rgba(31, 29, 26, 0.07) !important;
        }
        div[data-testid="stChatInput"]:focus-within {
            border-color: var(--klh-crimson) !important;
            box-shadow: 0 0 0 2px rgba(163, 18, 42, 0.14) !important;
        }
        div[data-testid="stChatInput"] button {
            background: var(--klh-crimson) !important;
            color: #ffffff !important;
            border-radius: 6px !important;
        }

        /* ---- Footer ---- */
        .klh-footer {
            margin-top: 2.2rem;
            padding-top: 0.85rem;
            border-top: 2px solid var(--klh-border);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.76rem;
            color: var(--klh-text-muted);
        }

        /* ---- Responsive ---- */
        @media (max-width: 768px) {
            .main .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-bottom: 7.4rem !important;
            }
            .st-key-klh_top_header {
                padding: 0.65rem 0.95rem 0.6rem 0.95rem !important;
            }
            .klh-wordmark-mark {
                font-size: 1.55rem;
            }
            .klh-wordmark-sep {
                height: 28px;
            }
            .klh-wordmark-name {
                font-size: 0.95rem;
            }
            .klh-intro {
                padding: 1.15rem 1.1rem;
            }
            div[data-testid="stChatMessage"]:has(.klh-role-user) [data-testid="stChatMessageContent"] {
                max-width: 96% !important;
            }
            .klh-wordmark-sub { display: none; }
        }
        </style>
        """,
    )


def _render_notice(st_mod: Any, kind: str, title: str, body: str) -> None:
    if kind == "error":
        cls = "klh-notice-err"
        icon = _svg_icon("alert", size=18, stroke="#a3122a")
    else:
        cls = "klh-notice-warn"
        icon = _svg_icon("info", size=18, stroke="#9a6b0a")
    _render_html(
        st_mod,
        f"""
        <div class="klh-notice {cls}" role="alert">
        <div style="flex-shrink:0;margin-top:2px;">{icon}</div>
        <div>
        <div class="klh-notice-title">{_esc(title)}</div>
        <div class="klh-notice-body">{_esc(body)}</div>
        </div>
        </div>
        """,
    )


def _render_citations(st_mod: Any, citations: List[Dict[str, Any]]) -> None:
    if not citations:
        return
    pills: List[str] = []
    icon = _svg_icon("file-text", size=13, stroke="#6e0c1b")
    for c in citations[:MAX_DISPLAY_CITATIONS]:
        printed = str(c.get("printed_page") or "").strip()
        doc_label = (
            f"<span class='klh-citation-page'>Doc {_esc(printed)}</span>"
            f"<span>&middot;</span>"
            if printed
            else ""
        )
        sub = f" › {_esc(c['subsection'])}" if c.get("subsection") else ""
        pills.append(
            f"<span class='klh-citation'>"
            f"{icon}"
            f"{doc_label}"
            f"<span class='klh-citation-page'>PDF p. {c['page_number']}</span>"
            f"<span>{_esc(c['section'])}{sub}</span>"
            f"</span>"
        )
    _render_html(
        st_mod,
        "<div class='klh-cite-heading'>Sources</div>"
        "<div class='klh-citation-wrap'>" + "".join(pills) + "</div>",
    )


def _render_evidence_expander(st_mod: Any, results: List[RetrievalResult]) -> None:
    if not results:
        return
    with st_mod.expander(f"Optional: View source evidence ({len(results)} retrieved passages)"):
        for i, res in enumerate(results, start=1):
            c = res.chunk
            printed = str(c.printed_page).strip() if c.printed_page is not None else ""
            doc_bit = f"<strong>Doc {_esc(printed)}</strong> &middot; " if printed else ""
            sub = f" › {_esc(c.subsection)}" if c.subsection else ""
            matched = _esc(", ".join(res.matched_terms)) if res.matched_terms else "—"
            _render_html(
                st_mod,
                f"<div class='klh-evidence-meta'>"
                f"<strong>#{i}</strong> &bull; <code>{_esc(c.chunk_id)}</code> &bull; "
                f"{doc_bit}<strong>PDF p. {c.page_number}</strong> &bull; "
                f"{_esc(c.section)}{sub}<br/>"
                f"Relevance score <code>{res.score:.3f}</code> &middot; "
                f"Word TF-IDF <code>{res.word_score:.3f}</code> &middot; "
                f"Char TF-IDF <code>{res.char_score:.3f}</code> &middot; "
                f"Matched: {matched}"
                f"</div>",
            )
            if c.has_embedded_images:
                _render_html(
                    st_mod,
                    "<div class='klh-img-note'>"
                    "Embedded image table(s) detected on this PDF page — table cell values are not extracted as plain text."
                    "</div>",
                )
            _render_html(
                st_mod,
                f"<div class='klh-evidence-box'>{_esc(c.text)}</div>",
            )


def _render_assistant_message(st_mod: Any, msg: Dict[str, Any]) -> None:
    with st_mod.chat_message("assistant"):
        error_kind = msg.get("error_kind")
        if msg.get("error"):
            if error_kind == "rate_limit":
                badge = "<span class='klh-msg-badge klh-badge-warn'>Rate Limited</span>"
            else:
                badge = "<span class='klh-msg-badge klh-badge-err'>Service Notice</span>"
        elif msg.get("sufficient"):
            badge = "<span class='klh-msg-badge klh-badge-ok'>Grounded in PDF</span>"
        else:
            badge = "<span class='klh-msg-badge klh-badge-warn'>Insufficient Evidence</span>"

        _render_html(
            st_mod,
            f"<span class='klh-role-assistant'></span>"
            f"<div class='klh-msg-kicker klh-msg-kicker-ai'>"
            f"<span>{PORTAL_NAME}</span>{badge}"
            f"</div>",
        )

        if msg.get("error"):
            if error_kind == "rate_limit":
                _render_notice(st_mod, "warn", "Please Wait Before Retrying", msg["error"])
            else:
                _render_notice(st_mod, "error", "Unable to Complete Request", msg["error"])
        elif msg.get("sufficient"):
            st_mod.markdown(msg["content"])
        else:
            _render_notice(
                st_mod,
                "warn",
                "Not Found in Official Regulations",
                msg["content"],
            )

        # Only show Sources when an answer was successfully generated from evidence
        if not msg.get("error") and msg.get("sufficient") and msg.get("citations"):
            _render_citations(st_mod, msg["citations"])

        meta_bits: List[str] = []
        if msg.get("model_used"):
            meta_bits.append(f"model: {_esc(msg['model_used'])}")
        if msg.get("retrieval_time_ms") is not None:
            meta_bits.append(f"retrieval: {msg['retrieval_time_ms']:.0f} ms")
        if msg.get("error"):
            meta_bits.append("answer generation did not complete")
        elif msg.get("llm_time_ms"):
            meta_bits.append(f"response: {msg['llm_time_ms'] / 1000:.1f} s")
        if meta_bits:
            _render_html(
                st_mod,
                f"<div class='klh-meta-line'>{' &middot; '.join(meta_bits)}</div>",
            )

        if msg.get("results"):
            _render_evidence_expander(st_mod, msg["results"])


def _render_conversation(st_mod: Any, messages: List[Dict[str, Any]]) -> None:
    for msg in messages:
        if msg["role"] == "user":
            with st_mod.chat_message("user"):
                _render_html(
                    st_mod,
                    "<span class='klh-role-user'></span>"
                    "<div class='klh-msg-kicker klh-msg-kicker-user'>Student Question</div>",
                )
                st_mod.markdown(msg["content"])
        else:
            _render_assistant_message(st_mod, msg)


def _execute_query(
    st_mod: Any,
    rag_index: LocalRAGIndex,
    question: str,
    selected_model: Optional[str],
    top_k: int,
    relevance_threshold: float,
) -> None:
    """Append question, run live RAG pipeline with loading indicator, store reply."""
    cleaned = (question or "").strip()
    if not cleaned:
        _render_notice(
            st_mod,
            "warn",
            "Empty Question",
            "Please enter a question about KLH academic regulations.",
        )
        return

    st_mod.session_state.messages.append({"role": "user", "content": cleaned})
    with st_mod.chat_message("user"):
        _render_html(
            st_mod,
            "<span class='klh-role-user'></span>"
            "<div class='klh-msg-kicker klh-msg-kicker-user'>Student Question</div>",
        )
        st_mod.markdown(cleaned)

    with st_mod.chat_message("assistant"):
        with st_mod.spinner("Searching official KLH regulations and preparing your answer..."):
            response = answer_question(
                index=rag_index,
                question=cleaned,
                model=selected_model,
                top_k=top_k,
                relevance_threshold=relevance_threshold,
                provider="groq",
            )

    st_mod.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sufficient": response.sufficient,
            "error": response.error,
            "error_kind": response.error_kind,
            "retry_after": response.retry_after,
            "citations": response.citations,
            "results": response.results,
            "model_used": response.model_used,
            "retrieval_time_ms": response.retrieval_time_ms,
            "llm_time_ms": response.llm_time_ms,
        }
    )
    st_mod.rerun()


def _render_header(st_mod: Any, active_page: str) -> None:
    """Render the KLH university-style white horizontal header with gold accent."""
    with st_mod.container(key="klh_top_header"):
        cols = st_mod.columns([3.0, 0.85, 1.35, 0.85, 0.8, 1.7], vertical_alignment="center")
        with cols[0]:
            _render_html(st_mod, _logo_markup(BASE_DIR))
        for idx, item in enumerate(NAV_ITEMS):
            with cols[idx + 1]:
                btn_label = f"• {item}" if active_page == item else item
                if st_mod.button(btn_label, key=f"nav_{item}", use_container_width=True):
                    st_mod.session_state.active_page = item
                    st_mod.rerun()
        with cols[5]:
            if st_mod.button(
                "Ask the Assistant",
                key="nav_cta_ask",
                type="primary",
                use_container_width=True,
            ):
                st_mod.session_state.active_page = "Ask AI"
                st_mod.rerun()


def _render_footer(st_mod: Any, rag_index: Optional[LocalRAGIndex]) -> None:
    src = _esc(rag_index.pdf_name) if rag_index else "PDF unavailable"
    _render_html(
        st_mod,
        f"""
        <div class="klh-footer">
        <span><strong>{PORTAL_NAME}</strong> &mdash; {PORTAL_SUBTITLE}</span>
        <span>Knowledge Source: {src} (read-only official document)</span>
        </div>
        """,
    )


def _load_index_cached(
    force_rebuild: bool = False,
) -> Tuple[Optional[LocalRAGIndex], Optional[str], Optional[Path]]:
    try:
        pdf_path = find_pdf_path(BASE_DIR)
    except FileNotFoundError as exc:
        return None, str(exc), None

    try:
        index = build_or_load_index(Path(str(pdf_path)), force_rebuild=force_rebuild)
        return index, None, pdf_path
    except Exception as exc:
        return None, f"Failed to index PDF `{pdf_path.name}`: {exc}", pdf_path


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title=PORTAL_NAME,
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_custom_css()

    # Session state defaults
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"
    if "rag_index" not in st.session_state:
        st.session_state.rag_index = None
    if "index_error" not in st.session_state:
        st.session_state.index_error = None
    if "pdf_path" not in st.session_state:
        st.session_state.pdf_path = None

    if st.session_state.rag_index is None and st.session_state.index_error is None:
        with st.spinner("Indexing official KLH regulations PDF..."):
            idx, err, path = _load_index_cached(force_rebuild=False)
            st.session_state.rag_index = idx
            st.session_state.index_error = err
            st.session_state.pdf_path = path

    rag_index: Optional[LocalRAGIndex] = st.session_state.rag_index
    index_error: Optional[str] = st.session_state.index_error
    groq_status = check_groq_status()
    active_page: str = st.session_state.active_page

    # ---- Sidebar (Collapsed by default; Document & Model Settings) ----
    with st.sidebar:
        st.markdown("### Document Status")
        if rag_index is not None:
            _render_html(
                st,
                f"<div class='klh-sidebar-card'>"
                f"<span class='klh-dot klh-dot-ok'></span>&nbsp;<strong>Verified &amp; Indexed</strong><br/>"
                f"File: <code>{_esc(rag_index.pdf_name)}</code><br/>"
                f"PDF Pages: <strong>{rag_index.page_count}</strong> &middot; "
                f"Passages: <strong>{len(rag_index.chunks)}</strong><br/>"
                f"Sections: <strong>{len(rag_index.sections)}</strong><br/>"
                f"SHA-256: <code>{_esc(rag_index.pdf_sha256[:10])}…</code>"
                f"</div>",
            )
            if rag_index.image_pages:
                pages_str = ", ".join(str(p) for p in rag_index.image_pages)
                st.caption(
                    f"Note: Embedded image table(s) appear on PDF page(s) {pages_str} "
                    "and cannot be read as plain text."
                )
        else:
            _render_notice(
                st,
                "error",
                "PDF Missing",
                index_error or "Official KLH regulations PDF not found.",
            )

        if st.button("Rebuild PDF Index", use_container_width=True):
            with st.spinner("Re-indexing official KLH regulations PDF..."):
                idx, err, path = _load_index_cached(force_rebuild=True)
                st.session_state.rag_index = idx
                st.session_state.index_error = err
                st.session_state.pdf_path = path
            st.rerun()

        st.markdown("### Retrieval Settings")
        top_k = st.slider(
            "Top-K retrieved passages",
            min_value=2,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Number of PDF passages sent as evidence to the LLM.",
        )
        relevance_threshold = st.slider(
            "Relevance threshold",
            min_value=0.05,
            max_value=0.50,
            value=DEFAULT_RELEVANCE_THRESHOLD,
            step=0.01,
            help="Queries below this score are refused without calling the LLM.",
        )

        st.markdown("### AI Model (Groq API)")
        selected_model: Optional[str] = None
        if groq_status["available"] and groq_status["models"]:
            selected_model = st.selectbox(
                "Active Groq model",
                options=groq_status["models"],
                index=0,
            )
            st.caption("Hosted via official Groq Python SDK using `st.secrets[\"GROQ_API_KEY\"]`.")
        else:
            _render_notice(st, "error", "Groq API Unavailable", groq_status["error"])

        st.markdown("### Knowledge Source")
        _render_html(
            st,
            "<div class='klh-sidebar-card'>"
            "Answers come <strong>exclusively</strong> from the official KLH "
            "regulations PDF in this folder. No external sources or invented rules."
            "</div>",
        )
        if st.button("Clear Chat", use_container_width=True, key="sidebar_clear"):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

    # ---- Horizontal University Header ----
    _render_header(st, active_page)

    if index_error or rag_index is None:
        _render_notice(
            st,
            "error",
            "Official Regulations Document Unavailable",
            f"{index_error} Place KLH_Document.pdf in this project folder and click 'Rebuild PDF Index' in the sidebar.",
        )
        _render_footer(st, None)
        return

    # Helper status badges reused across views
    model_chip = (
        f"<span class='klh-status-chip'><span class='klh-dot klh-dot-ok'></span>Groq: {_esc(selected_model)}</span>"
        if groq_status["available"] and selected_model
        else "<span class='klh-status-chip'><span class='klh-dot klh-dot-err'></span>Groq Key Missing</span>"
    )
    doc_chip = (
        f"<span class='klh-status-chip'><span class='klh-dot klh-dot-ok'></span>"
        f"{_esc(rag_index.pdf_name)} &middot; {rag_index.page_count} PDF Pages &middot; {len(rag_index.chunks)} Passages</span>"
    )

    # ---- Handle queued navigation/topic question ----
    pending = st.session_state.pending_question
    if pending is not None and active_page == "Ask AI":
        st.session_state.pending_question = None
        _render_conversation(st, st.session_state.messages)
        _execute_query(st, rag_index, pending, selected_model, top_k, relevance_threshold)
        return

    # =======================================================================
    # PAGE 1: HOME (Intro + Main Assistant + Academic Topic Navigation)
    # =======================================================================
    if active_page == "Home":
        _render_html(
            st,
            f"""
            <section class="klh-intro">
            <span class="klh-intro-eyebrow">Koneru Lakshmaiah Education Foundation &middot; Official Y25 Regulations</span>
            <h1 class="klh-intro-title">{HERO_HEADING}</h1>
            <p class="klh-intro-text">{HERO_SUPPORTING}</p>
            <div class="klh-status-strip">{doc_chip}{model_chip}</div>
            </section>
            """,
        )

        # Main Assistant Panel right on Home
        with st.form("klh_home_ask_form", clear_on_submit=True):
            _render_html(
                st,
                "<span class='klh-ask-form-marker'></span>"
                "<div class='klh-form-label'>Ask the Academic Regulations Assistant</div>",
            )
            in_col, btn_col = st.columns([5.2, 1.0])
            with in_col:
                q_home = st.text_input(
                    "Question",
                    placeholder="Ask about attendance, condonation, grading, promotion, branch transfer, or plagiarism...",
                    label_visibility="collapsed",
                )
            with btn_col:
                home_submit = st.form_submit_button("Ask", use_container_width=True)
            if home_submit:
                cleaned = (q_home or "").strip()
                if not cleaned:
                    _render_notice(
                        st,
                        "warn",
                        "Empty Question",
                        "Please enter a question about KLH academic regulations.",
                    )
                else:
                    st.session_state.active_page = "Ask AI"
                    st.session_state.pending_question = cleaned
                    st.rerun()

        # Compact suggested-question buttons derived from actual PDF content
        _render_html(st, "<div class='klh-small-kicker'>Suggested Questions</div>")
        s_cols = st.columns(2, gap="small")
        for idx, sq in enumerate(SUGGESTED_QUESTIONS):
            with s_cols[idx % 2]:
                if st.button(sq, key=f"home_sug_{idx}", use_container_width=True):
                    st.session_state.active_page = "Ask AI"
                    st.session_state.pending_question = sq
                    st.rerun()

        # Show brief link to existing conversation if user already asked questions
        if st.session_state.messages:
            turns = sum(1 for m in st.session_state.messages if m["role"] == "user")
            st.markdown("")
            c_info, c_open, c_clr = st.columns([4.2, 1.2, 1.0], vertical_alignment="center")
            with c_info:
                _render_html(
                    st,
                    f"<div class='klh-card' style='margin:0;padding:0.55rem 0.9rem;'>"
                    f"<strong>Active session:</strong> {turns} question(s) answered in this session.</div>",
                )
            with c_open:
                if st.button("Open Chat", key="home_resume_chat", type="primary", use_container_width=True):
                    st.session_state.active_page = "Ask AI"
                    st.rerun()
            with c_clr:
                if st.button("Clear Chat", key="home_clear_chat", use_container_width=True):
                    st.session_state.messages = []
                    st.session_state.pending_question = None
                    st.rerun()

        # Academic Topic Navigation Cards
        _render_html(st, "<div class='klh-section-heading'>Academic Regulation Topics</div>")
        t_cols = st.columns(4, gap="medium")
        for idx, topic in enumerate(TOPIC_CARDS):
            with t_cols[idx]:
                with st.container(key=f"klh_topic_card_{idx}"):
                    _render_html(
                        st,
                        f"<div class='klh-topic-top'>"
                        f"{_svg_icon(topic['icon'], size=18, stroke='#a3122a')}"
                        f"<span class='klh-topic-page'>{topic['pages']}</span>"
                        f"</div>"
                        f"<div class='klh-topic-title'>{_esc(topic['title'])}</div>"
                        f"<div class='klh-topic-desc'>{_esc(topic['summary'])}</div>",
                    )
                    if st.button("Explore", key=f"topic_{idx}", use_container_width=True):
                        st.session_state.active_page = "Ask AI"
                        st.session_state.pending_question = topic["query"]
                        st.rerun()

        _render_footer(st, rag_index)
        return

    # =======================================================================
    # PAGE 2: ACADEMIC RULES (Live PDF Section Directory)
    # =======================================================================
    if active_page == "Academic Rules":
        _render_html(
            st,
            f"""
            <section class="klh-intro">
            <span class="klh-intro-eyebrow">Official Regulations Directory</span>
            <h1 class="klh-intro-title" style="font-size:1.95rem;">Indexed Academic Rule Sections</h1>
            <p class="klh-intro-text">
            Browse all {len(rag_index.sections)} sections extracted automatically from
            <strong>{_esc(rag_index.pdf_name)}</strong> ({rag_index.page_count} PDF pages).
            Select any section to ask a question using live document retrieval.
            </p>
            </section>
            """,
        )

        search_filter = st.text_input(
            "Filter sections",
            placeholder="Filter by keyword (e.g., attendance, grading, branch, plagiarism, credit)...",
            label_visibility="collapsed",
        ).strip().lower()

        filtered_sections = [
            s for s in rag_index.sections if not search_filter or search_filter in s.lower()
        ]
        _render_html(
            st,
            f"<div class='klh-small-kicker'>Showing {len(filtered_sections)} of {len(rag_index.sections)} sections</div>",
        )

        dir_cols = st.columns(2, gap="medium")
        for idx, sec in enumerate(filtered_sections):
            sec_chunks = [c for c in rag_index.chunks if c.section == sec]
            sec_pages = sorted({c.page_number for c in sec_chunks})
            page_label = (
                f"PDF p. {sec_pages[0]}"
                if len(sec_pages) == 1
                else f"PDF pp. {sec_pages[0]}–{sec_pages[-1]}"
            )
            has_img = any(c.has_embedded_images for c in sec_chunks)
            img_note = " · Image table present" if has_img else ""
            with dir_cols[idx % 2]:
                with st.container():
                    _render_html(
                        st,
                        f"<div class='klh-card' style='margin-bottom:0.35rem;'>"
                        f"<div class='klh-card-title'>{_esc(sec)}</div>"
                        f"<div class='klh-evidence-meta' style='margin:0;'>"
                        f"<strong>{page_label}</strong> &middot; {len(sec_chunks)} indexed passage(s){img_note}"
                        f"</div></div>",
                    )
                    if st.button("Ask about this section", key=f"dir_ask_{idx}", use_container_width=True):
                        st.session_state.active_page = "Ask AI"
                        st.session_state.pending_question = f"Summarize the rules in the {sec} section."
                        st.rerun()

        _render_footer(st, rag_index)
        return

    # =======================================================================
    # PAGE 3: ASK AI (Focused Assistant Workspace)
    # =======================================================================
    if active_page == "Ask AI":
        turns = sum(1 for m in st.session_state.messages if m["role"] == "user")
        h_left, h_right = st.columns([4.6, 1.1], vertical_alignment="center")
        with h_left:
            _render_html(
                st,
                f"<div class='klh-chat-bar'>"
                f"<span class='klh-chat-bar-title'>{PORTAL_NAME} &mdash; Ask AI</span>"
                f"<span class='klh-chat-meta'>{turns} question(s) &middot; {rag_index.page_count} PDF pages indexed</span>"
                f"</div>",
            )
        with h_right:
            if st.button("Clear Chat", key="ask_clear_top", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pending_question = None
                st.rerun()

        if not st.session_state.messages:
            _render_html(
                st,
                f"""
                <div class="klh-card" style="border-left:4px solid var(--klh-gold);">
                <div class="klh-card-title">Ask a question about KLH academic regulations</div>
                <div class="klh-card-body">
                Every answer is retrieved directly from <strong>{_esc(rag_index.pdf_name)}</strong>
                and includes exact PDF page citations and supporting passages. Questions not
                covered by the regulations return a safe insufficient-information response.
                </div>
                </div>
                """,
            )
            _render_html(st, "<div class='klh-small-kicker'>Suggested Questions</div>")
            q_cols = st.columns(2, gap="small")
            for idx, sq in enumerate(SUGGESTED_QUESTIONS):
                with q_cols[idx % 2]:
                    if st.button(sq, key=f"ask_sug_{idx}", use_container_width=True):
                        st.session_state.pending_question = sq
                        st.rerun()
        else:
            _render_conversation(st, st.session_state.messages)

        follow_up = st.chat_input("Ask a question about KLH academic regulations...")
        if follow_up is not None:
            _execute_query(st, rag_index, follow_up, selected_model, top_k, relevance_threshold)
            return

        _render_footer(st, rag_index)
        return

    # =======================================================================
    # PAGE 4: ABOUT (Methodology, Grounding & System Info)
    # =======================================================================
    _render_html(
        st,
        f"""
        <section class="klh-intro">
        <span class="klh-intro-eyebrow">About This Service</span>
        <h1 class="klh-intro-title" style="font-size:1.95rem;">{PORTAL_NAME}</h1>
        <p class="klh-intro-text">{PORTAL_SUBTITLE} built to help students verify official academic rules quickly with transparent page-level citations.</p>
        </section>
        """,
    )
    a_cols = st.columns(2, gap="medium")
    with a_cols[0]:
        _render_html(
            st,
            f"""
            <div class="klh-card" style="border-top:3px solid var(--klh-crimson);">
            <div class="klh-card-title">Single Official Knowledge Source</div>
            <div class="klh-card-body">
            All responses are grounded exclusively in <strong>{_esc(rag_index.pdf_name)}</strong>
            ({rag_index.page_count} PDF pages, {len(rag_index.sections)} sections,
            {len(rag_index.chunks)} passages). The original PDF is never modified and no
            external web sources or hard-coded answers are used.
            </div>
            </div>
            <div class="klh-card" style="border-top:3px solid var(--klh-gold);">
            <div class="klh-card-title">Strict Accuracy &amp; Safe Refusal</div>
            <div class="klh-card-body">
            A relevance threshold filters off-topic queries before calling the local model.
            When evidence is missing or insufficient, the assistant responds:<br/>
            <em>&ldquo;{INSUFFICIENT_EVIDENCE_MSG}&rdquo;</em>
            </div>
            </div>
            """,
        )
    with a_cols[1]:
        img_pages_txt = ", ".join(str(p) for p in rag_index.image_pages) if rag_index.image_pages else "None"
        _render_html(
            st,
            f"""
            <div class="klh-card" style="border-top:3px solid var(--klh-crimson);">
            <div class="klh-card-title">Retrieval &amp; Generation Pipeline</div>
            <div class="klh-card-body">
            <strong>1. Extraction:</strong> PyMuPDF page-by-page extraction preserving PDF page numbers and heading hierarchy.<br/>
            <strong>2. Indexing:</strong> Single-page overlapping chunks cached locally with SHA-256 verification.<br/>
            <strong>3. Retrieval:</strong> Hybrid word (1–2 gram) and character (3–5 gram) TF-IDF with cosine similarity.<br/>
            <strong>4. Generation:</strong> Hosted Groq API model (default <code>{DEFAULT_GROQ_MODEL}</code>) constrained by a strict citation-only system prompt.
            </div>
            </div>
            <div class="klh-card" style="border-top:3px solid var(--klh-gold);">
            <div class="klh-card-title">Document Limitations</div>
            <div class="klh-card-body">
            PDF page(s) <strong>{img_pages_txt}</strong> contain embedded image-based tables
            whose cell values cannot be read as plain text by PyMuPDF. Those pages are flagged
            in the evidence panel so table values are never guessed.
            </div>
            </div>
            """,
        )

    _render_footer(st, rag_index)


if __name__ == "__main__":
    main()
