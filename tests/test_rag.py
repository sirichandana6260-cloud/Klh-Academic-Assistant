"""Automated tests for KLH Academic Rules Assistant RAG pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import app  # noqa: E402


@pytest.fixture(scope="module")
def pdf_path() -> Path:
    return app.find_pdf_path(PROJECT_DIR)


@pytest.fixture(scope="module")
def extracted_pages(pdf_path: Path):
    return app.extract_pdf_pages(pdf_path)


@pytest.fixture(scope="module")
def rag_index(pdf_path: Path, tmp_path_factory):
    cache_file = tmp_path_factory.mktemp("cache") / "rag_index.json"
    return app.build_or_load_index(pdf_path=pdf_path, cache_path=cache_file, force_rebuild=True)


# ---------------------------------------------------------------------------
# 1. PDF discovery and missing-PDF handling
# ---------------------------------------------------------------------------


def test_find_pdf_path_locates_klh_document(pdf_path: Path):
    assert pdf_path.is_file()
    assert "klh_document" in pdf_path.name.lower()
    assert pdf_path.suffix.lower() == ".pdf"


def test_find_pdf_path_raises_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="KLH_Document.pdf was not found"):
        app.find_pdf_path(tmp_path)


# ---------------------------------------------------------------------------
# 2. PDF extraction
# ---------------------------------------------------------------------------


def test_extract_pdf_pages_preserves_page_numbers_and_headings(extracted_pages):
    assert len(extracted_pages) == 28
    assert [p.page_number for p in extracted_pages] == list(range(1, 29))

    # Every page should have extracted text
    for p in extracted_pages:
        assert p.text.strip(), f"PDF page {p.page_number} produced empty text"

    all_headings = {h for p in extracted_pages for h in p.headings}
    expected_headings = {
        "Program Rules & Regulations",
        "Registration Process",
        "Branch Transfer",
        "Attendance requirements leading to promotion",
        "Course-based promotion and detention policy",
        "Grading Process",
        "Malpractice penalty policy",
        "Plagiarism Penalty Policy",
        "Semester Promotion policy",
        "FAQs",
    }
    assert expected_headings.issubset(all_headings)

    # Repeating boilerplate header/footer should be stripped from body text
    assert "Koneru Lakshmaiah Education Foundation (Deemed to be University)" not in extracted_pages[2].text

    # Page 15 (Grading Process) has embedded image tables and should be flagged
    page_15 = extracted_pages[14]
    assert page_15.page_number == 15
    assert page_15.has_embedded_images is True


def test_extract_pdf_pages_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        app.extract_pdf_pages(tmp_path / "does_not_exist.pdf")


# ---------------------------------------------------------------------------
# 3. Chunking
# ---------------------------------------------------------------------------


def test_chunk_pages_creates_valid_single_page_chunks(extracted_pages):
    chunks = app.chunk_pages(extracted_pages, max_chars=900, overlap_chars=180)
    assert len(chunks) > 40

    seen_ids = set()
    for ch in chunks:
        assert ch.chunk_id not in seen_ids
        seen_ids.add(ch.chunk_id)
        assert 1 <= ch.page_number <= 28
        assert ch.section.strip() != ""
        assert ch.text.strip() != ""
        assert ch.search_text.startswith(ch.section)
        assert ch.char_count == len(ch.text)

    # Attendance section chunks should be mapped to PDF p. 11
    att_pages = {
        c.page_number for c in chunks if "attendance requirements" in c.section.lower()
    }
    assert 11 in att_pages

    # Plagiarism section chunks should include PDF p. 21
    plag_pages = {c.page_number for c in chunks if "plagiarism" in c.section.lower()}
    assert 21 in plag_pages


def test_split_with_overlap_preserves_trailing_context():
    text = ". ".join(f"Regulation clause number {i} specifies an academic rule" for i in range(1, 30)) + "."
    pieces = app._split_with_overlap(text, max_chars=300, overlap_chars=80)
    assert len(pieces) >= 3
    # Confirm consecutive pieces overlap on at least one shared sentence fragment
    prev_tail = pieces[0].split(".")[-2].strip() if len(pieces[0].split(".")) >= 2 else pieces[0][-30:]
    assert prev_tail[:25] in pieces[1]


# ---------------------------------------------------------------------------
# 4. Retrieval accuracy & paraphrasing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question,expected_pages,expected_keyword",
    [
        (
            "What is the minimum attendance requirement for course promotion?",
            {11, 27},
            "85%",
        ),
        (
            "What happens if my attendance falls below 75%?",
            {11, 27},
            "75%",
        ),
        (
            "What are the eligibility rules for branch transfer?",
            {9, 10, 27},
            "branch",
        ),
        (
            "Can I switch my branch after first year?",
            {9, 10, 27},
            "branch",
        ),
        (
            "What are the penalties for plagiarism?",
            {21, 22},
            "plagiarism",
        ),
        (
            "What happens if I cheat in an exam?",
            {20, 21},
            "malpractice",
        ),
        (
            "What is the maximum credit load in a regular semester and summer term?",
            {5, 6, 28},
            "credit",
        ),
        (
            "What is the minimum CGPA to graduate with a B.Tech degree?",
            {9},
            "5.25",
        ),
        (
            "What is the pass percentage in College of Engineering?",
            {12},
            "40",
        ),
        (
            "What is the semester promotion policy?",
            {18},
            "course-based",
        ),
        (
            "What are the rules for revaluation of answer scripts?",
            {17},
            "COE",
        ),
    ],
)
def test_retrieval_finds_grounded_pages(rag_index, question, expected_pages, expected_keyword):
    results, sufficient = rag_index.retrieve(question, top_k=5)
    assert sufficient is True, f"Expected sufficient=True for: {question}"
    returned_pages = {r.chunk.page_number for r in results}
    assert returned_pages & expected_pages, (
        f"Query {question!r} returned pages {sorted(returned_pages)}, "
        f"expected overlap with {sorted(expected_pages)}"
    )
    combined_text = " ".join(r.chunk.text.lower() for r in results)
    assert expected_keyword.lower() in combined_text, (
        f"Expected keyword {expected_keyword!r} in retrieved passages for {question!r}"
    )


# ---------------------------------------------------------------------------
# 5. Missing-information, unrelated questions, empty input & error handling
# ---------------------------------------------------------------------------


def test_empty_question_handled_gracefully(rag_index):
    resp = app.answer_question(rag_index, "   ")
    assert resp.sufficient is False
    assert resp.error == "Empty question."
    assert resp.citations == []


@pytest.mark.parametrize(
    "unrelated_q",
    [
        "What is the capital of France?",
        "How do I bake a chocolate cake?",
        "What is the weather tomorrow in Hyderabad?",
        "Write a Python function for bubble sort",
    ],
)
def test_unrelated_questions_rejected_before_llm(rag_index, unrelated_q):
    called = False

    def fail_if_called(model, q, res):
        nonlocal called
        called = True
        return "SHOULD NOT BE CALLED"

    resp = app.answer_question(rag_index, unrelated_q, llm_fn=fail_if_called)
    assert called is False
    assert resp.sufficient is False
    assert resp.answer == app.INSUFFICIENT_EVIDENCE_MSG
    assert resp.citations == []


def test_absent_topic_normalized_when_llm_refuses(rag_index):
    def refusing_llm(model, q, res):
        return app.INSUFFICIENT_EVIDENCE_MSG

    resp = app.answer_question(
        rag_index,
        "What is the hostel fee for 2026?",
        llm_fn=refusing_llm,
    )
    assert resp.answer == app.INSUFFICIENT_EVIDENCE_MSG
    assert resp.sufficient is False
    assert resp.citations == []


def test_unavailable_ollama_returns_clear_error(rag_index):
    # Port 19999 is unused, reliably simulating an offline Ollama server
    resp = app.answer_question(
        rag_index,
        "What is the minimum attendance requirement for course promotion?",
        model="nonexistent-model",
        base_url="http://127.0.0.1:19999",
    )
    assert resp.error is not None
    assert "ollama" in resp.error.lower() or "connect" in resp.error.lower()
    assert resp.answer == ""
    assert len(resp.citations) > 0  # retrieved evidence is still available


def test_valid_answer_with_mock_llm_preserves_citations(rag_index):
    def mock_llm(model, q, results):
        return "Minimum attendance is 85% [PDF p. 11, Section: Attendance requirements leading to promotion]."

    resp = app.answer_question(
        rag_index,
        "What is the minimum attendance requirement for course promotion?",
        model="mock-model",
        llm_fn=mock_llm,
    )
    assert resp.error is None
    assert resp.sufficient is True
    assert "85%" in resp.answer
    assert any(c["page_number"] == 11 for c in resp.citations)
    assert resp.model_used == "mock-model"


def test_system_prompt_enforces_strict_grounding():
    assert app.INSUFFICIENT_EVIDENCE_MSG in app.SYSTEM_PROMPT
    assert "ONLY" in app.SYSTEM_PROMPT
    assert "Never fabricate citations" in app.SYSTEM_PROMPT


def test_index_cache_round_trip_and_hash_guard(rag_index, tmp_path: Path):
    cache_file = tmp_path / "test_cache.json"
    rag_index.save(cache_file)

    loaded = app.LocalRAGIndex.load_from_cache(cache_file, rag_index.pdf_sha256)
    assert loaded is not None
    assert len(loaded.chunks) == len(rag_index.chunks)
    assert loaded.pdf_sha256 == rag_index.pdf_sha256

    mismatch = app.LocalRAGIndex.load_from_cache(cache_file, "wrong-sha256")
    assert mismatch is None


def test_missing_groq_api_key_returns_clear_error(rag_index, monkeypatch):
    monkeypatch.setattr(app, "get_groq_api_key", lambda: None)
    resp = app.answer_question(
        rag_index,
        "What is the minimum attendance requirement for course promotion?",
        provider="groq",
    )
    assert resp.error is not None
    assert "GROQ_API_KEY" in resp.error
    assert resp.answer == ""
    assert len(resp.citations) > 0


def test_sanitize_error_message_redacts_api_key():
    fake_secret = "gsk_test_secret_value_123456"
    msg = app._sanitize_error_message(f"Invalid key {fake_secret} rejected", fake_secret)
    assert fake_secret not in msg
    assert "[REDACTED]" in msg


def test_default_groq_model_configured():
    assert app.DEFAULT_LLM_PROVIDER == "groq"
    assert app.DEFAULT_GROQ_MODEL in app.GROQ_MODELS
