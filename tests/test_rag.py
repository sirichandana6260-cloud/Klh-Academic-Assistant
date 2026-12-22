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
    assert resp.sufficient is False
    assert resp.citations == []
    assert len(resp.results) > 0  # retrieval diagnostics remain available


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
    assert 1 <= len(resp.citations) <= app.MAX_DISPLAY_CITATIONS
    assert resp.citations[0]["score"] >= resp.citations[-1]["score"]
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
    assert resp.error_kind == "general"
    assert resp.answer == ""
    assert resp.sufficient is False
    assert resp.citations == []
    assert len(resp.results) > 0


def test_sanitize_error_message_redacts_api_key():
    fake_secret = "gsk_test_secret_value_123456"
    msg = app._sanitize_error_message(f"Invalid key {fake_secret} rejected", fake_secret)
    assert fake_secret not in msg
    assert "[REDACTED]" in msg


def test_default_groq_model_configured():
    assert app.DEFAULT_LLM_PROVIDER == "groq"
    assert app.DEFAULT_GROQ_MODEL in app.GROQ_MODELS


def _make_result(chunk_id: str, page: int, section: str, subsection: str, score: float):
    chunk = app.Chunk(
        chunk_id=chunk_id,
        page_number=page,
        printed_page=str(page + 1),
        section=section,
        subsection=subsection,
        text="Sample regulation text.",
        search_text="Sample regulation text.",
    )
    return app.RetrievalResult(
        chunk=chunk,
        score=score,
        word_score=score,
        raw_word_score=score,
        char_score=score,
        keyword_bonus=0.0,
    )


def test_build_citations_ranks_deduplicates_filters_and_caps_at_two():
    results = [
        _make_result("c_low", 18, "Semester Promotion policy", "", 0.12),
        _make_result("c_dup_1", 11, "Attendance requirements", "Condonation", 0.42),
        _make_result("c_top", 27, "FAQs", "", 0.65),
        _make_result("c_dup_2", 11, "  attendance   requirements ", "condonation ", 0.51),
        _make_result("c_third", 12, "Course-based promotion", "", 0.35),
    ]
    citations = app._build_citations(results, max_citations=2, min_score=0.17)
    assert len(citations) == 2
    assert citations[0]["page_number"] == 27
    assert citations[0]["printed_page"] == "28"
    assert citations[0]["score"] == 0.65
    assert citations[1]["page_number"] == 11
    assert citations[1]["printed_page"] == "12"
    assert citations[1]["score"] == 0.51

    # Missing printed_page stays None (never fabricated from PDF page number)
    no_doc_num = _make_result("c_none", 12, "Attendance", "", 0.40)
    no_doc_num.chunk.printed_page = None
    res_none = app._build_citations([no_doc_num], max_citations=2, min_score=0.17)
    assert len(res_none) == 1
    assert res_none[0]["page_number"] == 12
    assert res_none[0]["printed_page"] is None

    # When all passages are below relevance threshold, return none
    low_only = [_make_result("c_x", 5, "Registration", "", 0.08)]
    assert app._build_citations(low_only, max_citations=2, min_score=0.17) == []


def test_extract_retry_after_headers():
    class FakeResp:
        def __init__(self, headers):
            self.headers = headers

    class FakeErr(Exception):
        def __init__(self, headers):
            self.response = FakeResp(headers)

    assert app._extract_retry_after(FakeErr({"Retry-After": "12"})) == "about 12 seconds"
    assert app._extract_retry_after(FakeErr({"retry-after": "1"})) == "about 1 second"
    assert app._extract_retry_after(FakeErr({"x-ratelimit-reset-requests": "1m5s"})) == "about 1 minute 5 seconds"
    assert app._extract_retry_after(FakeErr({"x-ratelimit-reset-tokens": "450ms"})) == "a few seconds"
    assert app._extract_retry_after(FakeErr({})) is None
    assert app._extract_retry_after(Exception("no headers")) is None


def test_groq_429_rate_limit_no_retries_and_safe_response(rag_index, monkeypatch):
    import types

    calls = {"init_kwargs": None, "create_calls": 0}

    class FakeRateLimitError(Exception):
        def __init__(self):
            super().__init__("Error code: 429 - raw internal secret gsk_never_show")
            self.status_code = 429
            self.response = types.SimpleNamespace(headers={"Retry-After": "15"})

    class FakeGroqClient:
        def __init__(self, **kwargs):
            calls["init_kwargs"] = kwargs
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            calls["create_calls"] += 1
            raise FakeRateLimitError()

    import groq as groq_mod

    monkeypatch.setattr(groq_mod, "Groq", FakeGroqClient)
    monkeypatch.setattr(groq_mod, "RateLimitError", FakeRateLimitError)

    resp = app.answer_question(
        rag_index,
        "What is the minimum attendance requirement for course promotion?",
        provider="groq",
        groq_api_key="gsk_never_show",
    )

    assert calls["init_kwargs"]["max_retries"] == 0
    assert calls["create_calls"] == 1
    assert resp.error_kind == "rate_limit"
    assert resp.retry_after == "about 15 seconds"
    assert "about 15 seconds" in resp.error
    assert "gsk_never_show" not in resp.error
    assert "raw internal" not in resp.error
    assert resp.sufficient is False
    assert resp.answer == ""
    assert resp.citations == []
    assert len(resp.results) > 0


def test_render_citations_preserves_doc_label_and_caps_at_two():
    captured = []

    class DummySt:
        def markdown(self, text, unsafe_allow_html=False):
            captured.append(text)

    citations = [
        {"page_number": 11, "printed_page": "12", "section": "Attendance", "subsection": "Condonation"},
        {"page_number": 12, "printed_page": None, "section": "Promotion", "subsection": ""},
        {"page_number": 13, "printed_page": "14", "section": "Evaluation", "subsection": ""},
    ]
    app._render_citations(DummySt(), citations)
    html_out = "\n".join(captured)
    assert "Sources" in html_out
    assert "Source Citations" not in html_out
    # First source keeps its distinct Doc identifier alongside its PDF page number
    assert "Doc 12" in html_out
    assert "PDF p. 11" in html_out
    # Second source has no printed_page so no Doc label is invented
    assert "PDF p. 12" in html_out
    assert "Doc 13" not in html_out
    # Third source is excluded by the two-source display cap
    assert "Doc 14" not in html_out
    assert "PDF p. 13" not in html_out


def test_chat_state_preserved_and_single_notice_on_429_failure(monkeypatch):
    import types
    import groq as groq_mod
    from streamlit.testing.v1 import AppTest

    class FakeRateLimitError(Exception):
        def __init__(self):
            super().__init__("Error code: 429")
            self.status_code = 429
            self.response = types.SimpleNamespace(headers={"Retry-After": "10"})

    class FakeGroqClient:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            raise FakeRateLimitError()

    monkeypatch.setattr(groq_mod, "Groq", FakeGroqClient)
    monkeypatch.setattr(groq_mod, "RateLimitError", FakeRateLimitError)

    at = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Ask an in-scope question using the Home suggested button
    sug_btn = next(
        b for b in at.button if "minimum attendance requirement" in b.label.lower()
    )
    sug_btn.click().run()

    assert not at.exception
    msgs = at.session_state["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert "minimum attendance requirement" in msgs[0]["content"].lower()
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["error_kind"] == "rate_limit"
    assert msgs[1]["sufficient"] is False
    assert msgs[1]["citations"] == []
    assert "about 10 seconds" in msgs[1]["error"]

    # Verify exactly ONE rate-limit notice card is rendered in the assistant message
    notice_html = [m.value for m in at.markdown if "Please Wait Before Retrying" in m.value]
    assert len(notice_html) == 1
    # Ensure no Sources section is rendered for the failed reply (ignore CSS definition)
    assert not any("<div class='klh-cite-heading'>" in m.value for m in at.markdown)
