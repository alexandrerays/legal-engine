"""Basic unit tests for the pipeline components (no OpenAI calls needed)."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.config import RAW_DIR
from app.models import AnswerResult, Citation, DocumentMeta
from app.utils import doc_id_from_filename
from src.citations import format_citations_markdown, format_citations_text


def test_doc_id_deterministic():
    a = doc_id_from_filename("test.pdf")
    b = doc_id_from_filename("test.pdf")
    assert a == b
    assert len(a) == 12


def test_doc_id_unique():
    a = doc_id_from_filename("a.pdf")
    b = doc_id_from_filename("b.pdf")
    assert a != b


def test_document_meta_model():
    meta = DocumentMeta(
        doc_id="abc123", title="Test", filename="test.pdf", total_pages=5
    )
    assert meta.doc_id == "abc123"
    assert meta.total_pages == 5


def test_answer_result_defaults():
    ans = AnswerResult(question="test?", answer_text="answer")
    assert ans.confidence == "high"
    assert ans.citations == []
    assert ans.retrieved_nodes == 0


def test_citation_formatting():
    ans = AnswerResult(
        question="What is fair use?",
        answer_text="Fair use allows [1] limited use.",
        citations=[
            Citation(
                doc_title="Copyright Act",
                doc_id="abc123",
                page_numbers=[3, 4],
                node_id="node_001",
                excerpt="the fair use of a copyrighted work",
            )
        ],
    )
    text = format_citations_text(ans)
    assert "Copyright Act" in text
    assert "3, 4" in text

    md = format_citations_markdown(ans)
    assert "**[1]**" in md
    assert "`abc123`" in md


def test_citation_empty():
    ans = AnswerResult(question="x", answer_text="y", citations=[])
    assert "No citations" in format_citations_text(ans)
    assert "No citations" in format_citations_markdown(ans)


def _node(metadata: dict):
    from llama_index.core.schema import NodeWithScore, TextNode

    return NodeWithScore(node=TextNode(text="x", metadata=metadata), score=1.0)


def test_citation_pages_fall_back_to_string_page_label():
    from src.qa import _build_citations

    node = _node({"doc_id": "abc123", "title": "Act", "page_number": "3"})
    citations = _build_citations({"citations": [{"source_idx": 1}]}, [node])
    assert citations[0].page_numbers == [3]
    assert citations[0].doc_id == "abc123"


def test_citation_pages_skip_non_numeric_labels():
    from src.qa import _build_citations

    node = _node({"doc_id": "abc123", "title": "Act", "page_number": "3"})
    parsed = {"citations": [{"source_idx": 1, "page_numbers": ["3-4", "iv", 5, "6"]}]}
    citations = _build_citations(parsed, [node])
    assert citations[0].page_numbers == [5, 6]


def test_citation_accepts_string_source_idx():
    from src.qa import _build_citations

    node = _node({"doc_id": "abc123", "title": "Act", "page_number": "3"})
    citations = _build_citations({"citations": [{"source_idx": "1"}]}, [node])
    assert citations[0].doc_id == "abc123"
    assert citations[0].page_numbers == [3]


def test_citation_ignores_non_numeric_source_idx():
    from src.qa import _build_citations

    node = _node({"doc_id": "abc123", "title": "Act", "page_number": "3"})
    parsed = {"citations": [{"source_idx": None}, {"source_idx": "first"}]}
    citations = _build_citations(parsed, [node])
    assert [c.doc_id for c in citations] == ["", ""]


@pytest.mark.parametrize("pages", [None, [], ["iv"]])
def test_citation_pages_fall_back_when_model_gives_none(pages):
    from src.qa import _build_citations

    node = _node({"doc_id": "abc123", "title": "Act", "page_number": "7"})
    parsed = {"citations": [{"source_idx": 1, "page_numbers": pages}]}
    citations = _build_citations(parsed, [node])
    assert citations[0].page_numbers == [7]
