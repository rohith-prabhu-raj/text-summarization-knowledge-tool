"""Tests for Automated Text Summarization & Knowledge Extraction Tool."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.exporter import KnowledgeExporter
from src.indexer import NotesSearchIndex
from src.nlp_utils import extract_definitions, split_sentences, tokenize
from src.summarizer import StudyNotesSummarizer


SAMPLE_DBMS = (
    "# Database Normalization\n"
    "Database normalization is defined as organizing relational tables to reduce redundancy.\n"
    "Primary Key refers to a column or set of columns that uniquely identifies each row.\n"
    "Third Normal Form removes transitive dependencies so non-key fields depend only on the key.\n"
    "Normalization improves data integrity and prevents update anomalies across tables.\n"
)

SAMPLE_OOP = (
    "# Object-Oriented Programming\n"
    "Encapsulation refers to bundling data and methods inside a class while hiding internal state.\n"
    "Polymorphism allows different classes to share the same method interface.\n"
)


def test_nlp_tokenization_and_definitions():
    tokens = tokenize("The Primary Key uniquely identifies every row in a table.")
    assert "the" not in tokens
    assert "primary" in tokens
    assert "uniquely" in tokens

    sents = split_sentences(SAMPLE_DBMS)
    defs = extract_definitions(sents)
    terms = [term.lower() for term, _ in defs]
    assert "database normalization" in terms
    assert "primary key" in terms


def test_summarizer_extracts_takeaways_and_keywords():
    summarizer = StudyNotesSummarizer(max_summary_sentences=2, max_takeaways=3)
    doc = summarizer.summarize_text(SAMPLE_DBMS, doc_id="dbms")

    assert doc.title == "Database Normalization"
    assert len(doc.summary_sentences) == 2
    assert len(doc.key_takeaways) == 3
    assert doc.word_count > 20
    assert any(kw == "normalization" or kw == "key" for kw, _ in doc.top_keywords)


def test_inverted_index_search_ranking():
    summarizer = StudyNotesSummarizer()
    doc1 = summarizer.summarize_text(SAMPLE_DBMS, doc_id="dbms")
    doc2 = summarizer.summarize_text(SAMPLE_OOP, doc_id="oop")

    index = NotesSearchIndex()
    index.build_from_knowledge([doc1, doc2], {"dbms": SAMPLE_DBMS, "oop": SAMPLE_OOP})

    results = index.search("primary key normalization")
    assert len(results) >= 1
    assert results[0].doc_id == "dbms"
    assert "normalization" in results[0].matched_terms or "primary" in results[0].matched_terms


def test_pandas_export_outputs(tmp_path: Path):
    summarizer = StudyNotesSummarizer()
    doc1 = summarizer.summarize_text(SAMPLE_DBMS, doc_id="dbms")
    doc2 = summarizer.summarize_text(SAMPLE_OOP, doc_id="oop")

    index = NotesSearchIndex()
    index.build_from_knowledge([doc1, doc2], {"dbms": SAMPLE_DBMS, "oop": SAMPLE_OOP})

    summaries_df = KnowledgeExporter.summaries_dataframe([doc1, doc2])
    assert len(summaries_df) == 2
    assert set(["doc_id", "title", "concise_summary"]).issubset(summaries_df.columns)

    exported = KnowledgeExporter.export_all([doc1, doc2], index, tmp_path)
    for path in exported.values():
        assert path.exists()
        assert path.stat().st_size > 0
