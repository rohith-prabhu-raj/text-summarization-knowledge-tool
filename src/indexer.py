"""Inverted text index and TF-IDF search engine for technical study material."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List

from .nlp_utils import split_sentences, tokenize
from .summarizer import DocumentKnowledge


@dataclass
class IndexedDocument:
    """Internal representation of an indexed study note."""

    doc_id: str
    title: str
    source_path: str
    sentences: List[str]
    token_counts: Counter[str]
    total_tokens: int


@dataclass
class SearchResult:
    """Ranked search match returned by `NotesSearchIndex`."""

    doc_id: str
    title: str
    score: float
    matched_terms: List[str]
    snippet: str
    source_path: str


class NotesSearchIndex:
    """Inverted index supporting fast keyword search and snippet retrieval across study notes."""

    def __init__(self) -> None:
        self.documents: Dict[str, IndexedDocument] = {}
        # term -> {doc_id: term_frequency_count}
        self.inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)

    def add_document(
        self,
        doc_id: str,
        title: str,
        text: str,
        source_path: str = "<memory>",
    ) -> None:
        """Tokenize and add a study note to the inverted index."""
        sentences = split_sentences(text)
        tokens = tokenize(text, remove_stopwords=True)
        counts = Counter(tokens)

        self.documents[doc_id] = IndexedDocument(
            doc_id=doc_id,
            title=title,
            source_path=source_path,
            sentences=sentences,
            token_counts=counts,
            total_tokens=len(tokens),
        )
        for term, freq in counts.items():
            self.inverted_index[term][doc_id] = freq

    def build_from_knowledge(self, items: List[DocumentKnowledge], raw_texts: Dict[str, str]) -> None:
        """Populate the index from summarized `DocumentKnowledge` objects and raw note contents."""
        for item in items:
            text = raw_texts.get(item.doc_id, item.summary_text)
            self.add_document(
                doc_id=item.doc_id,
                title=item.title,
                text=text,
                source_path=item.source_path,
            )

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Search indexed notes using TF-IDF scoring and return ranked snippets."""
        query_terms = tokenize(query, remove_stopwords=True)
        if not query_terms or not self.documents:
            return []

        num_docs = len(self.documents)
        scores: Dict[str, float] = defaultdict(float)
        matched_by_doc: Dict[str, List[str]] = defaultdict(list)

        for term in set(query_terms):
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = math.log((1 + num_docs) / (1 + len(postings))) + 1.0
            for doc_id, count in postings.items():
                doc = self.documents[doc_id]
                tf = count / max(doc.total_tokens, 1)
                scores[doc_id] += tf * idf
                matched_by_doc[doc_id].append(term)

        # Boost exact title matches slightly for better study-topic retrieval
        for doc_id in list(scores.keys()):
            title_tokens = set(tokenize(self.documents[doc_id].title, remove_stopwords=True))
            overlap = len(title_tokens & set(query_terms))
            if overlap:
                scores[doc_id] += 0.15 * overlap

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: List[SearchResult] = []
        for doc_id, score in ranked:
            doc = self.documents[doc_id]
            matched = sorted(matched_by_doc[doc_id])
            snippet = self._best_snippet(doc.sentences, matched)
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=doc.title,
                    score=round(score, 4),
                    matched_terms=matched,
                    snippet=snippet,
                    source_path=doc.source_path,
                )
            )
        return results

    @staticmethod
    def _best_snippet(sentences: List[str], matched_terms: List[str]) -> str:
        if not sentences:
            return ""
        best_sent = sentences[0]
        best_hits = -1
        for sent in sentences:
            sent_tokens = set(tokenize(sent, remove_stopwords=True))
            hits = len(sent_tokens & set(matched_terms))
            if hits > best_hits:
                best_hits = hits
                best_sent = sent

        highlighted = best_sent
        for term in matched_terms:
            highlighted = re.sub(
                rf"\b({re.escape(term)}\w*)\b",
                r"[\1]",
                highlighted,
                flags=re.IGNORECASE,
            )
        return highlighted

    def vocabulary_summary(self, top_n: int = 20) -> List[Dict[str, object]]:
        """Return most widespread indexed terms and their document coverage."""
        rows: List[Dict[str, object]] = []
        for term, postings in self.inverted_index.items():
            rows.append(
                {
                    "term": term,
                    "doc_frequency": len(postings),
                    "total_occurrences": sum(postings.values()),
                    "documents": ", ".join(sorted(postings.keys())),
                }
            )
        rows.sort(key=lambda r: (int(r["total_occurrences"]), int(r["doc_frequency"])), reverse=True)
        return rows[:top_n]
