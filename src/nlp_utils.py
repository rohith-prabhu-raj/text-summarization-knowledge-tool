"""Basic NLP and text-processing utilities for study note analysis."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
        "doing", "down", "during", "each", "etc", "few", "for", "from", "further",
        "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
        "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
        "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
    }
)

_DEFINITION_RE = re.compile(
    r"^(?P<term>[A-Za-z0-9][A-Za-z0-9\s\-/()]{1,48}?)\s+"
    r"(?:is defined as|refers to|means|is a|is an|is the|represents)\s+"
    r"(?P<definition>.+?)[.;]?$",
    re.IGNORECASE,
)


def clean_markdown_noise(text: str) -> str:
    """Normalize markdown formatting while preserving sentence boundaries."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Split study text into clean, readable sentences or standalone bullet points."""
    cleaned = clean_markdown_noise(text)
    raw_chunks = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    sentences: List[str] = []
    for chunk in raw_chunks:
        s = re.sub(r"\s+", " ", chunk).strip()
        if len(s) >= 20 and any(ch.isalpha() for ch in s):
            sentences.append(s)
    return sentences


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Extract normalized alphanumeric tokens from text."""
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    if not remove_stopwords:
        return [t for t in tokens if len(t) > 1]
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def compute_tf(tokens: List[str]) -> Dict[str, float]:
    """Compute normalized term frequency for a token list."""
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(documents_tokens: Iterable[List[str]]) -> Dict[str, float]:
    """Compute smooth inverse document frequency across a corpus."""
    docs = list(documents_tokens)
    num_docs = len(docs)
    if num_docs == 0:
        return {}
    doc_freq: Counter[str] = Counter()
    for tokens in docs:
        doc_freq.update(set(tokens))
    return {
        term: math.log((1 + num_docs) / (1 + df)) + 1.0
        for term, df in doc_freq.items()
    }


def extract_top_keywords(text: str, top_k: int = 8) -> List[Tuple[str, int]]:
    """Return the most frequent meaningful terms in a piece of text."""
    tokens = tokenize(text, remove_stopwords=True)
    return Counter(tokens).most_common(top_k)


def extract_definitions(sentences: List[str]) -> List[Tuple[str, str]]:
    """Extract candidate (term, definition) pairs using lightweight linguistic patterns."""
    results: List[Tuple[str, str]] = []
    seen_terms: set[str] = set()
    for sent in sentences:
        match = _DEFINITION_RE.match(sent.strip())
        if match:
            term = match.group("term").strip(" :-")
            definition = match.group("definition").strip()
            key = term.lower()
            if key not in seen_terms and len(term.split()) <= 6:
                seen_terms.add(key)
                results.append((term, definition))
    return results


def extract_headings(markdown_text: str) -> List[str]:
    """Extract Markdown headings or capitalized section headers."""
    headings: List[str] = []
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                headings.append(title)
    return headings
