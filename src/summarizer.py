"""Extractive summarization and knowledge extraction for technical study notes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .nlp_utils import (
    compute_idf,
    compute_tf,
    extract_definitions,
    extract_headings,
    extract_top_keywords,
    split_sentences,
    tokenize,
)


@dataclass
class DocumentKnowledge:
    """Structured knowledge extracted from a single technical study note."""

    doc_id: str
    title: str
    source_path: str
    word_count: int
    sentence_count: int
    topics: List[str] = field(default_factory=list)
    summary_sentences: List[str] = field(default_factory=list)
    key_takeaways: List[str] = field(default_factory=list)
    top_keywords: List[Tuple[str, int]] = field(default_factory=list)
    definitions: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def summary_text(self) -> str:
        return " ".join(self.summary_sentences)


class StudyNotesSummarizer:
    """Summarizes technical study notes and extracts structured takeaways."""

    _CUE_WORDS = frozenset(
        {"important", "key", "note", "summary", "takeaway", "advantage", "disadvantage", "used", "ensures", "prevents"}
    )

    def __init__(self, max_summary_sentences: int = 3, max_takeaways: int = 5) -> None:
        self.max_summary_sentences = max_summary_sentences
        self.max_takeaways = max_takeaways

    def summarize_text(
        self,
        text: str,
        doc_id: str = "note_1",
        title: str | None = None,
        source_path: str = "<memory>",
    ) -> DocumentKnowledge:
        """Analyze raw study note text and produce a `DocumentKnowledge` summary."""
        headings = extract_headings(text)
        resolved_title = title or (headings[0] if headings else doc_id)
        sentences = split_sentences(text)
        all_tokens = tokenize(text, remove_stopwords=False)

        if not sentences:
            return DocumentKnowledge(
                doc_id=doc_id,
                title=resolved_title,
                source_path=source_path,
                word_count=len(all_tokens),
                sentence_count=0,
                topics=headings,
            )

        sentence_tokens = [tokenize(s, remove_stopwords=True) for s in sentences]
        idf = compute_idf(sentence_tokens)
        heading_tokens = set(tokenize(" ".join(headings), remove_stopwords=True))

        scored: List[Tuple[int, float, str]] = []
        total_sents = len(sentences)
        for idx, (sent, toks) in enumerate(zip(sentences, sentence_tokens)):
            if not toks:
                continue
            tf = compute_tf(toks)
            tfidf_score = sum(tf[t] * idf.get(t, 1.0) for t in toks) / max(len(toks), 1)
            position_bonus = 0.25 if idx == 0 else (0.12 if idx < total_sents * 0.25 else 0.0)
            heading_overlap = 0.15 * len(set(toks) & heading_tokens)
            cue_bonus = 0.15 if any(w in toks for w in self._CUE_WORDS) else 0.0
            length_penalty = -0.15 if len(toks) < 4 else 0.0

            score = tfidf_score + position_bonus + heading_overlap + cue_bonus + length_penalty
            scored.append((idx, score, sent))

        top_for_summary = sorted(
            sorted(scored, key=lambda item: item[1], reverse=True)[: self.max_summary_sentences],
            key=lambda item: item[0],
        )
        summary_sentences = [item[2] for item in top_for_summary]

        top_for_takeaways = sorted(
            sorted(scored, key=lambda item: item[1], reverse=True)[: self.max_takeaways],
            key=lambda item: item[0],
        )
        takeaways = [item[2] for item in top_for_takeaways]

        return DocumentKnowledge(
            doc_id=doc_id,
            title=resolved_title,
            source_path=source_path,
            word_count=len(all_tokens),
            sentence_count=total_sents,
            topics=headings,
            summary_sentences=summary_sentences,
            key_takeaways=takeaways,
            top_keywords=extract_top_keywords(text, top_k=8),
            definitions=extract_definitions(sentences),
        )

    def summarize_file(self, file_path: Path) -> DocumentKnowledge:
        """Read and summarize a `.txt` or `.md` study note file."""
        content = file_path.read_text(encoding="utf-8")
        return self.summarize_text(
            text=content,
            doc_id=file_path.stem,
            source_path=str(file_path),
        )

    def summarize_directory(self, folder: Path) -> List[DocumentKnowledge]:
        """Summarize all `.md` and `.txt` study notes inside a directory."""
        files = sorted(
            [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
        )
        return [self.summarize_file(path) for path in files]
