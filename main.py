"""CLI entry point for the Automated Text Summarization & Knowledge Extraction Tool."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from src.exporter import KnowledgeExporter
from src.indexer import NotesSearchIndex
from src.summarizer import DocumentKnowledge, StudyNotesSummarizer


def load_notes(input_path: Path) -> tuple[List[DocumentKnowledge], Dict[str, str]]:
    summarizer = StudyNotesSummarizer(max_summary_sentences=3, max_takeaways=5)
    raw_texts: Dict[str, str] = {}
    items: List[DocumentKnowledge] = []

    if input_path.is_file():
        text = input_path.read_text(encoding="utf-8")
        doc = summarizer.summarize_text(text, doc_id=input_path.stem, source_path=str(input_path))
        items.append(doc)
        raw_texts[doc.doc_id] = text
    else:
        for file_path in sorted(input_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt"}:
                text = file_path.read_text(encoding="utf-8")
                doc = summarizer.summarize_text(
                    text, doc_id=file_path.stem, source_path=str(file_path)
                )
                items.append(doc)
                raw_texts[doc.doc_id] = text
    return items, raw_texts


def print_search_results(index: NotesSearchIndex, query: str, top_k: int = 5) -> None:
    results = index.search(query, top_k=top_k)
    print(f"\nSearch Results for: '{query}'")
    print("-" * 60)
    if not results:
        print("No matching study notes found.")
        return
    for rank, res in enumerate(results, start=1):
        print(f"{rank}. {res.title} ({res.doc_id}) | Score: {res.score}")
        print(f"   Matched terms: {', '.join(res.matched_terms)}")
        print(f"   Snippet: {res.snippet}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Text Summarization & Knowledge Extraction Tool"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("sample_notes"),
        help="Path to a study note file or folder of .md/.txt notes",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("output"),
        help="Directory to write CSV, JSON, Excel, and Markdown outputs",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Run a single search query over the indexed notes",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive keyword search over indexed notes",
    )
    args = parser.parse_args()

    items, raw_texts = load_notes(args.input)
    if not items:
        print(f"No .md or .txt notes found at: {args.input}")
        return

    index = NotesSearchIndex()
    index.build_from_knowledge(items, raw_texts)

    summaries_df = KnowledgeExporter.summaries_dataframe(items)
    print("=== Structured Study Notes Summary (Pandas) ===")
    print(summaries_df[["doc_id", "title", "word_count", "top_keywords"]].to_string(index=False))

    print("\n=== Concise Takeaways ===")
    for item in items:
        print(f"\n[{item.title}]")
        for idx, tk in enumerate(item.key_takeaways, start=1):
            print(f"  {idx}. {tk}")

    exported = KnowledgeExporter.export_all(items, index, args.export_dir)
    print(f"\nExported {len(exported)} structured files to '{args.export_dir}':")
    for label, path in exported.items():
        print(f"  - {label}: {path}")

    if args.query:
        print_search_results(index, args.query)

    if args.interactive:
        print("\nInteractive Search Mode (type 'q' to quit)")
        while True:
            q = input("Search notes > ").strip()
            if q.lower() in {"q", "quit", "exit"}:
                break
            if q:
                print_search_results(index, q)


if __name__ == "__main__":
    main()
