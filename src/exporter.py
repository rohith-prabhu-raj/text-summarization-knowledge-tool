"""Pandas-based organization and structured export utilities for extracted study knowledge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .indexer import NotesSearchIndex
from .summarizer import DocumentKnowledge


class KnowledgeExporter:
    """Converts extracted knowledge and search index data into Pandas DataFrames and export files."""

    @staticmethod
    def summaries_dataframe(items: List[DocumentKnowledge]) -> pd.DataFrame:
        """Build a structured summary DataFrame with one row per study note."""
        rows = [
            {
                "doc_id": item.doc_id,
                "title": item.title,
                "word_count": item.word_count,
                "sentence_count": item.sentence_count,
                "topics": "; ".join(item.topics),
                "top_keywords": ", ".join(f"{kw} ({cnt})" for kw, cnt in item.top_keywords[:5]),
                "concise_summary": item.summary_text,
            }
            for item in items
        ]
        return pd.DataFrame(rows)

    @staticmethod
    def takeaways_dataframe(items: List[DocumentKnowledge]) -> pd.DataFrame:
        """Build a normalized DataFrame listing every extracted takeaway."""
        rows: List[Dict[str, object]] = []
        for item in items:
            for idx, takeaway in enumerate(item.key_takeaways, start=1):
                rows.append(
                    {
                        "doc_id": item.doc_id,
                        "title": item.title,
                        "takeaway_no": idx,
                        "takeaway": takeaway,
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def definitions_dataframe(items: List[DocumentKnowledge]) -> pd.DataFrame:
        """Build a glossary DataFrame of extracted technical terms and definitions."""
        rows: List[Dict[str, object]] = []
        for item in items:
            for term, definition in item.definitions:
                rows.append(
                    {
                        "doc_id": item.doc_id,
                        "title": item.title,
                        "term": term,
                        "definition": definition,
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def index_dataframe(index: NotesSearchIndex, top_n: int = 30) -> pd.DataFrame:
        """Return a DataFrame summarizing the inverted text index."""
        return pd.DataFrame(index.vocabulary_summary(top_n=top_n))

    @classmethod
    def export_all(
        cls,
        items: List[DocumentKnowledge],
        index: NotesSearchIndex,
        output_dir: Path,
    ) -> Dict[str, Path]:
        """Export structured CSV, JSON, Excel workbook, and Markdown study guide."""
        output_dir.mkdir(parents=True, exist_ok=True)

        summaries_df = cls.summaries_dataframe(items)
        takeaways_df = cls.takeaways_dataframe(items)
        definitions_df = cls.definitions_dataframe(items)
        index_df = cls.index_dataframe(index)

        paths: Dict[str, Path] = {}

        summaries_csv = output_dir / "study_summaries.csv"
        summaries_df.to_csv(summaries_csv, index=False)
        paths["summaries_csv"] = summaries_csv

        takeaways_csv = output_dir / "key_takeaways.csv"
        takeaways_df.to_csv(takeaways_csv, index=False)
        paths["takeaways_csv"] = takeaways_csv

        definitions_csv = output_dir / "extracted_definitions.csv"
        definitions_df.to_csv(definitions_csv, index=False)
        paths["definitions_csv"] = definitions_csv

        index_csv = output_dir / "search_index_terms.csv"
        index_df.to_csv(index_csv, index=False)
        paths["index_csv"] = index_csv

        json_path = output_dir / "knowledge_bundle.json"
        payload = {
            "summaries": summaries_df.to_dict(orient="records"),
            "takeaways": takeaways_df.to_dict(orient="records"),
            "definitions": definitions_df.to_dict(orient="records"),
            "index_terms": index_df.to_dict(orient="records"),
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        paths["json"] = json_path

        excel_path = output_dir / "study_knowledge_report.xlsx"
        with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
            summaries_df.to_excel(writer, sheet_name="Summaries", index=False)
            takeaways_df.to_excel(writer, sheet_name="Takeaways", index=False)
            definitions_df.to_excel(writer, sheet_name="Definitions", index=False)
            index_df.to_excel(writer, sheet_name="SearchIndex", index=False)
        paths["excel"] = excel_path

        md_path = output_dir / "study_guide.md"
        md_lines: List[str] = ["# Extracted Study Notes & Knowledge Guide\n"]
        for item in items:
            md_lines.append(f"## {item.title} (`{item.doc_id}`)")
            md_lines.append(f"- **Words**: {item.word_count} | **Sentences**: {item.sentence_count}")
            if item.top_keywords:
                kw_str = ", ".join(f"`{kw}` ({cnt})" for kw, cnt in item.top_keywords[:6])
                md_lines.append(f"- **Top Keywords**: {kw_str}")
            md_lines.append(f"\n**Concise Summary:** {item.summary_text}\n")
            if item.key_takeaways:
                md_lines.append("**Key Takeaways:**")
                for tk in item.key_takeaways:
                    md_lines.append(f"- {tk}")
            if item.definitions:
                md_lines.append("\n**Extracted Terms & Definitions:**")
                for term, defn in item.definitions:
                    md_lines.append(f"- **{term}**: {defn}")
            md_lines.append("")
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        paths["markdown"] = md_path

        return paths
