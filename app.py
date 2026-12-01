"""Streamlit UI for Automated Text Summarization & Knowledge Extraction Tool."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.exporter import KnowledgeExporter
from src.indexer import NotesSearchIndex
from src.summarizer import DocumentKnowledge, StudyNotesSummarizer


st.set_page_config(
    page_title="Study Notes Summarizer & Knowledge Extractor",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Automated Text Summarization & Knowledge Extraction Tool")
st.caption(
    "Extract concise takeaways, index technical study notes for fast search, "
    "and organize outputs with Pandas & basic NLP."
)

with st.sidebar:
    st.header("Processing Settings")
    max_summary = st.slider("Summary Sentences per Note", 1, 6, 3)
    max_takeaways = st.slider("Key Takeaways per Note", 2, 10, 5)
    source_mode = st.radio("Note Source", ["Built-in Sample Notes", "Paste Custom Notes"])

summarizer = StudyNotesSummarizer(
    max_summary_sentences=max_summary,
    max_takeaways=max_takeaways,
)

items: list[DocumentKnowledge] = []
raw_texts: dict[str, str] = {}

if source_mode == "Built-in Sample Notes":
    notes_dir = Path(__file__).parent / "sample_notes"
    for path in sorted(notes_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8")
            doc = summarizer.summarize_text(text, doc_id=path.stem, source_path=str(path))
            items.append(doc)
            raw_texts[doc.doc_id] = text
else:
    custom_title = st.text_input("Study Note Title", value="Custom Technical Notes")
    custom_text = st.text_area(
        "Paste technical study notes here:",
        height=220,
        value=(
            "# Database Indexing\n"
            "Database indexing refers to a data structure technique used to quickly locate rows without scanning every row.\n"
            "B-Tree indexing is the default index structure in most relational databases.\n"
            "An index speeds up SELECT queries, though it adds slight overhead to INSERT and UPDATE operations."
        ),
    )
    if custom_text.strip():
        doc = summarizer.summarize_text(custom_text, doc_id="custom_note", title=custom_title)
        items.append(doc)
        raw_texts[doc.doc_id] = custom_text

if items:
    index = NotesSearchIndex()
    index.build_from_knowledge(items, raw_texts)

    tab_summary, tab_tables, tab_search = st.tabs(
        ["📝 Summaries & Takeaways", "📊 Pandas DataFrames", "🔎 Search & Retrieve"]
    )

    with tab_summary:
        for item in items:
            with st.expander(f"{item.title} ({item.word_count} words)", expanded=True):
                st.markdown(f"**Concise Summary:** {item.summary_text}")
                st.markdown("**Key Takeaways:**")
                for tk in item.key_takeaways:
                    st.markdown(f"- {tk}")
                if item.definitions:
                    st.markdown("**Extracted Terms & Definitions:**")
                    for term, defn in item.definitions:
                        st.markdown(f"- **{term}**: {defn}")

    with tab_tables:
        st.subheader("Document Summaries Table")
        summaries_df = KnowledgeExporter.summaries_dataframe(items)
        st.dataframe(summaries_df, use_container_width=True)

        st.subheader("Key Takeaways Table")
        takeaways_df = KnowledgeExporter.takeaways_dataframe(items)
        st.dataframe(takeaways_df, use_container_width=True)

        st.subheader("Extracted Definitions Table")
        defs_df = KnowledgeExporter.definitions_dataframe(items)
        st.dataframe(defs_df, use_container_width=True)

        st.subheader("Inverted Index Vocabulary")
        idx_df = KnowledgeExporter.index_dataframe(index)
        st.dataframe(idx_df, use_container_width=True)

        st.download_button(
            "Download Summaries CSV",
            data=summaries_df.to_csv(index=False).encode("utf-8"),
            file_name="study_summaries.csv",
            mime="text/csv",
        )

    with tab_search:
        query = st.text_input("Search indexed study material:", value="normalization primary key")
        if query.strip():
            results = index.search(query, top_k=5)
            if not results:
                st.warning("No matching sections found.")
            for res in results:
                st.markdown(f"### {res.title} (`score: {res.score}`)")
                st.caption(f"Matched terms: {', '.join(res.matched_terms)}")
                st.write(res.snippet)
