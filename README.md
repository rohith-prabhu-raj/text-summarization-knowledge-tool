# Automated Text Summarization & Knowledge Extraction Tool

A Python text-processing and NLP tool built to extract concise takeaways from technical study notes, index study material for fast keyword search and retrieval, and organize extracted knowledge into structured Pandas DataFrames and exportable study sheets.

## Features

- **Extractive Summarization & Takeaway Extraction**: Uses TF-IDF sentence scoring, position weighting, and heading/definition cues to extract high-signal summaries from `.txt` and `.md` study notes.
- **Knowledge Extraction**: Identifies key technical terms, definitions (`is defined as`, `refers to`, `means`, etc.), and structured bullet takeaways.
- **Inverted Text Index & Search Engine**: Builds a term-to-document/section inverted index with TF-IDF ranking and snippet highlighting so study material is easy to search and retrieve.
- **Pandas Structured Output & Export**: Organizes document summaries, takeaways, key terms, and search index statistics into `pandas.DataFrame` tables and exports them to CSV, JSON, Excel (`.xlsx`), and Markdown.
- **CLI & Interactive Web UI**: Run directly from the terminal (`main.py`) or launch the Streamlit dashboard (`app.py`).

## Project Structure

```text
text-summarization-knowledge-tool/
├── src/
│   ├── __init__.py
│   ├── nlp_utils.py     # Tokenization, sentence splitting, stopwords, TF-IDF & definition extraction
│   ├── summarizer.py    # StudyNotesSummarizer & DocumentKnowledge models
│   ├── indexer.py       # Inverted index and TF-IDF search/retrieval engine
│   └── exporter.py      # Pandas DataFrame organization & CSV/JSON/Excel/Markdown exporters
├── sample_notes/
│   ├── dbms_normalization.md
│   ├── oop_python_notes.md
│   └── nlp_basics.md
├── tests/
│   └── test_tool.py
├── main.py              # CLI pipeline & interactive search
├── app.py               # Streamlit UI
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Summarize sample notes, export structured outputs, and run a search query
python main.py --input sample_notes --export-dir output --query "normalization primary key"

# Interactive search mode over indexed study notes
python main.py --input sample_notes --interactive

# Launch Streamlit UI
streamlit run app.py

# Run tests
pytest -v
```
