# CampusHelp AI — Project Vectorforge (RAG)

**Demo Video:** [Watch the CampusHelp AI Demo](https://drive.google.com/file/d/1wVkfZksVdDGjSKLG60qsDXqIuwEmET1A/view?usp=sharing)

A Retrieval-Augmented Generation (RAG) web application that answers student questions strictly from the NITK Surathkal Academic & Hostel Rulebook, comparing **No RAG (Vanilla LLM)**, **Keyword Search (BM25)**, **Semantic Search (ChromaDB + `all-MiniLM-L6-v2`)**, and **Hybrid Search (Reciprocal Rank Fusion)** live.

## Project Structure
- `campus_handbook.txt` — Knowledge base extracted from the NITK Academic & Hostel Rulebook.
- `retriever.py` — Chunks the handbook (99 chunks, `chunk_size=500`, `chunk_overlap=50`), builds BM25 + ChromaDB indexes, and implements `keyword_search`, `semantic_search`, and `hybrid_search` (RRF).
- `backend.py` — FastAPI server exposing `POST /ask` with a grounded prompt and Chunk ID citations.
- `app.py` — Streamlit + `streamlit-shadcn-ui` chat interface with live mode switching and *"View Retrieved Sources"*.
- `lab_log.md` — Stage 2 retrieval comparison, Stage 4 stress-test analysis, and reading reflection.
- `requirements.txt` — Python dependencies.

## Quick Start

1. **Install dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. **Start the FastAPI backend (Terminal 1):**
   ```bash
   export GROQ_API_KEY="your_groq_api_key"
   .venv/bin/uvicorn backend:app --reload
   ```

3. **Start the Streamlit frontend (Terminal 2):**
   ```bash
   .venv/bin/streamlit run app.py
   ```
