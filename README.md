# RAG AI Assistant

A focused, transparent **Retrieval-Augmented Generation (RAG)** web application for ingesting PDFs, retrieving relevant chunks, and generating strictly grounded answers with citations. Built with Python, FastAPI, SQLite, ChromaDB, and Streamlit.

---

## How It Works

```mermaid
flowchart TD
    subgraph Add["Step 1: Add Your PDF  (Streamlit + FastAPI)"]
        direction LR
        U(["Upload a PDF (Streamlit)"]) --> R["Read text from every page (PyMuPDF)"]
        R --> T{"Readable text found?"}
        T -- "No" --> NO_TXT["Ask for another PDF (HTTP 422)"]
        T -- "Yes" --> C["Split into overlapping pieces (Chunker, 512w / 64w)"]
        C --> EM["Add context & turn into numbers (Contextualizer + Gemini Embed)"]
        EM --> LIB[("Searchable library (ChromaDB + SQLite FTS5)")]
    end

    subgraph Ask["Step 2: Ask a Question  (FastAPI)"]
        direction LR
        Q(["Ask a question (Streamlit Chat)"]) --> EX["Rewrite & expand question (Query Expansion)"]
        EX --> QE["Turn queries into numbers (Gemini Embed Batch)"]
        QE --> F["Hybrid match: meaning + keywords (ChromaDB + BM25 RRF)"]
        F --> RK["Re-order best matches (OpenRouter Rerank API)"]
        RK --> M{"Good matches found?"}
        M -- "No" --> SAFE["Say not found, no guessing (Threshold Guard)"]
        M -- "Yes" --> AI["AI reads only those pieces (OpenRouter Qwen 2.5 72B)"]
        AI --> ANS(["Answer with quotes & page numbers (Citations)"])
    end

    LIB --> F
```

---

## Key Features

*   **Hardened PDF Ingestion**: Validates `.pdf` extension (case-insensitive), `%PDF-` magic bytes, and upload size (`MAX_UPLOAD_MB`); stores files under UUID names to prevent path traversal and cross-session overwrites; rejects empty/scanned PDFs; rolls back ChromaDB vectors if the SQLite commit fails.
*   **Cross-Page Sentence-Aware Chunking**: Splits PDFs continuously across page boundaries while recording `page_start` and `page_end` metadata for every chunk, splitting oversized sentences safely.
*   **Async Gemini Embeddings**: Uses Google `gemini-embedding-001` (384-d) via async `httpx` with the `x-goog-api-key` header (no key in URLs) and retry/backoff including HTTP `429`.
*   **Persistent Local Library**: Designed for single-user local use—uploaded PDFs stay in your library across browser refreshes and restarts, with optional `document_ids` filtering to scope queries to specific files.
*   **Contextual Retrieval & Hybrid Search**: Prepends an LLM-generated 1–2 sentence context header to each chunk before indexing (`CONTEXTUAL_RETRIEVAL_ENABLED=true`), and fuses dense ChromaDB search with built-in **SQLite FTS5 BM25** lexical search via **Reciprocal Rank Fusion (RRF)**—catching both meaning and exact acronyms/IDs/names. Existing uncontextualized PDFs can be upgraded via `POST /documents/{id}/reindex` or the sidebar `Re-index` button.
*   **Query Expansion**: Rewrites conversational follow-ups into a standalone query and generates diverse search variants, batch-embedded in a single Gemini `embed_batch()` call before hybrid retrieval and reranking.
*   **Two-Stage Retrieval with Reranking**: Recalls a wider candidate pool (`RERANK_CANDIDATES=20`), then re-scores pairs with **OpenRouter's Rerank API** (`cohere/rerank-5-fast` by default, or `nvidia/nemotron-3.5-rerank-8b:free` for zero cost) using your existing `OPENROUTER_API_KEY`, falling back gracefully on transient API errors.
*   **Grounded Generation & Refusal Guard**: Answers strictly from retrieved chunks with inline `[1]`, `[2]` citations and bounded conversation history. If no chunks pass the similarity threshold (`min_score`), it skips the LLM call and returns a clear insufficient-context response.
*   **Inspectable RAG Chat UI**: Single Streamlit chat workspace with sidebar ingestion, knowledge-base management, document scope filter, `Top-K` / `Min Similarity` controls, escaped source excerpts, and an optional per-answer **Pipeline Trace** (chunk counts, context chars, embed/retrieve/generate latency, model).
*   **LLM Provider Layer**: Defaults to **OpenRouter Qwen 2.5 72B (`qwen/qwen-2.5-72b-instruct`)**, with optional backend support for `gemini`, `qwen`, `groq`, and `ollama` via `.env` or `X-LLM-Provider` / `X-LLM-Model` headers.

---

## Tech Stack

*   **Frontend**: Streamlit (single RAG chat interface)
*   **Backend**: FastAPI, Uvicorn, Pydantic v2, async `httpx`
*   **Database**: SQLAlchemy (async), SQLite (`aiosqlite`)
*   **Vector Store**: ChromaDB (`document_chunks` collection, cosine similarity)
*   **Embeddings**: Google `gemini-embedding-001` (384-d)
*   **PDF Parser**: PyMuPDF (`fitz`)

---

## Local Setup

### 1. Prerequisites
*   Python 3.10+

### 2. Installation
```bash
git clone https://github.com/omraj9545/Rag-AI-Assistant.git
cd Rag-AI-Assistant

python -m venv venv
# Windows
venv\Scripts\activate

# Runtime dependencies
pip install -r requirements.txt

# Or runtime + test dependencies (pytest, pytest-asyncio)
pip install -r requirements-dev.txt
```

### 3. Environment Variables
Create a `.env` file in the repository root:

```ini
LLM_PROVIDER=openrouter
LLM_MODEL=qwen/qwen-2.5-72b-instruct
OLLAMA_HOST=http://localhost:11434

CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION=document_chunks
UPLOAD_DIR=./uploads
DATABASE_URL=sqlite+aiosqlite:///./papers.db

CHUNK_SIZE=512
CHUNK_OVERLAP=64
MAX_UPLOAD_MB=25
MAX_CONTEXT_CHARS=12000
CONTEXTUAL_RETRIEVAL_ENABLED=true
CONTEXTUAL_CONCURRENCY=4
HYBRID_SEARCH_ENABLED=true
RRF_K=60
DENSE_WEIGHT=0.6
BM25_WEIGHT=0.4
QUERY_EXPANSION_ENABLED=true
QUERY_EXPANSION_COUNT=3
RERANK_ENABLED=true
RERANK_MODEL=cohere/rerank-5-fast   # Free option: nvidia/nemotron-3.5-rerank-8b:free
RERANK_CANDIDATES=20
RERANK_FALLBACK_ON_ERROR=true
ALLOWED_ORIGINS=http://127.0.0.1:8501,http://localhost:8501

# API Keys
OPENROUTER_API_KEY=your_openrouter_api_key
GEMINI_API_KEY=your_gemini_api_key   # Required for Gemini Embedding API
# GROQ_API_KEY=your_groq_api_key
# QWEN_API_KEY=your_qwen_api_key
```

Optionally set `API_URL` before launching Streamlit if the backend runs on another host/port (defaults to `http://127.0.0.1:8000`).

### 4. Running the Application
Using `python -m` ensures commands work reliably even if the virtual environment folder is moved:

*   **Terminal 1 — FastAPI Backend** (`http://127.0.0.1:8000`, docs at `/docs`):
    ```powershell
    venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
    ```
*   **Terminal 2 — Streamlit Frontend** (`http://127.0.0.1:8501`):
    ```powershell
    venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
    ```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check (`status`, `version`) |
| `POST` | `/documents/upload` | Upload, validate, chunk, embed, and index a PDF |
| `GET` | `/documents/` | List all indexed documents |
| `GET` | `/documents/{document_id}` | Get document metadata (without internal `file_path`) |
| `POST` | `/documents/{document_id}/reindex` | Re-chunk, contextualize, and re-index an existing PDF |
| `DELETE` | `/documents/{document_id}` | Delete a document's PDF, ChromaDB vectors, FTS5, and SQLite rows |
| `POST` | `/rag/query` | Expand → Hybrid RRF → Rerank → Generate (`question`, optional `document_ids`, `top_k`, `min_score`, `use_hybrid`, `use_query_expansion`, `use_rerank`, `candidate_k`, `history`) |

---

## Project Structure

```text
├── app/
│   ├── main.py              # FastAPI app, CORS, upstream error handler, routers
│   ├── config.py            # Pydantic v2 settings from .env
│   ├── database.py          # Async SQLite engine (with foreign keys enabled)
│   ├── models.py            # ORM models: Document, Chunk
│   ├── schemas.py           # Typed Pydantic request/response schemas
│   ├── routers/
│   │   ├── documents.py     # PDF upload, list, get, delete
│   │   └── rag.py           # POST /rag/query endpoint
│   ├── services/
│   │   ├── ingestion.py     # Parse → chunk → contextualize → embed → store (+ reindex)
│   │   ├── contextualizer.py # LLM 1–2 sentence chunk context headers
│   │   ├── embeddings.py    # Async Gemini Embedding API client
│   │   ├── vector_store.py  # ChromaDB persistence & scoped cosine search
│   │   ├── lexical_store.py # Built-in SQLite FTS5 BM25 keyword search
│   │   ├── query_expander.py # Follow-up rewriting + multi-query variant generator
│   │   ├── retriever.py     # Query expansion + hybrid RRF + rerank + threshold
│   │   ├── reranker.py      # Async OpenRouter Rerank API client
│   │   ├── rag.py           # Prompt assembly, context budget, generation, trace
│   │   └── llm.py           # Async LLM client with shared retry/backoff
│   └── utils/
│       ├── chunker.py       # Cross-page sentence-aware chunking
│       └── metadata.py      # PDF title/author/page-count extraction
├── tests/
│   ├── conftest.py          # Isolated tmp_path DB/Chroma/uploads + mocked APIs
│   ├── test_chunker.py      # Chunking & page-tracking unit tests
│   ├── test_ingestion.py    # Validation, sanitization, isolation & cleanup tests
│   ├── test_rag_pipeline.py # End-to-end RAG, thresholding, header & LLM tests
│   ├── test_reranker.py     # Rerank reordering, fallback, threshold & key tests
│   └── test_contextual_rag.py # Contextualizer, FTS5 BM25, RRF, expansion & reindex
├── streamlit_app.py         # Single classic RAG chat UI
├── requirements.txt         # Runtime dependencies
└── requirements-dev.txt     # Runtime + pytest dependencies
```

---
