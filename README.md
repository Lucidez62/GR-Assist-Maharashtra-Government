# GR-Assist: Adaptive Hybrid RAG for Maharashtra Government Resolutions

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)](https://www.trychroma.com/)
[![RAGAS Evaluated](https://img.shields.io/badge/RAGAS%20Faithfulness-0.908-2EA44F)](https://docs.ragas.io/)

**GR-Assist** is a citation-grounded Retrieval-Augmented Generation (RAG) research assistant built over **5,731 Maharashtra Home Department Government Resolutions (GRs)** (**43,819 indexed chunks**).

Designed to handle dense administrative jargon, domain abbreviations (e.g., *SR PI*, *ACP*, *DySP*, *Raushu*), and exact GR identifiers, the system combines **Hybrid Retrieval (BM25 + Dense Vector Search)**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Reranking**, a **LangGraph conditional Multi-Query fallback**, and **RAGAS evaluation**—served through an interactive FastAPI web interface with optional live news enrichment via **Tavily**.

---

## System Architecture (LangGraph Workflow)

The pipeline is orchestrated as a deterministic, observable `StateGraph` (`src/graph.py`) with confidence-gated conditional routing and a keep-best guardrail:

```mermaid
flowchart TD
    START([User Query via FastAPI / Web UI]) --> RET

    RET["<b>Node 1: retrieve</b><br/>BM25 Lexical + BGE-small Dense Search<br/>Reciprocal Rank Fusion (RRF) + Exact GR Boost<br/>MS-Marco Cross-Encoder + Neighbor Stitch (+2)"]
    RET --> GATE{"<b>Conditional Edge: _route_after_retrieve</b><br/>Empty results OR Conf &lt; 45%<br/>OR (BM25 &lt; 2.0 &amp; Conf &lt; 65%)?"}

    GATE -- "Yes (Low Confidence / Weak Keywords)" --> FB["<b>Node 2: multi_query_fallback</b><br/>Abbreviation &amp; Synonym Expansion (gpt-oss-20b)<br/>Pooled Hybrid RRF (Max 2 chunks/doc, Pool=20)<br/>Rerank on Expanded Query + Keep-Best Guardrail"]
    GATE -- "No (High Confidence Fast Path)" --> GEN

    FB --> GEN["<b>Node 3: generate</b><br/>Citation-Grounded Synthesis<br/>(openai/gpt-oss-120b via Groq)"]
    GEN --> CITE["<b>Node 4: cite</b><br/>Multi-Format Citation Counter<br/>Sigmoid Confidence Calibration &amp; Telemetry"]
    CITE --> ENDNODE([JSON Response + Graph Trace + Optional Tavily News])

    classDef io fill:#f1f5f9,stroke:#475569,stroke-width:1.5px,color:#0f172a;
    classDef node fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef decision fill:#fefce8,stroke:#ca8a04,stroke-width:1.5px,color:#713f12;
    classDef fallback fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12;

    class START,ENDNODE io;
    class RET,GEN,CITE node;
    class GATE decision;
    class FB fallback;
```

---

## Model & Component Stack

| Layer | Technology / Model | Role in Pipeline |
| :--- | :--- | :--- |
| **Orchestration** | `langgraph` (`StateGraph`) | Stateful graph execution, conditional fallback routing, and step-level trace telemetry |
| **Dense Embeddings** | `BAAI/bge-small-en-v1.5` | 384-dim semantic embeddings stored in persistent `ChromaDB` (43,819 chunks) |
| **Lexical Search** | `rank_bm25` (`BM25Okapi`) | Exact keyword, officer name, and GR number matching |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Pairwise semantic relevance scoring and logit-to-confidence calibration |
| **Primary Generator** | `openai/gpt-oss-120b` (Groq API) | Low-latency, grounded answer synthesis with strict inline `[Source N]` citations |
| **Query Rewriter** | `openai/gpt-oss-20b` (Groq API) | Domain-aware abbreviation expansion (`SR PI`, `ACP`, `DCP`, `Raushu`) for fallback queries |
| **Live News Add-on** | `tavily-python` (`topic="news"`) | Optional UI-toggled recent news lookup, strictly isolated from official GR citations |
| **Backend & UI** | `FastAPI` + `Uvicorn` + Vanilla JS | REST API (`/api/query`, `/api/stats`) and interactive research dashboard |

---

## Evaluation & Benchmarks

The retrieval and generation pipeline was benchmarked across progressive architectural stages (`src/evaluate.py`) and end-to-end LLM-as-a-Judge evaluation (`src/evaluate_ragas.py`):

### End-to-End RAGAS Metrics
| Metric | Score | What It Measures |
| :--- | :---: | :--- |
| **Faithfulness** | **0.9078** | Claims in the generated answer are directly supported by retrieved GR excerpts |
| **Answer Relevancy** | **0.8641** | Generated responses directly and completely address the user query |

### Key Retrieval Engineering Decisions
* **Hybrid RRF + Exact GR ID Boost:** Combines semantic recall (`BGE-small`) with exact administrative code matching (`BM25`), boosting exact GR number hits so official file references surface first.
* **Pre-Rerank Document Diversity Cap:** During Multi-Query fallback, candidate chunks are capped at **2 chunks per GR** within a **20-chunk reranking pool**, preventing long policy circulars from starving shorter posting/transfer orders before Cross-Encoder scoring.
* **Expanded-Query Reranking & Keep-Best Guardrail:** Reranks fallback candidates against the abbreviation-expanded query rather than raw shorthand, and adopts fallback results **only** if the top Cross-Encoder score strictly beats primary retrieval.
* **Neighbor-Chunk Stitching (`+2`):** Automatically merges adjacent chunks from the same GR document to preserve multi-paragraph tables, officer lists, and financial approvals.
* **Decoupled Live News (`Tavily`):** Controlled via an explicit **Include Recent News** UI toggle; renders external news in a separate card without contaminating the official GR context window.

---

## Project Structure

```text
GR-Assist-Maharashtra-Government/
├── src/
│   ├── config.py             # Paths, model identifiers, chunking & retrieval hyperparameters
│   ├── ingest.py             # GR text parsing, metadata extraction (GR No., date, year) & indexing
│   ├── query.py              # HybridRetriever (BM25 + Chroma RRF + Cross-Encoder) & RAGPipeline
│   ├── graph.py              # LangGraph StateGraph orchestrator, conditional routing & citation parser
│   ├── news.py               # Decoupled Tavily live news integration (time_range="month")
│   ├── api.py                # FastAPI endpoints (/api/query, /api/stats) & static file serving
│   ├── evaluate.py           # Retrieval ablation benchmarks (Baseline vs. Rerank vs. Multi-Query)
│   ├── evaluate_ragas.py     # RAGAS Faithfulness & Answer Relevancy evaluation suite
│   └── utils.py              # Shared text normalization and metadata helpers
├── static/
│   └── index.html            # Web UI with year filter, top-k selector, trace badges & Tavily card
├── eval_dataset.json         # Ground-truth evaluation queries and expected GR document IDs
├── eval_results_*.json       # Saved benchmark outputs across pipeline stages
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── README.md
```

---

## Quickstart & Local Setup

### 1. Clone & Create Virtual Environment
```bash
git clone [https://github.com/Lucidez62/GR-Assist-Maharashtra-Government.git](https://github.com/Lucidez62/GR-Assist-Maharashtra-Government.git)
cd GR-Assist-Maharashtra-Government

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TAVILY_API_KEY=tvly-your_tavily_api_key_here
```

### 3. Ingest GR Corpus (First-Time Index Build)
Place the raw Maharashtra GR text corpus in your configured data directory (`src/config.py`) and build the persistent ChromaDB + BM25 index:
```bash
python -m src.ingest
```

### 4. Launch the Web Application
```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to query GRs, filter by year (`2018–2026`), inspect LangGraph execution traces and confidence scores, or toggle **Include Recent News**.

### 5. Run Evaluation Suites
```bash
# Retrieval ablation benchmark
python -m src.evaluate

# End-to-end RAGAS evaluation (Faithfulness & Answer Relevancy)
python -m src.evaluate_ragas
```

---

## API Reference

### `POST /api/query`
Runs the compiled LangGraph workflow and returns a grounded answer, cited GR metadata, execution telemetry, and optional news results.

**Request Body:**
```json
{
  "query": "PI to ACP promotion orders",
  "top_k": 5,
  "year": 2024,
  "include_news": false
}
```

**Response Highlights:**
* `answer`: Markdown-formatted, citation-grounded response (`[Source 1]`, `[Source 2]`).
* `sources`: Ranked GR documents with `gr_number`, `date`, `file_name`, `chunks`, and calibrated `confidence_pct`.
* `metrics`: `confidence_label`, `retrieval_ms`, `generation_ms`, `citations_used`, `pipeline_mode`, `fallback_triggered`, and `graph_trace`.
* `news`: Recent news articles via Tavily when `include_news` is `true` (empty list otherwise).