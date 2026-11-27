"""
FastAPI backend for the Maharashtra GR Legislative Research Assistant.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src import config
from src.graph import GRAssistGraph
from src.news import fetch_recent_news

rag_pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_pipeline
    rag_pipeline = GRAssistGraph()
    yield
    rag_pipeline = None


app = FastAPI(title="Maharashtra GR Legislative Research Assistant", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=config.DEFAULT_TOP_K, ge=1, le=15)
    include_news: bool = False
    year: Optional[int] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    metrics: Dict[str, Any] = {}


@app.get("/")
async def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(index_file)


@app.get("/api/stats")
async def get_stats():
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is still initializing.")
    metas = rag_pipeline.retriever.metadatas
    unique_docs = {m.get("document_id") for m in metas if m.get("document_id")}
    years = sorted({int(m["year"]) for m in metas if m.get("year")})
    return {
        "total_grs": len(unique_docs),
        "total_chunks": len(metas),
        "years": years,
        "model": config.LLM_MODEL,
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_grs(req: QueryRequest):
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is still initializing.")
    try:
        result = rag_pipeline.ask(
            query=req.query.strip(),
            top_k=req.top_k,
            year_filter=req.year,
        )
        news_items = fetch_recent_news(req.query.strip()) if req.include_news else []
        return QueryResponse(answer=result["answer"], sources=result["sources"], metrics=result.get("metrics", {}), news=news_items)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
