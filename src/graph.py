"""LangGraph StateGraph orchestrator for GR-Assist Adaptive Hybrid RAG."""

import re
import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src import config
from src.query import RAGPipeline


class RAGState(TypedDict, total=False):
    query: str
    top_k: int
    year_filter: Optional[int]
    use_reranker: bool
    enable_fallback: bool
    contexts: List[Dict[str, Any]]
    top_conf: float
    top_bm25: float
    fallback_triggered: bool
    fallback_adopted: bool
    expanded_queries: List[str]
    answer: str
    retrieval_ms: float
    generation_ms: float
    metrics: Dict[str, Any]
    sources: List[Dict[str, Any]]
    trace: List[str]


class GRAssistGraph:
    """Wraps RAGPipeline inside a traceable LangGraph StateGraph."""

    def __init__(self, rag: Optional[RAGPipeline] = None) -> None:
        self.rag = rag or RAGPipeline()
        self.retriever = self.rag.retriever
        self.llm = self.rag.llm
        self.app = self._build_graph()

    def _node_retrieve(self, state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        use_reranker = state.get("use_reranker", True)
        contexts = self.rag.retriever.retrieve(
            query=state["query"],
            top_k=state.get("top_k", config.DEFAULT_TOP_K),
            year_filter=state.get("year_filter"),
            use_reranker=use_reranker,
        )
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        top_conf = (
            self.rag._logit_to_pct(contexts[0]["score"], is_reranked=use_reranker)
            if contexts
            else 0.0
        )
        top_bm25 = float(getattr(self.rag.retriever, "last_top_bm25", 0.0))

        return {
            "contexts": contexts,
            "top_conf": top_conf,
            "top_bm25": top_bm25,
            "retrieval_ms": ret_ms,
            "fallback_triggered": False,
            "fallback_adopted": False,
            "expanded_queries": [],
            "trace": state.get("trace", []) + ["retrieve"],
        }

    def _route_after_retrieve(self, state: RAGState) -> str:
        if not state.get("enable_fallback", True):
            return "generate"
        contexts = state.get("contexts", [])
        top_conf = state.get("top_conf", 0.0)
        top_bm25 = state.get("top_bm25", 0.0)
        if (not contexts) or (top_conf < 45.0) or (top_bm25 < 2.0 and top_conf < 65.0):
            return "multi_query_fallback"
        return "generate"

    def _node_multi_query_fallback(self, state: RAGState) -> RAGState:
        t0 = time.perf_counter()
        query = state["query"]
        primary = state.get("contexts", [])
        use_reranker = state.get("use_reranker", True)

        variations = self.rag._generate_query_variations(query)
        if not variations:
            return {
                "trace": state.get("trace", []) + ["multi_query_fallback(skipped)"],
            }

        fb_contexts = self.rag.retriever.retrieve_multi(
            queries=[query] + variations,
            original_query=query,
            top_k=state.get("top_k", config.DEFAULT_TOP_K),
            year_filter=state.get("year_filter"),
            use_reranker=use_reranker,
        )
        extra_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        adopted = bool(fb_contexts and (not primary or fb_contexts[0]["score"] > primary[0]["score"]))
        chosen = fb_contexts if adopted else primary
        new_conf = (
            self.rag._logit_to_pct(chosen[0]["score"], is_reranked=use_reranker)
            if chosen
            else 0.0
        )

        return {
            "contexts": chosen,
            "top_conf": new_conf,
            "retrieval_ms": round(state.get("retrieval_ms", 0.0) + extra_ms, 1),
            "fallback_triggered": True,
            "fallback_adopted": adopted,
            "expanded_queries": variations,
            "trace": state.get("trace", []) + ["multi_query_fallback"],
        }

    def _node_generate(self, state: RAGState) -> RAGState:
        contexts = state.get("contexts", [])
        if not contexts:
            return {
                "answer": "No relevant Government Resolutions were found for your query.",
                "generation_ms": 0.0,
                "trace": state.get("trace", []) + ["generate"],
            }
        prompt = self.rag._build_prompt(state["query"], contexts)
        t0 = time.perf_counter()
        answer = self.rag.llm.generate(prompt)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "answer": answer,
            "generation_ms": gen_ms,
            "trace": state.get("trace", []) + ["generate"],
        }

    @staticmethod
    def _count_cited_sources(answer: str, contexts: List[Dict[str, Any]]) -> int:
        cited_indices = set()
        for grp in re.findall(r"[\[\(?]Sources?\s+([0-9,\s&and-]+)[\]\)?]", answer, flags=re.IGNORECASE):
            for num in re.findall(r"\d+", grp):
                idx = int(num)
                if 1 <= idx <= len(contexts):
                    cited_indices.add(idx)
        for num in re.findall(r"\[(\d+)\]", answer):
            idx = int(num)
            if 1 <= idx <= len(contexts):
                cited_indices.add(idx)
        norm_ans = re.sub(r"[^a-z0-9]", "", answer.lower())
        for idx, c in enumerate(contexts, start=1):
            meta = c.get("metadata", {})
            doc_id = str(meta.get("document_id", "")).lower()
            gr_no = re.sub(r"[^a-z0-9]", "", str(meta.get("gr_number", "")).lower())
            if (doc_id and doc_id in answer.lower()) or (len(gr_no) >= 8 and gr_no in norm_ans):
                cited_indices.add(idx)
        return len(cited_indices)

    def _node_cite(self, state: RAGState) -> RAGState:
        contexts = state.get("contexts", [])
        answer = state.get("answer", "")
        use_reranker = state.get("use_reranker", True)
        top_conf = state.get("top_conf", 0.0)
        citations_used = self._count_cited_sources(answer, contexts)
        ret_ms = state.get("retrieval_ms", 0.0)
        gen_ms = state.get("generation_ms", 0.0)
        trace = state.get("trace", []) + ["cite"]

        if top_conf >= 75.0:
            conf_label = "High"
        elif top_conf >= 45.0:
            conf_label = "Medium"
        else:
            conf_label = "Low"

        sources = [
            {
                "index": idx,
                "document_id": c["metadata"].get("document_id", ""),
                "file_name": c["metadata"].get("file_name", ""),
                "gr_number": c["metadata"].get("gr_number", "N/A"),
                "date": c["metadata"].get("date", "N/A"),
                "year": c["metadata"].get("year", "N/A"),
                "chunks": c.get("chunks", ""),
                "score": c.get("score", 0.0),
                "confidence_pct": self.rag._logit_to_pct(c.get("score", 0.0), is_reranked=use_reranker),
                "snippet": c["text"][:400],
            }
            for idx, c in enumerate(contexts, start=1)
        ]

        metrics = {
            "confidence_pct": round(top_conf, 1),
            "confidence_label": conf_label,
            "retrieval_ms": ret_ms,
            "generation_ms": gen_ms,
            "total_ms": round(ret_ms + gen_ms, 1),
            "citations_used": citations_used,
            "sources_retrieved": len(contexts),
            "pipeline_mode": (
                "LangGraph (Multi-Query Fallback)"
                if state.get("fallback_adopted")
                else ("LangGraph (Hybrid RRF + Reranker)" if use_reranker else "LangGraph (Hybrid RRF)")
            ),
            "fallback_triggered": state.get("fallback_triggered", False),
            "fallback_adopted": state.get("fallback_adopted", False),
            "expanded_queries": state.get("expanded_queries", []),
            "graph_trace": " -> ".join(trace),
        }

        return {"sources": sources, "metrics": metrics, "trace": trace}

    def _build_graph(self):
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("multi_query_fallback", self._node_multi_query_fallback)
        builder.add_node("generate", self._node_generate)
        builder.add_node("cite", self._node_cite)

        builder.add_edge(START, "retrieve")
        builder.add_conditional_edges(
            "retrieve",
            self._route_after_retrieve,
            {
                "multi_query_fallback": "multi_query_fallback",
                "generate": "generate",
            },
        )
        builder.add_edge("multi_query_fallback", "generate")
        builder.add_edge("generate", "cite")
        builder.add_edge("cite", END)
        return builder.compile()

    def ask(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        year_filter: Optional[int] = None,
        use_reranker: bool = True,
        enable_fallback: bool = True,
    ) -> Dict[str, Any]:
        final_state = self.app.invoke(
            {
                "query": query,
                "top_k": top_k,
                "year_filter": year_filter,
                "use_reranker": use_reranker,
                "enable_fallback": enable_fallback,
                "trace": [],
            }
        )
        return {
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "metrics": final_state["metrics"],
        }
