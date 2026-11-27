"""
Hybrid RAG Query Pipeline for Maharashtra Government General Resolutions (GRs).
Combines BM25 lexical search + ChromaDB dense vector search via Reciprocal Rank Fusion (RRF),
adjacent-chunk neighbor stitching for multi-page tables, and a metadata query router.
"""

from collections import Counter, defaultdict
import math
import re
import time
from typing import Any, Dict, List, Optional

import chromadb
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src import config
from src.utils import get_logger

logger = get_logger(__name__)

YEAR_PATTERN = re.compile(r"\b(20[1-2]\d)\b")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Alphanumeric tokenizer that normalizes spaced/slashed GR codes for BM25."""
    return TOKEN_PATTERN.findall(text.lower())


class HybridRetriever:
    """Hybrid BM25 + Dense Vector retriever with RRF, neighbor stitching, and metadata routing."""

    def __init__(self) -> None:
        logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)

        reranker_name = getattr(config, "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info(f"Loading cross-encoder reranker: {reranker_name}")
        self.reranker = CrossEncoder(reranker_name)

        logger.info(f"Connecting to ChromaDB at: {config.CHROMA_DB_DIR}")
        self.client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))
        self.collection = self.client.get_collection(config.COLLECTION_NAME)

        # Load corpus in paginated batches to avoid SQLite's max variable limit
        total_chunks = self.collection.count()
        batch_size = 5000
        self.ids: List[str] = []
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        logger.info(f"Loading {total_chunks} chunks from ChromaDB in batches of {batch_size}...")
        for offset in range(0, total_chunks, batch_size):
            batch = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            self.ids.extend(batch["ids"])
            self.documents.extend(batch["documents"])
            self.metadatas.extend(batch["metadatas"])

        self.id_to_idx: Dict[str, int] = {cid: i for i, cid in enumerate(self.ids)}
        self.doc_chunks: Dict[tuple[str, int], int] = {}
        for i, meta in enumerate(self.metadatas):
            doc_id = meta.get("document_id")
            c_idx = meta.get("chunk_index")
            if doc_id is not None and c_idx is not None:
                self.doc_chunks[(doc_id, int(c_idx))] = i

        logger.info(f"Building BM25 lexical index over {len(self.documents)} chunks...")
        tokenized_corpus = [tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.last_top_bm25: float = 0.0
        logger.info(f"Connected to '{config.COLLECTION_NAME}' ({len(self.ids)} chunks ready)")

    def _detect_year_filter(self, query: str) -> Optional[int]:
        """Extract a single explicit 4-digit year from the query (skipping ranges)."""
        years = sorted(set(int(y) for y in YEAR_PATTERN.findall(query)))
        return years[0] if len(years) == 1 else None

    def route_metadata_query(self, query: str) -> Optional[Dict[str, Any]]:
        """Answer global recency, earliest-date, and count questions directly from metadata."""
        q = query.lower().strip()
        is_latest = any(k in q for k in ("latest gr", "last gr", "most recent gr", "newest gr"))
        is_earliest = any(k in q for k in ("earliest gr", "oldest gr", "first gr"))
        is_count = any(k in q for k in ("how many gr", "total gr", "count of gr", "number of gr"))

        if not (is_latest or is_earliest or is_count):
            return None

        year_filter = self._detect_year_filter(query)
        unique_docs: Dict[str, Dict[str, Any]] = {}
        for meta in self.metadatas:
            doc_id = meta.get("document_id")
            if not doc_id or doc_id in unique_docs:
                continue
            if year_filter and meta.get("year") != year_filter:
                continue
            unique_docs[doc_id] = meta

        if not unique_docs:
            return {
                "answer": f"No General Resolutions found in the database for year {year_filter}.",
                "sources": [],
            }

        if is_count:
            by_year = Counter(m.get("year", "Unknown") for m in unique_docs.values())
            breakdown = "\n".join(f"- **{yr}:** {cnt} GRs" for yr, cnt in sorted(by_year.items()))
            scope = f"in **{year_filter}**" if year_filter else "across all indexed years"
            return {
                "answer": f"There are **{len(unique_docs)} unique General Resolutions** {scope}:\n\n{breakdown}",
                "sources": [],
            }

        dated_docs = [m for m in unique_docs.values() if m.get("gr_date", "Unknown") != "Unknown"]
        dated_docs.sort(key=lambda m: (m["gr_date"], m["document_id"]), reverse=is_latest)
        target = dated_docs[0]
        label = "most recent" if is_latest else "earliest"
        scope = f" in {year_filter}" if year_filter else ""

        preview = ""
        idx0 = self.doc_chunks.get((target["document_id"], 0))
        if idx0 is not None:
            preview = self.documents[idx0][:350].replace("\n", " ").strip() + "..."

        answer = (
            f"The **{label} General Resolution{scope}** in the database is:\n\n"
            f"- **Date:** {target.get('gr_date')}\n"
            f"- **GR Number:** {target.get('gr_number')}\n"
            f"- **File:** {target.get('file_name')}\n"
            f"- **Preview:** {preview}"
        )
        return {
            "answer": answer,
            "sources": [
                {
                    "file_name": target.get("file_name", "Unknown"),
                    "gr_number": target.get("gr_number", "Unknown"),
                    "gr_date": target.get("gr_date", "Unknown"),
                    "score": 1.0,
                    "chunks": "0",
                }
            ],
        }

    def retrieve(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        year_filter: Optional[int] = None,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run BM25 + Vector RRF hybrid search and stitch adjacent trailing chunks."""
        rrf_k = getattr(config, "RRF_K", 60)
        candidates = max(getattr(config, "HYBRID_CANDIDATES", 20), top_k * 4)
        neighbor_window = getattr(config, "NEIGHBOR_CHUNKS", 2)

        if year_filter is None:
            year_filter = self._detect_year_filter(query)

        # 1. Dense Vector Search
        where_clause = {"year": year_filter} if year_filter else None
        q_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        dense_res = self.collection.query(
            query_embeddings=q_emb,
            n_results=candidates,
            where=where_clause,
        )
        dense_ids = dense_res["ids"][0] if dense_res["ids"] else []

        # 2. BM25 Lexical Search
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else []
        bm25_ranked = sorted(
            (
                (i, score)
                for i, score in enumerate(bm25_scores)
                if score > 0 and (year_filter is None or self.metadatas[i].get("year") == year_filter)
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:candidates]
        self.last_top_bm25 = float(bm25_ranked[0][1]) if bm25_ranked else 0.0
        bm25_ids = [self.ids[i] for i, _ in bm25_ranked]

        # 3. Reciprocal Rank Fusion (RRF) + Exact GR Number Metadata Boost
        rrf_scores: Dict[str, float] = defaultdict(float)
        for rank, cid in enumerate(dense_ids, start=1):
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] += 1.0 / (rrf_k + rank)

        exact_gr_ids = set()
        norm_q = re.sub(r"[^a-z0-9]", "", query.lower())
        if len(norm_q) >= 8:
            for idx, meta in enumerate(self.metadatas):
                if year_filter is not None and meta.get("year") != year_filter:
                    continue
                gr_no = str(meta.get("gr_number", ""))
                norm_gr = re.sub(r"[^a-z0-9]", "", gr_no.lower())
                if len(norm_gr) >= 8 and norm_gr in norm_q:
                    cid = self.ids[idx]
                    rrf_scores[cid] += 0.15
                    exact_gr_ids.add(cid)

        rerank_pool_size = max(top_k * 3, 15)
        ranked_pool = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:rerank_pool_size]

        if use_reranker and ranked_pool:
            pairs = [(query, self.documents[self.id_to_idx[cid]]) for cid, _ in ranked_pool]
            ce_scores = self.reranker.predict(pairs)
            score_map = {
                cid: float(sc) + (5.0 if cid in exact_gr_ids else 0.0)
                for (cid, _), sc in zip(ranked_pool, ce_scores)
            }
            ordered_cids = [cid for cid, _ in sorted(score_map.items(), key=lambda x: x[1], reverse=True)]
            rrf_scores = score_map
        else:
            ordered_cids = [cid for cid, _ in ranked_pool]

        top_seed_ids = []
        seen_docs = set()
        for cid in ordered_cids:
            doc_id = self.metadatas[self.id_to_idx[cid]].get("document_id", cid)
            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                top_seed_ids.append(cid)
            if len(top_seed_ids) >= top_k:
                break

        logger.info(
            f"Hybrid RRF{' + CrossEncoder' if use_reranker else ''} retrieved {len(top_seed_ids)} seeds "
            f"for query='{query[:55]}' (year_filter={year_filter}, neighbors=+{neighbor_window})"
        )

        # 4. Adjacent Neighbor Expansion & Document-Level Grouping
        grouped_chunks: Dict[str, Dict[int, int]] = {}
        doc_best_score: Dict[str, float] = {}

        for cid in top_seed_ids:
            idx = self.id_to_idx[cid]
            meta = self.metadatas[idx]
            doc_id = meta.get("document_id", cid)
            c_idx = int(meta.get("chunk_index", 0))

            if doc_id not in grouped_chunks:
                grouped_chunks[doc_id] = {}
                doc_best_score[doc_id] = rrf_scores[cid]
            else:
                doc_best_score[doc_id] = max(doc_best_score[doc_id], rrf_scores[cid])

            grouped_chunks[doc_id][c_idx] = idx
            for offset in range(1, neighbor_window + 1):
                n_idx = self.doc_chunks.get((doc_id, c_idx + offset))
                if n_idx is not None:
                    grouped_chunks[doc_id][c_idx + offset] = n_idx

        # Merge stitched chunks chronologically per document
        results: List[Dict[str, Any]] = []
        for doc_id, chunk_map in sorted(
            grouped_chunks.items(), key=lambda item: doc_best_score[item[0]], reverse=True
        ):
            sorted_c_indices = sorted(chunk_map.keys())
            merged_text = "\n\n".join(self.documents[chunk_map[ci]] for ci in sorted_c_indices)
            first_meta = self.metadatas[chunk_map[sorted_c_indices[0]]]
            chunk_label = (
                f"{sorted_c_indices[0]}-{sorted_c_indices[-1]}"
                if len(sorted_c_indices) > 1
                else str(sorted_c_indices[0])
            )
            results.append(
                {
                    "text": merged_text,
                    "metadata": first_meta,
                    "score": round(doc_best_score[doc_id], 4),
                    "chunks": chunk_label,
                }
            )
        return results


    def retrieve_multi(
        self,
        queries: List[str],
        original_query: str,
        top_k: int = config.DEFAULT_TOP_K,
        year_filter: Optional[int] = None,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run Hybrid BM25 + Vector search across multiple query variations, fuse via RRF, and rerank once."""
        rrf_k = getattr(config, "RRF_K", 60)
        candidates = max(getattr(config, "HYBRID_CANDIDATES", 20), top_k * 3)
        neighbor_window = getattr(config, "NEIGHBOR_CHUNKS", 2)

        if year_filter is None:
            year_filter = self._detect_year_filter(original_query)
        where_clause = {"year": year_filter} if year_filter else None

        rrf_scores: Dict[str, float] = defaultdict(float)
        for q_var in queries:
            q_emb = self.embedder.encode([q_var], normalize_embeddings=True).tolist()
            dense_res = self.collection.query(
                query_embeddings=q_emb,
                n_results=candidates,
                where=where_clause,
            )
            dense_ids = dense_res["ids"][0] if dense_res["ids"] else []
            for rank, cid in enumerate(dense_ids, start=1):
                rrf_scores[cid] += 1.0 / (rrf_k + rank)

            q_tokens = tokenize(q_var)
            bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else []
            bm25_ranked = sorted(
                (
                    (i, score)
                    for i, score in enumerate(bm25_scores)
                    if score > 0 and (year_filter is None or self.metadatas[i].get("year") == year_filter)
                ),
                key=lambda x: x[1],
                reverse=True,
            )[:candidates]
            for rank, (i, _) in enumerate(bm25_ranked, start=1):
                rrf_scores[self.ids[i]] += 1.0 / (rrf_k + rank)

        exact_gr_ids = set()
        norm_q = re.sub(r"[^a-z0-9]", "", original_query.lower())
        if len(norm_q) >= 8:
            for idx, meta in enumerate(self.metadatas):
                if year_filter is not None and meta.get("year") != year_filter:
                    continue
                gr_no = str(meta.get("gr_number", ""))
                norm_gr = re.sub(r"[^a-z0-9]", "", gr_no.lower())
                if len(norm_gr) >= 8 and norm_gr in norm_q:
                    cid = self.ids[idx]
                    rrf_scores[cid] += 0.15
                    exact_gr_ids.add(cid)

        rerank_pool_size = max(top_k * 3, 15)
        ranked_pool = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:rerank_pool_size]

        if use_reranker and ranked_pool:
            rerank_query = queries[1] if len(queries) > 1 else original_query
            pairs = [(rerank_query, self.documents[self.id_to_idx[cid]]) for cid, _ in ranked_pool]
            ce_scores = self.reranker.predict(pairs)
            score_map = {
                cid: float(sc) + (5.0 if cid in exact_gr_ids else 0.0)
                for (cid, _), sc in zip(ranked_pool, ce_scores)
            }
            top_seed_ids = [
                cid for cid, _ in sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
            ]
            rrf_scores = score_map
        else:
            top_seed_ids = [cid for cid, _ in ranked_pool[:top_k]]

        grouped_chunks: Dict[str, Dict[int, int]] = {}
        doc_best_score: Dict[str, float] = {}
        for cid in top_seed_ids:
            idx = self.id_to_idx[cid]
            meta = self.metadatas[idx]
            doc_id = meta.get("document_id", cid)
            c_idx = int(meta.get("chunk_index", 0))
            if doc_id not in grouped_chunks:
                grouped_chunks[doc_id] = {}
                doc_best_score[doc_id] = rrf_scores[cid]
            else:
                doc_best_score[doc_id] = max(doc_best_score[doc_id], rrf_scores[cid])
            grouped_chunks[doc_id][c_idx] = idx
            for offset in range(1, neighbor_window + 1):
                n_idx = self.doc_chunks.get((doc_id, c_idx + offset))
                if n_idx is not None:
                    grouped_chunks[doc_id][c_idx + offset] = n_idx

        results: List[Dict[str, Any]] = []
        for doc_id, chunk_map in sorted(
            grouped_chunks.items(), key=lambda item: doc_best_score[item[0]], reverse=True
        ):
            sorted_c_indices = sorted(chunk_map.keys())
            merged_text = "\n\n".join(self.documents[chunk_map[ci]] for ci in sorted_c_indices)
            first_meta = self.metadatas[chunk_map[sorted_c_indices[0]]]
            chunk_label = (
                f"{sorted_c_indices[0]}-{sorted_c_indices[-1]}"
                if len(sorted_c_indices) > 1
                else str(sorted_c_indices[0])
            )
            results.append(
                {
                    "text": merged_text,
                    "metadata": first_meta,
                    "score": round(doc_best_score[doc_id], 4),
                    "chunks": chunk_label,
                }
            )
        return results


class LLMClient:
    """Modular LLM wrapper using Groq."""

    def __init__(
        self,
        api_key: str = config.LLM_API_KEY,
        model_name: str = config.LLM_MODEL,
    ) -> None:
        if not api_key or api_key == "your_api_key_here":
            raise ValueError("LLM_API_KEY is missing! Please set your API key in the .env file.")
        self.model_name = model_name
        self.client = Groq(api_key=api_key)
        logger.info(f"Initialized LLMClient with model: {self.model_name}")

    def generate(self, prompt: str, temperature: float = 0.2, max_retries: int = 4) -> str:
        """Send a prompt to the LLM with automatic retry on Groq 429 TPM rate limits."""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as exc:
                if "429" in str(exc) and attempt < max_retries - 1:
                    wait_s = 12 * (attempt + 1)
                    logger.warning(f"Groq TPM rate limit hit; waiting {wait_s}s before retry...")
                    time.sleep(wait_s)
                    continue
                logger.error(f"LLM generation failed: {exc}")
                raise
        return "" 


class RAGPipeline:
    """End-to-end RAG orchestrator combining metadata routing, hybrid retrieval, and LLM synthesis."""

    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.llm = LLMClient()
        self.expander_llm = LLMClient(model_name="openai/gpt-oss-20b")

    def _build_prompt(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        context_blocks = []
        for i, item in enumerate(contexts, start=1):
            m = item["metadata"]
            header = (
                f"[Source {i}] File: {m.get('file_name')} | "
                f"GR No: {m.get('gr_number')} | Date: {m.get('gr_date')} | Chunks: {item['chunks']}"
            )
            context_blocks.append(f"{header}\n{item['text']}")

        joined_context = "\n\n---\n\n".join(context_blocks)
        return (
            "You are a legislative research assistant analyzing Maharashtra Government General Resolutions (GRs).\n"
            "Answer the user's question strictly using the provided GR excerpts. "
            "Cite exact GR numbers, dates, and inline source tags like [Source 1]. "
            "If the excerpts do not contain the answer, state clearly what is missing without fabricating details.\n\n"
            f"EXCERPTS:\n{joined_context}\n\n"
            f"QUESTION: {query}\n\n"
            "ANSWER:"
        )

    @staticmethod
    def _logit_to_pct(score: float, is_reranked: bool = True) -> float:
        if not is_reranked:
            return round(min(score / 0.035, 1.0) * 100.0, 1)
        return round((1.0 / (1.0 + math.exp(-max(min(score, 20.0), -20.0)))) * 100.0, 1)

    def _generate_query_variations(self, query: str) -> List[str]:
        """Generate 3 domain-aware search rewrites using openai/gpt-oss-20b."""
        prompt = (
            "Rewrite the user's query into 3 short, clean search queries (max 10 words each) to retrieve relevant official documents.\n"
            "Rules:\n"
            "- Expand abbreviations accurately: SR PI = Senior Police Inspector, PI = Police Inspector, "
            "ACP = Assistant Commissioner of Police, DCP = Deputy Commissioner of Police, "
            "DySP = Deputy Superintendent of Police, ADG = Additional Director General of Police, Raushu = State Excise.\n"
            "- Do NOT add boilerplate words like 'Maharashtra', 'Home Department', or 'Government Resolution' unless they are in the original query.\n"
            "- Query 1: simple direct expansion of abbreviations. Query 2 & 3: concise administrative synonyms (e.g., promotion order, posting, transfer, cadre) without adding 'guidelines' or 'procedure'.\n"
            "Return ONLY the 3 queries, one per line, with no numbering or extra text.\n\n"
            f"Original query: {query}\n\nVariations:"
        )
        try:
            raw = self.expander_llm.generate(prompt, temperature=0.3)
            lines = [re.sub(r"^[\d\-\*\.\)\s]+", "", ln).strip() for ln in raw.splitlines()]
            return [ln for ln in lines if len(ln) >= 6][:3]
        except Exception as exc:
            logger.warning(f"Query expansion failed; skipping fallback: {exc}")
            return []

    def retrieve_with_fallback(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        year_filter: Optional[int] = None,
        use_reranker: bool = True,
        enable_fallback: bool = True,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run primary Hybrid RRF + Reranker, triggering Multi-Query fallback only on low confidence or weak BM25."""
        primary = self.retriever.retrieve(
            query=query, top_k=top_k, year_filter=year_filter, use_reranker=use_reranker
        )
        top_conf = self._logit_to_pct(primary[0]["score"], is_reranked=use_reranker) if primary else 0.0
        top_bm25 = self.retriever.last_top_bm25

        needs_fallback = enable_fallback and (
            (not primary)
            or (top_conf < 45.0)
            or (top_bm25 < 2.0 and top_conf < 65.0)
        )

        info: Dict[str, Any] = {
            "fallback_triggered": False,
            "fallback_adopted": False,
            "expanded_queries": [],
            "top_bm25": round(top_bm25, 2),
        }

        if not needs_fallback:
            return primary, info

        variations = self._generate_query_variations(query)
        if not variations:
            return primary, info

        info["fallback_triggered"] = True
        info["expanded_queries"] = variations
        logger.info(
            f"Multi-Query fallback triggered (conf={top_conf}%, bm25={top_bm25:.2f}) -> {variations}"
        )

        fb_contexts = self.retriever.retrieve_multi(
            queries=[query] + variations,
            original_query=query,
            top_k=top_k,
            year_filter=year_filter,
            use_reranker=use_reranker,
        )

        if fb_contexts and (not primary or fb_contexts[0]["score"] > primary[0]["score"]):
            info["fallback_adopted"] = True
            return fb_contexts, info

        return primary, info

    def ask(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        year_filter: Optional[int] = None,
        use_reranker: bool = True,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()

        routed = self.retriever.route_metadata_query(query)
        if routed is not None:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            routed["metrics"] = {
                "confidence_pct": 100.0,
                "confidence_label": "High",
                "retrieval_ms": total_ms,
                "generation_ms": 0.0,
                "total_ms": total_ms,
                "citations_used": len(routed.get("sources", [])),
                "sources_retrieved": len(routed.get("sources", [])),
                "context_words": 0,
                "pipeline_mode": "Metadata Router",
            }
            return routed

        t_ret = time.perf_counter()
        contexts, fb_info = self.retrieve_with_fallback(
            query=query, top_k=top_k, year_filter=year_filter, use_reranker=use_reranker
        )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 1)

        if not contexts:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            return {
                "answer": "No relevant General Resolutions were found in the database for your query.",
                "sources": [],
                "metrics": {
                    "confidence_pct": 0.0,
                    "confidence_label": "Low",
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": 0.0,
                    "total_ms": total_ms,
                    "citations_used": 0,
                    "sources_retrieved": 0,
                    "context_words": 0,
                    "pipeline_mode": (
                "Multi-Query Fallback" if fb_info["fallback_adopted"]
                else ("Hybrid RRF + Reranker" if use_reranker else "Hybrid RRF")
            ),
            "fallback_triggered": fb_info["fallback_triggered"],
            "fallback_adopted": fb_info["fallback_adopted"],
            "expanded_queries": fb_info["expanded_queries"],
                },
            }

        prompt = self._build_prompt(query, contexts)
        t_gen = time.perf_counter()
        answer = self.llm.generate(prompt)
        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 1)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        top_conf = self._logit_to_pct(contexts[0]["score"], is_reranked=use_reranker)
        conf_label = "High" if top_conf >= 75.0 else ("Medium" if top_conf >= 45.0 else "Low")
        cited_nums = set(re.findall(r"\[Source\s+(\d+)\]", answer))
        context_words = sum(len(c["text"].split()) for c in contexts)

        sources = [
            {
                "file_name": c["metadata"].get("file_name", "Unknown"),
                "gr_number": c["metadata"].get("gr_number", "Unknown"),
                "gr_date": c["metadata"].get("gr_date", "Unknown"),
                "score": c["score"],
                "confidence_pct": self._logit_to_pct(c["score"], is_reranked=use_reranker),
                "chunks": c["chunks"],
            }
            for c in contexts
        ]
        metrics = {
            "confidence_pct": top_conf,
            "confidence_label": conf_label,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
            "total_ms": total_ms,
            "citations_used": len(cited_nums),
            "sources_retrieved": len(sources),
            "context_words": context_words,
            "pipeline_mode": (
                "Multi-Query Fallback" if fb_info["fallback_adopted"]
                else ("Hybrid RRF + Reranker" if use_reranker else "Hybrid RRF")
            ),
            "fallback_triggered": fb_info["fallback_triggered"],
            "fallback_adopted": fb_info["fallback_adopted"],
            "expanded_queries": fb_info["expanded_queries"],
        }
        return {"answer": answer, "sources": sources, "metrics": metrics}


if __name__ == "__main__":
    rag = RAGPipeline()
    print("\nMaharashtra GR Legislative Research Assistant (Hybrid RAG CLI)")
    print("Type your question and press Enter (or type 'exit' to quit).\n")

    while True:
        user_q = input("Question: ").strip()
        if not user_q or user_q.lower() in {"exit", "quit"}:
            break

        result = rag.ask(query=user_q, top_k=config.DEFAULT_TOP_K)
        print("\n" + "=" * 70)
        print("ANSWER:\n")
        print(result["answer"])
        if result["sources"]:
            print("\nSOURCES:")
            for i, s in enumerate(result["sources"], start=1):
                print(
                    f"  [{i}] {s['file_name']} | GR No: {s['gr_number']} | "
                    f"Date: {s['gr_date']} | Chunks: {s['chunks']} | RRF: {s['score']}"
                )
        print("=" * 70 + "\n")
