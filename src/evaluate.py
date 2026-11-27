"""
RAG Evaluation Benchmark for Maharashtra Home Department GRs.
Measures Recall@K, MRR, Latency (ms), and LLM-as-Judge Faithfulness & Answer Relevancy.
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from src import config
from src.query import LLMClient, RAGPipeline
from src.utils import get_logger

logger = get_logger(__name__)

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def compute_retrieval_metrics(
    retrieved_doc_ids: List[str], expected_doc_ids: List[str]
) -> Dict[str, float]:
    """Compute Recall@K (Hit Rate) and Reciprocal Rank for a single query."""
    expected_set = set(expected_doc_ids)
    if not expected_set:
        return {"recall": 0.0, "hit": 0.0, "rr": 0.0}

    matched = expected_set.intersection(retrieved_doc_ids)
    recall = len(matched) / len(expected_set)
    hit = 1.0 if matched else 0.0

    rr = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            rr = 1.0 / rank
            break

    return {"recall": recall, "hit": hit, "rr": rr}


def judge_answer(
    llm, query: str, contexts: List[Dict[str, Any]], answer: str
) -> Dict[str, Any]:
    """Use the Groq LLM at temperature=0 to score Faithfulness and Answer Relevancy (0.0 - 1.0)."""
    joined_ctx = "\n\n---\n\n".join(
        f"[{c['metadata'].get('document_id')}] {c['text'][:4500]}" for c in contexts
    )
    prompt = (
        "You are a strict RAG evaluation judge. Score the assistant's ANSWER on two metrics from 0.0 to 1.0:\n"
        "1. faithfulness: Are ALL facts, dates, GR numbers, and names in the ANSWER strictly supported by the CONTEXT? "
        "(1.0 = completely grounded with zero hallucination; 0.0 = fabricated claims).\n"
        "2. answer_relevancy: Does the ANSWER directly and completely address the QUESTION?\n\n"
        "Return ONLY valid JSON with keys: \"faithfulness\" (float), \"answer_relevancy\" (float), \"reason\" (short string).\n\n"
        f"QUESTION: {query}\n\n"
        f"CONTEXT:\n{joined_ctx}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "JSON:"
    )
    raw = llm.generate(prompt, temperature=0.0)
    match = JSON_BLOCK_RE.search(raw)
    if not match:
        return {"faithfulness": 0.0, "answer_relevancy": 0.0, "reason": "Judge JSON parse failed"}

    try:
        parsed = json.loads(match.group(0))
        return {
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "answer_relevancy": float(parsed.get("answer_relevancy", 0.0)),
            "reason": str(parsed.get("reason", "")),
        }
    except (json.JSONDecodeError, ValueError):
        return {"faithfulness": 0.0, "answer_relevancy": 0.0, "reason": "Invalid judge JSON"}


def run_evaluation(dataset_path: Path, output_path: Path, top_k: int, use_reranker: bool = True, enable_fallback: bool = False) -> None:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    rag = RAGPipeline()
    judge_llm = LLMClient(model_name="openai/gpt-oss-20b")

    records: List[Dict[str, Any]] = []
    print(f"\nRunning evaluation on {len(dataset)} queries (top_k={top_k})...\n")

    for item in dataset:
        qid = item["id"]
        query = item["query"]
        expected_ids = item["expected_doc_ids"]

        # 1. Measure retrieval only
        t0 = time.perf_counter()
        if enable_fallback:
            contexts, fb_info = rag.retrieve_with_fallback(query=query, top_k=top_k, use_reranker=use_reranker, enable_fallback=True)
        else:
            contexts = rag.retriever.retrieve(query=query, top_k=top_k, use_reranker=use_reranker)
            fb_info = {'fallback_triggered': False, 'fallback_adopted': False}
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_ids = [c["metadata"].get("document_id", "") for c in contexts]
        ret_metrics = compute_retrieval_metrics(retrieved_ids, expected_ids)

        # 2. Measure generation
        t1 = time.perf_counter()
        prompt = rag._build_prompt(query, contexts)
        answer = rag.llm.generate(prompt)
        gen_ms = (time.perf_counter() - t1) * 1000.0

        # 3. LLM-as-Judge scoring
        judge = judge_answer(judge_llm, query, contexts, answer)
        time.sleep(6)

        rec = {
            "id": qid,
            "category": item.get("category", "general"),
            "query": query,
            "expected_doc_ids": expected_ids,
            "retrieved_doc_ids": retrieved_ids,
            "hit_at_k": ret_metrics["hit"],
            "recall_at_k": round(ret_metrics["recall"], 4),
            "mrr": round(ret_metrics["rr"], 4),
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": round(gen_ms, 1),
            "faithfulness": round(judge["faithfulness"], 4),
            "answer_relevancy": round(judge["answer_relevancy"], 4),
            "judge_reason": judge["reason"],
            "fallback_triggered": fb_info["fallback_triggered"],
            "fallback_adopted": fb_info["fallback_adopted"],
        }
        records.append(rec)
        print(
            f"[{qid}] Hit@{top_k}: {int(rec['hit_at_k'])} | Recall@{top_k}: {rec['recall_at_k']:.2f} | "
            f"MRR: {rec['mrr']:.2f} | Faith: {rec['faithfulness']:.2f} | Rel: {rec['answer_relevancy']:.2f} | "
            f"Ret: {rec['retrieval_ms']:.0f}ms"
        )

    n = max(len(records), 1)
    summary = {
        "top_k": top_k,
        "num_queries": len(records),
        "hit_rate_at_k": round(sum(r["hit_at_k"] for r in records) / n, 4),
        "mean_recall_at_k": round(sum(r["recall_at_k"] for r in records) / n, 4),
        "mrr": round(sum(r["mrr"] for r in records) / n, 4),
        "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in records) / n, 1),
        "avg_generation_ms": round(sum(r["generation_ms"] for r in records) / n, 1),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in records) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in records) / n, 4),
    }

    output_path.write_text(
        json.dumps({"summary": summary, "details": records}, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print(f"EVALUATION SUMMARY (Saved to {output_path})")
    print("=" * 68)
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Maharashtra GR RAG pipeline.")
    parser.add_argument("--dataset", type=Path, default=Path("eval_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("eval_results_baseline.json"))
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()

    run_evaluation(args.dataset, args.output, args.top_k, use_reranker=not args.no_rerank, enable_fallback=args.fallback)
