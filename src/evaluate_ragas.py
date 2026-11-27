"""RAGAS evaluation harness for GR-Assist (Groq LLM + local BGE embeddings)."""

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy

from dotenv import load_dotenv

load_dotenv()

from src import config
from src.query import RAGPipeline


def compute_retrieval_metrics(retrieved_ids: List[str], expected_ids: List[str]) -> Dict[str, float]:
    expected_set = set(expected_ids)
    if not expected_set:
        return {"hit_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    hits = [1 if doc_id in expected_set else 0 for doc_id in retrieved_ids]
    hit_at_k = 1.0 if any(hits) else 0.0
    recall_at_k = len(expected_set.intersection(retrieved_ids)) / len(expected_set)
    mrr = next((1.0 / i for i, h in enumerate(hits, start=1) if h == 1), 0.0)
    return {"hit_at_k": hit_at_k, "recall_at_k": recall_at_k, "mrr": mrr}


def run_ragas_eval(dataset_path: Path, output_path: Path, top_k: int, enable_fallback: bool) -> None:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    rag = RAGPipeline()

    samples: List[SingleTurnSample] = []
    retrieval_rows: List[Dict[str, Any]] = []

    print(f"\nCollecting RAG outputs for {len(dataset)} queries (top_k={top_k}, fallback={enable_fallback})...\n")
    for item in dataset:
        qid = item["id"]
        query = item["query"]
        expected = item.get("expected_doc_ids", [])

        t0 = time.perf_counter()
        if enable_fallback:
            contexts, fb_info = rag.retrieve_with_fallback(query=query, top_k=top_k, use_reranker=True, enable_fallback=True)
        else:
            contexts = rag.retriever.retrieve(query=query, top_k=top_k, use_reranker=True)
            fb_info = {"fallback_triggered": False, "fallback_adopted": False}
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        prompt = rag._build_prompt(query, contexts)
        t1 = time.perf_counter()
        answer = rag.llm.generate(prompt)
        gen_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        retrieved_ids = [c["metadata"].get("document_id", "") for c in contexts]
        ret_metrics = compute_retrieval_metrics(retrieved_ids, expected)

        samples.append(
            SingleTurnSample(
                user_input=query,
                response=answer,
                retrieved_contexts=[c["text"][:3000] for c in contexts],
            )
        )
        retrieval_rows.append(
            {
                "id": qid,
                "query": query,
                **ret_metrics,
                "retrieval_ms": ret_ms,
                "generation_ms": gen_ms,
                "fallback_triggered": fb_info["fallback_triggered"],
            }
        )
        print(f"[{qid}] Hit@{top_k}: {int(ret_metrics['hit_at_k'])} | MRR: {ret_metrics['mrr']:.2f} | Ret: {ret_ms:.0f}ms")
        time.sleep(6)

    print("\nRunning RAGAS (Faithfulness + ResponseRelevancy) with openai/gpt-oss-20b & BGE-small...\n")
    evaluator_llm = LangchainLLMWrapper(
        ChatGroq(
            model="openai/gpt-oss-20b",
            api_key=rag.llm.client.api_key,
            temperature=0.0,
            max_tokens=4096,
        ),
        bypass_n=True,
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    )

    ragas_dataset = EvaluationDataset(samples=samples)
    run_cfg = RunConfig(max_workers=1, max_retries=5, max_wait=60, timeout=180)

    ragas_result = evaluate(
        dataset=ragas_dataset,
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1)],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_cfg,
        raise_exceptions=False,
    )

    df = ragas_result.to_pandas()
    faith_col = "faithfulness"
    rel_col = "answer_relevancy" if "answer_relevancy" in df.columns else "response_relevancy"

    details = []
    for idx, row in enumerate(retrieval_rows):
        f_val = float(df.loc[idx, faith_col]) if faith_col in df.columns and df.loc[idx, faith_col] == df.loc[idx, faith_col] else None
        r_val = float(df.loc[idx, rel_col]) if rel_col in df.columns and df.loc[idx, rel_col] == df.loc[idx, rel_col] else None
        details.append({**row, "ragas_faithfulness": f_val, "ragas_relevancy": r_val})

    valid_f = [d["ragas_faithfulness"] for d in details if d["ragas_faithfulness"] is not None]
    valid_r = [d["ragas_relevancy"] for d in details if d["ragas_relevancy"] is not None]

    summary = {
        "top_k": top_k,
        "num_queries": len(details),
        "hit_rate_at_k": round(sum(d["hit_at_k"] for d in details) / len(details), 4),
        "mean_recall_at_k": round(sum(d["recall_at_k"] for d in details) / len(details), 4),
        "mrr": round(sum(d["mrr"] for d in details) / len(details), 4),
        "ragas_faithfulness": round(sum(valid_f) / len(valid_f), 4) if valid_f else None,
        "ragas_relevancy": round(sum(valid_r) / len(valid_r), 4) if valid_r else None,
        "avg_retrieval_ms": round(sum(d["retrieval_ms"] for d in details) / len(details), 1),
        "avg_generation_ms": round(sum(d["generation_ms"] for d in details) / len(details), 1),
    }

    output_path.write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"RAGAS EVALUATION SUMMARY (Saved to {output_path})")
    print("=" * 68)
    for k, v in summary.items():
        print(f"  {k:<22}: {v}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on GR-Assist.")
    parser.add_argument("--dataset", type=Path, default=Path("eval_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("eval_results_ragas.json"))
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()
    run_ragas_eval(args.dataset, args.output, args.top_k, args.fallback)
