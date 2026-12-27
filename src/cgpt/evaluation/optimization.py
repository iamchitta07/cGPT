"""End-to-end evaluation and optimization utilities for InstituteGPT retrieval."""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from cgpt.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from cgpt.hybrid_retrieval.fusion import (
    reciprocal_rank_fusion,
    retrieve_hybrid,
)
from cgpt.reranking.reranker import rerank_candidates
from cgpt.retrieval.retriever import retrieve_syllabus


def validate_evaluation_dataset(dataset: Sequence[Mapping[str, Any]]) -> bool:
    """Validate query records used as retrieval ground truth.

    Each record must contain a non-empty query and category, plus a non-empty
    set of relevant chunk IDs.

    Args:
        dataset: Sequence of ground-truth evaluation records.

    Returns:
        ``True`` when every record is valid.

    Raises:
        TypeError: If the dataset or a record has an invalid type.
        ValueError: If the dataset is empty or required values are missing.
    """
    if not isinstance(dataset, Sequence) or isinstance(dataset, (str, bytes)):
        raise TypeError("dataset must be a sequence of mapping records.")
    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    required_fields = {"query", "category", "relevant_chunk_ids"}
    for index, item in enumerate(dataset):
        if not isinstance(item, Mapping):
            raise TypeError(f"Dataset record {index} must be a mapping.")
        missing = required_fields.difference(item)
        if missing:
            raise ValueError(f"Record {index} is missing fields: {sorted(missing)}.")

        for field in ("query", "category"):
            value = item[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Record {index} field '{field}' must be a non-empty string.")

        relevant_ids = item["relevant_chunk_ids"]
        if not isinstance(relevant_ids, (set, frozenset)):
            raise TypeError(f"Record {index} relevant_chunk_ids must be a set or frozenset.")
        if not relevant_ids:
            raise ValueError(f"Record {index} has no relevant chunk IDs.")
        if any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in relevant_ids):
            raise ValueError(f"Record {index} contains an invalid relevant chunk ID.")

    return True


def validate_ground_truth_ids(
    dataset: Sequence[Mapping[str, Any]],
    embedded_records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Return relevant chunk IDs that are absent from the embedded records.

    Args:
        dataset: Validated evaluation records.
        embedded_records: Embedded JSONL records containing ``chunk_id``.

    Returns:
        A list of unknown chunk IDs, in first-seen order.
    """
    validate_evaluation_dataset(dataset)
    if not isinstance(embedded_records, Sequence) or isinstance(embedded_records, (str, bytes)):
        raise TypeError("embedded_records must be a sequence of mappings.")

    known_ids: set[str] = set()
    for index, record in enumerate(embedded_records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Embedded record {index} must be a mapping.")
        chunk_id = record.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"Embedded record {index} has an invalid chunk_id.")
        known_ids.add(chunk_id)

    unknown: list[str] = []
    seen: set[str] = set()
    for item in dataset:
        for chunk_id in item["relevant_chunk_ids"]:
            if chunk_id not in known_ids and chunk_id not in seen:
                unknown.append(chunk_id)
                seen.add(chunk_id)
    return unknown


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | frozenset[str],
    k: int,
) -> float:
    """Calculate binary-relevance normalized discounted cumulative gain@K."""
    if not isinstance(retrieved_ids, Sequence) or isinstance(retrieved_ids, (str, bytes)):
        raise TypeError("retrieved_ids must be a sequence of chunk ID strings.")
    if any(not isinstance(value, str) for value in retrieved_ids):
        raise TypeError("retrieved_ids must contain only strings.")
    if not isinstance(relevant_ids, (set, frozenset)):
        raise TypeError("relevant_ids must be a set or frozenset.")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    relevance = [1 if chunk_id in relevant_ids else 0 for chunk_id in retrieved_ids[:k]]
    dcg = sum(score / math.log2(rank + 1) for rank, score in enumerate(relevance, start=1))
    ideal_count = min(len(relevant_ids), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return 0.0 if idcg == 0.0 else dcg / idcg


def extract_chunk_ids(results: Sequence[Any], method: str) -> list[str]:
    """Normalize dense Qdrant points or dictionary results to chunk IDs."""
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise TypeError("results must be a sequence.")
    if not isinstance(method, str) or not method.strip():
        raise TypeError("method must be a non-empty string.")

    chunk_ids: list[str] = []
    for index, result in enumerate(results):
        if method == "dense":
            raw_id = getattr(result, "id", None)
        else:
            if not isinstance(result, Mapping):
                raise TypeError(f"{method} result at index {index} must be a mapping.")
            raw_id = result.get("chunk_id")
        if raw_id is None or not str(raw_id).strip():
            raise ValueError(f"{method} result at index {index} has no valid chunk ID.")
        chunk_ids.append(str(raw_id))
    return chunk_ids


class RetrievalEvaluationSuite:
  """Run, evaluate, and benchmark InstituteGPT retrieval configurations.

  The suite reuses the project's existing dense, BM25, hybrid, and reranking
  implementations. It does not duplicate those retrieval algorithms.
  """

  def __init__(
    self,
    qdrant_client: Any,
    collection_name: str,
    bm25_retriever: Any,
  ) -> None:
    """Initialize the evaluation suite with existing retrieval dependencies."""
    if qdrant_client is None or not callable(getattr(qdrant_client, "query_points", None)):
      raise TypeError("qdrant_client must expose a callable query_points method.")
    if not isinstance(collection_name, str) or not collection_name.strip():
      raise TypeError("collection_name must be a non-empty string.")
    if bm25_retriever is None or not callable(getattr(bm25_retriever, "search", None)):
      raise TypeError("bm25_retriever must expose a callable search method.")

    self.qdrant_client = qdrant_client
    self.collection_name = collection_name
    self.bm25_retriever = bm25_retriever

  @staticmethod
  def _validate_query_and_depth(query: str, candidate_k: int) -> None:
    if not isinstance(query, str) or not query.strip():
      raise TypeError("query must be a non-empty string.")
    if isinstance(candidate_k, bool) or not isinstance(candidate_k, int):
      raise TypeError("candidate_k must be an integer.")
    if candidate_k <= 0:
      raise ValueError("candidate_k must be greater than zero.")

  def run_all_retrieval_methods(self, query: str, candidate_k: int = 30) -> dict[str, list[str]]:
    """Run dense, sparse, hybrid, and reranked retrieval for one query."""
    self._validate_query_and_depth(query, candidate_k)

    dense_results = retrieve_syllabus(
      query=query,
      client=self.qdrant_client,
      collection_name=self.collection_name,
      top_k=candidate_k,
    )
    sparse_results = [
      result for result in self.bm25_retriever.search(query=query, top_k=candidate_k)
      if result["score"] > 0
    ]
    hybrid_results = retrieve_hybrid(
      query=query,
      client=self.qdrant_client,
      collection_name=self.collection_name,
      bm25_retriever=self.bm25_retriever,
      top_k=candidate_k,
      retrieval_k=candidate_k,
      rrf_k=60,
    )
    reranked_results = rerank_candidates(
      query=query,
      candidates=hybrid_results,
      top_k=candidate_k,
    )
    return {
      "dense": extract_chunk_ids(dense_results, "dense"),
      "sparse": extract_chunk_ids(sparse_results, "sparse"),
      "hybrid": extract_chunk_ids(hybrid_results, "hybrid"),
      "reranked": extract_chunk_ids(reranked_results, "reranked"),
    }

  def evaluate_dataset(
    self,
    dataset: Sequence[Mapping[str, Any]],
    k_values: Sequence[int] = (5, 10, 20),
    candidate_k: int = 30,
  ) -> Any:
    """Evaluate all four retrieval methods and return a pandas DataFrame."""
    import pandas as pd

    validate_evaluation_dataset(dataset)
    self._validate_query_and_depth("evaluation query", candidate_k)
    if not isinstance(k_values, Sequence) or isinstance(k_values, (str, bytes)) or not k_values:
      raise TypeError("k_values must be a non-empty sequence of positive integers.")
    
    for value in k_values:
      if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Every k_values entry must be an integer.")
      if value <= 0:
        raise ValueError("Every k_values entry must be greater than zero.")

    rows: list[dict[str, Any]] = []
    for query_index, item in enumerate(dataset):
      relevant_ids = set(item["relevant_chunk_ids"])
      retrieved = self.run_all_retrieval_methods(item["query"], candidate_k)
      for method, retrieved_ids in retrieved.items():
        for k in k_values:
          rows.append({
            "query_index": query_index,
            "query": item["query"],
            "category": item["category"],
            "method": method,
            "k": k,
            "precision": precision_at_k(retrieved_ids, relevant_ids, k),
            "recall": recall_at_k(retrieved_ids, relevant_ids, k),
            "mrr": reciprocal_rank(retrieved_ids[:k], relevant_ids),
            "ndcg": ndcg_at_k(retrieved_ids, relevant_ids, k),
          })

    return pd.DataFrame(rows)

  def benchmark(self, query: str, candidate_k: int = 30, repeats: int = 5) -> dict[str, float]:
    """Measure median latency for dense, sparse, hybrid, and reranked retrieval."""
    self._validate_query_and_depth(query, candidate_k)
    if isinstance(repeats, bool) or not isinstance(repeats, int):
      raise TypeError("repeats must be an integer.")
    if repeats <= 0:
      raise ValueError("repeats must be greater than zero.")

    self.run_all_retrieval_methods(query, candidate_k)  # warm-up
    timings: dict[str, list[float]] = {
        "dense": [], "sparse": [], "hybrid": [], "reranked": []
    }

    for _ in range(repeats):
      start = time.perf_counter()
      retrieve_syllabus(query=query, client=self.qdrant_client,
                        collection_name=self.collection_name, top_k=candidate_k)
      timings["dense"].append(time.perf_counter() - start)

      start = time.perf_counter()
      self.bm25_retriever.search(query=query, top_k=candidate_k)
      timings["sparse"].append(time.perf_counter() - start)

      start = time.perf_counter()
      candidates = retrieve_hybrid(
        query=query, client=self.qdrant_client,
        collection_name=self.collection_name,
        bm25_retriever=self.bm25_retriever,
        top_k=candidate_k, retrieval_k=candidate_k,
      )
      timings["hybrid"].append(time.perf_counter() - start)

      start = time.perf_counter()
      rerank_candidates(query=query, candidates=candidates, top_k=candidate_k)
      timings["reranked"].append(time.perf_counter() - start)

    return {method: statistics.median(samples) for method, samples in timings.items()}

  def retrieve_hybrid_with_rrf(self, query: str, candidate_k: int = 30, rrf_k: int = 60) -> list[dict[str, Any]]:
    """Retrieve dense and sparse candidates and fuse them with a chosen RRF K."""
    self._validate_query_and_depth(query, candidate_k)
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int):
      raise TypeError("rrf_k must be an integer.")
    if rrf_k <= 0:
      raise ValueError("rrf_k must be greater than zero.")

    dense_results = retrieve_syllabus(
      query=query, client=self.qdrant_client,
      collection_name=self.collection_name, top_k=candidate_k,
    )
    sparse_results = [
      result for result in self.bm25_retriever.search(query=query, top_k=candidate_k)
      if result["score"] > 0
    ]
    return reciprocal_rank_fusion(
      dense_results=dense_results,
      sparse_results=sparse_results,
      rrf_k=rrf_k,
      top_k=candidate_k,
    )


def build_evaluation_report(
  dataset_size: int,
  overall_metrics: Sequence[Mapping[str, Any]],
  category_metrics: Sequence[Mapping[str, Any]],
  latency_seconds: Mapping[str, float],
  configuration: Mapping[str, Any],
  project: str = "cGPT",
) -> dict[str, Any]:
  """Build a JSON-serializable summary of retrieval evaluation results."""
  if isinstance(dataset_size, bool) or not isinstance(dataset_size, int):
    raise TypeError("dataset_size must be an integer.")
  if dataset_size <= 0:
    raise ValueError("dataset_size must be greater than zero.")
  if not isinstance(project, str) or not project.strip():
    raise TypeError("project must be a non-empty string.")
  
  for name, value in (("overall_metrics", overall_metrics), ("category_metrics", category_metrics)):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
      raise TypeError(f"{name} must be a sequence of mappings.")
    if any(not isinstance(row, Mapping) for row in value):
      raise TypeError(f"Every {name} entry must be a mapping.")

  if not isinstance(latency_seconds, Mapping):
    raise TypeError("latency_seconds must be a mapping.")
  if not isinstance(configuration, Mapping):
    raise TypeError("configuration must be a mapping.")

  return {
    "project": project,
    "evaluation_date": datetime.now(timezone.utc).isoformat(),
    "dataset_size": dataset_size,
    "methods": ["dense", "sparse", "hybrid", "reranked"],
    "k_values": [5, 10, 20],
    "overall_metrics": list(overall_metrics),
    "category_metrics": list(category_metrics),
    "latency_seconds": dict(latency_seconds),
    "configuration": dict(configuration),
  }


def save_evaluation_report(report: Mapping[str, Any], output_path: str | Path) -> Path:
  """Write an evaluation report as UTF-8 JSON and return its destination path."""
  if not isinstance(report, Mapping):
    raise TypeError("report must be a mapping.")
  if not isinstance(output_path, (str, Path)):
    raise TypeError("output_path must be a string or pathlib.Path.")
  
  path = Path(output_path)
  if not str(path).strip():
    raise ValueError("output_path cannot be empty.")
  
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False, default=_json_default)
  
  return path


def _json_default(value: Any) -> Any:
  """Convert common NumPy scalar values to native Python values for JSON."""
  item_method = getattr(value, "item", None)
  if callable(item_method):
    return item_method()
  
  raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")
