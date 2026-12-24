"""Ranking metrics used to evaluate retrieval quality."""
import math
from collections.abc import Iterable, Sequence


def _validate_k(k: int) -> None:
  """Ensure a metric cutoff is a positive integer."""
  if isinstance(k, bool) or not isinstance(k, int):
    raise TypeError("k must be an integer.")

  if k <= 0:
    raise ValueError("k must be greater than zero.")


def _validated_relevant_ids(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> set[str]:
  """Validate chunk ID inputs and normalize relevant IDs to a set."""
  if isinstance(retrieved_ids, (str, bytes)) or not isinstance(retrieved_ids, Sequence):
    raise TypeError("retrieved_ids must be a sequence of strings.")

  if any(not isinstance(value, str) or not value for value in retrieved_ids):
    raise TypeError("retrieved_ids must contain non-empty strings.")

  if isinstance(relevant_ids, (str, bytes)) or not isinstance(relevant_ids, Iterable):
    raise TypeError("relevant_ids must be an iterable of strings.")

  relevant = set(relevant_ids)
  if any(not isinstance(value, str) or not value for value in relevant):
    raise TypeError("relevant_ids must contain non-empty strings.")

  return relevant


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
  """Calculate Precision@K as relevant results in the first K divided by K."""
  _validate_k(k)
  relevant = _validated_relevant_ids(retrieved_ids, relevant_ids)
  return sum(value in relevant for value in retrieved_ids[:k]) / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
  """Calculate Recall@K as relevant results in the first K divided by all relevant IDs."""
  _validate_k(k)
  
  relevant = _validated_relevant_ids(retrieved_ids, relevant_ids)
  if not relevant:
    return 0.0
  
  return sum(value in relevant for value in retrieved_ids[:k]) / len(relevant)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
  """Return the reciprocal rank of the first relevant result, or zero if absent."""
  relevant = _validated_relevant_ids(retrieved_ids, relevant_ids)
  for rank, value in enumerate(retrieved_ids, start=1):
    if value in relevant:
      return 1.0 / rank
    
  return 0.0


def mean_reciprocal_rank(evaluation_results: Iterable[tuple[Sequence[str], Iterable[str]]]) -> float:
  """Average reciprocal rank over a collection of query result pairs."""

  if isinstance(evaluation_results, (str, bytes)) or not isinstance(evaluation_results, Iterable):
    raise TypeError("evaluation_results must be an iterable of pairs.")
  
  scores = []
  for index, pair in enumerate(evaluation_results):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
      raise TypeError(f"evaluation_results[{index}] must be a (retrieved_ids, relevant_ids) pair.")
    scores.append(reciprocal_rank(pair[0], pair[1]))
  
  return sum(scores) / len(scores) if scores else 0.0


def dcg_at_k(relevance_scores: Sequence[float], k: int) -> float:
  """Calculate DCG@K using logarithmic rank discounting."""
  _validate_k(k)
  if isinstance(relevance_scores, (str, bytes)) or not isinstance(relevance_scores, Sequence):
    raise TypeError("relevance_scores must be a sequence of non-negative numbers.")

  for value in relevance_scores:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise TypeError("relevance_scores must contain only numeric values.")
    if value < 0:
      raise ValueError("relevance scores cannot be negative.")
  
  return sum(float(value) / math.log2(rank + 1)
          for rank, value in enumerate(relevance_scores[:k], start=1))


def ndcg_at_k(relevance_scores: Sequence[float], k: int) -> float:
  """Calculate NDCG@K by dividing observed DCG by ideal sorted DCG."""
  _validate_k(k)
  actual = dcg_at_k(relevance_scores, k)
  ideal = dcg_at_k(sorted(relevance_scores, reverse=True), k)
  
  return actual / ideal if ideal else 0.0


def calculate_average_metrics(metrics: Sequence[dict[str, float]]) -> dict[str, float]:
  """Calculate macro averages for precision, recall, MRR, and NDCG."""
  if isinstance(metrics, (str, bytes)) or not isinstance(metrics, Sequence):
    raise TypeError("metrics must be a sequence of dictionaries.")
  
  if not metrics:
    raise ValueError("No evaluation results available.")
  
  required = {"precision", "recall", "rr", "ndcg"}
  for index, item in enumerate(metrics):
    if not isinstance(item, dict):
      raise TypeError(f"metrics[{index}] must be a dictionary.")
    
    missing = required - item.keys()
    if missing:
      raise ValueError(f"metrics[{index}] is missing keys: {sorted(missing)}.")
    
    if any(isinstance(item[key], bool) or not isinstance(item[key], (int, float)) for key in required):
      raise TypeError(f"metrics[{index}] values must be numeric.")

  count = len(metrics)
  return {
    "Precision@K": sum(item["precision"] for item in metrics) / count,
    "Recall@K": sum(item["recall"] for item in metrics) / count,
    "MRR": sum(item["rr"] for item in metrics) / count,
    "NDCG@K": sum(item["ndcg"] for item in metrics) / count,
  }
