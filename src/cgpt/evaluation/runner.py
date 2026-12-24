"""Dataset-level retrieval evaluation runner."""
from collections.abc import Callable, Sequence
from typing import Any
from .metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def evaluate_retrieval(dataset: Sequence[dict[str, Any]], retrieve_fn: Callable[..., Sequence[Any]], *, top_k: int = 5) -> list[dict[str, float]]:
  """Evaluate a retrieval callable against query/relevant-ID dataset entries.

  Each entry must contain ``query`` and ``relevant_chunk_ids``. The retrieval
  callable is invoked as ``retrieve_fn(query=..., top_k=...)`` and must return
  objects exposing an ``id`` attribute.
  """
  if isinstance(dataset, (str, bytes)) or not isinstance(dataset, Sequence):
    raise TypeError("dataset must be a sequence of dictionaries.")

  if not callable(retrieve_fn):
    raise TypeError("retrieve_fn must be callable.")

  if isinstance(top_k, bool) or not isinstance(top_k, int):
    raise TypeError("top_k must be an integer.")

  if top_k <= 0:
    raise ValueError("top_k must be greater than zero.")
  
  results_by_query: list[dict[str, float]] = []
  for index, item in enumerate(dataset):
    if not isinstance(item, dict):
      raise TypeError(f"dataset[{index}] must be a dictionary.")
  
    query, relevant_ids = item.get("query"), item.get("relevant_chunk_ids")
    if not isinstance(query, str) or not query.strip():
      raise TypeError(f"dataset[{index}].query must be a non-empty string.")
  
    if isinstance(relevant_ids, (str, bytes)) or not isinstance(relevant_ids, Sequence):
      raise TypeError(f"dataset[{index}].relevant_chunk_ids must be a sequence.")
  
    if any(not isinstance(value, str) or not value for value in relevant_ids):
      raise TypeError(f"dataset[{index}].relevant_chunk_ids must contain non-empty strings.")
  
    hits = retrieve_fn(query=query, top_k=top_k)
    retrieved_ids = []
    for hit in hits:
      point_id = getattr(hit, "id", None)
      if point_id is None:
        raise TypeError("Each retrieved hit must expose an id attribute.")
      retrieved_ids.append(str(point_id))
  
    relevant_set = set(relevant_ids)
    relevance = [1.0 if value in relevant_set else 0.0 for value in retrieved_ids]
    results_by_query.append({
      "precision": precision_at_k(retrieved_ids, relevant_ids, top_k),
      "recall": recall_at_k(retrieved_ids, relevant_ids, top_k),
      "rr": reciprocal_rank(retrieved_ids, relevant_ids),
      "ndcg": ndcg_at_k(relevance, top_k),
    })
    
  return results_by_query
