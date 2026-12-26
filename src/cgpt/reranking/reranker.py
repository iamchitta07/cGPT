"""Candidate reranking functions."""

from __future__ import annotations
from typing import Any
from .client import request_reranker_scores


def rerank_candidates(
  query: str,
  candidates: list[dict[str, Any]],
  top_k: int = 5,
  *,
  base_url: str = "http://localhost:8081",
  timeout: float = 120.0,
) -> list[dict[str, Any]]:
  """Rerank retrieved candidates with the configured TEI reranker.

  Each candidate must contain a non-empty ``text`` field. The returned
  dictionaries are copies of the input candidates with ``reranker_score``
  and ``reranker_rank`` fields added.

  Args:
    query: Natural-language query.
    candidates: Candidate dictionaries returned by hybrid retrieval.
    top_k: Maximum number of reranked candidates to return.
    base_url: Base URL of the TEI reranker service.
    timeout: HTTP request timeout in seconds.

  Returns:
    Candidate dictionaries ordered by descending reranker score.

  Raises:
    TypeError: If argument types are invalid.
    ValueError: If values are invalid or candidate texts are missing.
    RuntimeError: If TEI returns invalid indices or scores.
  """
  if not isinstance(query, str) or not query.strip():
    raise ValueError("query must be a non-empty string.")
  if not isinstance(candidates, list):
    raise TypeError("candidates must be a list.")
  if isinstance(top_k, bool) or not isinstance(top_k, int):
    raise TypeError("top_k must be an integer.")
  if top_k <= 0:
    raise ValueError("top_k must be greater than zero.")
  if not candidates:
    return []
  for index, candidate in enumerate(candidates):
    if not isinstance(candidate, dict):
      raise TypeError(f"candidates[{index}] must be a dictionary.")
    text = candidate.get("text")
    if not isinstance(text, str) or not text.strip():
      raise ValueError(f"candidates[{index}]['text'] must be a non-empty string.")

  documents = [candidate["text"] for candidate in candidates]
  scores = request_reranker_scores(
    query,
    documents,
    base_url=base_url,
    timeout=timeout,
    raw_scores=False,
  )

  reranked: list[dict[str, Any]] = []
  seen_indices: set[int] = set()
  for result in scores:
    index = result["index"]
    score = result["score"]
    if isinstance(index, bool) or not isinstance(index, int):
      raise RuntimeError("Reranker returned a non-integer document index.")
    if index < 0 or index >= len(candidates):
      raise RuntimeError("Reranker returned an out-of-range document index.")
    if index in seen_indices:
      raise RuntimeError("Reranker returned a duplicate document index.")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
      raise RuntimeError("Reranker returned a non-numeric score.")

    seen_indices.add(index)
    item = candidates[index].copy()
    item["reranker_score"] = float(score)
    reranked.append(item)

  reranked.sort(key=lambda item: item["reranker_score"], reverse=True)
  for rank, item in enumerate(reranked, start=1):
    item["reranker_rank"] = rank

  return reranked[:top_k]
