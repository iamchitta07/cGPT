"""End-to-end hybrid retrieval followed by reranking."""

from __future__ import annotations

from typing import Any, Protocol

from cgpt.hybrid_retrieval.fusion import retrieve_hybrid
from .reranker import rerank_candidates


class BM25RetrieverProtocol(Protocol):
  """Structural type for the BM25 retriever accepted by hybrid retrieval."""

  def search(self, query: str, top_k: int = ...) -> list[Any]:
    """Return sparse retrieval results for a query."""


def retrieve_reranked(
  query: str,
  *,
  client: Any,
  collection_name: str,
  bm25_retriever: Any,
  top_k: int = 5,
  candidate_k: int = 20,
  retrieval_k: int = 30,
  rrf_k: int = 60,
  department: str | None = None,
  semester: str | None = None,
  course_code: str | None = None,
  chunk_type: str | None = None,
  score_threshold: float | None = None,
  reranker_url: str = "http://localhost:8081",
  reranker_timeout: float = 120.0,
) -> list[dict[str, Any]]:
  """Run hybrid retrieval and rerank its candidate set.

  Metadata filters are applied during hybrid retrieval, before reranking.

  Args:
    query: Natural-language query.
    client: Configured Qdrant client.
    collection_name: Existing Qdrant collection name.
    bm25_retriever: Initialized sparse BM25 retriever.
    top_k: Number of final reranked results.
    candidate_k: Number of hybrid candidates passed to the reranker.
    retrieval_k: Candidate depth used by each underlying retriever.
    rrf_k: Reciprocal-rank-fusion constant.
    department: Optional department metadata filter.
    semester: Optional semester metadata filter.
    course_code: Optional course-code metadata filter.
    chunk_type: Optional chunk-type metadata filter.
    score_threshold: Optional dense-retrieval score threshold.
    reranker_url: Base URL of the TEI reranker service.
    reranker_timeout: Reranker HTTP timeout in seconds.

  Returns:
    Final candidates ordered by reranker relevance score.

  Raises:
    TypeError: If argument types are invalid.
    ValueError: If retrieval parameters or filters are invalid.
  """
  if not isinstance(query, str) or not query.strip():
    raise ValueError("query must be a non-empty string.")
  if client is None:
    raise TypeError("client must not be None.")
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise ValueError("collection_name must be a non-empty string.")
  if bm25_retriever is None:
    raise TypeError("bm25_retriever must not be None.")

  for name, value in {
    "top_k": top_k,
    "candidate_k": candidate_k,
    "retrieval_k": retrieval_k,
    "rrf_k": rrf_k,
  }.items():
    if isinstance(value, bool) or not isinstance(value, int):
      raise TypeError(f"{name} must be an integer.")
    if value <= 0:
      raise ValueError(f"{name} must be greater than zero.")
  if top_k > candidate_k:
    raise ValueError("top_k cannot exceed candidate_k.")

  for name, value in {
    "department": department,
    "semester": semester,
    "course_code": course_code,
    "chunk_type": chunk_type,
  }.items():
    if value is not None and (not isinstance(value, str) or not value.strip()):
      raise ValueError(f"{name} must be None or a non-empty string.")
  if score_threshold is not None:
    if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
      raise TypeError("score_threshold must be numeric or None.")
    if not 0.0 <= float(score_threshold) <= 1.0:
      raise ValueError("score_threshold must be between 0.0 and 1.0.")

  candidates = retrieve_hybrid(
    query=query,
    client=client,
    collection_name=collection_name,
    bm25_retriever=bm25_retriever,
    top_k=candidate_k,
    retrieval_k=retrieval_k,
    rrf_k=rrf_k,
    department=department,
    semester=semester,
    course_code=course_code,
    chunk_type=chunk_type,
    score_threshold=score_threshold,
  )
  
  return rerank_candidates(
    query=query,
    candidates=candidates,
    top_k=top_k,
    base_url=reranker_url,
    timeout=reranker_timeout,
  )
