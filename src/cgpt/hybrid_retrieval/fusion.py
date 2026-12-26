"""Hybrid syllabus retrieval using Reciprocal Rank Fusion (RRF)."""

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

from cgpt.retrieval.retriever import retrieve_syllabus

def reciprocal_rank_fusion(
  dense_results: Sequence[Any],
  sparse_results: Sequence[Mapping[str, Any]],
  rrf_k: int = 60,
  top_k: int = 5
) -> list[dict[str, Any]]:
  """Fuse dense and sparse ranked results using Reciprocal Rank Fusion.

  The original dense and sparse scores are retained for inspection, but only
  result positions contribute to the fused RRF score.

  Args:
    dense_results: Qdrant point objects with ``id``, ``score``, and
      ``payload`` attributes (or equivalent mapping keys).
    sparse_results: BM25 result mappings containing ``chunk_id``, ``score``,
      ``text``, and ``metadata``.
    rrf_k: Positive RRF ranking constant.
    top_k: Maximum number of fused results to return.

  Returns:
    Fused results sorted by descending ``rrf_score``.

  Raises:
    TypeError: If an argument or result has an invalid type.
    ValueError: If parameters or required result fields are invalid.
  """
  for name, value in {"rrf_k": rrf_k, "top_k": top_k}.items():
    if isinstance(value, bool) or not isinstance(value, int):
      raise TypeError(f"{name} must be an integer.")
    
    if value <= 0:
      raise ValueError(f"{name} must be greater than zero.")

  if isinstance(dense_results, (str, bytes)) or not isinstance(dense_results, Sequence):
    raise TypeError("dense_results must be a sequence.")
  
  if isinstance(sparse_results, (str, bytes)) or not isinstance(sparse_results, Sequence):
    raise TypeError("sparse_results must be a sequence of mappings.")

  fused: dict[str, dict[str, Any]] = {}
  seen_dense: set[str] = set()
  seen_sparse: set[str] = set()

  def read_field(item: Any, field: str) -> Any:
    """Read a field from either a mapping or an attribute-based object."""
    return item.get(field) if isinstance(item, Mapping) else getattr(item, field, None)

  def validate_common(chunk_id: Any, text: Any, metadata: Any, source: str) -> str:
    if chunk_id is None:
      raise ValueError(f"{source} result is missing chunk_id.")
    
    normalized_id = str(chunk_id)
    if not normalized_id.strip():
      raise ValueError(f"{source} result has an empty chunk_id.")
    
    if not isinstance(text, str) or not text.strip():
      raise ValueError(f"{source} result {normalized_id!r} has invalid text.")
    
    if not isinstance(metadata, Mapping):
      raise TypeError(f"{source} result {normalized_id!r} metadata must be a mapping.")
    
    return normalized_id

  for rank, result in enumerate(dense_results, start=1):
    payload = read_field(result, "payload")
    if not isinstance(payload, Mapping):
      raise TypeError(f"dense_results[{rank - 1}].payload must be a mapping.")
    
    chunk_id = validate_common(read_field(result, "id"), payload.get("text"), payload.get("metadata"), "Dense")
    if chunk_id in seen_dense:
      raise ValueError(f"Duplicate dense chunk_id: {chunk_id!r}.")
    seen_dense.add(chunk_id)

    raw_score = read_field(result, "score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
      raise TypeError(f"Dense score for chunk {chunk_id!r} must be numeric.")
    
    dense_score = float(raw_score)
    if not isfinite(dense_score):
      raise ValueError(f"Dense score for chunk {chunk_id!r} must be finite.")

    fused.setdefault(
      chunk_id,{
        "chunk_id": chunk_id,
        "rrf_score": 0.0,
        "dense_score": None,
        "sparse_score": None,
        "dense_rank": None,
        "sparse_rank": None,
        "text": payload["text"],
        "metadata": dict(payload["metadata"]),
    })
    fused[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)
    fused[chunk_id]["dense_score"] = dense_score
    fused[chunk_id]["dense_rank"] = rank

  for rank, result in enumerate(sparse_results, start=1):
    if not isinstance(result, Mapping):
      raise TypeError(f"sparse_results[{rank - 1}] must be a mapping.")
    
    chunk_id = validate_common(result.get("chunk_id"), result.get("text"), result.get("metadata"), "Sparse")
    if chunk_id in seen_sparse:
      raise ValueError(f"Duplicate sparse chunk_id: {chunk_id!r}.")
    seen_sparse.add(chunk_id)

    raw_score = result.get("score")
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
      raise TypeError(f"Sparse score for chunk {chunk_id!r} must be numeric.")

    sparse_score = float(raw_score)
    if not isfinite(sparse_score):
      raise ValueError(f"Sparse score for chunk {chunk_id!r} must be finite.")

    fused.setdefault(
      chunk_id,{
        "chunk_id": chunk_id,
        "rrf_score": 0.0,
        "dense_score": None,
        "sparse_score": None,
        "dense_rank": None,
        "sparse_rank": None,
        "text": result["text"],
        "metadata": dict(result["metadata"]),
    })
    fused[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)
    fused[chunk_id]["sparse_score"] = sparse_score
    fused[chunk_id]["sparse_rank"] = rank

  ranked = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
  return ranked[:top_k]


def retrieve_hybrid(
  query: str,
  client: Any,
  collection_name: str,
  bm25_retriever: Any,
  *,
  top_k: int = 5,
  retrieval_k: int = 20,
  rrf_k: int = 60,
  department: str | None = None,
  semester: str | None = None,
  course_code: str | None = None,
  chunk_type: str | None = None,
  score_threshold: float | None = None,
) -> list[dict[str, Any]]:
  """Retrieve syllabus chunks with dense and BM25 search, then fuse rankings.

  Both retrievers receive the same optional metadata filters. Dense retrieval
  uses the configured Qdrant client; sparse retrieval uses the supplied
  reusable ``BM25Retriever`` instance.

  Args:
    query: Natural-language question.
    client: Configured Qdrant client exposing ``query_points``.
    collection_name: Existing Qdrant collection name.
    bm25_retriever: Initialized BM25 retriever exposing ``search``.
    top_k: Number of fused results to return.
    retrieval_k: Number of candidates requested from each retriever.
    rrf_k: Positive Reciprocal Rank Fusion constant.
    department: Optional exact department filter.
    semester: Optional exact semester filter.
    course_code: Optional exact course-code filter.
    chunk_type: Optional exact chunk-type filter.
    score_threshold: Optional minimum dense similarity score in [0, 1].

  Returns:
    Fused results ordered by descending RRF score.

  Raises:
    TypeError: If an argument has an invalid type.
    ValueError: If a numeric parameter is outside its valid range.
  """
  if not isinstance(query, str):
    raise TypeError("query must be a string.")
  
  if not query.strip():
    raise ValueError("query cannot be empty.")
  
  if client is None or not callable(getattr(client, "query_points", None)):
    raise TypeError("client must expose a callable query_points method.")
  
  if not isinstance(collection_name, str):
    raise TypeError("collection_name must be a string.")
  
  if not collection_name.strip():
    raise ValueError("collection_name cannot be empty.")
  
  if bm25_retriever is None or not callable(getattr(bm25_retriever, "search", None)):
    raise TypeError("bm25_retriever must expose a callable search method.")

  for name, value in {"top_k": top_k, "retrieval_k": retrieval_k, "rrf_k": rrf_k}.items():
    if isinstance(value, bool) or not isinstance(value, int):
      raise TypeError(f"{name} must be an integer.")
    if value <= 0:
      raise ValueError(f"{name} must be greater than zero.")

  filters = {
    "department": department,
    "semester": semester,
    "course_code": course_code,
    "chunk_type": chunk_type,
  }
  for name, value in filters.items():
    if value is not None:
        if not isinstance(value, str):
          raise TypeError(f"{name} must be a string or None.")
        if not value.strip():
          raise ValueError(f"{name} cannot be empty.")

  if score_threshold is not None:
    if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
      raise TypeError("score_threshold must be numeric or None.")
    if not 0.0 <= float(score_threshold) <= 1.0:
      raise ValueError("score_threshold must be between 0.0 and 1.0.")

  dense_results = retrieve_syllabus(
    query=query,
    client=client,
    collection_name=collection_name,
    top_k=retrieval_k,
    department=department,
    semester=semester,
    course_code=course_code,
    chunk_type=chunk_type,
    score_threshold=score_threshold,
  )
  sparse_results = bm25_retriever.search(
    query=query,
    top_k=retrieval_k,
    department=department,
    semester=semester,
    course_code=course_code,
    chunk_type=chunk_type,
  )

  if isinstance(sparse_results, (str, bytes)) or not isinstance(sparse_results, Sequence):
    raise TypeError("BM25 search must return a sequence of result mappings.")

  # BM25 can return zero/negative scores; keep only positive lexical matches.
  positive_sparse_results: list[Mapping[str, Any]] = []
  for index, result in enumerate(sparse_results):
    if not isinstance(result, Mapping):
      raise TypeError(f"BM25 result at index {index} must be a mapping.")
    
    score = result.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
      raise TypeError(f"BM25 score at index {index} must be numeric.")
    
    if not isfinite(float(score)):
      raise ValueError(f"BM25 score at index {index} must be finite.")
    
    if float(score) > 0.0:
      positive_sparse_results.append(result)

  return reciprocal_rank_fusion(
    dense_results=dense_results,
    sparse_results=positive_sparse_results,
    rrf_k=rrf_k,
    top_k=top_k,
  )
