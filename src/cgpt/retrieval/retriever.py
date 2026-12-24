"""Embedding-based syllabus retrieval from Qdrant."""
from typing import Any
from cgpt.embeddings.generator import embed_text

def retrieve_syllabus(
  query: str,
  client: Any,
  collection_name: str,
  *,
  top_k: int = 5,
  department: str | None = None,
  semester: str | None = None,
  course_code: str | None = None,
  chunk_type: str | None = None,
  score_threshold: float | None = None,
  embedding_model: str = "bge-m3:latest",
) -> list[Any]:
  """Retrieve ranked syllabus chunks, optionally filtering by payload metadata.

  Args:
    query: Natural-language question.
    client: Configured Qdrant client exposing ``query_points``.
    collection_name: Existing Qdrant collection name.
    top_k: Maximum number of points to return.
    department: Optional exact department filter.
    semester: Optional exact semester filter.
    course_code: Optional exact course-code filter.
    chunk_type: Optional exact chunk-type filter.
    score_threshold: Optional Qdrant minimum similarity score (0 to 1).
    embedding_model: Ollama embedding model for query encoding.

  Returns:
    Ranked Qdrant point objects with payloads.

  Raises:
    TypeError: When an argument has an invalid type.
    ValueError: When a numeric argument is outside its valid range.
  """

  if not isinstance(query, str) or not query.strip():
    raise TypeError("query must be a non-empty string.")
  
  if client is None or not callable(getattr(client, "query_points", None)):
    raise TypeError("client must expose a callable query_points method.")
  
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if isinstance(top_k, bool) or not isinstance(top_k, int):
    raise TypeError("top_k must be an integer.")

  if top_k <= 0:
    raise ValueError("top_k must be greater than zero.")
  
  for name, value in {"department": department, "semester": semester, "course_code": course_code, "chunk_type": chunk_type}.items():
    if value is not None and (not isinstance(value, str) or not value.strip()):
      raise TypeError(f"{name} must be None or a non-empty string.")

  if score_threshold is not None:
    if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
      raise TypeError("score_threshold must be None or numeric.")
    if not 0.0 <= float(score_threshold) <= 1.0:
      raise ValueError("score_threshold must be between 0.0 and 1.0.")
  if not isinstance(embedding_model, str) or not embedding_model.strip():
    raise TypeError("embedding_model must be a non-empty string.")

  try:
    from qdrant_client.models import (
      Filter,
      FieldCondition,
      MatchValue,
      Condition,
    )
  except ImportError as exc:
    raise ImportError("Install 'qdrant-client' to use syllabus retrieval.") from exc

  query_vector = embed_text(query, model=embedding_model)
  conditions: list[Condition] = []

  for key, value in {
    "department": department,
    "semester": semester,
    "course_code": course_code,
    "chunk_type": chunk_type,
  }.items():
    if value is not None:
      conditions.append(FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value)))

  query_filter = Filter(must=conditions) if conditions else None
  response = client.query_points(
    collection_name=collection_name,
    query=[float(value) for value in query_vector],
    query_filter=query_filter,
    limit=top_k,
    score_threshold=float(score_threshold) if score_threshold is not None else None,
    with_payload=True,
    with_vectors=False,
  )

  return list(response.points)
