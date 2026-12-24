"""Qdrant upload, retrieval, and similarity-search operations."""

from collections.abc import Sequence
from typing import Any


def upload_points(client: Any, collection_name: str, points: Sequence[Any], *, batch_size: int = 128, wait: bool = True) -> int:
  """Upsert Qdrant points in batches and return the number submitted."""
  if client is None or not callable(getattr(client, "upsert", None)):
    raise TypeError("client must be a configured Qdrant client.")
  
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
    raise TypeError("points must be a sequence.")
  
  if not isinstance(batch_size, int) or batch_size <= 0:
    raise ValueError("batch_size must be a positive int.")
  
  if not isinstance(wait, bool):
    raise TypeError("wait must be bool.")
  
  total = len(points)
  for start in range(0, total, batch_size):
    batch = points[start : start + batch_size]
    client.upsert(collection_name=collection_name, points=list(batch), wait=wait)
    print(f"Uploaded {min(start + len(batch), total)}/{total} points")
  
  return total


def retrieve_points(client: Any, collection_name: str, point_ids: Sequence[str], *, with_payload: bool = True, with_vectors: bool = True) -> list[Any]:
  """Retrieve points by ID, optionally including payloads and vectors."""
  if client is None or not callable(getattr(client, "retrieve", None)):
    raise TypeError("client must be a configured Qdrant client.")
  
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if isinstance(point_ids, (str, bytes)) or not isinstance(point_ids, Sequence):
    raise TypeError("point_ids must be a sequence of IDs.")
  
  if any(not isinstance(point_id, str) or not point_id.strip() for point_id in point_ids):
    raise TypeError("every point ID must be a non-empty string.")
  
  if not isinstance(with_payload, bool) or not isinstance(with_vectors, bool):
    raise TypeError("with_payload and with_vectors must be bool.")
  
  return client.retrieve(
    collection_name=collection_name, ids=list(point_ids),
    with_payload=with_payload, with_vectors=with_vectors,
  )


def search_points(client: Any, collection_name: str, query_vector: Sequence[float], *, limit: int = 5, with_payload: bool = True, with_vectors: bool = False) -> list[Any]:
  """Run dense-vector similarity search and return ranked Qdrant points."""
  if client is None or not callable(getattr(client, "query_points", None)):
    raise TypeError("client must be a configured Qdrant client.")
  
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if isinstance(query_vector, (str, bytes)) or not isinstance(query_vector, Sequence):
    raise TypeError("query_vector must be a sequence of numbers.")
  
  if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in query_vector):
    raise TypeError("query_vector must contain only numeric values.")
  
  if not isinstance(limit, int) or limit <= 0:
    raise ValueError("limit must be a positive int.")
  
  if not isinstance(with_payload, bool) or not isinstance(with_vectors, bool):
    raise TypeError("with_payload and with_vectors must be bool.")
  
  response = client.query_points(
    collection_name=collection_name,
    query=[float(value) for value in query_vector],
    limit=limit,
    with_payload=with_payload,
    with_vectors=with_vectors,
  )

  return response.points
