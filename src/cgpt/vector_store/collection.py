"""Qdrant collection configuration and lifecycle helpers."""

from typing import Any

DEFAULT_COLLECTION_NAME = "cgpt_syllabus"
DEFAULT_VECTOR_SIZE = 1024


def get_collection_config(collection_name: str = DEFAULT_COLLECTION_NAME, vector_size: int = DEFAULT_VECTOR_SIZE, embedding_model: str = "bge-m3:latest") -> dict[str, Any]:
  """Return the collection settings used by the syllabus vector store."""
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if not isinstance(vector_size, int) or vector_size <= 0:
    raise ValueError("vector_size must be a positive int.")
  
  if not isinstance(embedding_model, str) or not embedding_model.strip():
    raise TypeError("embedding_model must be a non-empty string.")
  
  return {
    "collection_name": collection_name,
    "vector_size": vector_size,
    "distance_metric": "COSINE",
    "embedding_model": embedding_model,
    "vector_type": "dense",
  }


def ensure_collection(client: Any, collection_name: str = DEFAULT_COLLECTION_NAME, vector_size: int = DEFAULT_VECTOR_SIZE) -> bool:
  """Create a cosine-distance collection if absent; otherwise leave it unchanged."""
  if client is None or not callable(getattr(client, "collection_exists", None)):
    raise TypeError("client must be a configured Qdrant client.")
  
  if not isinstance(collection_name, str) or not collection_name.strip():
    raise TypeError("collection_name must be a non-empty string.")
  
  if not isinstance(vector_size, int) or vector_size <= 0:
    raise ValueError("vector_size must be a positive int.")
  
  from qdrant_client.models import Distance, VectorParams
  if not client.collection_exists(collection_name):
    client.create_collection(
      collection_name=collection_name,
      vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    return True
  
  return False
