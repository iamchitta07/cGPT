"""Qdrant client construction."""

from typing import Any

def create_qdrant_client(url: str = "http://localhost:6333", *, timeout: float = 10.0) -> Any:
  """Create a QdrantClient connected to ``url``."""
  if not isinstance(url, str) or not url.strip():
    raise TypeError("url must be a non-empty string.")

  if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
    raise ValueError("timeout must be a positive number.")

  try:
    from qdrant_client import QdrantClient
  except ImportError as exc:
    raise ImportError("Install the 'qdrant-client' package to use Qdrant.") from exc

  return QdrantClient(url=url, timeout=int(timeout))
