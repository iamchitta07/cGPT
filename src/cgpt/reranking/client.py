"""HTTP client helpers for the Text Embeddings Inference reranker service."""

from __future__ import annotations
from typing import Any
import requests

def check_reranker_health(
  base_url: str = "http://localhost:8081",
  *,
  timeout: float = 10.0,
) -> bool:
  """Check whether the reranker service is healthy.

  Args:
    base_url: Base URL of the TEI reranker service.
    timeout: Request timeout in seconds.

  Returns:
    True when the health endpoint responds successfully.

  Raises:
    TypeError: If an argument has an invalid type.
    ValueError: If the URL is empty or timeout is not positive.
    requests.RequestException: If the service cannot be reached.
  """
  if not isinstance(base_url, str) or not base_url.strip():
    raise ValueError("base_url must be a non-empty string.")
  if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
    raise TypeError("timeout must be a number.")
  if timeout <= 0:
    raise ValueError("timeout must be greater than zero.")

  response = requests.get(
    f"{base_url.rstrip('/')}/health",
    timeout=float(timeout),
  )
  response.raise_for_status()
  
  return True


def request_reranker_scores(
  query: str,
  documents: list[str],
  *,
  base_url: str = "http://localhost:8081",
  timeout: float = 120.0,
  raw_scores: bool = False,
) -> list[dict[str, Any]]:
  """Send a query and candidate documents to the TEI rerank endpoint.

  Args:
    query: Non-empty natural-language query.
    documents: Candidate document texts, in their original order.
    base_url: Base URL of the TEI reranker service.
    timeout: Request timeout in seconds.
    raw_scores: Whether TEI should return un-normalized scores.

  Returns:
    TEI result objects containing each document index and relevance score.

  Raises:
    TypeError: If an argument has an invalid type.
    ValueError: If query/documents are invalid or timeout is not positive.
    requests.RequestException: If the HTTP request fails.
    RuntimeError: If the response payload is malformed.
  """
  if not isinstance(query, str) or not query.strip():
    raise ValueError("query must be a non-empty string.")
  if not isinstance(documents, list):
    raise TypeError("documents must be a list of strings.")
  if not documents:
    return []
  if any(not isinstance(doc, str) or not doc.strip() for doc in documents):
    raise ValueError("Every document must be a non-empty string.")
  if not isinstance(base_url, str) or not base_url.strip():
    raise ValueError("base_url must be a non-empty string.")
  if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
    raise TypeError("timeout must be a number.")
  if timeout <= 0:
    raise ValueError("timeout must be greater than zero.")
  if not isinstance(raw_scores, bool):
    raise TypeError("raw_scores must be a boolean.")

  response = requests.post(
    f"{base_url.rstrip('/')}/rerank",
    json={"query": query, "texts": documents, "raw_scores": raw_scores},
    timeout=float(timeout),
  )
  if not response.ok:
    print("Reranker API Status:", response.status_code)
    print("Reranker API Response:", response.text)

  response.raise_for_status()

  payload = response.json()

  if not isinstance(payload, list):
    raise RuntimeError("Reranker response must be a list.")
  for item in payload:
    if not isinstance(item, dict) or "index" not in item or "score" not in item:
      raise RuntimeError("Reranker response contains a malformed result.")
  
  return payload
