"""BM25-based sparse retrieval for syllabus chunks.

This module keeps tokenization, BM25 index construction, and metadata-filtered
retrieval independent from notebook code.
"""

from collections.abc import Mapping, Sequence
from typing import Any


def tokenize_text(text: str) -> list[str]:
  """Normalize text to lowercase whitespace-separated tokens.

  Args:
    text: Text to tokenize.

  Returns:
    A list of lowercase tokens.

  Raises:
    TypeError: If ``text`` is not a string.
    ValueError: If ``text`` is empty or contains only whitespace.
  """
  if not isinstance(text, str):
    raise TypeError("text must be a string.")
  if not text.strip():
    raise ValueError("text cannot be empty.")
  
  return text.lower().split()


def build_bm25_documents(
  embedded_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
  """Extract the text and metadata required by BM25 from embedded records.

  Embedding vectors are omitted because BM25 operates on tokenized text.

  Args:
    embedded_records: Records containing ``chunk_id``, ``text``, and
      ``metadata`` fields.

  Returns:
    A list of normalized BM25 document dictionaries.

  Raises:
    TypeError: If the input or a record has an invalid type.
    ValueError: If required values are empty, missing, or duplicated.
  """
  if isinstance(embedded_records, (str, bytes)) or not isinstance(embedded_records, Sequence):
    raise TypeError("embedded_records must be a sequence of mappings.")


  documents: list[dict[str, Any]] = []
  seen_chunk_ids: set[str] = set()
  for index, record in enumerate(embedded_records):
    if not isinstance(record, Mapping):
      raise TypeError(f"embedded_records[{index}] must be a mapping.")


    chunk_id = record.get("chunk_id")
    text = record.get("text")
    metadata = record.get("metadata")
    if not isinstance(chunk_id, str):
      raise TypeError(f"embedded_records[{index}].chunk_id must be a string.")

    if not chunk_id.strip():
      raise ValueError(f"embedded_records[{index}].chunk_id cannot be empty.")

    if chunk_id in seen_chunk_ids:
      raise ValueError(f"Duplicate chunk_id found: {chunk_id!r}.")

    if not isinstance(text, str):
      raise TypeError(f"embedded_records[{index}].text must be a string.")
    
    if not text.strip():
      raise ValueError(f"embedded_records[{index}].text cannot be empty.")
    
    if not isinstance(metadata, Mapping):
      raise TypeError(f"embedded_records[{index}].metadata must be a mapping.")

    documents.append({
      "chunk_id": chunk_id, 
      "text": text, 
      "metadata": dict(metadata)
    })
    
    seen_chunk_ids.add(chunk_id)

  if not documents:
    raise ValueError("embedded_records cannot be empty.")
  
  return documents


class BM25Retriever:
  """In-memory BM25 index for syllabus chunks with metadata filtering."""

  def __init__(
      self,
      documents: Sequence[Mapping[str, Any]],
      *,
      k1: float = 1.5,
      b: float = 0.75,
      epsilon: float = 0.25,
  ) -> None:
    """Validate documents and build a BM25Okapi index.

    Args:
      documents: Prepared documents with chunk ID, text, and metadata.
      k1: BM25 term-frequency saturation parameter.
      b: BM25 document-length normalization parameter.
      epsilon: BM25 IDF floor parameter.

    Raises:
      TypeError: If an argument has an invalid type.
      ValueError: If documents or BM25 parameters are invalid.
      ImportError: If ``rank-bm25`` is not installed.
    """
    for name, value in {"k1": k1, "b": b, "epsilon": epsilon}.items():
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
      if value < 0:
        raise ValueError(f"{name} must be non-negative.")

    if not 0 <= b <= 1:
      raise ValueError("b must be between 0 and 1.")

    self.documents = build_bm25_documents(documents)
    self.corpus = [tokenize_text(doc["text"]) for doc in self.documents]

    try:
      from rank_bm25 import BM25Okapi
    except ImportError as exc:
      raise ImportError(
        "Install the BM25 dependency with `uv add rank-bm25`."
      ) from exc

    self._index = BM25Okapi(self.corpus, k1=float(k1), b=float(b), epsilon=float(epsilon))

  def search(
    self,
    query: str,
    top_k: int = 5,
    *,
    department: str | None = None,
    semester: str | None = None,
    course_code: str | None = None,
    chunk_type: str | None = None,
  ) -> list[dict[str, Any]]:
    """Return top-scoring chunks, optionally filtered by metadata.

    Args:
      query: Natural-language search query.
      top_k: Maximum number of results to return.
      department: Optional exact department filter.
      semester: Optional exact semester filter.
      course_code: Optional exact course-code filter.
      chunk_type: Optional exact chunk-type filter.

    Returns:
      Results ordered by descending BM25 score. Each result contains
      ``chunk_id``, ``score``, ``text``, and ``metadata``.

    Raises:
      TypeError: If an argument has an invalid type.
      ValueError: If the query is empty or top_k is not positive.
    """
    if not isinstance(query, str):
      raise TypeError("query must be a string.")

    if not query.strip():
      raise ValueError("query cannot be empty.")
    
    if isinstance(top_k, bool) or not isinstance(top_k, int):
      raise TypeError("top_k must be an integer.")
    
    if top_k <= 0:
      raise ValueError("top_k must be greater than zero.")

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


    scores = self._index.get_scores(tokenize_text(query))
    results: list[dict[str, Any]] = []
    for index, raw_score in enumerate(scores):
      document = self.documents[index]
      metadata = document["metadata"]
      if any(
        expected is not None and metadata.get(field) != expected
        for field, expected in filters.items()
      ):
        continue

      results.append({
        "chunk_id": document["chunk_id"],
        "score": float(raw_score),
        "text": document["text"],
        "metadata": metadata,
      })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]
