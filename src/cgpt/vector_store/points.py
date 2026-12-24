"""Convert and validate JSONL embedding records as Qdrant points."""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID


def validate_records(records: Sequence[Mapping[str, Any]], *, vector_size: int = 1024, require_unique_ids: bool = True) -> None:
  """Validate the record shape, UUID identifiers, vector dimensions, and metadata."""
  if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
    raise TypeError("records must be a sequence of mappings.")
  
  if not isinstance(vector_size, int) or vector_size <= 0:
    raise ValueError("vector_size must be a positive int.")
  
  if not isinstance(require_unique_ids, bool):
    raise TypeError("require_unique_ids must be bool.")

  seen: set[str] = set()
  for index, record in enumerate(records):
    if not isinstance(record, Mapping):
      raise TypeError(f"records[{index}] must be a mapping.")
    chunk_id = record.get("chunk_id")

    if not isinstance(chunk_id, str):
      raise TypeError(f"records[{index}].chunk_id must be a string UUID.")
    try:
      UUID(chunk_id)
    except ValueError as exc:
      raise ValueError(f"records[{index}].chunk_id is not a valid UUID.") from exc

    if require_unique_ids and chunk_id in seen:
      raise ValueError(f"Duplicate chunk_id found: {chunk_id}")

    seen.add(chunk_id)
    if not isinstance(record.get("text"), str) or not record["text"].strip():
      raise TypeError(f"records[{index}].text must be a non-empty string.")

    if not isinstance(record.get("metadata"), Mapping):
      raise TypeError(f"records[{index}].metadata must be a mapping.")
    
    vector = record.get("embedding")
    if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
      raise TypeError(f"records[{index}].embedding must be a sequence.")

    if len(vector) != vector_size:
      raise ValueError(f"records[{index}] vector has {len(vector)} dimensions; expected {vector_size}.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vector):
      raise TypeError(f"records[{index}].embedding must contain only numeric values.")


def records_to_points(records: Sequence[Mapping[str, Any]], *, vector_size: int = 1024) -> list[Any]:
  """Convert validated records to Qdrant PointStruct instances."""
  validate_records(records, vector_size=vector_size)

  from qdrant_client.models import PointStruct
  return [
    PointStruct(
      id=record["chunk_id"],
      vector=[float(value) for value in record["embedding"]],
      payload={"text": record["text"], "metadata": dict(record["metadata"])},
    )
    for record in records
  ]
