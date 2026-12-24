"""Build, save, and load embedding records in JSON Lines format."""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def build_embedded_records(chunks: Sequence[Any], embeddings: Sequence[Sequence[float]]) -> list[dict[str, Any]]:
  """Pair chunks and vectors into JSON-serializable records after strict validation."""
  if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
    raise TypeError("chunks must be a sequence.")
  
  if isinstance(embeddings, (str, bytes)) or not isinstance(embeddings, Sequence):
    raise TypeError("embeddings must be a sequence.")
  
  if len(chunks) != len(embeddings):
    raise ValueError("chunks and embeddings must have equal lengths.")
  
  records: list[dict[str, Any]] = []
  for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
    chunk_id = getattr(chunk, "chunk_id", None)
    text = getattr(chunk, "text", None)
    metadata = getattr(chunk, "metadata", None)
    
    if not isinstance(chunk_id, str) or not chunk_id.strip():
      raise TypeError(f"chunks[{index}].chunk_id must be a non-empty string.")
    
    if not isinstance(text, str) or not text.strip():
      raise TypeError(f"chunks[{index}].text must be a non-empty string.")
    
    if metadata is None or not callable(getattr(metadata, "model_dump", None)):
      raise TypeError(f"chunks[{index}].metadata must expose model_dump().")
    
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
      raise TypeError(f"embeddings[{index}] must be a sequence.")
    vector = []

    for value in embedding:
      if isinstance(value, bool) or not isinstance(value, (int, float)):
          raise TypeError(f"embeddings[{index}] must contain only numeric values.")
    
      vector.append(float(value))
    
    records.append({
      "chunk_id": chunk_id,
      "text": text,
      "metadata": metadata.model_dump(),
      "embedding": vector,
    })

  return records


def save_jsonl(records: Iterable[Mapping[str, Any]], output_path: str | Path) -> Path:
  """Write mapping records as UTF-8 JSONL, creating parent directories as needed."""
  if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
    raise TypeError("records must be an iterable of mappings.")
  
  if not isinstance(output_path, (str, Path)):
    raise TypeError("output_path must be str or pathlib.Path.")

  path = Path(output_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  
  with path.open("w", encoding="utf-8") as file:
    for index, record in enumerate(records):
      if not isinstance(record, Mapping):
        raise TypeError(f"records[{index}] must be a mapping.")
  
      file.write(json.dumps(dict(record), ensure_ascii=False) + "\n")

  return path


def load_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
  """Load JSONL records and report malformed lines with their line number."""
  if not isinstance(input_path, (str, Path)):
    raise TypeError("input_path must be str or pathlib.Path.")
  
  path = Path(input_path)
  if not path.is_file():
    raise FileNotFoundError(f"JSONL file does not exist: {path}")
  
  records: list[dict[str, Any]] = []
  
  with path.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
      if not line.strip():
        continue

      try:
        record = json.loads(line)
      except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON on line {line_number} of {path}.") from exc
      
      if not isinstance(record, dict):
        raise TypeError(f"JSONL line {line_number} must contain a JSON object.")
      
      records.append(record)
  
  return records
