"""Validation, normalization, deduplication, and formatting of retrieved chunks."""

from typing import Any, TypedDict


class SyllabusChunk(TypedDict):
  """Normalized syllabus chunk used by the generation pipeline."""

  chunk_id: str
  course_name: str
  course_code: str
  department: str
  semester: str
  chunk_type: str
  text: str


def _validate_chunk_list(chunks: list[dict[str, Any]], name: str = "chunks") -> None:
  """Validate that a value is a list containing dictionary records."""
  if not isinstance(chunks, list):
    raise TypeError(f"{name} must be a list.")

  for index, chunk in enumerate(chunks):
    if not isinstance(chunk, dict):
      raise TypeError(f"{name}[{index}] must be a dictionary.")


def normalize_retrieved_chunks(results: list[dict[str, Any]]) -> list[SyllabusChunk]:
  """Normalize retrieval records into a consistent syllabus-chunk structure.

  Args:
    results: Retrieval records containing ``chunk_id``, ``metadata``, and ``text``.

  Returns:
    Normalized chunks with stable metadata keys.

  Raises:
    TypeError: If the input or required fields have invalid types.
    ValueError: If a required field is missing or empty.
  """
  _validate_chunk_list(results, "results")
  normalized_chunks: list[SyllabusChunk] = []
  for index, result in enumerate(results):
    if "metadata" not in result or not isinstance(result["metadata"], dict):
      raise TypeError(f"results[{index}]['metadata'] must be a dictionary.")
    if "chunk_id" not in result or not isinstance(result["chunk_id"], (str, int)):
      raise TypeError(f"results[{index}]['chunk_id'] must be a string or integer.")
    if "text" not in result or not isinstance(result["text"], str):
      raise TypeError(f"results[{index}]['text'] must be a string.")
    if not str(result["chunk_id"]).strip():
      raise ValueError(f"results[{index}]['chunk_id'] cannot be empty.")
  
    metadata = result["metadata"]
    normalized_chunks.append({
      "chunk_id": str(result["chunk_id"]),
      "course_name": str(metadata.get("course_name", "Unknown Course")),
      "course_code": str(metadata.get("course_code", "Unknown")),
      "department": str(metadata.get("department", "Unknown")),
      "semester": str(metadata.get("semester", "Unknown")),
      "chunk_type": str(metadata.get("chunk_type", "Unknown")),
      "text": result["text"],
    })

  return normalized_chunks


def deduplicate_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Remove repeated chunks by ``chunk_id``, preserving first-seen order."""
  _validate_chunk_list(chunks)
  
  unique_chunks: list[dict[str, Any]] = []
  seen_chunk_ids: set[str] = set()
  for index, chunk in enumerate(chunks):
    chunk_id = chunk.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
      raise TypeError(f"chunks[{index}]['chunk_id'] must be a non-empty string.")

    if chunk_id not in seen_chunk_ids:
      seen_chunk_ids.add(chunk_id)
      unique_chunks.append(chunk)
  return unique_chunks


def truncate_chunk(chunk: dict[str, Any], max_chars: int = 2500) -> dict[str, Any]:
  """Return a copy of a chunk with its text truncated to ``max_chars``."""
  if not isinstance(chunk, dict):
    raise TypeError("chunk must be a dictionary.")
  if isinstance(max_chars, bool) or not isinstance(max_chars, int):
    raise TypeError("max_chars must be an integer.")
  if max_chars <= 0:
    raise ValueError("max_chars must be greater than zero.")
  
  text = chunk.get("text")
  if not isinstance(text, str):
    raise TypeError("chunk['text'] must be a string.")
  
  updated_chunk = chunk.copy()
  if len(text) > max_chars:
    updated_chunk["text"] = text[:max_chars] + "\\n[Content truncated]"
  
  return updated_chunk


def limit_context(
  chunks: list[dict[str, Any]],
  max_chunk_chars: int = 2500,
  max_context_chars: int = 12000,
) -> list[dict[str, Any]]:
  """Truncate chunks and select them in order within a total character budget.

  Selection stops at the first chunk that would exceed the remaining budget,
  matching the original notebook behavior.
  """
  _validate_chunk_list(chunks)
  if isinstance(max_context_chars, bool) or not isinstance(max_context_chars, int):
    raise TypeError("max_context_chars must be an integer.")
  if max_context_chars <= 0:
    raise ValueError("max_context_chars must be greater than zero.")
  if isinstance(max_chunk_chars, bool) or not isinstance(max_chunk_chars, int):
    raise TypeError("max_chunk_chars must be an integer.")
  if max_chunk_chars <= 0:
    raise ValueError("max_chunk_chars must be greater than zero.")
  
  selected_chunks: list[dict[str, Any]] = []
  current_length = 0
  for chunk in chunks:
    updated_chunk = truncate_chunk(chunk, max_chars=max_chunk_chars)
    chunk_length = len(updated_chunk["text"])
    if current_length + chunk_length > max_context_chars:
      break
  
    selected_chunks.append(updated_chunk)
    current_length += chunk_length
  
  return selected_chunks


def format_context(chunks: list[dict[str, Any]]) -> str:
  """Format normalized chunks into labeled source sections for the LLM."""
  _validate_chunk_list(chunks)
  context_sections: list[str] = []
  required_fields = (
    "course_name", "course_code", "department", "semester", "chunk_type", "text"
  )
  for index, chunk in enumerate(chunks, start=1):
    missing = [field for field in required_fields if field not in chunk]
    if missing:
      raise ValueError(f"chunks[{index - 1}] is missing fields: {missing}")
    if not all(isinstance(chunk[field], str) for field in required_fields):
      raise TypeError(f"chunks[{index - 1}] metadata and text fields must be strings.")
    section = f"""[S{index}]

Course: {chunk["course_name"]}
Course Code: {chunk["course_code"]}
Department: {chunk["department"]}
Semester: {chunk["semester"]}
Chunk Type: {chunk["chunk_type"]}

Content:
{chunk["text"]}"""
    context_sections.append(section.strip())
  return ("\n\n" + ("-" * 70) + "\n\n").join(context_sections)
