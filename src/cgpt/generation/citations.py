"""Source mapping and generated-answer citation validation."""

from typing import Any


def build_source_mapping(chunks: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
  """Assign stable display IDs (S1, S2, ...) to the supplied chunks."""
  if not isinstance(chunks, list):
    raise TypeError("chunks must be a list.")

  source_mapping: dict[str, dict[str, str]] = {}
  required_fields = ("chunk_id", "course_name", "course_code", "department", "semester", "chunk_type")
  for index, chunk in enumerate(chunks, start=1):
    if not isinstance(chunk, dict):
      raise TypeError(f"chunks[{index - 1}] must be a dictionary.")

    for field in required_fields:
      if field not in chunk:
        raise ValueError(f"chunks[{index - 1}] is missing '{field}'.")
      if not isinstance(chunk[field], str):
        raise TypeError(f"chunks[{index - 1}]['{field}'] must be a string.")
    source_mapping[f"S{index}"] = {field: chunk[field] for field in required_fields}

  return source_mapping


def validate_answer_citations(answer: str, source_mapping: dict[str, dict[str, Any]],) -> dict[str, list[str]]:
  """Separate unique valid and invalid ``[S<number>]`` citations in an answer."""
  import re

  if not isinstance(answer, str):
    raise TypeError("answer must be a string.")
  if not isinstance(source_mapping, dict):
    raise TypeError("source_mapping must be a dictionary.")
  if not all(isinstance(key, str) for key in source_mapping):
    raise TypeError("source_mapping keys must be strings.")

  citations = re.findall(r"\[S(\d+)\]", answer)
  valid_sources: list[str] = []
  invalid_sources: list[str] = []
  for citation in citations:
    source_id = f"S{citation}"
    target = valid_sources if source_id in source_mapping else invalid_sources
    if source_id not in target:
      target.append(source_id)
      
  return {"valid_sources": valid_sources, "invalid_sources": invalid_sources}
