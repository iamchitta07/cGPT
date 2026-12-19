"""Generate structured semantic chunks from normalized course records."""

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from cgpt.chunking.course_validator import _require_non_empty_string, validate_course
from cgpt.chunking.text_templates import (format_activities, format_course_outcomes, format_course_overview, format_lab_assignments, format_references, format_unit_topics)
from cgpt.schemas.chunk import ChunkMetadata, DocumentChunk

def generate_chunk_id(course: Any, chunk_type: str, sub_id: str | int, course_index: int = 0) -> str:
  """Create a deterministic UUID5 suitable for a Qdrant point ID."""
  _require_non_empty_string(chunk_type, "chunk_type")
  if isinstance(sub_id, bool) or not isinstance(sub_id, (str, int)):
    raise TypeError("'sub_id' must be a string or integer.")
  if isinstance(course_index, bool) or not isinstance(course_index, int):
    raise TypeError("'course_index' must be an integer.")
  if course_index < 0:
    raise ValueError("'course_index' cannot be negative.")

  validate_course(course)
  unique_string = (
    f"{course.department}|{course.semester}|{course.course_code}|"
    f"{course.subject_name}|{course.course_type}|{course_index}|"
    f"{chunk_type}|{sub_id}"
  )
  return str(uuid5(NAMESPACE_URL, unique_string))


def generate_course_chunks(course: Any, course_index: int) -> list[DocumentChunk]:
  """Generate overview, outcome, unit, assignment, activity and reference chunks."""
  validate_course(course)
  if isinstance(course_index, bool) or not isinstance(course_index, int):
    raise TypeError("'course_index' must be an integer.")
  if course_index < 0:
    raise ValueError("'course_index' cannot be negative.")

  chunks: list[DocumentChunk] = []
  base_metadata = {
    "department": course.department,
    "semester": course.semester,
    "course_code": course.course_code,
    "course_name": course.subject_name,
    "course_type": course.course_type,
  }

  def add_chunk(text: str, chunk_type: str, sub_id: str | int = "main", **extra_metadata: Any) -> None:
    """Validate and append one document chunk with its metadata."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Generated '{chunk_type}' chunk text is empty.")
    chunk_id = generate_chunk_id(course, chunk_type, sub_id, course_index)
    metadata = ChunkMetadata(**base_metadata, chunk_type=chunk_type, **extra_metadata)

    chunks.append(DocumentChunk(chunk_id=chunk_id, text=text, metadata=metadata))

  add_chunk(format_course_overview(course), "course_overview")

  for item in format_course_outcomes(course):
    add_chunk(
      item["text"], "course_outcome",
      sub_id=item["co_code"], co_code=item["co_code"],
    )

  for item in format_unit_topics(course):
    add_chunk(
      item["text"], "unit",
      sub_id=item["unit_number"], unit_number=item["unit_number"],
    )

  for item in format_lab_assignments(course):
    add_chunk(
      item["text"], "assignment",
      sub_id=item["assignment_number"],
      assignment_number=item["assignment_number"],
    )

  for item in format_activities(course):
    add_chunk(
      item["text"], "activity",
      sub_id=item["activity_number"],
      activity_number=item["activity_number"],
    )

  add_chunk(format_references(course), "references")
  return chunks
