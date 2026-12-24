"""Human-readable inspection helpers for processed syllabus records."""
from collections.abc import Sequence
from typing import Any


def inspect_course_chunks(records: Sequence[dict[str, Any]], course_code: str) -> None:
  """Print all stored chunks belonging to a course code.

  Args:
    records: Loaded embedded records containing text and metadata.
    course_code: Exact course code to inspect.
  """

  if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
    raise TypeError("records must be a sequence of dictionaries.")

  if not isinstance(course_code, str) or not course_code.strip():
    raise TypeError("course_code must be a non-empty string.")

  matches = []
  for index, record in enumerate(records):
    if not isinstance(record, dict):
      raise TypeError(f"records[{index}] must be a dictionary.")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
      raise TypeError(f"records[{index}].metadata must be a dictionary.")

    if metadata.get("course_code") == course_code:
      matches.append(record)

  print("Course Code:", course_code)
  print("Total Chunks:", len(matches))
  for record in matches:
    metadata = record["metadata"]
    print("\n" + "-" * 60)
    print("Chunk ID:", record.get("chunk_id"))
    print("Course:", metadata.get("course_name"))
    print("Chunk Type:", metadata.get("chunk_type"))
    print("\nText:")
    print(record.get("text", ""))
