"""Shared validation helpers for semantic chunking modules.

This module intentionally does not import chunk_generator or text_templates,
so both modules can safely import these helpers without a circular import.
"""

from collections.abc import Mapping
from typing import Any

from cgpt.schemas.subject import UnitTopic, AssignmentTopic, ActivityTopic

def _get_value(obj: Any, field_name: str) -> Any:
  """Read a required field from a mapping or an attribute-based object."""
  if isinstance(obj, Mapping):
    if field_name not in obj:
      raise ValueError(f"Missing required field: {field_name}")
    return obj[field_name]
  
  if not hasattr(obj, field_name):
    raise ValueError(f"Missing required attribute: {field_name}")
  return getattr(obj, field_name)


def _require_non_empty_string(value: Any, field_name: str) -> None:
  """Require a non-empty string value."""
  if not isinstance(value, str) or not value.strip():
    raise ValueError(f"'{field_name}' must be a non-empty string.")


def _require_integer(value: Any, field_name: str) -> None:
  """Require an integer, explicitly rejecting booleans."""
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"'{field_name}' must be an integer.")


def _require_string_list(value: Any, field_name: str) -> None:
  """Require a list containing only strings."""
  if not isinstance(value, list):
    raise TypeError(f"'{field_name}' must be a list of strings.")
  if not all(isinstance(item, str) for item in value):
    raise TypeError(f"Every item in '{field_name}' must be a string.")


def _read_topic_content(topic_object: Any, field_name: str) -> Any:
  """Read topic content from either a ``topic`` or ``topics`` attribute."""
  if hasattr(topic_object, "topic"):
    return topic_object.topic
  if hasattr(topic_object, "topics"):
    return topic_object.topics
  raise ValueError(f"{field_name} must expose either a 'topic' or 'topics' attribute.")


def validate_course(course: Any) -> None:
  """Validate fields required by chunk formatters and metadata generation.

  The input must be a validated normalized-course object, not a raw dict.
  """
  if isinstance(course, Mapping):
    raise TypeError(
      "'course' must be a validated normalized-course object, not a raw "
      "dictionary. Validate extracted records with NormalizedCourse first."
    )

  for field_name in ("subject_name", "course_code", "department", "semester", "course_type", "weightage"):
    _require_non_empty_string(_get_value(course, field_name), field_name)

  for field_name in ("total_credits", "lecture_hour", "tutorial_hour", "practical_hour", "total_hour"):
    _require_integer(_get_value(course, field_name), field_name)

  page_range = _get_value(course, "page_range")
  if not isinstance(page_range, list) or not all(isinstance(page, int) and not isinstance(page, bool) for page in page_range):
    raise TypeError("'page_range' must be a list of integers.")

  for field_name in ("prerequisites", "text_books", "reference_books"):
    _require_string_list(_get_value(course, field_name), field_name)

  outcomes = _get_value(course, "course_outcomes")
  if not isinstance(outcomes, Mapping):
    raise TypeError("'course_outcomes' must be a dictionary.")
  if not all(isinstance(key, str) and isinstance(value, str) for key, value in outcomes.items()):
    raise TypeError("'course_outcomes' must map strings to strings.")

  topics = _get_value(course, "topics_covered")
  if not isinstance(topics, Mapping):
    raise TypeError("'topics_covered' must be a dictionary.")
  if not all(isinstance(topic, (UnitTopic, AssignmentTopic, ActivityTopic)) for topic in topics.values()):
    raise TypeError(
      "'topics_covered' values must be UnitTopic, AssignmentTopic, "
      "or ActivityTopic instances."
    )
