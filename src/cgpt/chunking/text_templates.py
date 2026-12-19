"""Convert validated course records into readable semantic chunk text."""

from typing import Any

from cgpt.chunking.course_validator import (
  _read_topic_content,
  _require_integer,
  _require_non_empty_string,
  _require_string_list,
  validate_course,
)
from cgpt.schemas.subject import UnitTopic, AssignmentTopic, ActivityTopic


def format_course_overview(course: Any) -> str:
  """Format the general academic and administrative details of a course."""
  validate_course(course)
  prerequisites = ", ".join(course.prerequisites) if course.prerequisites else "Not specified"

  return f"""Course Overview

Department: {course.department}
Semester: {course.semester}
Course Name: {course.subject_name}
Course Code: {course.course_code}
Course Type: {course.course_type}
Credits: {course.total_credits}
Lecture Hours: {course.lecture_hour}
Tutorial Hours: {course.tutorial_hour}
Practical Hours: {course.practical_hour}
Total Contact Hours: {course.total_hour}
Prerequisites: {prerequisites}
Assessment Weightage: {course.weightage}""".strip()


def format_course_outcomes(course: Any) -> list[dict[str, str]]:
  """Create one formatted text record for each course outcome."""
  validate_course(course)
  chunks: list[dict[str, str]] = []
  for co_code, description in course.course_outcomes.items():
    text = f"""Course: {course.subject_name}
Course Code: {course.course_code}
Course Outcome: {co_code}
Description: {description}"""
    chunks.append({"co_code": co_code, "text": text.strip()})
  return chunks


def format_unit_topics(course: Any) -> list[dict[str, Any]]:
  """Create one formatted text record for each theory unit."""
  validate_course(course)
  chunks: list[dict[str, Any]] = []
  for unit_key, unit_data in course.topics_covered.items():
    if not isinstance(unit_data, UnitTopic):
      continue
    _require_non_empty_string(unit_key, "unit key")
    _require_non_empty_string(unit_data.unit_name, "unit name")
    _require_non_empty_string(unit_data.topics, "unit topics")
    _require_integer(unit_data.unit, "unit number")
    text = f"""Course: {course.subject_name}
Course Code: {course.course_code}
{unit_key}: {unit_data.unit_name}
Topics:
{unit_data.topics}"""
    chunks.append({"unit_number": unit_data.unit, "text": text.strip()})
  return chunks


def format_lab_assignments(course: Any) -> list[dict[str, Any]]:
  """Create one formatted text record for each laboratory assignment."""
  validate_course(course)
  chunks: list[dict[str, Any]] = []
  for assignment_key, assignment_data in course.topics_covered.items():
    if not isinstance(assignment_data, AssignmentTopic):
      continue
    assignment_number = assignment_data.assignment
    topic_content = _read_topic_content(assignment_data, "AssignmentTopic")
    _require_non_empty_string(assignment_key, "assignment key")
    _require_integer(assignment_number, "assignment number")
    _require_non_empty_string(topic_content, "assignment topic")
    text = f"""Course: {course.subject_name}
Course Code: {course.course_code}
{assignment_key}
Topic:
{topic_content}"""
    chunks.append({"assignment_number": assignment_number, "text": text.strip()})
  return chunks


def format_activities(course: Any) -> list[dict[str, Any]]:
  """Create one formatted text record for each activity-based syllabus entry."""
  validate_course(course)
  chunks: list[dict[str, Any]] = []
  for activity_key, activity_data in course.topics_covered.items():
    if not isinstance(activity_data, ActivityTopic):
        continue
    activity_number = activity_data.activity
    activity_name = activity_data.activity_name
    activity_topics = _read_topic_content(activity_data, "ActivityTopic")
    _require_non_empty_string(activity_key, "activity key")
    _require_integer(activity_number, "activity number")
    _require_non_empty_string(activity_name, "activity name")
    _require_string_list(activity_topics, "activity topics")
    topics_text = "\n".join(f"- {topic}" for topic in activity_topics)
    text = f"""Course: {course.subject_name}
Course Code: {course.course_code}
{activity_key}: {activity_name}
Topics:
{topics_text}"""
    chunks.append({"activity_number": activity_number, "text": text.strip()})
  return chunks


def format_references(course: Any) -> str:
  """Format prescribed textbooks and reference books in one text block."""
  validate_course(course)
  textbooks = "\n".join(f"- {book}" for book in course.text_books) or "Not specified"
  reference_books = "\n".join(f"- {book}" for book in course.reference_books) or "Not specified"
  return f"""Course: {course.subject_name}
Course Code: {course.course_code}
Department: {course.department}
Semester: {course.semester}
Prescribed Textbooks:
{textbooks}
Reference Books:
{reference_books}""".strip()
