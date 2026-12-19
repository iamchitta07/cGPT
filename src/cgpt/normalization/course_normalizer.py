from typing import Any

from cgpt.chunking.course_validator import _require_non_empty_string
from cgpt.schemas.syllabus import Syllabus

def extract_courses(syllabus: Syllabus) -> list[dict[str, Any]]:
  """Flatten all semester subject categories into course-record dictionaries.

  Each returned record preserves the subject fields and adds the department,
  semester name, and course category.

  Args:
      syllabus: A Pydantic-validated Syllabus instance.

  Returns:
      A list of dictionaries, one for each subject occurrence in the
      semester structure. Repeated course codes are deliberately preserved,
      since elective placeholders can share course codes.

  Raises:
      TypeError: If ``syllabus`` is not a Syllabus instance.
      ValueError: If a subject cannot be serialized to a dictionary.
  """
  if not isinstance(syllabus, Syllabus):
    raise TypeError("'syllabus' must be a validated Syllabus instance.")

  _require_non_empty_string(syllabus.department, "department")

  courses: list[dict[str, Any]] = []

  course_categories = {
    "Core Subject": "core_subjects",
    "Elective Subject": "elective_subjects",
    "Laboratory": "laboratories",
    "Open Elective": "open_electives",
  }

  for semester_name, semester in syllabus.semesters.items():
    _require_non_empty_string(semester_name, "semester name")

    for course_type, attribute_name in course_categories.items():
      subjects = getattr(semester, attribute_name)

      if not isinstance(subjects, list):
        raise TypeError(f"'{attribute_name}' in '{semester_name}' must be a list.")

      for subject in subjects:
        if not hasattr(subject, "model_dump"):
          raise TypeError(f"Subject in '{semester_name}' must be a Pydantic model.")

        course_record = subject.model_dump()
        if not isinstance(course_record, dict):
          raise TypeError("Subject.model_dump() must return a dictionary.")

        course_record.update(
          {
            "department": syllabus.department,
            "semester": semester_name,
            "course_type": course_type,
          }
        )
        courses.append(course_record)

  return courses
