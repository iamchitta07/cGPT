from pydantic import BaseModel, ConfigDict
from cgpt.schemas.subject import CourseOutcomes, TopicsCovered

class NormalizedCourse(BaseModel):
  model_config = ConfigDict(extra="forbid")

  subject_name: str
  course_code: str
  total_credits: int

  page_range: list[int]

  lecture_hour: int
  tutorial_hour: int
  practical_hour: int
  total_hour: int

  prerequisites: list[str]
  weightage: str

  course_outcomes: CourseOutcomes
  topics_covered: TopicsCovered

  text_books: list[str]
  reference_books: list[str]

  department: str
  semester: str
  course_type: str

class ChunkMetadata(BaseModel):
  model_config = ConfigDict(extra="allow")

  department: str
  semester: str
  course_code: str
  course_name: str
  course_type: str

  chunk_type: str

class DocumentChunk(BaseModel):
  model_config = ConfigDict(extra="forbid")

  chunk_id: str
  text: str
  metadata: ChunkMetadata