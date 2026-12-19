from pydantic import ConfigDict, BaseModel, Field

class UnitTopic(BaseModel):
  model_config = ConfigDict(extra="forbid")

  unit: int
  unit_name: str
  lecture_assigned: int
  topics: str

class AssignmentTopic(BaseModel):
  model_config = ConfigDict(extra="forbid")
  
  assignment: int
  topics: str

class ActivityTopic(BaseModel):
  model_config = ConfigDict(extra="forbid")

  activity: int
  activity_name: str
  topics: list[str]

TopicDetails = UnitTopic | AssignmentTopic | ActivityTopic
CourseOutcomes =  dict[str, str]
TopicsCovered = dict[str, TopicDetails]

class Subject(BaseModel):
  model_config = ConfigDict(populate_by_name=True, extra="forbid")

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

class Semester(BaseModel):
  model_config = ConfigDict(populate_by_name=True, extra="forbid")

  core_subjects: list[Subject]
  elective_subjects: list[Subject] = Field(default_factory=list)
  laboratories: list[Subject]
  open_electives: list[Subject] = Field(default_factory=list)

SemesterCollection = dict[str, Semester]

class ElectiveSubject(BaseModel):
  model_config = ConfigDict(populate_by_name=True)

  code: str
  subject: str

ElectiveBasket = dict[str, list[ElectiveSubject]]