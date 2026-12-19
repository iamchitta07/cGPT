from pydantic import BaseModel, ConfigDict
from cgpt.schemas.subject import ElectiveBasket, Semester
from cgpt.schemas.curriculum import Legend, ApprovalEvent, CurriculumOverview

class Syllabus(BaseModel):
  model_config = ConfigDict(populate_by_name=True, extra="allow")

  institute: str
  department: str
  program_name: str
  degree: str
  admission_batch: str
  version: str
  approval_history: list[ApprovalEvent]
  legend: Legend
  total_program_credits: int
  credit_unit_distribution: dict[str, int]
  curriculum_overview: CurriculumOverview
  elective_policy: str
  depth_elective_course_baskets: ElectiveBasket
  open_elective_course_baskets: ElectiveBasket
  semesters: dict[str, Semester]
