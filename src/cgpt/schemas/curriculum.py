from pydantic import BaseModel, ConfigDict, Field

class ApprovalEvent(BaseModel):
  model_config = ConfigDict(extra="forbid")
  
  event: str
  date: str

class Legend(BaseModel):
  model_config = ConfigDict(extra="forbid")

  l: str
  t: str
  s: str
  c: str
  h: str

class CurriculumSubject(BaseModel):
  model_config = ConfigDict(populate_by_name=True)

  code: str
  subject: str

  lecture: int = Field(alias="l")
  tutorial: int = Field(alias="t")
  sessional: int = Field(alias="s")

  credits: int = Field(alias="c")
  contact_hours: int = Field(alias="h")

class CurriculumSemester(BaseModel):
  model_config = ConfigDict(populate_by_name=True)

  total_credits: int
  total_hours: int
  subjects: list[CurriculumSubject]

class FirstYear(BaseModel):
  model_config = ConfigDict(extra="forbid")

  group_1: dict[str, CurriculumSemester] = Field(alias="Group 1")
  group_2: dict[str, CurriculumSemester] = Field(alias="Group 2")

class CurriculumOverview(BaseModel):
  model_config = ConfigDict(populate_by_name=True, extra="forbid")

  first_year: FirstYear = Field(alias="First Year")

  semester_3: CurriculumSemester = Field(alias="Semester 3")
  semester_4: CurriculumSemester = Field(alias="Semester 4")
  semester_5: CurriculumSemester = Field(alias="Semester 5")
  semester_6: CurriculumSemester = Field(alias="Semester 6")
  semester_7: CurriculumSemester = Field(alias="Semester 7")
  semester_8: CurriculumSemester = Field(alias="Semester 8")