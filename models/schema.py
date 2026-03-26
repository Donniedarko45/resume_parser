"""
Pydantic models for the Resume Parser API.
Matches the production output contract expected by the frontend.
"""
from typing import List, Optional

from pydantic import BaseModel, Field, validator


class Experience(BaseModel):
    company: str = Field(default="")
    position: str = Field(default="")
    role: str = Field(default="")
    duration: str = Field(default="")
    start_date: str = Field(default="")
    end_date: str = Field(default="")
    description: List[str] = Field(default_factory=list)
    location: str = Field(default="")

    @validator(
        "company", "position", "role", "duration",
        "start_date", "end_date", "location",
        pre=True,
    )
    @classmethod
    def coerce_none(cls, v):
        return str(v).strip() if v is not None else ""

    @validator("description", pre=True)
    @classmethod
    def coerce_desc(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return list(v)


class EducationEntry(BaseModel):
    degree: str = Field(default="")
    institution: str = Field(default="")
    university: str = Field(default="")
    year: str = Field(default="")
    gpa: str = Field(default="")
    field_of_study: str = Field(default="")
    start_year: str = Field(default="")
    end_year: str = Field(default="")

    @validator(
        "degree", "institution", "university", "year",
        "gpa", "field_of_study", "start_year", "end_year",
        pre=True,
    )
    @classmethod
    def coerce_none(cls, v):
        return str(v).strip() if v is not None else ""


class Project(BaseModel):
    title: str = Field(default="")
    full_title: str = Field(
        default="",
        description="Full header line (e.g. with hackathon subtitle) after URL/date cleanup.",
    )
    description: str = Field(default="")
    technologies: List[str] = Field(default_factory=list)
    accomplishments: List[str] = Field(default_factory=list)
    duration: str = Field(default="")
    date: str = Field(default="")
    url: str = Field(default="")
    link: str = Field(default="")

    @validator("title", "full_title", "description", "duration", "date", "url", "link", pre=True)
    @classmethod
    def coerce_none(cls, v):
        return str(v).strip() if v is not None else ""

    @validator("technologies", "accomplishments", pre=True)
    @classmethod
    def ensure_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return list(v)


class ResumeData(BaseModel):
    first_name: str = Field(default="")
    last_name: str = Field(default="")
    email: str = Field(default="")
    phone_number: str = Field(default="")
    location: str = Field(default="")
    skills: List[str] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    education: List[EducationEntry] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)
    accomplishments: List[str] = Field(default_factory=list)
    leadership: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    career_objective: str = Field(default="")
    linkedin: str = Field(default="")
    github: str = Field(default="")
    detected_stacks: List[str] = Field(default_factory=list)
    total_experience_years: float = Field(default=0)
    confidence: str = Field(default="low")
    raw_text_preview: str = Field(default="")

    @validator(
        "first_name", "last_name", "email", "phone_number",
        "location", "linkedin", "github", "career_objective",
        "confidence", "raw_text_preview",
        pre=True,
    )
    @classmethod
    def coerce_none_str(cls, v):
        return str(v).strip() if v is not None else ""

    @validator(
        "skills", "experience", "education", "projects",
        "accomplishments", "leadership", "certifications", "detected_stacks",
        pre=True,
    )
    @classmethod
    def coerce_none_list(cls, v):
        return v if isinstance(v, list) else []

    @validator("email")
    @classmethod
    def validate_email_format(cls, v):
        return v if v and "@" in v else ""

    @validator("skills")
    @classmethod
    def deduplicate_skills(cls, v):
        seen: set = set()
        unique: list = []
        for skill in v:
            key = skill.strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(skill.strip())
        return unique


class ParseResponse(BaseModel):
    success: bool
    data: Optional[ResumeData] = None
    error: Optional[str] = None
    processing_time_ms: Optional[float] = None
