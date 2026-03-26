"""
Main parsing pipeline orchestrator.

Pipeline:
  PDF → Text Extraction → Cleaning → Section Segmentation →
  Entity Extraction → Structuring → Validation → Response

All steps are deterministic (regex + spaCy NLP).  No LLM APIs.
"""
import logging
import time

from ..models.schema import (
    EducationEntry,
    Experience,
    ParseResponse,
    Project,
    ResumeData,
)
from .cleaner import clean_text, extract_text_from_pdf
from .segmenter import segment_text
from . import extractor

logger = logging.getLogger(__name__)


def parse_resume(pdf_bytes: bytes, filename: str = "unknown") -> ParseResponse:
    """
    Parse a resume PDF into structured JSON.

    Returns a :class:`ParseResponse` with ``success=True`` and populated
    ``data`` on success, or ``success=False`` with an ``error`` message.
    """
    start = time.time()

    try:
        # ── Step 1: PDF → raw text ─────────────────────────────────────
        raw_text = extract_text_from_pdf(pdf_bytes)
        if not raw_text:
            return ParseResponse(
                success=False,
                error="Failed to extract text from PDF. File may be empty or image-based.",
                processing_time_ms=_elapsed_ms(start),
            )

        # ── Step 2: Text cleaning ──────────────────────────────────────
        text = clean_text(raw_text)
        if not text.strip():
            return ParseResponse(
                success=False,
                error="No readable text found in PDF after cleaning.",
                processing_time_ms=_elapsed_ms(start),
            )

        logger.info("Extracted %d chars from '%s'", len(text), filename)

        # ── Step 3: Section segmentation ───────────────────────────────
        sections = segment_text(text)
        logger.info("Detected sections: %s", list(sections.keys()))

        # ── Step 4: Entity extraction ──────────────────────────────────
        first_name, last_name = extractor.extract_name(text)
        email = extractor.extract_email(text)
        phone = extractor.extract_phone(text)
        linkedin = extractor.extract_linkedin(text)
        github = extractor.extract_github(text)
        location = extractor.extract_location(text)

        skills = extractor.extract_skills(text, sections)
        raw_experiences = extractor.extract_experiences(text, sections)
        raw_education = extractor.extract_education(text, sections)
        raw_projects, accomplishment_tail = extractor.extract_projects(
            text, sections, skills,
        )
        raw_accomplishments = extractor.extract_accomplishments(
            text,
            sections,
            accomplishment_body=accomplishment_tail,
        )
        raw_leadership = extractor.extract_leadership(text, sections)
        career_objective = extractor.extract_career_objective(text, sections)
        detected_stacks = extractor.detect_stacks(skills)
        total_exp_years = extractor.calculate_experience_years(raw_experiences)
        confidence = extractor.calculate_confidence(
            first_name, email, phone, skills, raw_experiences, raw_education,
        )

        # ── Step 5+6: Structuring + Pydantic validation ────────────────
        resume_data = ResumeData(
            first_name=first_name,
            last_name=last_name,
            email=email,
            phone_number=phone,
            location=location,
            skills=skills,
            experience=[Experience(**e) for e in raw_experiences],
            education=[EducationEntry(**e) for e in raw_education],
            projects=[Project(**p) for p in raw_projects],
            accomplishments=raw_accomplishments,
            leadership=raw_leadership,
            certifications=[],
            career_objective=career_objective,
            linkedin=linkedin,
            github=github,
            detected_stacks=detected_stacks,
            total_experience_years=total_exp_years,
            confidence=confidence,
            raw_text_preview=text[:300],
        )

        elapsed = _elapsed_ms(start)
        logger.info(
            "Parsed '%s' in %.0fms | Name: %s %s | Skills: %d | "
            "Exp: %d | Edu: %d | Projects: %d | Confidence: %s",
            filename, elapsed, first_name, last_name,
            len(skills), len(raw_experiences), len(raw_education),
            len(raw_projects), confidence,
        )

        return ParseResponse(
            success=True,
            data=resume_data,
            processing_time_ms=elapsed,
        )

    except Exception as exc:
        logger.error("Parse failed for '%s': %s", filename, exc, exc_info=True)
        return ParseResponse(
            success=False,
            error=str(exc),
            processing_time_ms=_elapsed_ms(start),
        )


def _elapsed_ms(start: float) -> float:
    return (time.time() - start) * 1000
