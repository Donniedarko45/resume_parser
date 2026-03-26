"""
Resume parsing API routes.

Endpoint:
  POST /parse-resume  — upload a PDF, receive structured JSON.
"""
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..models.schema import ParseResponse
from ..services.parser import parse_resume

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Resume Parsing"])

MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = {".pdf"}


@router.post("/parse-resume", response_model=ParseResponse)
async def parse_resume_endpoint(file: UploadFile = File(...)):
    """
    Parse a resume PDF and return structured JSON.

    **Input:** PDF file (multipart upload, max 10 MB)

    **Output:** Structured JSON with name, email, phone, skills,
    experience, education, projects, accomplishments, LinkedIn, GitHub.
    """
    # ── Validate ────────────────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = "." + file.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File size {size_mb:.1f}MB exceeds limit of {MAX_FILE_SIZE_MB}MB",
        )

    logger.info("Processing: %s (%.2f MB)", file.filename, size_mb)

    # ── Parse ───────────────────────────────────────────────────────────
    result = parse_resume(content, filename=file.filename)
    return result
