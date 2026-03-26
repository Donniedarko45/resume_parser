"""
Resume Parser API — FastAPI Application

Production-grade resume parsing without LLM dependencies.
Tech: pdfplumber + spaCy + regex + Pydantic.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging

from .routes.resume import router as resume_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Resume Parser API",
    description=(
        "Production-grade Resume Parser.  "
        "Extracts structured data from PDF resumes using spaCy NLP and regex.  "
        "No LLM APIs — fully deterministic, zero hallucination."
    ),
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://44.197.97.159",
        "http://ec2-44-197-97-159.compute-1.amazonaws.com",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(resume_router)


@app.on_event("startup")
async def startup():
    """Pre-load the spaCy model so the first request is fast."""
    logger.info("Resume Parser API v3.0.0 starting up …")
    try:
        from .services.extractor import _get_nlp
        _get_nlp()
        logger.info("spaCy model pre-loaded successfully")
    except Exception as exc:
        logger.warning("Could not pre-load spaCy model: %s", exc)


@app.get("/", tags=["Health"])
async def root():
    """Health check."""
    return {
        "status": "healthy",
        "message": "Resume Parser API is running",
        "version": "3.0.0",
    }


@app.get("/health", tags=["Health"])
async def health():
    """Detailed health check."""
    return {"status": "healthy", "version": "3.0.0"}


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled error: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal server error"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "resume_parser.main:app",
        host="0.0.0.0",
        port=8002,
        reload=True,
    )
