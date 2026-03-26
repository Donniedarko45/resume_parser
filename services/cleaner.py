"""
PDF text extraction and text cleaning module.

Responsibilities:
  - Extract text from PDF bytes (PyMuPDF primary, pdfplumber fallback / link URI harvest)
  - Repair glyph-level spacing corruption before regex parsing
  - Clean and normalize text (PDF “glue” words, camelCase, dates, commas)

Note: We do *not* lowercase the full document — section headings and NER need real case.
"""
import io
import re
import logging
from typing import Dict, List, Optional, Tuple

import pdfplumber

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None  # type: ignore[misc, assignment]

from ..utils.regex_patterns import GLUED_SECTION_HEADER_PHRASES, SKILL_LIST

logger = logging.getLogger(__name__)

_SORTED_GLUED_HEADERS: Optional[Tuple[str, ...]] = None


def _sorted_glued_headers() -> Tuple[str, ...]:
    global _SORTED_GLUED_HEADERS
    if _SORTED_GLUED_HEADERS is None:
        _SORTED_GLUED_HEADERS = tuple(
            sorted(GLUED_SECTION_HEADER_PHRASES, key=len, reverse=True)
        )
    return _SORTED_GLUED_HEADERS


def fix_glued_section_headers(text: str) -> str:
    """
    Insert newlines where PDFs glued a section title to the next token:
    ``EDUCATIONUniversity`` → ``EDUCATION\\nUniversity``, ``PROJECTSFloat`` → two lines.
    """
    if not text:
        return ""
    out = text
    for phrase in _sorted_glued_headers():
        esc = re.escape(phrase)
        out = re.sub(
            rf"(?m)({esc})(?=[A-Za-z0-9(•])",
            r"\1\n",
            out,
            flags=re.IGNORECASE,
        )
    return out


def split_inline_section_header_lines(text: str) -> str:
    """
    When a heading and body share one line with a space (``EDUCATION University …``),
    split into two lines so section bodies are not dropped by the segmenter.
    """
    if not text:
        return ""
    lines_out: list[str] = []
    for raw in text.split("\n"):
        line = raw.rstrip("\r")
        stripped = line.strip()
        if not stripped:
            lines_out.append("")
            continue
        span = None
        for phrase in _sorted_glued_headers():
            if len(stripped) <= len(phrase) + 1:
                continue
            head = stripped[: len(phrase)]
            if head.upper() != phrase.upper():
                continue
            tail = stripped[len(phrase) :]
            if not tail.strip():
                break
            if tail[0].isspace():
                lines_out.append(phrase)
                lines_out.append(tail.strip())
                span = True
                break
        if not span:
            lines_out.append(line.strip())
    return "\n".join(lines_out)


# Pre-build alternation of known skills (longest first) for safe masking before aggressive splits
_SKILL_PROTECT_RE: Optional[re.Pattern] = None
_PLACEHOLDER_PREFIX = "\x7fSK"
_PLACEHOLDER_SUFFIX = "\x7f"


def _get_skill_protect_pattern() -> re.Pattern:
    global _SKILL_PROTECT_RE
    if _SKILL_PROTECT_RE is None:
        # len < 3 would false-positive inside words (e.g. "R" in "Engineer")
        long_parts = sorted(
            (re.escape(s) for s in SKILL_LIST if len(s) >= 3),
            key=len,
            reverse=True,
        )
        short_bounded = [
            rf"\b{re.escape(s)}\b"
            for s in SKILL_LIST
            if len(s) == 2 and re.match(r"^[A-Za-z#+]+$", s)
        ]
        all_parts = long_parts + short_bounded
        _SKILL_PROTECT_RE = re.compile(
            "(?:" + "|".join(all_parts) + ")", re.IGNORECASE
        )
    return _SKILL_PROTECT_RE


def _mask_skills(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace known skill names with placeholders so aggressive splits don't break them."""
    store: Dict[str, str] = {}
    idx = 0
    pat = _get_skill_protect_pattern()

    def repl(m: re.Match) -> str:
        nonlocal idx
        key = f"{_PLACEHOLDER_PREFIX}{idx}{_PLACEHOLDER_SUFFIX}"
        store[key] = m.group(0)
        idx += 1
        return key

    return pat.sub(repl, text), store


def _unmask_skills(text: str, store: Dict[str, str]) -> str:
    for key, val in store.items():
        text = text.replace(key, val)
    return text


# Month name glued directly to 4-digit year (PDF): Jun2025 → Jun 2025
_MONTH_YEAR_GLUE = re.compile(
    r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"((?:19|20)\d{2})\b",
)

# Common tokens broken by naive splitting — repair after normalization
_POST_GLUE_FIXUPS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bAP I\b"), "API"),
    (re.compile(r"\bAP Is\b"), "APIs"),
    (re.compile(r"\bREs? Tful\b", re.I), "RESTful"),
    (re.compile(r"\bREST ful\b", re.I), "RESTful"),
    (re.compile(r"\bPostgr e\s*SQL\b", re.I), "PostgreSQL"),
    (re.compile(r"\bWeb RTC\b"), "WebRTC"),
    (re.compile(r"\bOpen AI\b"), "OpenAI"),
    (re.compile(r"\bMicro services\b", re.I), "Microservices"),
    (re.compile(r"\bFast AP I\b", re.I), "FastAPI"),
    (re.compile(r"\bFast AP Is\b", re.I), "FastAPIs"),
    (re.compile(r"\bNode\.?\s*js\b", re.I), "Node.js"),
    (re.compile(r"\bReact\.?\s*js\b", re.I), "React.js"),
    (re.compile(r"\bNext\.?\s*js\b", re.I), "Next.js"),
    (re.compile(r"\bLeaflet\.?\s*js\b", re.I), "Leaflet.js"),
    (re.compile(r"\bPrisma\s+OR\s*M\b", re.I), "Prisma ORM"),
    (re.compile(r"\bArgo\s*CD\b", re.I), "Argo CD"),
    (re.compile(r"\bCI\s*/\s*CD\b", re.I), "CI/CD"),
    (re.compile(r"\bYou\s+Tube\b", re.I), "YouTube"),
    (re.compile(r"\bLinked\s+In\b", re.I), "LinkedIn"),
    (re.compile(r"\bLeet\s+Code\b", re.I), "LeetCode"),
    (re.compile(r"\bGit\s+Hub\b", re.I), "GitHub"),
    (re.compile(r"\bDev\s+Ops\b", re.I), "DevOps"),
    (re.compile(r"\bProficientin\b", re.I), "Proficient in"),
    (re.compile(r"\bAP\s+Iinteract", re.I), "API interact"),
    (re.compile(r"\binteractionlayers\b", re.I), "interaction layers"),
    (re.compile(r"\bI\s*nteraction\s+layers\b", re.I), "interaction layers"),
    (re.compile(r"measurable(decrease|increase)\b", re.I), r"measurable \1"),
    (re.compile(r"smoothersui(transitions?)\b", re.I), r"smoother UI \1"),
]


def fix_broken_pdf_spacing(text: str) -> str:
    """
    First-pass repair for PDFs with bad glyph spacing / encoding (Canva, custom kerning).

    Intentionally **does not** use ``(\\w)\\s+(\\w)`` → join globally — that destroys
    normal word boundaries (“hello world” → “helloworld”).
    """
    if not text:
        return ""
    t = text
    # Bogus *single-line* space inside words: "AP Iinteract…" — use [ \t] only,
    # not \s (would eat newlines from fix_glued_section_headers).
    for _ in range(6):
        n = re.sub(r"([A-Z]{2,})[ \t]+([A-Z])(?=[a-z])", r"\1\2", t)
        if n == t:
            break
        t = n
    # Legitimate separation: lowercase ↔ Uppercase+lower (…developed Real…)
    for _ in range(10):
        n = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", t)
        if n == t:
            break
        t = n
    for _ in range(8):
        n = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
        if n == t:
            break
        t = n
    # Common resume glue: "Developedareal-time…"
    t = re.sub(r"([a-z])(a)(real-)", r"\1 \2 \3", t, flags=re.I)
    return t


def _normalize_pdf_word_glue(text: str) -> str:
    """
    Insert missing spaces typical of PDF text extraction:
      - Month+year glued (Jun2025)
      - Lowercase followed by TitleCase word (UniversityofPetroleum → of Petroleum)
      - camelCase / PascalCase stacks (WebDeveloperIntern)
    Known skill names are masked first so JavaScript / FastAPI stay intact.
    """
    masked, store = _mask_skills(text)

    # Month directly followed by year (repeat — handles Jul2025 after a dash)
    for _ in range(4):
        nxt = _MONTH_YEAR_GLUE.sub(r"\1 \2", masked)
        if nxt == masked:
            break
        masked = nxt

    # Space around dash between year and next month: 2025-Jul → 2025 - Jul
    masked = re.sub(
        r"((?:19|20)\d{2})\s*([–—-])\s*(?=(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b)",
        r"\1 \2 ",
        masked,
        flags=re.I,
    )
    for _ in range(3):
        nxt = _MONTH_YEAR_GLUE.sub(r"\1 \2", masked)
        if nxt == masked:
            break
        masked = nxt

    # of+Petroleum, and+Energy — lowercase glue words only; tail must start TitleCase
    # (avoid (?i) on whole pattern: "in" would match "In" in "Intern")
    for _ in range(6):
        nxt = re.sub(
            r"(?<=[a-z])(of|and|in|the)(?=[A-Z][a-z])",
            r" \1 ",
            masked,
        )
        if nxt == masked:
            break
        masked = nxt
    for _ in range(4):
        nxt = re.sub(
            r"(?<=[a-z])(Of|And|In|The)(?=[A-Z][a-z])",
            r" \1 ",
            masked,
        )
        if nxt == masked:
            break
        masked = nxt

    # Letter + digit boundaries (e.g. word2nd → rare; Jun already fixed)
    masked = re.sub(r"([a-zA-Z])(\d{4})\b", r"\1 \2", masked)
    masked = re.sub(r"(\d)([A-Za-z]{2,})\b", r"\1 \2", masked)

    # camelCase / PascalCase: WebDeveloperIntern, EnergyStudies (skills masked above)
    for _ in range(8):
        nxt = re.sub(r"([a-z])([A-Z])", r"\1 \2", masked)
        if nxt == masked:
            break
        masked = nxt

    out = _unmask_skills(masked, store)

    for rx, rep in _POST_GLUE_FIXUPS:
        out = rx.sub(rep, out)

    out = re.sub(r"\s+", " ", out)
    return out


def _extraction_quality_score(raw: Optional[str]) -> float:
    """Prefer extractions with more word-like tokens and fewer 'glued' alpha runs."""
    if not raw:
        return -1.0
    t = raw.strip()
    if len(t) < 25:
        return float(len(t))
    long_runs = len(re.findall(r"[a-zA-Z]{20,}", t))
    spaces = t.count(" ") + t.count("\n") * 2
    words = len(re.findall(r"[a-zA-Z]{2,}", t))
    return words + spaces * 0.4 - long_runs * 10.0 + len(t) * 0.0001


def _extract_text_pymupdf(pdf_bytes: bytes) -> Optional[str]:
    if fitz is None:
        return None
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        logger.warning("PyMuPDF open failed: %s", exc)
        return None
    try:
        parts: list[str] = []
        link_uris: list[str] = []
        for page in doc:
            try:
                parts.append(page.get_text(sort=True) or "")
            except Exception:
                parts.append(page.get_text() or "")
            try:
                for ln in page.get_links() or []:
                    uri = (ln.get("uri") or "").strip()
                    if uri and (
                        "@" in uri
                        or uri.startswith("http")
                        or uri.startswith("mailto:")
                    ):
                        link_uris.append(uri)
            except Exception:
                pass
        body = "\n\n".join(p for p in parts if p.strip())
        if link_uris:
            body = (
                body + "\n\n" + " ".join(sorted(set(link_uris)))
            ).strip() if body else " ".join(sorted(set(link_uris)))
        return body or None
    finally:
        doc.close()


def _extract_text_pdfplumber(pdf_bytes: bytes) -> Optional[str]:
    buf = io.BytesIO(pdf_bytes)
    text_pages: list[str] = []
    try:
        with pdfplumber.open(buf) as pdf:
            if not pdf.pages:
                logger.warning("PDF contains no pages")
                return None

            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    page_text = page.extract_text(x_tolerance=3, y_tolerance=3)

                    if not page_text or len(page_text.strip()) < 50:
                        try:
                            layout_text = page.extract_text(
                                layout=True,
                                x_tolerance=3,
                                y_tolerance=3,
                                x_density=3,
                                y_density=3,
                            )
                            if layout_text and len(layout_text.strip()) > len(
                                (page_text or "").strip()
                            ):
                                page_text = layout_text
                        except Exception:
                            pass

                    if page_text:
                        text_pages.append(page_text)
                    else:
                        logger.warning("Page %d: no text extracted", page_num)

                except Exception as exc:
                    logger.error("Error on page %d: %s", page_num, exc)
                    continue

            hyperlinks = _extract_hyperlinks(pdf)
            if hyperlinks:
                text_pages.append(hyperlinks)

        if not text_pages:
            return None

        full_text = "\n\n".join(text_pages)
        logger.info(
            "pdfplumber: %d characters from %d pages",
            len(full_text), len(pdf.pages),
        )
        return full_text

    except Exception as exc:
        logger.error("pdfplumber extraction failed: %s", exc)
        return None


def extract_text_from_pdf(pdf_bytes: bytes) -> Optional[str]:
    """
    Extract text from all pages of a PDF.

    Uses **PyMuPDF** when available and scores better on spacing quality; otherwise
    **pdfplumber** (with higher ``x_tolerance`` / ``y_tolerance``).  Hyperlinks
    are merged from both paths where applicable.
    """
    pymupdf_text = _extract_text_pymupdf(pdf_bytes)
    plumber_text = _extract_text_pdfplumber(pdf_bytes)

    s_m = _extraction_quality_score(pymupdf_text)
    s_p = _extraction_quality_score(plumber_text)

    if s_m < 0 and s_p < 0:
        return None

    if s_m >= s_p:
        chosen, src = pymupdf_text, "PyMuPDF"
        score_main, score_alt = s_m, s_p
    else:
        chosen, src = plumber_text, "pdfplumber"
        score_main, score_alt = s_p, s_m

    logger.info(
        "PDF extraction: using %s (score %.1f vs alt %.1f, len %d)",
        src, score_main, score_alt, len(chosen or ""),
    )
    return chosen


def _extract_hyperlinks(pdf) -> str:
    """Return space-joined URIs from PDF annotation layers."""
    uris: list[str] = []
    try:
        for page in pdf.pages:
            for annot in page.annots or []:
                uri = annot.get("uri", "")
                if uri and (
                    "@" in uri
                    or uri.startswith("http")
                    or uri.startswith("mailto:")
                ):
                    uris.append(uri)
    except Exception:
        pass
    return " ".join(uris)


def clean_text(text: str) -> str:
    """
    Clean and normalize extracted resume text.

    Transformations:
      1. Remove PDF artifacts — CID font refs, null bytes, BOM
      2. fix_glued_section_headers + split_inline_section_header_lines — headings stuck to body
      3. fix_broken_pdf_spacing — glyph-level space errors (case runs, AP I×…)
      4. PDF word-glue repair (skills masked, then spaces inserted)
      5. Split word + abbreviation: DevelopedAPI → Developed API
      6. Split abbreviation + word: ITSolutions → IT Solutions
      7. Fix missing spaces after commas
      8. Collapse horizontal whitespace (preserve newlines)
      9. Normalize blank lines
    """
    if not text:
        return ""

    text = re.sub(r"\(cid:\d+\)", " ", text)
    text = re.sub(r"\x00", "", text)
    text = re.sub(r"\ufeff", "", text)

    # Canva / template PDFs: headings run into the next word with no newline.
    text = fix_glued_section_headers(text)
    text = split_inline_section_header_lines(text)

    # Repair bogus glyph spacing before line-aware glue (bad PDF text layers).
    text = fix_broken_pdf_spacing(text)

    # Line-aware glue fix: run word-glue per line so we don't destroy newlines
    lines_out: list[str] = []
    for line in text.split("\n"):
        lines_out.append(_normalize_pdf_word_glue(line))
    text = "\n".join(lines_out)

    text = re.sub(r"([a-z])([A-Z]{2,})", r"\1 \2", text)

    def _split_trailing_acronym_from_word(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        # Keep "APIinteraction…" / "HTML5foo" — acronym last letter == word's first letter
        if len(left) >= 3 and left[-1].upper() == right[0].upper():
            return m.group(0)
        return f"{left} {right}"

    text = re.sub(r"([A-Z]{2,})([A-Z][a-z])", _split_trailing_acronym_from_word, text)

    # Second pass: bogus cap-internal spaces often survive per-line glue
    text = fix_broken_pdf_spacing(text)

    text = re.sub(r",([^\s\d])", r", \1", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n", "\n\n", text)

    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()
