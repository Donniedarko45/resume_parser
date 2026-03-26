"""
Section segmentation module.

Detects and splits resume text into semantic sections using:
  1. Pattern-based heading detection with curated section-header regexes.
  2. Heuristic fallback for ALL-CAPS, Title Case, or underlined headings.
  3. Everything before the first heading is treated as "header" (name/contact).
"""
import re
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..utils.regex_patterns import SECTION_HEADINGS

logger = logging.getLogger(__name__)

_HEADING_MAX_LEN = 80
_DECORATOR_STRIP = re.compile(
    r"^[\s\-=_*#|\u2022\u00b7\u25ba\u25b8\u25cb\u25a0\u2192\u2605\u2713\u2714]+|"
    r"[\s\-=_*#|\u2022\u00b7\u25ba\u25b8\u25cb\u25a0\u2192\u2605\u2713\u2714]+$"
)


@dataclass
class Section:
    label: str
    text: str
    start_line: int
    end_line: int


def segment_text(text: str) -> Dict[str, List[Section]]:
    """
    Segment resume text into labelled sections.

    Returns a dict mapping section labels to lists of Section objects.
    The key "header" holds the text before any recognised heading.
    """
    lines = text.split("\n")
    headings: List[Tuple[int, str]] = []

    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or len(line) > _HEADING_MAX_LEN:
            continue

        cleaned = _DECORATOR_STRIP.sub("", line).strip()
        alpha_cleaned = re.sub(r"[^a-zA-Z\s]", "", cleaned).strip()
        if not alpha_cleaned:
            continue

        matched = False
        for label, pattern in SECTION_HEADINGS.items():
            if pattern.search(alpha_cleaned):
                headings.append((idx, label))
                matched = True
                break

        if not matched and _looks_like_heading(line, lines, idx):
            headings.append((idx, "other"))

    return _build_sections(lines, headings)


def get_section_text(
    sections: Dict[str, List[Section]], label: str,
) -> Optional[str]:
    """Return the combined text of all sections with the given label."""
    section_list = sections.get(label, [])
    if not section_list:
        return None
    combined = "\n\n".join(s.text for s in section_list if s.text.strip())
    return combined or None


# ── Internal helpers ─────────────────────────────────────────────────────

def _looks_like_heading(line: str, lines: List[str], idx: int) -> bool:
    """
    Heuristic heading detection.  Accepts:
      - ALL-CAPS lines (1-5 words)
      - Title Case lines (1-3 words, no sentence punctuation at end)
      - Lines that are short, followed or preceded by blank lines
      - Lines ending with a colon (e.g. "Skills:")
    """
    words = line.split()
    if not words or len(words) > 5:
        return False

    alpha_ratio = sum(c.isalpha() for c in line) / max(len(line), 1)
    if alpha_ratio < 0.7:
        return False

    prev_blank = idx == 0 or lines[idx - 1].strip() == ""
    next_blank = idx >= len(lines) - 1 or lines[idx + 1].strip() == ""

    # ALL CAPS: strong heading signal (1-5 words)
    if line.isupper() and len(words) <= 5 and prev_blank:
        return True

    # Title Case: "Work Experience", "Technical Skills" — 1-3 words,
    # starts with uppercase, no trailing sentence punctuation
    if (
        len(words) <= 3
        and line[0].isupper()
        and not line.rstrip().endswith((".", ",", ";", "!", "?"))
        and prev_blank
    ):
        title_like = all(
            w[0].isupper() or w.lower() in {"and", "of", "the", "in", "&", "or"}
            for w in words
        )
        if title_like:
            return True

    # Colon-terminated: "Skills:", "Experience:" — strong signal
    if line.rstrip().endswith(":") and len(words) <= 4 and prev_blank:
        return True

    return False


def _build_sections(
    lines: List[str],
    headings: List[Tuple[int, str]],
) -> Dict[str, List[Section]]:
    sections: Dict[str, List[Section]] = {}

    if not headings:
        sections["other"] = [
            Section(
                label="other",
                text="\n".join(lines),
                start_line=0,
                end_line=len(lines) - 1,
            )
        ]
        return sections

    first_heading_line = headings[0][0]
    if first_heading_line > 0:
        header_text = "\n".join(lines[:first_heading_line]).strip()
        if header_text:
            sections.setdefault("header", []).append(
                Section(
                    label="header",
                    text=header_text,
                    start_line=0,
                    end_line=first_heading_line - 1,
                )
            )

    for i, (start, label) in enumerate(headings):
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else len(lines) - 1
        section_text = "\n".join(lines[start + 1 : end + 1]).strip()
        sections.setdefault(label, []).append(
            Section(label=label, text=section_text, start_line=start, end_line=end)
        )

    return sections
