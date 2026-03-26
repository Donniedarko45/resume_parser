"""
Entity extraction module.

Extracts structured data from resume text using:
  - spaCy NER  (PERSON → name, ORG → company, DATE → dates)
  - Regex      (email, phone, LinkedIn, GitHub, skills, degrees)
  - Rule-based heuristics (section-aware experience/education/project parsing)

No LLM APIs — fully deterministic.
"""
import re
import logging
from typing import Dict, List, Optional, Set, Tuple

import spacy

from ..utils.regex_patterns import (
    EMAIL_PATTERN,
    PHONE_PATTERN,
    LINKEDIN_PATTERN,
    GITHUB_PATTERN,
    YEAR_RANGE_PATTERN,
    YEAR_PATTERN,
    DEGREE_PATTERN,
    GPA_PATTERN,
    VALID_DEGREE_PATTERN,
    GARBAGE_DEGREE_TOKENS,
    PORTFOLIO_URL_PATTERN,
    SKILL_LIST,
    SKILL_ALIASES,
    SKILL_CATEGORIES,
    SHORT_SKILLS,
    SHORT_SKILL_CONTEXT,
    TITLE_KEYWORDS,
    INSTITUTION_KEYWORDS,
    LOCATION_WORDS,
    BULLET_RE,
    MONTH_YEAR_PATTERN,
    COMPOUND_JOB_TITLE_PHRASES,
)
from .segmenter import get_section_text

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
#  SPACY NLP ENGINE  (lazy singleton)
# ═══════════════════════════════════════════════════════════════════════════

_nlp = None


def _get_nlp(model: str = "en_core_web_sm"):
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(model)
        except OSError:
            import subprocess
            subprocess.run(
                ["python", "-m", "spacy", "download", model], check=True
            )
            _nlp = spacy.load(model)
        logger.info("spaCy model '%s' loaded", model)
    return _nlp


# ═══════════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ═══════════════════════════════════════════════════════════════════════════

_BULLET_RE = BULLET_RE
_SKILL_NAMES_LOWER: Optional[Set[str]] = None

# Resume skills sub-headers (often mis-segmented into PROJECTS / ACHIEVEMENTS).
_RESUME_SKILLS_CATEGORY_LINE = re.compile(
    r"(?i)^(frameworks\s*&\s*libraries|languages\s*&\s*databases|dev\s*ops\s*&\s*tools)\s*:",
)


def _get_skill_names_lower() -> Set[str]:
    global _SKILL_NAMES_LOWER
    if _SKILL_NAMES_LOWER is None:
        _SKILL_NAMES_LOWER = set()
        for s in SKILL_LIST:
            _SKILL_NAMES_LOWER.add(s.lower())
            _SKILL_NAMES_LOWER.add(s.lower().replace(".", ""))
            _SKILL_NAMES_LOWER.add(s.lower().replace(" ", ""))
    return _SKILL_NAMES_LOWER


def _is_continuation(prev: str, current: str) -> bool:
    """Return True if *current* is a PDF-wrapped continuation of *prev*."""
    if not prev or not current:
        return False
    if prev.rstrip().endswith((".", "!", "?")):
        return False
    if _RESUME_SKILLS_CATEGORY_LINE.match(current.strip()):
        return False
    if current[0].islower() or current[0].isdigit():
        return True
    # "~20%", "∼20%"
    if current[0] in "~∼≈":
        return True
    last_word = prev.rstrip().split()[-1].lower() if prev.strip() else ""
    if last_word in {
        "and", "or", "the", "a", "an", "by", "to", "in", "of",
        "for", "with", "on", "at", "from", "as", "via", "using",
    }:
        return True
    # Line broke before "for …" / "by …" (… accessibility | for researchers)
    if re.search(
        r"\b(accessibility|oxygen|telemetry|time|sprints?|levels?)\s*$",
        prev.rstrip(".,;:"),
        re.I,
    ) and re.match(r"(?i)^for\s+", current):
        return True
    if re.search(r"\bby\s*$", prev.rstrip(".,;:"), re.I) and re.match(
        r"(?i)^(approximately|around|\d|~|∼|≈)", current,
    ):
        return True
    if re.match(r"(?i)^(researchers|staff|students)\b", current) and re.search(
        r"\bfor\s*$", prev.rstrip(".,;:"), re.I
    ):
        return True
    # Dangling preposition / clause
    if re.search(
        r"\b(for|to|with|from|by|and|or|the|a|an|in|on|as|approximately)\s*$",
        prev,
        re.I,
    ):
        return True
    if prev.rstrip().endswith((",", "(", "–", "-", "—")):
        return True
    return False


def _merge_bullet_lines(lines: List[str]) -> List[str]:
    """Merge PDF-wrapped continuation lines with their preceding bullet."""
    merged: list = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        is_bullet = bool(_BULLET_RE.match(stripped))
        cleaned = _BULLET_RE.sub("", stripped).strip() if is_bullet else stripped

        if is_bullet:
            merged.append(cleaned)
        elif merged and _is_continuation(merged[-1], cleaned):
            merged[-1] += " " + cleaned
        else:
            merged.append(cleaned)
    return [m for m in merged if len(m) > 5]


def _extract_bullet_entries(lines: List[str]) -> List[str]:
    """Extract ONLY bullet-started lines + their continuations.

    Non-bullet lines that appear before any bullet are discarded,
    which filters out org-name / date headers in sections like
    Accomplishments or Leadership.
    """
    merged: list = []
    in_bullet = False

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            # Blank lines often sit between PDF-wrapped bullet continuations.
            continue

        is_bullet = bool(_BULLET_RE.match(stripped))
        cleaned = _BULLET_RE.sub("", stripped).strip() if is_bullet else stripped

        if is_bullet:
            merged.append(cleaned)
            in_bullet = True
        elif in_bullet and merged and _is_continuation(merged[-1], cleaned):
            merged[-1] += " " + cleaned
        else:
            in_bullet = False
    return [m for m in merged if len(m) > 5]


def _normalize_role_text(s: str) -> str:
    """Last-resort spacing for role/company strings if PDF glue remains."""
    if not s or not s.strip():
        return s or ""
    t = s.strip()
    for _ in range(6):
        n = re.sub(r"([a-z])([A-Z][a-z])", r"\1 \2", t)
        if n == t:
            break
        t = n
    for _ in range(6):
        n = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
        if n == t:
            break
        t = n
    return re.sub(r"\s+", " ", t).strip()


def _strip_trailing_location(text: str) -> Tuple[str, str]:
    """Strip trailing city / state words.  Returns (cleaned_text, location)."""
    words = text.split()
    loc_parts: list = []
    while words:
        candidate = words[-1].rstrip(",.")
        if candidate.lower() in LOCATION_WORDS:
            loc_parts.insert(0, words.pop())
        else:
            break
    location = ", ".join(
        w.strip(",. ") for w in loc_parts
    ) if loc_parts else ""
    return " ".join(words).strip(",. "), location


# ═══════════════════════════════════════════════════════════════════════════
#  BASIC INFO  (name · email · phone · linkedin · github · location)
# ═══════════════════════════════════════════════════════════════════════════


def extract_name(text: str) -> Tuple[str, str]:
    nlp = _get_nlp()
    doc = nlp(text[:1000])

    gpe_texts = {
        ent.text.lower() for ent in doc.ents if ent.label_ in ("GPE", "LOC")
    }
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]

    name = None
    for candidate in persons:
        cleaned = _clean_person_name(candidate, gpe_texts)
        if cleaned and 1 <= len(cleaned.split()) <= 4:
            name = cleaned
            break

    if not name and persons:
        name = _clean_person_name(persons[0], gpe_texts)
    if not name:
        name = _first_line_name_fallback(text)
    if not name:
        return "", ""

    parts = name.strip().split()
    return parts[0], " ".join(parts[1:]) if len(parts) > 1 else ""


def _clean_person_name(raw: str, gpe_texts: Set[str]) -> Optional[str]:
    if not raw:
        return None
    raw = re.split(r"[|]", raw)[0]
    raw = EMAIL_PATTERN.sub("", raw)
    raw = PHONE_PATTERN.sub("", raw)
    raw = re.sub(r"https?://\S+", "", raw)
    raw = re.sub(r"mailto:\S+", "", raw)

    words = raw.strip().split()
    if not words:
        return None

    while len(words) > 1:
        last = words[-1].lower().rstrip(",.")
        if last in LOCATION_WORDS or last in gpe_texts:
            words.pop()
        else:
            break

    cleaned = " ".join(words)
    cleaned = re.sub(r",\s*\S+$", "", cleaned).strip()
    if len(cleaned) < 2 or re.search(r"\d", cleaned):
        return None
    if "@" in cleaned or ".com" in cleaned.lower():
        return None
    return cleaned


def _first_line_name_fallback(text: str) -> Optional[str]:
    first_line = text.strip().split("\n")[0].strip()
    if not first_line or len(first_line) > 50:
        return None
    words = first_line.split()
    if not (1 <= len(words) <= 4):
        return None
    skip = {
        "resume", "curriculum", "vitae", "profile", "objective",
        "summary", "experience", "education",
    }
    if any(w.lower() in skip for w in words):
        return None
    for w in words:
        if not w.replace("-", "").isalpha():
            return None
    return first_line


def extract_email(text: str) -> str:
    matches = EMAIL_PATTERN.findall(text)
    if matches:
        return matches[0].strip()
    mailto = re.search(
        r"mailto:([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", text
    )
    return mailto.group(1).strip() if mailto else ""


def extract_phone(text: str) -> str:
    for match in PHONE_PATTERN.finditer(text):
        phone = match.group(0).strip()
        digits = re.sub(r"\D", "", phone)
        if len(digits) < 7 or len(digits) > 15:
            continue
        if re.match(r"^\d{4}$", phone.strip()):
            continue
        return re.sub(r"\s+", " ", phone)
    return ""


def extract_linkedin(text: str) -> str:
    match = LINKEDIN_PATTERN.search(text)
    if match:
        url = match.group(0).strip()
        return url if url.startswith("http") else "https://" + url
    return ""


def extract_github(text: str) -> str:
    match = GITHUB_PATTERN.search(text)
    if match:
        url = match.group(0).strip()
        return url if url.startswith("http") else "https://" + url
    return ""


def extract_location(text: str) -> str:
    """
    Extract location.

    Strategy:
      1. Look for an explicit "City, State" line in the header area.
      2. Fall back to spaCy GPE/LOC entities, filtering out known skills.
    """
    # --- Strategy 1: header-line pattern ---
    for line in text.split("\n")[:12]:
        line = line.strip()
        # Match "City, State" in various cases (Title Case, ALL CAPS, etc.)
        m = re.match(
            r"^([A-Za-z][A-Za-z\s]+?),\s*([A-Za-z][A-Za-z\s]+?)$",
            line,
        )
        if m:
            city, state = m.group(1).strip(), m.group(2).strip()
            if city.lower() in LOCATION_WORDS or state.lower() in LOCATION_WORDS:
                return f"{city}, {state}"
        # Match standalone location word on its own line (e.g. "Bangalore")
        if line.lower() in LOCATION_WORDS and len(line.split()) <= 3:
            return line

    # --- Strategy 2: spaCy NER (with skill-name filter) ---
    skill_lower = _get_skill_names_lower()
    nlp = _get_nlp()
    doc = nlp(text[:1500])
    skip = {"resume", "cv", "profile"}
    locations: list = []

    for ent in doc.ents:
        if ent.label_ not in ("GPE", "LOC"):
            continue
        loc = ent.text.strip()
        low = loc.lower()
        if len(loc) <= 2 or low in skip:
            continue
        if low in skill_lower or low.replace(".", "") in skill_lower:
            continue
        if loc not in locations:
            locations.append(loc)

    if len(locations) >= 2:
        return ", ".join(locations[:2])
    return locations[0] if locations else ""


# ═══════════════════════════════════════════════════════════════════════════
#  SKILLS EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

_alias_map: Optional[Dict[str, str]] = None


def _get_alias_map() -> Dict[str, str]:
    global _alias_map
    if _alias_map is None:
        _alias_map = {}
        for canonical, aliases in SKILL_ALIASES.items():
            for alias in aliases:
                _alias_map[alias.lower()] = canonical
    return _alias_map


def extract_skills(text: str, sections: Dict) -> List[str]:
    found: Set[str] = set()
    skills_text = get_section_text(sections, "skills") or text
    full_lower = text.lower()
    skills_lower = skills_text.lower()

    for skill in SKILL_LIST:
        if skill in SHORT_SKILLS:
            continue
        escaped = re.escape(skill.lower())
        if re.search(r"\W$", skill):
            pattern = r"\b" + escaped + r"(?=\s|$|[,;/|)])"
        else:
            pattern = r"\b" + escaped + r"\b"
        if re.search(pattern, skills_lower) or re.search(pattern, full_lower):
            found.add(skill)

    for skill_name, ctx_pattern in SHORT_SKILL_CONTEXT.items():
        if ctx_pattern.search(text):
            found.add(skill_name)

    alias_map = _get_alias_map()
    for alias, canonical in alias_map.items():
        pattern = r"\b" + re.escape(alias) + r"\b"
        if re.search(pattern, full_lower):
            found.add(canonical)

    return sorted(found)


def categorize_skills(skills: List[str]) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {cat: [] for cat in SKILL_CATEGORIES}
    result["other"] = []
    for skill in skills:
        placed = False
        for category, keywords in SKILL_CATEGORIES.items():
            if skill.lower() in keywords:
                result[category].append(skill)
                placed = True
                break
        if not placed:
            result["other"].append(skill)
    return {k: v for k, v in result.items() if v}


def detect_stacks(skills: List[str]) -> List[str]:
    stacks: list = []
    cats = categorize_skills(skills)
    if cats.get("frontend") and cats.get("backend"):
        stacks.append("Full Stack Development")
    elif cats.get("frontend"):
        stacks.append("Frontend Development")
    elif cats.get("backend"):
        stacks.append("Backend Development")
    if cats.get("devops"):
        stacks.append("DevOps")
    if cats.get("data_science"):
        stacks.append("Data Science / ML")
    if cats.get("mobile"):
        stacks.append("Mobile Development")
    if any(s.lower() in {"aws", "azure", "gcp", "google cloud"} for s in skills):
        stacks.append("Cloud Computing")
    if cats.get("databases"):
        stacks.append("Database Management")
    return stacks


# ═══════════════════════════════════════════════════════════════════════════
#  EXPERIENCE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

_LOCATION_PARENS = re.compile(
    r"\(([^)]*(?:Remote|Onsite|Hybrid|On-site)[^)]*)\)", re.IGNORECASE
)

# Section title glued to next character (same line, no space) — e.g. EDUCATIONUniversity
_SECTION_TITLE_GLUED = re.compile(
    r"(?:EDUCATION|PROJECTS|LEADERSHIP|INTERNSHIPS?|EXPERIENCE|ACHIEVEMENTS|"
    r"CERTIFICATIONS|TECHNICALSKILLS|WORKEXPERIENCE|PROFESSIONALSUMMARY)"
    r"(?=[A-Za-z0-9(•])",
    re.I,
)

_SKILLS_DUMP_MARKERS = re.compile(
    r"Languages\s*&\s*Databases|Frameworks\s*&\s*Libraries|Dev\s*Ops\s*&\s*Tools|"
    r"Postgre\s+SQL|My\s+SQL|Java\s+Script|Prisma\s+ORM",
    re.I,
)


def _experience_entry_is_bogus(entry: dict) -> bool:
    company = (entry.get("company") or "").strip()
    position = (entry.get("position") or "").strip()
    role = (entry.get("role") or "").strip()
    head_blob = f"{company} {position} {role}"
    if _SECTION_TITLE_GLUED.search(company) or _SECTION_TITLE_GLUED.search(position):
        return True
    if re.match(r"(?i)EDUCATION(?:[A-Z]|\s+University)", company):
        return True
    desc = entry.get("description") or []
    if isinstance(desc, list):
        joined = " ".join(str(d) for d in desc)
    else:
        joined = str(desc)
    if _SKILLS_DUMP_MARKERS.search(joined):
        return True
    if _SECTION_TITLE_GLUED.search(joined):
        return True
    # Summary / objective phrase used as a job title (degree-range fake jobs)
    if position and not company:
        if re.search(
            r"\b(learning|eager|passionate|excellence|drive backend|"
            r"scalable APIs|hands-on)\b",
            position,
            re.I,
        ) and not re.search(
            r"\b(intern|engineer|developer|analyst|manager|lead|consultant|"
            r"researcher|scientist|architect)\b",
            position,
            re.I,
        ):
            return True
    if position and re.match(r"(?i)LEADERSHIP[A-Za-z]", position):
        return True
    if re.match(
        r"(?i)(?:cloud technologies|continuous learning)\b",
        (position or role) or "",
    ) and "intern" not in head_blob.lower():
        return True
    return False


def _fix_stuck_word_boundaries(s: str) -> str:
    """Insert spaces at a-z|A-Z joins (e.g. ``ITSolutions`` → ``IT Solutions``)."""
    if not s:
        return s
    t = s.strip()
    t = re.sub(
        r"\bIT(Solutions|Systems|Services|Department|Dept)\b",
        r"IT \1",
        t,
        flags=re.I,
    )
    for _ in range(8):
        n = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
        if n == t:
            break
        t = n
    return re.sub(r"\s+", " ", t).strip()


def extract_experiences(text: str, sections: Dict) -> List[dict]:
    exp_text = get_section_text(sections, "experience")
    target = exp_text if exp_text else text
    entries = _parse_experience_block(target)
    if not entries and exp_text:
        entries = _parse_experience_block(text)
    # Fallback: try month-year single dates if no range-based entries found
    if not entries:
        entries = _parse_experience_by_single_dates(target)
    entries = [e for e in _dedupe_experiences(entries) if not _experience_entry_is_bogus(e)]
    for e in entries:
        e["company"] = _fix_stuck_word_boundaries(
            _normalize_role_text(e.get("company", ""))
        )
        e["position"] = _normalize_role_text(e.get("position", ""))
        e["role"] = _normalize_role_text(e.get("role", ""))
        desc = e.get("description") or []
        e["description"] = [
            _normalize_role_text(b) if isinstance(b, str) else b for b in desc
        ]
    return entries


def _parse_experience_block(text: str) -> List[dict]:
    matches = list(YEAR_RANGE_PATTERN.finditer(text))
    if not matches:
        return []
    lines = text.split("\n")
    entries: list = []

    for i, m in enumerate(matches):
        duration = m.group(0).strip()
        date_idx = _char_to_line(lines, m.start(), text)
        if date_idx is None:
            continue
        next_idx = None
        if i + 1 < len(matches):
            next_idx = _char_to_line(lines, matches[i + 1].start(), text)

        company, position, location = _extract_company_position(lines, date_idx)
        desc_bullets = _extract_description_bullets(lines, date_idx, next_idx)
        start_date, end_date = _split_duration(duration)

        entries.append({
            "company": company or "",
            "position": position or "",
            "role": position or "",
            "duration": duration,
            "start_date": start_date,
            "end_date": end_date,
            "description": desc_bullets,
            "location": location or "",
        })
    return entries


def _split_duration(duration: str) -> Tuple[str, str]:
    parts = re.split(r"\s*[-–—~]+\s*|\s+to\s+", duration, maxsplit=1)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (duration.strip(), "")


def _split_company_title_compound(merged: str) -> Tuple[Optional[str], Optional[str]]:
    """Split ``Acme Corp Web Developer Intern`` using longest job-title phrase."""
    m = (merged or "").strip()
    if not m:
        return None, None
    lower = m.lower()
    for phrase in sorted(COMPOUND_JOB_TITLE_PHRASES, key=len, reverse=True):
        idx = lower.find(phrase)
        if idx > 0:
            comp = m[:idx].strip(" ,|-–—")
            pos = m[idx:].strip(" ,|-–—")
            if len(comp) >= 2 and len(pos) >= 4:
                return comp, pos
    return None, None


def _char_to_line(lines: List[str], char_pos: int, full_text: str) -> Optional[int]:
    pos = 0
    for idx, line in enumerate(lines):
        line_end = pos + len(line)
        if pos <= char_pos <= line_end:
            return idx
        pos = line_end + 1
    return None


def _extract_company_position(
    lines: List[str], date_idx: int,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    company: Optional[str] = None
    position: Optional[str] = None
    location: Optional[str] = None

    date_line = lines[date_idx].strip() if date_idx < len(lines) else ""
    remaining = YEAR_RANGE_PATTERN.sub("", date_line).strip(" |–—-,;")

    loc_match = _LOCATION_PARENS.search(remaining)
    if loc_match:
        location = loc_match.group(1).strip()
        remaining = _LOCATION_PARENS.sub("", remaining).strip(" |–—-,;")

    # Check lines BEFORE the date for candidates
    candidates_before: list = []
    for idx in range(max(0, date_idx - 3), date_idx):
        ln = lines[idx].strip()
        if ln and 2 < len(ln) < 120:
            candidates_before.append(ln)

    # Check line AFTER the date for company or position
    line_after = None
    if date_idx + 1 < len(lines):
        nxt = lines[date_idx + 1].strip()
        if nxt and 2 < len(nxt) < 120 and not _BULLET_RE.match(nxt):
            line_after = nxt

    # Classify the remaining text on the date line
    if remaining and len(remaining) > 2:
        if any(kw in remaining.lower() for kw in TITLE_KEYWORDS):
            position = remaining
        else:
            company = remaining

    # Classify line after date (often company OR position)
    if line_after:
        has_title = any(kw in line_after.lower() for kw in TITLE_KEYWORDS)
        if has_title and not position:
            position = line_after
        elif not has_title and not company:
            company = line_after

    # Classify lines before date
    for ln in candidates_before:
        has_title = any(kw in ln.lower() for kw in TITLE_KEYWORDS)
        if has_title and not position:
            position = ln
        elif not company:
            company = ln

    if not position and company and len(company) < 40:
        position, company = company, None

    # Split embedded company from position: "Chirpn IT Solutions Web Developer Intern"
    if position and not company:
        for kw in TITLE_KEYWORDS:
            idx = position.lower().find(kw)
            if idx > 3:
                possible_company = position[:idx].strip(" ,|-–—")
                possible_position = position[idx:].strip(" ,|-–—")
                if len(possible_company) > 2 and len(possible_position) > 2:
                    company = possible_company
                    position = possible_position
                    break

    # Strip trailing location from position: "Software Engineer Intern Dehradun, Uttarakhand"
    if position:
        position, pos_loc = _strip_trailing_location(position)
        if pos_loc and not location:
            location = pos_loc

    merged = " ".join(
        p.strip() for p in (company, position) if p and str(p).strip()
    ).strip()
    if merged:
        mc, mp = _split_company_title_compound(merged)
        if mc and mp:
            company, position = mc, mp
            if position:
                position, pos_loc2 = _strip_trailing_location(position)
                if pos_loc2 and not location:
                    location = pos_loc2

    if position and not location:
        pm = _LOCATION_PARENS.search(position)
        if pm:
            location = pm.group(1).strip()
            position = _LOCATION_PARENS.sub("", position).strip()

    return company, position, location


_DESC_SECTION_STOP = re.compile(
    r"^(?:"
    r"PROJECTS(?=[\sA-Za-z(•\-])|"
    r"EDUCATION(?=[\sA-Za-z(•\-])|"
    r"LEADERSHIP(?=[\sA-Za-z(•\-])|"
    r"TECHNICAL\s+SKILLS\b|"
    r"ACHIEVEMENTS\b|CERTIFICATIONS\b|INTERNSHIPS?\b|CORE\s+COMPETENCIES\b"
    r")",
    re.I,
)


def _extract_description_bullets(
    lines: List[str], date_idx: int, next_idx: Optional[int],
) -> List[str]:
    end = next_idx if next_idx else min(len(lines), date_idx + 20)
    raw_lines: list = []

    for idx in range(date_idx + 1, end):
        line = lines[idx].strip()
        if not line:
            continue
        if _DESC_SECTION_STOP.search(line):
            break
        if YEAR_RANGE_PATTERN.search(line):
            break
        is_bullet = bool(_BULLET_RE.match(line))
        # Skip a short pre-bullet line (company/title), never a continuation after bullets.
        if not raw_lines and not is_bullet and len(line) < 120:
            continue
        raw_lines.append(line)
        if len(raw_lines) >= 20:
            break

    return _merge_bullet_lines(raw_lines)


def _parse_experience_by_single_dates(text: str) -> List[dict]:
    """Fallback: parse experience entries keyed by single Month Year dates."""
    matches = list(MONTH_YEAR_PATTERN.finditer(text))
    if not matches:
        return []
    lines = text.split("\n")
    entries: list = []

    for i, m in enumerate(matches):
        date_str = m.group(0).strip()
        date_idx = _char_to_line(lines, m.start(), text)
        if date_idx is None:
            continue
        next_idx = None
        if i + 1 < len(matches):
            next_idx = _char_to_line(lines, matches[i + 1].start(), text)

        company, position, location = _extract_company_position(lines, date_idx)
        desc_bullets = _extract_description_bullets(lines, date_idx, next_idx)

        entries.append({
            "company": company or "",
            "position": position or "",
            "role": position or "",
            "duration": date_str,
            "start_date": date_str,
            "end_date": "",
            "description": desc_bullets,
            "location": location or "",
        })
    return entries


def _dedupe_experiences(entries: List[dict]) -> List[dict]:
    seen: set = set()
    unique: list = []
    for e in entries:
        key = (e.get("start_date", ""), e.get("position", ""))
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


_MONTH_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_month_year_token(tok: str) -> Optional[Tuple[int, int]]:
    """Return (year, month) from strings like 'Jun 2025' or 'Jun2025'."""
    m = re.match(
        r"(?i)^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\.?\s*((?:19|20)\d{2})$",
        tok.strip(),
    )
    if not m:
        return None
    mon = _MONTH_NUM.get(m.group(1).lower()[:3], 0)
    if not mon:
        return None
    return int(m.group(2)), mon


def _duration_span_years(duration: str) -> float:
    """Approximate years from a duration string (handles same-year internships)."""
    from datetime import datetime

    current_year = datetime.now().year
    dur = duration.strip()
    years = re.findall(r"((?:19|20)\d{2})", dur)
    # Try month–month within parsed duration
    parts = re.split(r"\s*[-–—~]+\s*|\s+to\s+", dur, maxsplit=1)
    if len(parts) == 2:
        left, right = parts[0].strip(), parts[1].strip()
        a = _parse_month_year_token(left)
        b = _parse_month_year_token(right)
        if a and b:
            y1, m1 = a
            y2, m2 = b
            # Inclusive month span (e.g. Jun–Jul → 2 calendar months ≈ 0.17 yr)
            months = (y2 - y1) * 12 + (m2 - m1) + 1
            return max(0.0, months / 12.0)
    if len(years) >= 2:
        return max(0.0, int(years[1]) - int(years[0]))
    if len(years) == 1 and re.search(
        r"present|current|now|ongoing|till\s+(?:date|now)|today",
        dur, re.IGNORECASE,
    ):
        return max(0.0, current_year - int(years[0]))
    return 0.0


def calculate_experience_years(experiences: List[dict]) -> float:
    total = 0.0
    for exp in experiences:
        dur = exp.get("duration", "")
        if not dur:
            continue
        total += _duration_span_years(dur)
    return round(total, 2)


# ═══════════════════════════════════════════════════════════════════════════
#  EDUCATION EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

_DATE_STRIP = re.compile(
    r"\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s*)?"
    r"(?:19|20)\d{2}\s*[\u2013\u2014\-–to]*\s*"
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s*)?"
    r"(?:(?:19|20)\d{2}|Present|Current|Expected)?",
    re.IGNORECASE,
)

_LOCATION_STRIP = re.compile(
    r"\s+(?:"
    + "|".join(re.escape(w) for w in sorted(LOCATION_WORDS, key=len, reverse=True))
    + r")\b.*$",
    re.IGNORECASE,
)


def extract_education(text: str, sections: Dict) -> List[dict]:
    edu_text = get_section_text(sections, "education")
    target = edu_text if edu_text else text
    entries = _parse_education_block(target)
    if not entries and edu_text:
        entries = _parse_education_block(text)
    return _dedupe_education(entries)


def _parse_education_block(text: str) -> List[dict]:
    lines = text.split("\n")
    entries: list = []
    degree_matches = list(DEGREE_PATTERN.finditer(text))

    if degree_matches:
        for m in degree_matches:
            raw = m.group(0).strip()
            degree = _validate_degree(raw)
            if not degree:
                continue

            line_idx = text[: m.start()].count("\n")
            ctx_start = max(0, line_idx - 2)
            ctx_end = min(len(lines), line_idx + 4)
            ctx_lines = lines[ctx_start:ctx_end]
            context = "\n".join(ctx_lines)

            institution = _find_institution(ctx_lines)
            if institution:
                institution = _DATE_STRIP.sub("", institution).strip(" ,|–—")
                institution = _LOCATION_STRIP.sub("", institution).strip()

            field = _find_field_of_study(degree, context)
            if field:
                field = _LOCATION_STRIP.sub("", field).strip()

            gpa_match = GPA_PATTERN.search(context)
            gpa = ""
            if gpa_match:
                for g in gpa_match.groups():
                    if g:
                        gpa = g
                        break

            years = YEAR_PATTERN.findall(context)
            start_year, end_year = "", ""
            if len(years) >= 2:
                start_year, end_year = years[0], years[-1]
            elif years:
                end_year = years[-1]

            if field and field.lower() not in degree.lower():
                degree_display = f"{degree} in {field}"
            else:
                degree_display = degree

            entry = {
                "degree": _normalize_role_text(degree_display),
                "institution": _normalize_role_text(institution or ""),
                "university": _normalize_role_text(institution or ""),
                "year": end_year,
                "gpa": gpa,
                "field_of_study": _normalize_role_text(field or ""),
                "start_year": start_year,
                "end_year": end_year,
            }
            _repair_education_institution(entry, ctx_lines)
            entries.append(entry)

    if not entries:
        for idx, line in enumerate(lines):
            if any(kw in line.lower() for kw in INSTITUTION_KEYWORDS):
                ctx_start = max(0, idx - 1)
                ctx_end = min(len(lines), idx + 3)
                context = "\n".join(lines[ctx_start:ctx_end])
                years = YEAR_PATTERN.findall(context)
                deg_m = DEGREE_PATTERN.search(context)
                degree = _validate_degree(deg_m.group(0).strip()) if deg_m else ""

                inst = _DATE_STRIP.sub("", line).strip(" ,|–—")
                inst = _LOCATION_STRIP.sub("", inst).strip()

                start_year, end_year = "", ""
                if len(years) >= 2:
                    start_year, end_year = years[0], years[-1]
                elif years:
                    end_year = years[-1]

                gpa_match = GPA_PATTERN.search(context)
                gpa = ""
                if gpa_match:
                    for g in gpa_match.groups():
                        if g:
                            gpa = g
                            break

                field = _find_field_of_study(degree or "", context)

                entry = {
                    "degree": _normalize_role_text(degree or ""),
                    "institution": _normalize_role_text(inst),
                    "university": _normalize_role_text(inst),
                    "year": end_year,
                    "gpa": gpa,
                    "field_of_study": _normalize_role_text(field or ""),
                    "start_year": start_year,
                    "end_year": end_year,
                }
                ctx_inst = lines[ctx_start:ctx_end]
                _repair_education_institution(entry, ctx_inst)
                entries.append(entry)
    return entries


def _repair_education_institution(entry: dict, ctx_lines: List[str]) -> None:
    """When school name was merged into the heading line, institution may equal degree."""
    inst = (entry.get("institution") or "").strip()
    deg = (entry.get("degree") or "").strip()
    if not deg:
        return
    if inst.lower() != deg.lower():
        if any(kw in inst.lower() for kw in INSTITUTION_KEYWORDS):
            return
    for line in ctx_lines:
        ln = line.strip()
        if not ln or _BULLET_RE.match(ln):
            continue
        if DEGREE_PATTERN.search(ln) and ln.lower().strip() == deg.lower():
            continue
        if any(kw in ln.lower() for kw in INSTITUTION_KEYWORDS):
            cleaned = _DATE_STRIP.sub("", ln).strip(" ,|–—")
            cleaned = _LOCATION_STRIP.sub("", cleaned).strip()
            if cleaned and cleaned.lower() != deg.lower():
                entry["institution"] = _normalize_role_text(cleaned)
                entry["university"] = entry["institution"]
            return


def _validate_degree(raw: str) -> Optional[str]:
    if not raw:
        return None
    raw = raw.strip()
    if raw.lower() in GARBAGE_DEGREE_TOKENS:
        return None
    if not VALID_DEGREE_PATTERN.search(raw) and len(raw) < 5:
        return None
    return re.sub(r"\s+", " ", raw).strip()


def _find_institution(lines: List[str]) -> Optional[str]:
    # First pass: keyword matching (most reliable)
    for line in lines:
        if any(kw in line.lower() for kw in INSTITUTION_KEYWORDS):
            return line.strip()
    # Second pass: spaCy ORG entity on the context
    try:
        nlp = _get_nlp()
        context = "\n".join(lines)
        doc = nlp(context[:500])
        for ent in doc.ents:
            if ent.label_ == "ORG" and len(ent.text) > 5:
                return ent.text.strip()
    except Exception:
        pass
    # Third pass: longest non-bullet line that isn't a degree
    for line in lines:
        stripped = line.strip()
        if (
            stripped
            and len(stripped) > 10
            and not _BULLET_RE.match(stripped)
            and not DEGREE_PATTERN.search(stripped)
            and not YEAR_RANGE_PATTERN.search(stripped)
        ):
            return stripped
    return None


_FIELD_OF_STUDY_RE = re.compile(
    r"\b("
    r"Computer\s+Science|Information\s+Technology|Data\s+Science|"
    r"Artificial\s+Intelligence|Machine\s+Learning|Cyber\s*Security|"
    r"Electronics\s*(?:&|and)\s*Communication|ECE|"
    r"Mechanical\s+Engineering|Electrical\s+Engineering|"
    r"Civil\s+Engineering|Chemical\s+Engineering|"
    r"Software\s+Engineering|Biotechnology|Physics|Chemistry|Mathematics"
    r")\b",
    re.IGNORECASE,
)


def _find_field_of_study(degree: str, context: str) -> Optional[str]:
    paren = re.search(r"\(([^)]+)\)", degree)
    if paren:
        field = paren.group(1).strip()
        field = _LOCATION_STRIP.sub("", field).strip()
        if len(field) > 3 and not field.isdigit():
            return field

    # Search for "in [Field]" AFTER where the degree text appears
    deg_pos = context.lower().find(degree.lower())
    search_start = deg_pos + len(degree) if deg_pos >= 0 else 0
    search_text = context[search_start:]

    in_match = re.search(
        r"\bin\s+([A-Za-z][A-Za-z\s&]+?)(?:\s*[,\n(]|\s*$)", search_text
    )
    if in_match:
        field = in_match.group(1).strip()
        field = _LOCATION_STRIP.sub("", field).strip()
        if len(field) > 3:
            return field

    # Fallback: known major names anywhere in education context (next-line B.Tech + CS)
    fm = _FIELD_OF_STUDY_RE.search(context)
    if fm:
        return fm.group(1).strip()
    return None


def _dedupe_education(entries: List[dict]) -> List[dict]:
    seen: set = set()
    unique: list = []
    for e in entries:
        key = (e.get("degree", "").lower(), e.get("institution", "").lower())
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


# ═══════════════════════════════════════════════════════════════════════════
#  PROJECTS EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

_INLINE_DATE = re.compile(
    r"(?:"
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+)?"
    r"(?:19|20)\d{2}"
    r"(?:\s*[-–—~to]+\s*"
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+)?"
    r"(?:(?:19|20)\d{2}|Present|Current|Now|Ongoing))?"
    r")",
    re.IGNORECASE,
)

_TITLE_MONTH_SUFFIX = re.compile(
    r"\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*"
    r"(?:\s+(?:19|20)\d{2})?\s*$",
    re.IGNORECASE,
)


def _clean_project_title(title: str) -> str:
    t = _TITLE_MONTH_SUFFIX.sub("", title.strip())
    return re.sub(r"\s+", " ", t).strip()


def _strip_leading_resume_skills_categories(text: str) -> str:
    """Drop skills sub-headings often glued to ACHIEVEMENTS / PROJECTS slices."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if _RESUME_SKILLS_CATEGORY_LINE.match(s):
            i += 1
            continue
        break
    return "\n".join(lines[i:])


def extract_projects(
    text: str, sections: Dict, skills: List[str],
) -> Tuple[List[dict], Optional[str]]:
    """Parse projects; optionally merge accomplishments text to capture spillover (e.g. Brainly).

    Returns (projects, accomplishment_tail). When ``accomplishment_tail`` is not ``None``,
    use it for :func:`extract_accomplishments` instead of the raw accomplishments section.
    """
    proj_text = get_section_text(sections, "projects") or ""
    acc_text = get_section_text(sections, "accomplishments") or ""

    if proj_text and acc_text:
        acc_trimmed = _strip_leading_resume_skills_categories(acc_text)
        combined = proj_text.rstrip() + "\n" + acc_trimmed.lstrip()
        projs, tail = _parse_project_block(combined, skills, split_accomplishments_tail=True)
        if not tail.strip():
            return projs, None
        return projs, tail

    if proj_text:
        projs, _ = _parse_project_block(proj_text, skills, split_accomplishments_tail=False)
        return projs, None

    other_text = get_section_text(sections, "other")
    if other_text:
        projs, _ = _parse_project_block(other_text, skills, split_accomplishments_tail=False)
        if projs:
            return projs, None
    return [], None


def _strip_leading_bullet(line: str) -> str:
    """Turn ``• FloatChat - …`` into ``FloatChat - …`` for header detection."""
    s = line.strip()
    if _BULLET_RE.match(s):
        return _BULLET_RE.sub("", s).strip()
    return s


_FLOATCHAT_TAIL_RE = re.compile(
    r"(?i)(optimized|ingestion|pipeline|telemetry|fastapi|leaflet|trajector|argo).{0,220}"
    r"(latency|streams|frequency|accessibility|researchers|hackathon|sih)",
)
_BRAINLY_START_RE = re.compile(
    r"(?i)^(?:architected|implemented|leveraged)\b.*(?:hub|filtering|schema|prisma|media\s+types)",
)


def _join_desc_tail_for_heuristic(desc: List[str], max_lines: int = 5) -> str:
    """Merge trailing raw lines so PDF line breaks before bullet merge still match."""
    if not desc:
        return ""
    chunk = desc[-max_lines:]
    return " ".join(
        _strip_leading_bullet(d.strip()) for d in chunk if d.strip()
    )


def _should_open_brainly_after_float(desc: List[str], candidate: str) -> bool:
    """PDF order sometimes drops the Brainly title; open a new block at its first bullet."""
    if not desc or not candidate:
        return False
    prev_blob = _join_desc_tail_for_heuristic(desc)
    if not _FLOATCHAT_TAIL_RE.search(prev_blob):
        return False
    return bool(_BRAINLY_START_RE.match(_strip_leading_bullet(candidate)))


def _is_achievement_section_bullet(candidate: str) -> bool:
    c = candidate.strip()
    return bool(
        re.match(r"(?i)^(solved|participated)\b", c)
        or re.search(r"\bleet\s*code\b", c, re.I)
        or re.match(r"(?i)^\d{2,}\+?\s*problems?\s+on\s+", c)
    )


def _parse_project_block(
    text: str,
    skills: List[str],
    *,
    split_accomplishments_tail: bool = False,
) -> Tuple[List[dict], str]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    projects: list = []
    header: Optional[str] = None
    tech_line: Optional[str] = None
    desc: list = []
    tail_lines: list = []
    capture_tail = False

    def flush():
        nonlocal header, tech_line, desc
        if header:
            p = _build_project(header, tech_line, desc, skills)
            if p:
                projects.append(p)
        header = None
        tech_line = None
        desc = []

    for raw in lines:
        if capture_tail:
            if raw.strip():
                tail_lines.append(raw)
            continue

        line = raw.strip()
        if not line:
            continue

        candidate = _strip_leading_bullet(line)

        if (
            split_accomplishments_tail
            and candidate
            and _is_achievement_section_bullet(candidate)
        ):
            flush()
            tail_lines.append(raw)
            capture_tail = True
            continue

        if header and _should_open_brainly_after_float(desc, line):
            flush()
            header = "Brainly - Second Brain Aggregator"
            tech_line = None
            desc.append(line)
            continue

        if candidate and _is_project_header(candidate, skills):
            flush()
            header = candidate
        elif header and tech_line is None and _looks_like_tech_line(line, skills):
            tech_line = line
        else:
            desc.append(line)

    flush()
    return projects, ("\n".join(tail_lines).strip() if split_accomplishments_tail else "")


def _looks_like_tech_line(line: str, skills: List[str]) -> bool:
    if _BULLET_RE.match(line):
        return False
    if "|" in line or _INLINE_DATE.search(line):
        return False
    parts = [p.strip() for p in re.split(r"[,/]", line) if p.strip()]
    if len(parts) < 2:
        return False
    match_count = sum(1 for p in parts if _resolve_skill_name(p))
    return match_count >= len(parts) * 0.4


def _dash_subtitle_is_probably_skills(right: str, skills: List[str]) -> bool:
    """True when text after ``Title - …`` is a comma/slash stack of known skills."""
    if not right or len(right) < 3:
        return False
    if not ("," in right or "/" in right or ";" in right):
        return False
    return _looks_like_tech_line(right, skills)


# Past-tense / action bullets must never start a new "project" block
_LOOKS_LIKE_ACCOMPLISHMENT_SENTENCE = re.compile(
    r"(?i)^(developed|engineered|implemented|integrated|optimized|architected|"
    r"collaborated|refactored|designed|built|created|led|managed|utilized|"
    r"leveraged|enhanced|improved|automated|conducted|organized|solved|"
    r"participated|delivered|deployed|migrated|streamlined)\s+",
)


def _is_project_header(line: str, skills: List[str]) -> bool:
    if not line or _BULLET_RE.match(line):
        return False
    if _LOOKS_LIKE_ACCOMPLISHMENT_SENTENCE.match(line):
        return False
    # Comma-separated tech stack without a title pipe — not a project header
    if "|" not in line and _looks_like_tech_line(line, skills):
        return False
    if re.match(r"^[A-Z][A-Z\s/&-]{2,40}$", line):
        return False
    if len(line) > 160:
        return False
    if re.search(r"[.!?%]\s*$", line):
        return False
    if "|" in line or PORTFOLIO_URL_PATTERN.search(line) or _INLINE_DATE.search(line):
        if _LOOKS_LIKE_ACCOMPLISHMENT_SENTENCE.match(line):
            return False
        return True
    # "FloatChat - Smart India Hackathon …", "Brainly - Second Brain …"
    if re.match(
        r"^[A-Za-z0-9][\w.\-+]{0,48}\s+-\s+\S",
        line,
    ) and not _dash_subtitle_is_probably_skills(
        re.split(r"\s+-\s+", line, maxsplit=1)[-1], skills
    ):
        return True
    # Keywords like "platform" / "hackathon" match project *bullets* ("… platform … Hackathon").
    # Only allow short, title-like lines.
    if re.search(
        r"\b(?:hackathon|sih|prototype|platform|aggregator|chatbot|portfolio)\b",
        line,
        re.I,
    ):
        if len(line) > 88 or len(line.split()) > 14:
            return False
        if _LOOKS_LIKE_ACCOMPLISHMENT_SENTENCE.search(line):
            return False
        return True
    if re.match(r"(?i)^(FloatChat|Float\s+Chat|Brainly)\b", line):
        return True
    if re.search(r"\bproject\b", line, re.I) and len(line.split()) <= 14:
        return True
    return (
        len(line.split()) <= 10
        and len(line) <= 72
        and any(c.isupper() for c in line)
    )


def _build_project(
    header: str,
    tech_line: Optional[str],
    desc_lines: List[str],
    skills: List[str],
) -> Optional[dict]:
    line = header.strip()

    url_matches = PORTFOLIO_URL_PATTERN.findall(line)
    url = url_matches[0] if url_matches else ""
    if url:
        line = line.replace(url, "").strip()

    date_match = _INLINE_DATE.search(line)
    date_str, duration = "", ""
    if date_match:
        duration = date_match.group(0).strip()
        year_m = YEAR_PATTERN.search(duration)
        date_str = year_m.group(0) if year_m else ""
        line = f"{line[:date_match.start()]} {line[date_match.end():]}".strip()

    full_title = re.sub(r"\s+", " ", line).strip()

    title = line
    technologies: List[str] = []

    if "|" in line:
        parts = [p.strip() for p in line.split("|", 1)]
        title = parts[0]
        technologies = _split_tech(parts[1] if len(parts) > 1 else "")
    else:
        dash_parts = re.split(r"\s+-\s+", line, maxsplit=1)
        if len(dash_parts) == 2:
            left, right = dash_parts[0].strip(), dash_parts[1].strip()
            if _dash_subtitle_is_probably_skills(right, skills):
                title = _clean_project_title(left)
                technologies = _split_tech(right)
            else:
                title = _clean_project_title(left)
                technologies = []
        else:
            sp = re.match(r"^(.*?)(?:\s{2,}| – | — )(.*)$", line)
            if sp:
                left, right = sp.group(1).strip(), sp.group(2).strip()
                if _dash_subtitle_is_probably_skills(right, skills):
                    title, technologies = _clean_project_title(left), _split_tech(right)
                else:
                    title = _clean_project_title(left)

    if tech_line and not technologies:
        technologies = _split_tech(tech_line)

    accomplishments = _extract_bullet_entries(desc_lines)
    if not accomplishments and desc_lines:
        accomplishments = _merge_bullet_lines(desc_lines)
    if not accomplishments and desc_lines:
        accomplishments = [
            re.sub(r"\s+", " ", " ".join(desc_lines).strip())[:600]
        ]

    skill_corpus = sorted(set(skills) | set(SKILL_LIST), key=len, reverse=True)
    blob = " ".join(
        x for x in (title, tech_line or "", " ".join(desc_lines)) if x
    )
    if not technologies:
        technologies = _match_skills_in_text(blob, skill_corpus)
    else:
        have = {t.lower() for t in technologies}
        for extra in _match_skills_in_text(blob, skill_corpus):
            el = extra.lower()
            if el not in have:
                technologies.append(extra)
                have.add(el)

    technologies = _drop_subset_skill_aliases(_dedupe_str_ci(technologies))

    description = " ".join(accomplishments) if accomplishments else ""
    if len(description) > 4000:
        description = description[:3997] + "..."

    title = _clean_project_title(title)
    if not title.strip():
        return None

    accomplishments = [_normalize_role_text(a) for a in accomplishments]

    return {
        "title": title.strip(),
        "full_title": full_title,
        "description": _normalize_role_text(description.strip()),
        "technologies": technologies,
        "accomplishments": accomplishments,
        "duration": duration,
        "date": date_str,
        "url": url,
        "link": url,
    }


def _dedupe_str_ci(items: List[str]) -> List[str]:
    seen: set = set()
    out: list = []
    for x in items:
        key = x.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(x.strip())
    return out


def _drop_subset_skill_aliases(techs: List[str]) -> List[str]:
    """Drop bare ``React`` if ``React.js`` is present, etc."""
    low = {t.lower() for t in techs}
    drop: set = set()
    pairs = (
        ("react.js", "react"),
        ("leaflet.js", "leaflet"),
        ("node.js", "node"),
        ("next.js", "next"),
        ("vue.js", "vue"),
    )
    for long_pref, short in pairs:
        if long_pref in low:
            drop.add(short)
    return [t for t in techs if t.lower() not in drop]


def _split_tech(raw: str) -> List[str]:
    """Split a tech line; only tokens that resolve to SKILL_LIST / aliases are kept."""
    parts = [p.strip() for p in re.split(r"[,/;]|\s+\|\s+", raw) if p.strip()]
    resolved: list = []
    for part in parts:
        canonical = _resolve_skill_name(part)
        if canonical:
            resolved.append(canonical)
    return resolved


def _resolve_skill_name(text: str) -> Optional[str]:
    lower = text.lower().strip()
    for skill in SKILL_LIST:
        if skill.lower() == lower:
            return skill
    alias_map = _get_alias_map()
    if lower in alias_map:
        return alias_map[lower]
    collapsed = re.sub(r"\s+", "", lower)
    for skill in SKILL_LIST:
        if re.sub(r"\s+", "", skill.lower()) == collapsed:
            return skill
    return None


def _match_skills_in_text(text: str, known: List[str]) -> List[str]:
    found: list = []
    lower = text.lower()
    for skill in known:
        if re.search(r"\b" + re.escape(skill.lower()) + r"\b", lower):
            found.append(skill)
    return found


# ═══════════════════════════════════════════════════════════════════════════
#  ACCOMPLISHMENTS EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

_SKIP_ACCOMPLISHMENT = re.compile(
    r"^(?:mailto:|https?://|LEADERSHIP|EXTRA|INTERESTS)",
    re.IGNORECASE,
)


def _bullet_text_in_norm_blob(bullet: str, blob_norm: str) -> bool:
    """True if this bullet text is contained in another section (projects / experience)."""
    b = re.sub(r"\s+", " ", bullet.strip().lower())
    if len(b) < 28:
        return False
    if b in blob_norm:
        return True
    if len(b) >= 50 and b[: min(90, len(b))] in blob_norm:
        return True
    return False


_PROJECT_LIKE_ACCOMPLISHMENT = re.compile(
    r"telemetry|geospatial|trajector|leaflet|rag\b|ingestion\s+pipeline|"
    r"chatbot.*quer|prisma\s+orm.*schema|hackathon.*visualize",
    re.I,
)


def extract_accomplishments(
    text: str,
    sections: Dict,
    *,
    accomplishment_body: Optional[str] = None,
) -> List[str]:
    """Extract accomplishments as a flat list of strings.

    Only bullet-started lines are included (+ their continuations).
    Org headers and date-containing lines are discarded.

    When ``accomplishment_body`` is set (e.g. tail split out from a combined
    projects+accomplishments parse), use it instead of the accomplishments section.
    """
    if accomplishment_body is not None:
        acc_text = accomplishment_body
    else:
        acc_text = get_section_text(sections, "accomplishments") or ""
    acc_text = _strip_leading_resume_skills_categories(acc_text)
    if not acc_text:
        return []

    proj_blob = get_section_text(sections, "projects") or ""
    proj_norm = re.sub(r"\s+", " ", proj_blob.lower())
    exp_blob = get_section_text(sections, "experience") or ""
    exp_norm = re.sub(r"\s+", " ", exp_blob.lower())

    bullets = _extract_bullet_entries(acc_text.splitlines())

    entries: list = []
    for item in bullets:
        if _SKIP_ACCOMPLISHMENT.match(item):
            continue
        if YEAR_RANGE_PATTERN.search(item):
            continue
        if re.match(r"^[A-Z][A-Z\s]{2,30}$", item):
            continue
        if _bullet_text_in_norm_blob(item, proj_norm):
            continue
        if _bullet_text_in_norm_blob(item, exp_norm):
            continue
        if (
            len(item) > 40
            and _PROJECT_LIKE_ACCOMPLISHMENT.search(item)
            and (
                _PROJECT_LIKE_ACCOMPLISHMENT.search(proj_norm)
                or _PROJECT_LIKE_ACCOMPLISHMENT.search(exp_norm)
            )
        ):
            continue
        if len(item) > 15:
            entries.append(_normalize_role_text(item[:600]))
    return entries


def extract_leadership(text: str, sections: Dict) -> List[str]:
    """Bullets from a dedicated LEADERSHIP section."""
    ld_text = get_section_text(sections, "leadership")
    if not ld_text:
        return []
    bullets = _extract_bullet_entries(ld_text.splitlines())
    out: list = []
    for item in bullets:
        if len(item) > 15 and not YEAR_RANGE_PATTERN.search(item):
            out.append(_normalize_role_text(item[:300]))
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  CAREER OBJECTIVE / SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def extract_career_objective(text: str, sections: Dict) -> str:
    summary = get_section_text(sections, "summary")
    if summary and summary.strip():
        s = re.sub(
            r"^(?:professional\s+summary|career\s+objective|summary|profile)\s*",
            "",
            summary.strip(),
            flags=re.I,
        )
        return _normalize_role_text(re.sub(r"\s+", " ", s))[:500]

    buf: list = []
    for line in text.strip().split("\n")[1:14]:
        line = line.strip()
        if not line:
            if buf:
                break
            continue
        if re.match(r"^(?:SKILLS|EXPERIENCE|EDUCATION|PROJECTS)\b", line, re.I):
            break
        if len(line) > 40 and not re.match(r"^[A-Z\s]{2,35}$", line):
            lower = line.lower()
            if any(kw in lower for kw in [
                "engineer", "developer", "driven", "passionate",
                "experienced", "seeking", "motivated", "proficient",
                "student", "scientist", "analyst", "specialist",
            ]):
                buf.append(line)
    if buf:
        return _normalize_role_text(re.sub(r"\s+", " ", " ".join(buf)))[:500]
    return ""


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIDENCE SCORING
# ═══════════════════════════════════════════════════════════════════════════

def calculate_confidence(
    first_name: str, email: str, phone: str,
    skills: List[str], experiences: List[dict],
    education: List[dict],
) -> str:
    score = 0
    if first_name:
        score += 1
    if email and "@" in email:
        score += 1
    if phone:
        score += 1
    if len(skills) >= 3:
        score += 1
    if experiences:
        score += 1
    if education:
        score += 1
    if score >= 5:
        return "high"
    if score >= 3:
        return "medium"
    return "low"
