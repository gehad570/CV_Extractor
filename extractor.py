import re
import pandas as pd

# ---------- 1. SECTION SPLITTER ----------
SECTION_MAP = {
    "experience": ["experience", "work experience", "professional experience", "work history",
                   "employment history", "employment", "relevant experience", "career history", "company details"],
    "education":  ["education", "education and training", "education & training",
                   "educational background", "academic background", "training", "education details"],
    "skills":     ["skills", "technical skills", "key skills", "core skills", "computer skills",
                   "skill highlights", "technical proficiencies", "skill details"],
    "summary":    ["summary", "professional summary", "career summary", "objective",
                   "career overview", "profile", "professional profile", "executive profile"],
    "other":      ["highlights", "accomplishments", "qualifications", "core qualifications",
                   "certifications", "certifications and licenses", "additional information",
                   "awards", "interests", "languages", "affiliations", "professional affiliations",
                   "publications", "presentations", "references", "volunteer", "military service",
                   "activities", "software", "licenses"],
}
HEADER_TO_KEY = {h: k for k, hs in SECTION_MAP.items() for h in hs}
_header_alt = "|".join(sorted(map(re.escape, HEADER_TO_KEY), key=len, reverse=True))

# A header = known word(s) at start / after a newline / after 2+ spaces,
# and followed by an optional colon and then a newline / 2+ spaces / end.
HEADER_RE = re.compile(
    r"(?:^|(?<=\n)|(?<=\s\s))[ \t]*(" + _header_alt + r")[ \t]*:?[ \t]*(?=\n|\s\s|$)",
    flags=re.IGNORECASE,
)

def split_sections(text):
    """Return {'experience': '...', 'education': '...', 'skills': '...', ...}"""
    text = "" if pd.isna(text) else str(text)
    matches = list(HEADER_RE.finditer(text))
    sections = {}
    for i, m in enumerate(matches):
        key = HEADER_TO_KEY[m.group(1).lower()]
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[key] = (sections.get(key, "") + " " + text[m.end():end]).strip()
    return sections

# ---------- 2. CONTACT INFO ----------
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# needs 10 digits in a phone layout, so year ranges like "2006-2007" no longer match
PHONE_RE = re.compile(r"(?<![\d/])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\d/])")
LINK_RE  = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin\.com|github\.com)/\S+", flags=re.I)

# ---------- 3. SKILLS ----------
def split_skill_items(section_text):
    parts = re.split(r"[,;•·|●▪\n]|\s{2,}|\s[-–]\s", section_text)
    items = []
    for p in parts:
        p = p.strip(" .:-–\t")
        if 2 <= len(p) <= 60 and not p.isdigit():
            items.append(p)
    seen, out = set(), []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out

# ---------- 4. EXPERIENCE (job titles + date ranges) ----------
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
DATE  = rf"(?:{MONTH}\s+)?(?:19|20)\d{{2}}"
DATE_RANGE_RE = re.compile(rf"({DATE})\s+(?:to|-|–|—)\s+({DATE}|Current|Present|Now)", flags=re.I)

def extract_jobs(exp_text):
    jobs, last_end = [], 0
    for m in DATE_RANGE_RE.finditer(exp_text):
        before = exp_text[last_end:m.start()]
        chunks = [c.strip() for c in re.split(r"\s{2,}|\n", before) if c.strip()]
        title = chunks[-1] if chunks else ""
        if 2 <= len(title) <= 80:
            jobs.append({"title": title, "start": m.group(1), "end": m.group(2)})
        last_end = m.end()
    return jobs

# ---------- 5. EDUCATION (degrees + institutions) ----------
_FIELD = r"(?:\s+(?:of|in)\s+[A-Z][A-Za-z&]+(?:\s+[A-Z][A-Za-z&]+){0,3})?"
DEGREE_RE = re.compile(
    r"(?<![A-Za-z])(Ph\.?\s?D\.?|Doctorate|M\.?B\.?A\.?|"
    r"Master(?:'s|s)?" + _FIELD + r"|Bachelor(?:'s|s)?" + _FIELD + r"|Associate(?:'s|s)?" + _FIELD + r"|"
    r"B\.?Sc?\.?|B\.?A\.?|M\.?Sc?\.?|M\.?A\.?|A\.?A\.?S?\.?|"
    r"High School Diploma|Diploma|GED|Certificate)(?![A-Za-z])"
)
_CAP = r"[A-Z][A-Za-z&'.\-]*"
INSTITUTION_RE = re.compile(
    rf"((?:{_CAP}\s+){{0,4}}(?:University|College|Institute|Academy|School)(?:\s+of\s+{_CAP}(?:\s+{_CAP}){{0,2}})?"
    rf"|(?:University|College|Institute)\s+of\s+{_CAP}(?:\s+{_CAP}){{0,2}})"
)

def extract_education(edu_text):
    degrees = [m.group(1).strip() for m in DEGREE_RE.finditer(edu_text)]
    schools = [m.group(1).strip() for m in INSTITUTION_RE.finditer(edu_text)]
    dedup = lambda xs: list(dict.fromkeys(xs))
    return dedup(degrees), dedup(schools)

# ---------- 6. MAIN FUNCTION ----------
def extract_information(text, nlp=None):
    text = "" if pd.isna(text) else str(text)
    sec = split_sections(text)
    degrees, schools = extract_education(sec.get("education", ""))
    jobs = extract_jobs(sec.get("experience", ""))
    info = {
        "emails": list(dict.fromkeys(EMAIL_RE.findall(text))),
        "phones": list(dict.fromkeys(m.group(0).strip() for m in PHONE_RE.finditer(text))),
        "links": list(dict.fromkeys(LINK_RE.findall(text))),
        "skills": split_skill_items(sec.get("skills", "")),
        "degrees": degrees,
        "institutions": schools,
        "jobs": jobs,
        "job_titles": [j["title"] for j in jobs],
        "sections_found": sorted(sec),
    }
    if nlp is not None:  # optional (slow): names, organizations, places
        doc = nlp(text[:100000])
        info["persons"] = list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ == "PERSON"))
        info["organizations"] = list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ == "ORG"))
        info["locations"] = list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ in ("GPE", "LOC")))
    return info

# ---------- 7. EVALUATION ----------
def _tokens(x):
    if isinstance(x, (list, tuple)):
        x = " ".join(map(str, x))
    return set(re.findall(r"[a-z0-9+#]+", str(x).lower()))

def token_prf(gt, pred):
    g, p = _tokens(gt), _tokens(pred)
    if not g and not p:
        return 1.0, 1.0, 1.0
    tp = len(g & p)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1
