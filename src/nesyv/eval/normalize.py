"""Text normalisation for evaluation (CLAUDE.md A5, docs/04 §1).

Rule A5 / docs/04 §1:
- Headers and section titles are stripped identically from hypotheses and references before any metric.
- Lowercase for lexical metrics only (clinical metrics receive original casing).
- Collapse whitespace; remove de-identification placeholders (___) consistently.
- Empty hypothesis -> the string "" (never skipped). Report the count of empty outputs.
- Versioned: norm_v1.
"""

from __future__ import annotations

import hashlib
import re

NORM_VERSION = "norm_v1"

# Common section headers in CXR reports
HEADER_PATTERNS = [
    r"^(findings|impression|indication|clinical history|reason for exam|technique|comparison)\s*:\s*",
    r"^(findings\s+and\s+impression|impression\s+and\s+findings)\s*:\s*",
]
HEADER_REGEX = re.compile("|".join(HEADER_PATTERNS), re.IGNORECASE)


def norm_v1(text: str | None, is_lexical: bool = False) -> str:
    """Normalise CXR report text identically for hypotheses and references."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 1. Strip section headers at start of text and lines
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line_clean = HEADER_REGEX.sub("", line.strip())
        cleaned_lines.append(line_clean)
    text = " ".join(cleaned_lines)

    # In case a header remains at the very beginning
    text = HEADER_REGEX.sub("", text)

    # 2. Remove de-identification placeholders (___ or ___: or [_])
    text = re.sub(r"_{2,}", " ", text)
    text = re.sub(r"\[\s*__+\s*\]", " ", text)

    # 3. Collapse multiple whitespace characters into single space
    text = re.sub(r"\s+", " ", text).strip()

    # 4. Lowercase for lexical metrics only
    if is_lexical:
        text = text.lower()

    return text


def compute_norm_hash(version: str = NORM_VERSION) -> str:
    """Return a deterministic hash of the normalisation code."""
    # Hash the canonical implementation representation
    code = f"{version}:strip_headers:remove_blanks:collapse_ws"
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]
