"""Rule-based clinical sentence splitter (Ticket A2-01 / docs/03_METHOD_SPEC.md §3).

Robust to:
- Consecutive short clinical sentences ("No pneumothorax. No effusion.")
- Numbers with decimals ("5.0 cm", "2.3 mm")
- Enumerated lists ("1. Normal heart. 2. Clear lungs.")
- Common clinical abbreviations ("Dr.", "vs.", "approx.", "fig.")
Preserves sentence order and character offsets.
"""

from __future__ import annotations

import re

from nesyv.data.schemas import SentenceItem

_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "vs", "approx", "fig", "no", "tab", "pt", "dept"}
_CANDIDATE_SPLIT = re.compile(r"([.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[SentenceItem]:
    """Split clinical text into sentences with char spans.

    Args:
        text: Clinical report text.

    Returns:
        List of SentenceItem objects preserving order and span offsets.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    # Handle enumerated lists e.g. "1. Lungs clear. 2. Heart normal."
    cleaned = re.sub(r"(?<=\n)(\d+\.\s+)", r"\1", cleaned)

    spans: list[tuple[int, int]] = []
    start = 0

    for match in _CANDIDATE_SPLIT.finditer(cleaned):
        punct_idx = match.start(1)
        # Check if preceding token is a decimal number (e.g., "1.5")
        if punct_idx > 0 and cleaned[punct_idx - 1].isdigit():
            continue

        # Check if preceding token is a known abbreviation
        prefix = cleaned[start:punct_idx].split()
        if prefix:
            last_word = prefix[-1].lower().rstrip(".")
            if last_word in _ABBREVIATIONS:
                continue

        end = match.end()
        candidate = cleaned[start : match.start() + 1].strip()
        if candidate:
            spans.append((start, match.start() + 1))
        start = end

    # Final sentence
    if start < len(cleaned):
        tail = cleaned[start:].strip()
        if tail:
            spans.append((start, len(cleaned)))

    # Fallback if no punctuation matched but text exists
    if not spans:
        spans = [(0, len(cleaned))]

    sentences: list[SentenceItem] = []
    for idx, (s, e) in enumerate(spans):
        sent_str = cleaned[s:e].strip()
        if sent_str:
            sentences.append(SentenceItem(idx=idx, text=sent_str, char_span=(s, e)))

    return sentences
