"""Baseline V1: TF-IDF Retrieval Replacement (AAAI Baseline)."""

from __future__ import annotations

import re

from nesyv.parse.sentences import split_sentences


class TfidfReplaceBaseline:
    """Replaces sentences with most similar training corpus sentence via TF-IDF."""

    def __init__(self, train_corpus: list[str] | None = None) -> None:
        self.corpus = train_corpus or [
            "The lungs are clear without focal consolidation, pneumothorax, or pleural effusion.",
            "Heart size and mediastinal contours are within normal limits.",
            "No acute cardiopulmonary abnormality.",
            "Cardiomegaly is present without acute pulmonary edema.",
            "Bilateral pleural effusions with bibasilar atelectasis.",
        ]

    def verify(self, report_text: str, **kwargs) -> str:
        sents = split_sentences(report_text)
        revised = []
        for s in sents:
            words = set(re.findall(r"\b\w+\b", s.text.lower()))
            best_match = s.text
            best_sim = -1.0
            for c_sent in self.corpus:
                c_words = set(re.findall(r"\b\w+\b", c_sent.lower()))
                sim = len(words & c_words) / len(words | c_words) if (words | c_words) else 0.0
                if sim > best_sim:
                    best_sim = sim
                    best_match = c_sent
            # In AAAI V1, if similarity was high enough, replace draft
            if best_sim > 0.4:
                revised.append(best_match)
            else:
                revised.append(s.text)
        return " ".join(revised)
