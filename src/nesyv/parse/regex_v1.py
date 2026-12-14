"""Legacy regex entity linker port (Ticket A2-02 / Experiment E4 ablation).

Ports the AAAI 2026 legacy regex linker (`parser=regex_v1`) for empirical ablation
against the RadGraph-XL clinical parser.
"""

from __future__ import annotations

import re

from nesyv.data.schemas import EntityItem, ParsedReportItem
from nesyv.parse.sentences import split_sentences


class RegexV1Parser:
    """Legacy keyword/regex linker from AAAI submission."""

    KEYWORDS: dict[str, str] = {
        "effusion": "Pleural Effusion",
        "fluid": "Pleural Effusion",
        "pneumothorax": "Pneumothorax",
        "ptx": "Pneumothorax",
        "cardiomegaly": "Cardiomegaly",
        "enlarged heart": "Cardiomegaly",
        "edema": "Edema",
        "congestion": "Edema",
        "consolidation": "Consolidation",
        "infiltrate": "Lung Opacity",
        "opacity": "Lung Opacity",
        "atelectasis": "Atelectasis",
        "collapse": "Atelectasis",
        "pneumonia": "Pneumonia",
        "fracture": "Fracture",
        "tube": "Support Devices",
        "catheter": "Support Devices",
        "pacemaker": "Support Devices",
    }

    def parse_report(self, report_text: str, study_id: str = "report") -> ParsedReportItem:
        """Parse using legacy keyword search."""
        sentences = split_sentences(report_text)
        entities: list[EntityItem] = []
        eid = 0

        for sent in sentences:
            s_clean = sent.text.lower()
            is_neg = bool(re.search(r"\b(?:no|without|denies|clear)\b", s_clean))
            is_unc = bool(re.search(r"\b(?:possible|questionable|may)\b", s_clean))
            pol = "unc" if is_unc else ("neg" if is_neg else "pos")

            side = "U"
            if "left" in s_clean:
                side = "L"
            elif "right" in s_clean:
                side = "R"
            elif "bilateral" in s_clean or "both" in s_clean:
                side = "B"

            for kw, concept in self.KEYWORDS.items():
                if re.search(rf"\b{kw}\b", s_clean):
                    entities.append(
                        EntityItem(
                            eid=f"e{eid}",
                            sent_idx=sent.idx,
                            raw=kw,
                            concept=concept,
                            type="device" if concept == "Support Devices" else "finding",
                            polarity=pol,
                            side=side,
                            anatomy=[],
                            parser="regex_v1",
                        )
                    )
                    eid += 1

        return ParsedReportItem(study_id=study_id, sentences=sentences, entities=entities)
