"""Clinical report parser wrapping RadGraph-XL with normalization (Ticket A2-01 / docs/03 §3).

Extracts:
- Sentences (SentenceItem with offsets)
- Entities (EntityItem with concept, polarity, side, anatomy, normal_scope, unverifiable_attrs)
Produces ParsedReportItem objects matching docs/03_METHOD_SPEC.md §2.3.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from nesyv.data.schemas import EntityItem, ParsedReportItem
from nesyv.parse.normalize import ConceptNormalizer
from nesyv.parse.sentences import split_sentences

log = logging.getLogger("nesyv.parse.radgraph")


class ClinicalParser:
    """Extracts standardized clinical entities from chest X-ray reports."""

    def __init__(
        self,
        use_radgraph_model: bool = False,
        concepts_path: Path | str | None = None,
        normal_scope_path: Path | str | None = None,
    ) -> None:
        self.use_model = use_radgraph_model
        self.normalizer = ConceptNormalizer(
            concepts_path=concepts_path,
            normal_scope_path=normal_scope_path,
        )
        self.radgraph_model = None
        if self.use_model:
            try:
                from radgraph import RadGraph

                self.radgraph_model = RadGraph(model_type="radgraph-xl")
                log.info("Initialized RadGraph-XL model.")
            except Exception as e:
                log.warning("RadGraph model could not be initialized (%s); using rule parser.", e)

    def parse_report(self, report_text: str, study_id: str = "report") -> ParsedReportItem:
        """Parse full report text into sentences and entities."""
        sentences = split_sentences(report_text)
        entities: list[EntityItem] = []
        eid_counter = 0

        for sent in sentences:
            sent_text = sent.text
            sent_clean = sent_text.lower()

            # 1. Check for normal-scope phrase first (§3.5)
            norm_match = self.normalizer.match_normal_scope(sent_text)
            if norm_match is not None:
                negated_concepts, region = norm_match
                entities.append(
                    EntityItem(
                        eid=f"e{eid_counter}",
                        sent_idx=sent.idx,
                        raw=sent_text,
                        concept="Normal",
                        type="normal",
                        polarity="pos",
                        side="U",
                        anatomy=[region],
                        normal_scope=negated_concepts,
                        unverifiable_attrs=self.normalizer.extract_unverifiable_attributes(
                            sent_text
                        ),
                    )
                )
                eid_counter += 1

            # 2. Extract clinical observations and devices
            attrs = self.normalizer.extract_unverifiable_attributes(sent_text)

            # Sort synonyms by length descending so specific matches take precedence
            sorted_syns = sorted(
                self.normalizer.synonym_map.items(), key=lambda kv: len(kv[0]), reverse=True
            )
            matched_spans: list[tuple[int, int]] = []
            matched_concepts: set[tuple[str, str, str]] = set()

            for syn, canon in sorted_syns:
                for match in re.finditer(r"\b" + re.escape(syn) + r"\b", sent_clean):
                    m_start, m_end = match.start(), match.end()
                    # Check if already subsumed by longer match
                    if any(s <= m_start and m_end <= e for s, e in matched_spans):
                        continue

                    # Polarity in clause
                    prefix = sent_clean[:m_start]
                    contrast_prefix = re.split(
                        r"[;.]|\b(?:but|however|although|except|whereas)\b", prefix
                    )[-1]
                    if re.search(
                        r"\b(?:no|without|negative for|free of|clear of|denies|absence of|zero|(?:interval\s+|complete\s+)?resolution of|resolved|cleared)\b",
                        contrast_prefix,
                    ):
                        polarity = "neg"
                    elif re.search(
                        r"\b(?:possible|questionable|cannot rule out|may represent|may|suggests?|suspected|likely)\b",
                        contrast_prefix,
                    ):
                        polarity = "unc"
                    else:
                        suffix = sent_clean[m_end : m_end + 30]
                        if re.search(
                            r"^\s*(?:is|are|remains)?\s*(?:normal|unremarkable|within normal limits|cleared|resolved)\b",
                            suffix,
                        ):
                            polarity = "neg"
                        else:
                            polarity = "pos"

                    # Laterality in clause
                    clause_ctx = contrast_prefix + " " + sent_clean[m_start : m_end + 25]
                    if re.search(r"\b(?:bilateral|both|bibasilar|bilaterally)\b", clause_ctx):
                        side = "B"
                    elif re.search(r"\b(?:left|left-sided|leftward)\b", clause_ctx):
                        side = "L"
                    elif re.search(r"\b(?:right|right-sided|rightward)\b", clause_ctx):
                        side = "R"
                    else:
                        side = self.normalizer.extract_side(sent_text)

                    concept_key = (canon, polarity, side)
                    if concept_key in matched_concepts:
                        continue
                    matched_concepts.add(concept_key)
                    matched_spans.append((m_start, m_end))

                    is_device = (
                        canon == "Support Devices"
                        or "tube" in syn
                        or "catheter" in syn
                        or "pacemaker" in syn
                    )

                    # Check anatomy mention
                    anatomy_mappings = {
                        "bibasilar": "lower lung zone",
                        "basilar": "lower lung zone",
                        "base": "lower lung zone",
                        "retrocardiac": "lower lung zone",
                        "apical": "upper lung zone",
                        "apex": "upper lung zone",
                        "costophrenic": "costophrenic angle",
                        "cardiomediastinal": "mediastinum",
                        "cardiac": "cardiac silhouette",
                        "heart": "heart",
                        "pleural": "pleural space",
                        "lungs": "lungs",
                        "lung": "lungs",
                        "carina": "carina",
                        "stomach": "stomach",
                    }
                    anatomy_list: list[str] = []
                    for anat_kw, region in anatomy_mappings.items():
                        if re.search(r"\b" + re.escape(anat_kw) + r"\b", sent_clean):
                            if region not in anatomy_list:
                                anatomy_list.append(region)

                    if not anatomy_list:
                        default_anatomy = {
                            "Pneumothorax": ["pleural space"],
                            "Pleural Effusion": ["pleural space", "costophrenic angle"],
                            "Pleural Other": ["pleural space"],
                            "Cardiomegaly": ["heart", "cardiac silhouette"],
                            "Enlarged Cardiomediastinum": ["mediastinum"],
                            "Consolidation": ["lungs"],
                            "Atelectasis": ["lungs", "lower lung zone"],
                            "Pneumonia": ["lungs"],
                            "Edema": ["lungs"],
                            "Lung Opacity": ["lungs"],
                            "Lung Lesion": ["lungs"],
                        }
                        anatomy_list = default_anatomy.get(canon, [])

                    entities.append(
                        EntityItem(
                            eid=f"e{eid_counter}",
                            sent_idx=sent.idx,
                            raw=syn,
                            concept=canon,
                            type="device" if is_device else "finding",
                            polarity=polarity,
                            side=side,
                            anatomy=anatomy_list,
                            unverifiable_attrs=attrs,
                            normal_scope=[],
                        )
                    )
                    eid_counter += 1

        return ParsedReportItem(study_id=study_id, sentences=sentences, entities=entities)
