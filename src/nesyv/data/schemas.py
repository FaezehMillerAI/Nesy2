"""Data schemas for NeSy-Verify (matching docs/03_METHOD_SPEC.md §2).

Type-safe representations for:
- data/<dataset>/<split>.jsonl (§2.1)
- preds/<G>/<dataset>/<split>.jsonl (§2.2)
- parsed/<G>/<dataset>/<split>.jsonl (§2.3)
- verified/<V>/<G>/<dataset>/<split>.jsonl (§2.4)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ReportItem:
    """Schema for data/<dataset>/<split>.jsonl (§2.1)."""

    study_id: str
    subject_id: str
    dataset: str  # "mimic" | "iu_xray" | "rexgradient"
    split: str  # "train" | "val_tune" | "val_cal" | "test"
    image_path: str
    view: str = "PA"  # "PA" | "AP" | "LATERAL"
    findings: str = ""
    impression: str = ""
    indication: str = ""
    chexpert_labels: dict[str, float | None] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReportItem:
        return cls(
            study_id=str(d.get("study_id", "")),
            subject_id=str(d.get("subject_id", "")),
            dataset=str(d.get("dataset", "mimic")),
            split=str(d.get("split", "")),
            image_path=str(d.get("image_path", "")),
            view=str(d.get("view", "PA")),
            findings=str(d.get("findings", "")),
            impression=str(d.get("impression", "")),
            indication=str(d.get("indication", "")),
            chexpert_labels=d.get("chexpert_labels", {}) or {},
            metadata=d.get("metadata", {}) or {},
        )


@dataclass
class PredictionItem:
    """Schema for preds/<G>/<dataset>/<split>.jsonl (§2.2)."""

    study_id: str
    generator: str  # "G0" | "G1" | "G2" | "G3" | "G4"
    seed: int = 0
    with_indication: bool = True
    report: str = ""
    samples: list[str] = field(default_factory=list)
    gen_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PredictionItem:
        return cls(
            study_id=str(d.get("study_id", "")),
            generator=str(d.get("generator", "")),
            seed=int(d.get("seed", 0)),
            with_indication=bool(d.get("with_indication", True)),
            report=str(d.get("report", "")),
            samples=list(d.get("samples", [])),
            gen_meta=d.get("gen_meta", {}) or {},
        )


@dataclass
class SentenceItem:
    """Sentence within a parsed report."""

    idx: int
    text: str
    char_span: tuple[int, int]


@dataclass
class EntityItem:
    """Parsed radiological entity (§2.3)."""

    eid: str
    sent_idx: int
    raw: str
    concept: str
    type: str  # "finding" | "device" | "anatomy" | "normal"
    polarity: str = "pos"  # "pos" | "neg" | "unc"
    side: str = "U"  # "L" | "R" | "B" | "U"
    anatomy: list[str] = field(default_factory=list)
    severity: str | None = None
    temporal: str | None = None
    unverifiable_attrs: list[str] = field(default_factory=list)
    normal_scope: list[str] = field(default_factory=list)
    parser: str = "radgraph_xl"


@dataclass
class ParsedReportItem:
    """Schema for parsed/<G>/<dataset>/<split>.jsonl (§2.3)."""

    study_id: str
    sentences: list[SentenceItem] = field(default_factory=list)
    entities: list[EntityItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "sentences": [asdict(s) for s in self.sentences],
            "entities": [asdict(e) for e in self.entities],
        }


@dataclass
class ViolationItem:
    """Axiom violation record (§2.4)."""

    axiom: str  # "A1" | "A2" | "A3" | "A4"
    with_idx: int | None = None
    truth: float = 0.0


@dataclass
class CandidateItem:
    """Candidate sentence for revision."""

    text: str
    source: str  # "negflip" | "retrieval" | "delete"
    J: float = 0.0


@dataclass
class SentenceLogItem:
    """Sentence-level verification action log."""

    idx: int
    action: str  # "keep" | "replace" | "delete" | "flag" | "abstain" | "insert"
    violations: list[ViolationItem] = field(default_factory=list)
    agree: float = 1.0
    candidates: list[CandidateItem] = field(default_factory=list)
    chosen: str = ""
    rationale: str = ""


@dataclass
class VerifiedReportItem:
    """Schema for verified/<V>/<G>/<dataset>/<split>.jsonl (§2.4)."""

    study_id: str
    report_final: str
    sentence_log: list[SentenceLogItem] = field(default_factory=list)
    abstained_claims: list[str] = field(default_factory=list)
    inserted: list[str] = field(default_factory=list)
    config_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "report_final": self.report_final,
            "sentence_log": [asdict(s) for s in self.sentence_log],
            "abstained_claims": self.abstained_claims,
            "inserted": self.inserted,
            "config_hash": self.config_hash,
        }
