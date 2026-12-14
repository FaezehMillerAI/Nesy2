"""Unit tests for KB and concept hierarchy (Ticket A2-04 / Experiment E5)."""

from pathlib import Path

from nesyv.kb.hierarchy import ConceptHierarchy
from nesyv.kb.imagenome_kb import ImaGenomeKB


def test_concept_hierarchy_subsumption() -> None:
    hier = ConceptHierarchy()
    # Lung Opacity ⊃ {Consolidation, Atelectasis, Edema, Pneumonia, Lung Lesion}
    assert hier.is_ancestor("Lung Opacity", "Consolidation") is True
    assert hier.is_ancestor("Lung Opacity", "Atelectasis") is True
    assert hier.is_ancestor("Lung Opacity", "Edema") is True
    assert hier.is_descendant("Consolidation", "Lung Opacity") is True

    # Enlarged Cardiomediastinum ⊃ {Cardiomegaly}
    assert hier.is_ancestor("Enlarged Cardiomediastinum", "Cardiomegaly") is True
    assert hier.is_descendant("Cardiomegaly", "Enlarged Cardiomediastinum") is True

    # Negative check
    assert hier.is_ancestor("Consolidation", "Lung Opacity") is False
    assert hier.is_ancestor("Pneumothorax", "Cardiomegaly") is False


def test_imagenome_kb_admissibility() -> None:
    kb = ImaGenomeKB()

    # Anatomically admissible
    assert kb.can_occur("Pleural Effusion", "costophrenic angle") is True
    assert kb.can_occur("Cardiomegaly", "heart") is True
    assert kb.can_occur("Consolidation", "lower lung zone") is True

    # Anatomically inadmissible (A3 violation)
    assert kb.can_occur("Cardiomegaly", "pleural space") is False

    # Device positions are excluded from A3 (never an A3 violation)
    assert kb.can_occur("Support Devices", "stomach", entity_type="device") is True


def test_kb_coverage_report(tmp_path: Path) -> None:
    kb = ImaGenomeKB()
    dummy_parsed = [
        {
            "study_id": "s1",
            "entities": [
                {
                    "concept": "Pleural Effusion",
                    "anatomy": ["costophrenic angle"],
                    "type": "finding",
                },
                {"concept": "Cardiomegaly", "anatomy": ["heart"], "type": "finding"},
                {"concept": "Support Devices", "anatomy": ["stomach"], "type": "device"},
            ],
        }
    ]
    out_file = tmp_path / "kb_coverage_report.json"
    rep = kb.generate_coverage_report(dummy_parsed, out_path=out_file)

    assert rep["concept_coverage_rate"] == 1.0
    assert rep["admissibility_coverage_rate"] == 1.0
    assert rep["status"] == "PASS"
    assert out_file.exists()
