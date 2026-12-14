"""Unit tests for clinical parser and sentence splitting (Ticket A2-01 and A2-02)."""

from nesyv.parse.normalize import ConceptNormalizer
from nesyv.parse.radgraph_parser import ClinicalParser
from nesyv.parse.regex_v1 import RegexV1Parser
from nesyv.parse.sentences import split_sentences


def test_split_sentences_basic() -> None:
    text = (
        "The lungs are clear. Right-sided pneumothorax is noted. No acute cardiopulmonary process."
    )
    sents = split_sentences(text)
    assert len(sents) == 3
    assert sents[0].text == "The lungs are clear."
    assert sents[1].text == "Right-sided pneumothorax is noted."
    assert sents[2].text == "No acute cardiopulmonary process."


def test_split_sentences_decimals_and_abbr() -> None:
    text = "Nodule measures 1.5 cm in right upper lobe. Follow-up Dr. Smith recommendation."
    sents = split_sentences(text)
    # 1.5 cm should not split into two sentences
    assert len(sents) == 2
    assert "1.5 cm" in sents[0].text
    assert "Dr. Smith" in sents[1].text


def test_concept_normalizer() -> None:
    norm = ConceptNormalizer()
    assert norm.canonicalize_concept("pleural fluid") == "Pleural Effusion"
    assert norm.canonicalize_concept("enlarged heart") == "Cardiomegaly"
    assert norm.canonicalize_concept("ptx") == "Pneumothorax"
    assert norm.canonicalize_concept("atelectatic") == "Atelectasis"

    assert norm.extract_side("Left pleural effusion") == "L"
    assert norm.extract_side("Right-sided infiltrate") == "R"
    assert norm.extract_side("Bilateral opacities") == "B"
    assert norm.extract_side("Clear lungs") == "U"


def test_clinical_parser_entities() -> None:
    parser = ClinicalParser(use_radgraph_model=False)
    report = "Small right pleural effusion. No pneumothorax. Endotracheal tube is noted with tip in the stomach."
    parsed = parser.parse_report(report)

    assert len(parsed.sentences) == 3
    concepts = [e.concept for e in parsed.entities]
    assert "Pleural Effusion" in concepts
    assert "Pneumothorax" in concepts
    assert "Support Devices" in concepts

    # Check laterality
    eff_entity = [e for e in parsed.entities if e.concept == "Pleural Effusion"][0]
    assert eff_entity.side == "R"
    assert eff_entity.polarity == "pos"

    ptx_entity = [e for e in parsed.entities if e.concept == "Pneumothorax"][0]
    assert ptx_entity.polarity == "neg"

    # Check device attribute
    tube_entity = [e for e in parsed.entities if e.concept == "Support Devices"][0]
    assert "in the stomach" in tube_entity.unverifiable_attrs


def test_regex_v1_parser_ablation() -> None:
    parser = RegexV1Parser()
    report = "Bilateral pleural effusion. No consolidation."
    parsed = parser.parse_report(report)
    assert len(parsed.sentences) == 2
    concepts = [e.concept for e in parsed.entities]
    assert "Pleural Effusion" in concepts
    assert "Consolidation" in concepts
    assert parsed.entities[0].side == "B"
    assert parsed.entities[1].polarity == "neg"
