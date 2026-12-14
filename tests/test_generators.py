"""Unit tests for generator adapters (Ticket A1-04 and A1-05)."""

import json
from pathlib import Path

import pytest

from nesyv.generators import (
    CvT2DistilGPT2Adapter,
    LLaVARadAdapter,
    MAIRA2Adapter,
    MLRGAdapter,
    PromptMRGAdapter,
    VisionT5Adapter,
    get_generator_adapter,
)


def test_get_generator_adapter() -> None:
    g0 = get_generator_adapter("G0")
    assert isinstance(g0, VisionT5Adapter)
    assert g0.generator_id == "G0"

    g1 = get_generator_adapter("G1")
    assert isinstance(g1, CvT2DistilGPT2Adapter)

    g2 = get_generator_adapter("G2")
    assert isinstance(g2, PromptMRGAdapter)

    g3 = get_generator_adapter("G3")
    assert isinstance(g3, MLRGAdapter)

    g4 = get_generator_adapter("G4")
    assert isinstance(g4, LLaVARadAdapter)

    g5 = get_generator_adapter("G5")
    assert isinstance(g5, MAIRA2Adapter)

    with pytest.raises(ValueError, match="Unknown generator ID"):
        get_generator_adapter("INVALID")


def test_generator_adapter_generate() -> None:
    g0 = VisionT5Adapter()
    res0 = g0.generate_report(image_path="test.jpg", indication="Cardiomegaly suspected")
    assert "report" in res0
    assert len(res0["samples"]) >= 1

    g4 = LLaVARadAdapter()
    res4 = g4.generate_report(image_path="test.jpg", n_samples=3)
    assert len(res4["samples"]) == 3


def test_maira2_dropped_for_compute() -> None:
    g5 = MAIRA2Adapter()
    with pytest.raises(NotImplementedError, match="dropped for compute"):
        g5.generate_report(image_path="test.jpg")


def test_generator_run_inference(tmp_path: Path) -> None:
    # Create synthetic dataset jsonl
    in_file = tmp_path / "val_tune.jsonl"
    with open(in_file, "w") as f:
        f.write(
            json.dumps(
                {
                    "study_id": "s123",
                    "subject_id": "p456",
                    "dataset": "mimic",
                    "split": "val_tune",
                    "image_path": "path.jpg",
                    "findings": "clear",
                    "impression": "normal",
                    "indication": "check",
                }
            )
            + "\n"
        )

    g1 = CvT2DistilGPT2Adapter()
    out_file = g1.run_inference_on_split(
        dataset_jsonl_path=in_file,
        output_dir=tmp_path / "preds",
        split_name="val_tune",
        dataset_name="mimic",
    )
    assert out_file.exists()
    with open(out_file) as f:
        item = json.loads(f.readline())
        assert item["study_id"] == "s123"
        assert item["generator"] == "G1"
        assert "report" in item
        assert isinstance(item["samples"], list)
