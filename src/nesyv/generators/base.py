"""Base generator adapter interface (Ticket A1-04 / Experiment E3).

All report generators (G0-G4) inherit from BaseGeneratorAdapter and write:
  preds/<generator_id>/<dataset>/<split>.jsonl
matching the schema in docs/03_METHOD_SPEC.md §2.2.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from nesyv.data.schemas import PredictionItem, ReportItem
from nesyv.utils.thermal import CoolRunner

log = logging.getLogger("nesyv.generators.base")


class BaseGeneratorAdapter(ABC):
    """Abstract base class for CXR report generator adapters."""

    def __init__(
        self,
        generator_id: str,
        name: str,
        cfg: dict[str, Any] | None = None,
        cool_runner: CoolRunner | None = None,
    ) -> None:
        self.generator_id = generator_id
        self.name = name
        self.cfg = cfg or {}
        self.cool_runner = cool_runner or CoolRunner()
        self.model = None

    @abstractmethod
    def load_model(self, checkpoint_path: str | Path | None = None) -> None:
        """Load model weights into memory."""
        pass

    @abstractmethod
    def generate_report(
        self,
        image_path: str,
        indication: str | None = None,
        n_samples: int = 1,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate report for a single input study.

        Returns:
            Dict containing 'report' (primary beam decode) and 'samples' (list of sampled texts).
        """
        pass

    def run_inference_on_split(
        self,
        dataset_jsonl_path: Path | str,
        output_dir: Path | str = "preds",
        split_name: str = "val_tune",
        dataset_name: str = "mimic",
        seed: int = 0,
        with_indication: bool = True,
        max_samples: int | None = None,
    ) -> Path:
        """Run batch inference on a dataset split and write preds/<G>/<dataset>/<split>.jsonl.

        Args:
            dataset_jsonl_path: Path to input data/<dataset>/<split>.jsonl
            output_dir: Root output directory for predictions
            split_name: Name of split (e.g. 'val_tune', 'val_cal', 'test')
            dataset_name: Dataset identifier ('mimic' or 'iu_xray')
            seed: Generator seed
            with_indication: Whether indication text is provided to generator
            max_samples: Optional cap on processed samples (for dry runs)

        Returns:
            Path to the written prediction JSONL file.
        """
        in_path = Path(dataset_jsonl_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Dataset split file not found: {in_path}")

        out_path = Path(output_dir) / self.generator_id / dataset_name / f"{split_name}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        items: list[ReportItem] = []
        with open(in_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(ReportItem.from_dict(json.loads(line)))

        if max_samples is not None:
            items = items[:max_samples]

        log.info(
            "Running generator %s (%s) on %d studies from %s",
            self.generator_id,
            self.name,
            len(items),
            in_path,
        )

        n_written = 0
        with open(out_path, "w", encoding="utf-8") as f_out:
            for idx, item in enumerate(items):
                # Duty cycle between items/batches
                self.cool_runner.step()

                ind_text = item.indication if with_indication else None
                out_dict = self.generate_report(
                    image_path=item.image_path,
                    indication=ind_text,
                    study_id=item.study_id,
                    chexpert_labels=item.chexpert_labels,
                    view=item.view,
                )

                pred = PredictionItem(
                    study_id=item.study_id,
                    generator=self.generator_id,
                    seed=seed,
                    with_indication=with_indication,
                    report=out_dict.get("report", ""),
                    samples=out_dict.get("samples", []),
                    gen_meta=out_dict.get("gen_meta", {"model": self.name}),
                )
                f_out.write(json.dumps(pred.to_dict()) + "\n")
                n_written += 1

        log.info("Wrote %d predictions to %s", n_written, out_path)
        return out_path
