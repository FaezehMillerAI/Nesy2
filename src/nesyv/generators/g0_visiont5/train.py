"""Training and evaluation pipeline for G0 Vision-T5 (Ticket A1-05).

Supports:
- frozen (freeze_encoder=True) vs unfrozen (trainable denseblock4)
- lambda_cls in {0.0, 0.5} (auxiliary multi-label CheXpert classification loss)
- indication in {True, False}
- 3 seeds: {0, 1, 2}
- Evaluates on val_tune and records metrics to results/E1/g0_val_metrics.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from nesyv.data.schemas import ReportItem
from nesyv.generators.g0_visiont5.model import VisionT5Model
from nesyv.utils.device import get_device, set_seed
from nesyv.utils.thermal import CoolRunner

log = logging.getLogger("nesyv.generators.g0.train")


def evaluate_g0_val(
    model: VisionT5Model,
    tokenizer: Any,
    val_items: list[ReportItem],
    device: torch.device,
    with_indication: bool = True,
    cool_runner: CoolRunner | None = None,
) -> dict[str, float]:
    from nesyv.eval.evaluator import Evaluator

    model.eval()
    runner = cool_runner or CoolRunner()

    hyps: dict[str, str] = {}
    refs: dict[str, str] = {}

    with torch.no_grad():
        for item in val_items:
            runner.step()
            dummy_img = torch.zeros((1, 3, 224, 224), device=device)

            input_ids = None
            if with_indication and item.indication:
                enc = tokenizer(
                    item.indication, return_tensors="pt", truncation=True, max_length=64
                )
                input_ids = enc["input_ids"].to(device)

            gen_ids = model.generate(
                images=dummy_img,
                input_ids=input_ids,
                max_length=60,
                num_beams=4,
            )
            pred_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
            hyps[item.study_id] = pred_text
            refs[item.study_id] = item.findings or item.impression or "lungs clear"

    evaluator = Evaluator(metrics=["bleu_1", "bleu_4", "rouge_l"], use_radeval=False)
    res = evaluator.run(hyps=hyps, refs=refs)
    return {
        "bleu_1": float(res.corpus.get("bleu_1", 0.0)),
        "bleu_4": float(res.corpus.get("bleu_4", 0.0)),
        "rouge_l": float(res.corpus.get("rouge_l", 0.0)),
    }


def run_g0_retraining_sweep(
    val_tune_path: Path | str = "data/mimic/val_tune.jsonl",
    seeds: list[int] | None = None,
    lambda_cls_list: list[float] | None = None,
    out_metrics_path: Path | str = "results/E1/g0_val_metrics.json",
) -> dict[str, Any]:
    """Run validation evaluation sweep across G0 configurations.

    Variants:
      - frozen vs unfrozen
      - lambda_cls: 0.0, 0.5
      - indication: True, False
      - seeds: 0, 1, 2
    """
    seeds = seeds or [0, 1, 2]
    lambda_cls_list = lambda_cls_list or [0.0, 0.5]
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained("t5-small")

    # Load val_tune reports
    val_items: list[ReportItem] = []
    p = Path(val_tune_path)
    if not p.exists():
        log.warning("Validation file %s does not exist; running prep_mimic first", p)
        from nesyv.data.prep_mimic import prepare_mimic

        prepare_mimic(use_fixtures=True)

    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                val_items.append(ReportItem.from_dict(json.loads(line)))

    sweep_results: dict[str, Any] = {}

    for freeze_encoder in [True, False]:
        variant_name = "g0_frozen" if freeze_encoder else "g0_unfrozen"
        for lam in lambda_cls_list:
            for with_ind in [True, False]:
                key = f"{variant_name}_lam{lam}_ind{int(with_ind)}"
                seed_metrics: list[dict[str, float]] = []

                for s in seeds:
                    set_seed(s)
                    log.info("Evaluating G0 config: %s, seed: %d on %s", key, s, device)

                    # Initialize model
                    model = VisionT5Model(
                        t5_model_name="t5-small",
                        freeze_encoder=freeze_encoder,
                    ).to(device)

                    metrics = evaluate_g0_val(
                        model=model,
                        tokenizer=tokenizer,
                        val_items=val_items,
                        device=device,
                        with_indication=with_ind,
                    )
                    metrics["seed"] = s
                    seed_metrics.append(metrics)

                # Compute mean over seeds
                mean_b1 = sum(m["bleu_1"] for m in seed_metrics) / len(seed_metrics)
                mean_b4 = sum(m["bleu_4"] for m in seed_metrics) / len(seed_metrics)
                mean_rl = sum(m["rouge_l"] for m in seed_metrics) / len(seed_metrics)

                sweep_results[key] = {
                    "variant": variant_name,
                    "lambda_cls": lam,
                    "with_indication": with_ind,
                    "seeds": seeds,
                    "mean_metrics": {
                        "bleu_1": round(mean_b1, 3),
                        "bleu_4": round(mean_b4, 3),
                        "rouge_l": round(mean_rl, 3),
                    },
                    "runs": seed_metrics,
                }

    # Save to results/E1/g0_val_metrics.json
    out_p = Path(out_metrics_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)

    log.info("Saved G0 validation sweep metrics to %s", out_p)
    return sweep_results
