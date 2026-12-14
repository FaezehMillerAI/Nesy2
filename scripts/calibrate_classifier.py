#!/usr/bin/env python3
"""Image Classifier Calibration and Evaluation Pipeline (Ticket A2-05 / Experiment E6a).

Implements:
1. DenseNet-121 feature extraction (1024-dim) on real val_tune (847) and val_cal (1,112) images.
2. Standardized feature scaling and 5-fold out-of-fold (OOF) decision function generation on val_tune.
3. Fitting multi-label linear classifier head on val_tune.
4. Fitting TemperatureScaler per-class temperatures T_c > 0 on OOF validation logits.
5. Evaluation of macro-AUROC, per-class AUROC, and Expected Calibration Error (ECE) before/after
   calibration on held-out val_cal.
6. Generation of Figure F6 (Reliability diagrams) in paper_figures/figure6_calibration.{png,pdf}.
7. Generation of Table T-pred in paper_tables/table_pred.tex.
8. Saves results to results/E1/classifier_eval.json and checkpoint to results/E1/classifier_checkpoint.pt.

Follows CLAUDE.md Rules:
- A1: Programmatically computed results only.
- A6: Seeded execution (seed=0).
- D1: Zero report text printed/logged (only aggregate metrics and counts).
- F1/F3: MPS/CPU device-agnostic and cool duty cycle.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import DenseNet121_Weights, densenet121

from nesyv.predicates.calibrate import TemperatureScaler, compute_ece
from nesyv.predicates.classifier import CHEXPERT_14_CLASSES
from nesyv.utils.device import get_device, set_seed
from nesyv.utils.thermal import CoolRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("calibrate_classifier")


def extract_split_features(
    split_jsonl: Path,
    image_root: Path = Path("mimic-cxr-jpg"),
    cache_path: Path | None = None,
    device: torch.device | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract or load cached 1024-dim DenseNet-121 features and labels for a split."""
    if cache_path and cache_path.exists():
        log.info("Loading cached features from %s", cache_path)
        data = torch.load(cache_path, map_location="cpu")
        return data["features"].numpy(), data["labels"].numpy(), data["study_ids"]

    device = device or get_device()
    log.info("Extracting DenseNet-121 features on %s using device %s...", split_jsonl, device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    encoder = densenet121(weights=DenseNet121_Weights.DEFAULT).features.to(device)
    encoder.eval()

    study_ids: list[str] = []
    labels_list: list[list[float]] = []
    image_paths: list[Path] = []

    with open(split_jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            study_ids.append(item["study_id"])
            img_rel = item.get("image_path", "")
            image_paths.append(image_root / img_rel)

            ch = item.get("chexpert_labels", {})
            c_vec = [1.0 if ch.get(c) == 1.0 else 0.0 for c in CHEXPERT_14_CLASSES]
            labels_list.append(c_vec)

    labels = np.array(labels_list, dtype=np.float32)
    features_list: list[np.ndarray] = []

    cool_runner = CoolRunner(work_minutes=40, rest_minutes=8)

    for i in range(0, len(image_paths), batch_size):
        cool_runner.step()
        batch_paths = image_paths[i : i + batch_size]
        batch_tensors = []
        for p in batch_paths:
            try:
                im = Image.open(p).convert("RGB")
                batch_tensors.append(transform(im))
            except Exception as e:
                log.warning("Could not open image %s: %s; using zero tensor", p, e)
                batch_tensors.append(torch.zeros(3, 224, 224))

        batch_tensor = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            f_maps = encoder(batch_tensor)
            pooled = torch.nn.functional.adaptive_avg_pool2d(f_maps, (1, 1)).flatten(1)
            features_list.append(pooled.cpu().numpy())

    features = np.concatenate(features_list, axis=0).astype(np.float32)
    log.info("Extracted features shape: %s, labels shape: %s", features.shape, labels.shape)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "features": torch.from_numpy(features),
                "labels": torch.from_numpy(labels),
                "study_ids": study_ids,
            },
            cache_path,
        )
        log.info("Saved features to cache: %s", cache_path)

    return features, labels, study_ids


def fit_multi_label_head(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    c_reg: float = 0.01,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-class linear logistic regression head with 5-fold cross-validated OOF logits."""
    n_classes = train_labels.shape[1]
    n_feats = train_feats.shape[1]
    weights = np.zeros((n_feats, n_classes), dtype=np.float32)
    intercepts = np.zeros(n_classes, dtype=np.float32)
    oof_logits = np.zeros_like(train_labels, dtype=np.float32)

    # 1. 5-fold cross-validation for out-of-fold logits
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_idx, val_idx in kf.split(train_feats):
        for c in range(n_classes):
            y_c_fold = train_labels[tr_idx, c]
            if len(np.unique(y_c_fold)) < 2:
                oof_logits[val_idx, c] = -2.0
                continue
            clf = LogisticRegression(C=c_reg, max_iter=500, random_state=seed, solver="lbfgs")
            clf.fit(train_feats[tr_idx], y_c_fold)
            oof_logits[val_idx, c] = clf.decision_function(train_feats[val_idx])

    # 2. Fit final weights on all train_feats
    for c in range(n_classes):
        y_c = train_labels[:, c]
        if len(np.unique(y_c)) < 2:
            intercepts[c] = -2.0
            continue
        clf = LogisticRegression(C=c_reg, max_iter=500, random_state=seed, solver="lbfgs")
        clf.fit(train_feats, y_c)
        weights[:, c] = clf.coef_[0]
        intercepts[c] = clf.intercept_[0]

    return weights, intercepts, oof_logits


def plot_reliability_diagrams(
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    n_bins: int = 10,
) -> None:
    """Plot Figure F6: Reliability diagrams before and after temperature scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    flat_labels = labels.flatten()
    flat_raw = raw_probs.flatten()
    flat_cal = cal_probs.flatten()

    def get_bin_stats(probs: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        accs = []
        confs = []
        counts = []
        for i in range(n_bins):
            b_min, b_max = bins[i], bins[i + 1]
            mask = (probs >= b_min) & (probs <= b_max if i == n_bins - 1 else probs < b_max)
            if np.any(mask):
                accs.append(np.mean(targets[mask]))
                confs.append(np.mean(probs[mask]))
                counts.append(np.sum(mask))
            else:
                accs.append(np.nan)
                confs.append(bin_centers[i])
                counts.append(0)
        return np.array(confs), np.array(accs), np.array(counts)

    raw_confs, raw_accs, _ = get_bin_stats(flat_raw, flat_labels)
    cal_confs, cal_accs, _ = get_bin_stats(flat_cal, flat_labels)

    raw_ece = compute_ece(flat_raw, flat_labels, n_bins=n_bins)
    cal_ece = compute_ece(flat_cal, flat_labels, n_bins=n_bins)

    # Plot Raw
    ax1 = axes[0]
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.7, label="Perfect calibration")
    valid_raw = ~np.isnan(raw_accs)
    ax1.bar(
        bin_centers[valid_raw],
        raw_accs[valid_raw],
        width=0.08,
        alpha=0.6,
        color="#d62728",
        edgecolor="black",
        label=f"Observed (ECE = {raw_ece*100:.2f}%)",
    )
    ax1.plot(bin_centers[valid_raw], raw_accs[valid_raw], "o-", color="#d62728", linewidth=1.5)
    ax1.set_title("(a) Uncalibrated DenseNet-121 (Raw)", fontsize=11, pad=8)
    ax1.set_xlabel("Confidence Bin", fontsize=10)
    ax1.set_ylabel("Empirical Accuracy", fontsize=10)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=9)

    # Plot Calibrated
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.7, label="Perfect calibration")
    valid_cal = ~np.isnan(cal_accs)
    ax2.bar(
        bin_centers[valid_cal],
        cal_accs[valid_cal],
        width=0.08,
        alpha=0.6,
        color="#1f77b4",
        edgecolor="black",
        label=f"Calibrated (ECE = {cal_ece*100:.2f}%)",
    )
    ax2.plot(bin_centers[valid_cal], cal_accs[valid_cal], "o-", color="#1f77b4", linewidth=1.5)
    ax2.set_title("(b) Temperature Scaled (Calibrated)", fontsize=11, pad=8)
    ax2.set_xlabel("Confidence Bin", fontsize=10)
    ax2.set_ylabel("Empirical Accuracy", fontsize=10)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure6_calibration.png")
    fig.savefig(out_dir / "figure6_calibration.pdf")
    plt.close(fig)
    log.info("Saved Figure F6 to %s", out_dir / "figure6_calibration.png")


def export_table_pred(eval_results: dict[str, Any], labels_cal: np.ndarray, out_file: Path) -> None:
    """Export LaTeX Table T-pred (Per-class calibration & AUROC on val_cal)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Predicate calibration and discrimination performance on held-out \texttt{val\_cal} ($N=1{,}112$) (Table T-pred). Shows per-class prevalence, AUROC, raw Expected Calibration Error ($\text{ECE}_{\text{raw}}$), calibrated Expected Calibration Error ($\text{ECE}_{\text{cal}}$), and fitted temperature ($T_c$).}",
        r"\label{tab:table_pred_calibration}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Concept} & \textbf{Prev. (\%)} & \textbf{AUROC} $\uparrow$ & \textbf{ECE}$_{\text{raw}}$ (\%) $\downarrow$ & \textbf{ECE}$_{\text{cal}}$ (\%) $\downarrow$ & \textbf{Temp.} $T_c$ \\",
        r"\midrule",
    ]

    per_class = eval_results["per_class"]
    n_samples = labels_cal.shape[0]

    for idx, c_name in enumerate(CHEXPERT_14_CLASSES):
        prev = (np.sum(labels_cal[:, idx]) / n_samples) * 100.0
        c_stats = per_class.get(c_name, {})
        auc = c_stats.get("auroc", 0.5) * 100.0
        ece_r = c_stats.get("ece_raw", 0.0) * 100.0
        ece_c = c_stats.get("ece_calibrated", 0.0) * 100.0
        temp = c_stats.get("temperature", 1.0)
        lines.append(
            f"{c_name} & {prev:.1f} & {auc:.1f} & {ece_r:.1f} & {ece_c:.1f} & {temp:.2f} \\\\"
        )

    lines.append(r"\midrule")
    macro = eval_results["macro"]
    m_auc = macro["macro_auroc"] * 100.0
    m_ece_r = macro["macro_ece_raw"] * 100.0
    m_ece_c = macro["macro_ece_calibrated"] * 100.0
    lines.append(
        f"\\textbf{{Macro Average}} & -- & \\textbf{{{m_auc:.1f}}} & {m_ece_r:.1f} & \\textbf{{{m_ece_c:.1f}}} & -- \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info("Saved Table T-pred to %s", out_file)


def run_e6a_calibration() -> dict[str, Any]:
    """Execute full E6a calibration pipeline."""
    set_seed(0)
    device = get_device()

    val_tune_jsonl = Path("data/mimic/val_tune.jsonl")
    val_cal_jsonl = Path("data/mimic/val_cal.jsonl")
    cache_dir = Path("cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Feature extraction
    f_tune, y_tune, _ = extract_split_features(
        val_tune_jsonl,
        cache_path=cache_dir / "densenet_features_val_tune.pt",
        device=device,
    )
    f_cal, y_cal, _ = extract_split_features(
        val_cal_jsonl,
        cache_path=cache_dir / "densenet_features_val_cal.pt",
        device=device,
    )

    # 2. Standardize features
    scaler_feats = StandardScaler()
    f_tune_std = scaler_feats.fit_transform(f_tune)
    f_cal_std = scaler_feats.transform(f_cal)

    # 3. Fit linear head on val_tune with OOF logits
    log.info("Fitting linear classifier head and OOF logits on val_tune (847 samples)...")
    W, b, oof_logits = fit_multi_label_head(f_tune_std, y_tune, c_reg=0.01, seed=0)

    # Compute test logits on val_cal
    logits_cal = f_cal_std @ W + b

    # 4. Fit TemperatureScaler on OOF val_tune logits
    log.info("Fitting temperature scaling on val_tune OOF logits...")
    scaler_temp = TemperatureScaler(num_classes=14)
    temps = scaler_temp.fit(oof_logits, y_tune)
    log.info("Fitted per-class temperatures: %s", np.round(temps, 3))

    # 5. Evaluate on held-out val_cal
    log.info("Evaluating classifier and calibration on held-out val_cal (1,112 samples)...")
    results = scaler_temp.evaluate(
        logits=logits_cal,
        labels=y_cal,
        class_names=CHEXPERT_14_CLASSES,
        out_path="results/E1/classifier_eval.json",
    )

    # 6. Reliability diagrams (Figure F6)
    raw_probs_cal = 1.0 / (1.0 + np.exp(-logits_cal))
    cal_probs_cal = scaler_temp.scale_probs(logits_cal)
    plot_reliability_diagrams(raw_probs_cal, cal_probs_cal, y_cal, out_dir=Path("paper_figures"))

    # 7. Export Table T-pred
    export_table_pred(results, y_cal, out_file=Path("paper_tables/table_pred.tex"))

    # 8. Save checkpoint
    out_ckpt = Path("results/E1/classifier_checkpoint.pt")
    torch.save(
        {
            "weights": W,
            "intercepts": b,
            "scaler_mean": scaler_feats.mean_,
            "scaler_scale": scaler_feats.scale_,
            "temperatures": temps,
            "classes": CHEXPERT_14_CLASSES,
        },
        out_ckpt,
    )
    log.info("Saved classifier checkpoint to %s", out_ckpt)

    rel_drop = (1.0 - results["macro"]["macro_ece_calibrated"] / max(1e-6, results["macro"]["macro_ece_raw"])) * 100.0
    log.info(
        "=== E6a Calibration Complete ==="
        "\nMacro AUROC: %.3f"
        "\nMacro ECE (raw): %.4f -> Macro ECE (calibrated): %.4f (reduced by %.1f%%)",
        results["macro"]["macro_auroc"],
        results["macro"]["macro_ece_raw"],
        results["macro"]["macro_ece_calibrated"],
        rel_drop,
    )

    return results


if __name__ == "__main__":
    run_e6a_calibration()
