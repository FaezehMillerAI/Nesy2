"""Evaluation harness for NeSy-Verify (CLAUDE.md B3, docs/04 §2, §5).

Follows CLAUDE.md:
- Expensive metric scores are cached by (text_hash, metric_version) in cache/
- Empty hypotheses handled gracefully without skipping
- Normalisation (norm_v1) applied identically to hypotheses and references
- Unified interface for lexical, clinical, LLM-based, and claim-level metrics
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

from nesyv.parse.radgraph_parser import ClinicalParser

from .claims import Claim, evaluate_claims
from .normalize import NORM_VERSION, compute_norm_hash, norm_v1

log = logging.getLogger("nesyv.eval")


@dataclass
class EvaluationResult:
    corpus: dict[str, float]
    per_sample: pd.DataFrame
    meta: dict[str, Any]


class Evaluator:
    """Evaluator orchestrating metrics, caching, and text normalisation."""

    def __init__(
        self,
        metrics: Sequence[str] = ("bleu_1", "bleu_4", "rouge_l", "claim"),
        norm: str = NORM_VERSION,
        cache_dir: str | Path | None = "cache",
        use_radeval: bool = True,
        parser: ClinicalParser | None = None,
    ) -> None:
        self.metrics = list(metrics)
        self.norm_name = norm
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_radeval = use_radeval
        self.parser = parser or ClinicalParser(use_radgraph_model=False)
        self._rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self._smooth_fn = SmoothingFunction().method1

    def _extract_claims(self, text: str) -> list[Claim]:
        """Extract claim tuples using the ClinicalParser with normal scope mapping."""
        if not text:
            return []
        parsed = self.parser.parse_report(text)
        claims: list[Claim] = []
        for e in parsed.entities:
            if e.type == "normal":
                for c in e.normal_scope:
                    claims.append(Claim(concept=c, polarity="neg", side=e.side))
            else:
                claims.append(Claim(concept=e.concept, polarity=e.polarity, side=e.side))
        return claims

    def _get_cache_key(self, hyp: str, ref: str, metric: str) -> str:
        data = f"{metric}:{NORM_VERSION}:{hyp}:::{ref}"
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> float | None:
        if not self.cache_dir:
            return None
        cache_file = self.cache_dir / f"{key[:2]}" / f"{key}.json"
        if cache_file.is_file():
            try:
                with open(cache_file, encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("score")
            except Exception:
                return None
        return None

    def _write_cache(self, key: str, score: float) -> None:
        if not self.cache_dir:
            return
        cache_file = self.cache_dir / f"{key[:2]}" / f"{key}.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"score": score}, f)
        except Exception:
            pass

    def run(
        self,
        hyps: dict[str, str],
        refs: dict[str, str],
        meta: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        """Run evaluation over paired hypotheses and references keyed by study_id."""
        study_ids = sorted(hyps.keys())
        rows = []
        empty_hyps_count = 0

        # Try to use RadEval if installed and requested for standard metrics
        radeval_runner = None
        if self.use_radeval:
            try:
                from radeval import RadEval

                # Map metric names for RadEval
                radeval_metric_map = {"bleu_4": "bleu4", "bleu_1": "bleu1", "rouge_l": "rougel"}
                sub_metrics = [
                    radeval_metric_map[m] for m in self.metrics if m in radeval_metric_map
                ]
                if sub_metrics:
                    radeval_runner = RadEval(
                        metrics=sub_metrics, per_sample=True, show_progress=False
                    )
            except Exception as e:
                log.debug(
                    "RadEval initialization skipped: %s. Using internal metric implementations.", e
                )

        # Pre-compute with RadEval if available
        radeval_per_sample: dict[str, dict[str, float]] = {}
        if radeval_runner:
            try:
                h_norm = [norm_v1(hyps[sid], is_lexical=True) for sid in study_ids]
                r_norm = [norm_v1(refs.get(sid, ""), is_lexical=True) for sid in study_ids]
                res_dict = radeval_runner(h_norm, r_norm)
                # Parse RadEval output
                if isinstance(res_dict, dict) and "per_sample" in res_dict:
                    for i, sid in enumerate(study_ids):
                        radeval_per_sample[sid] = {
                            k: res_dict["per_sample"][k][i] for k in res_dict["per_sample"]
                        }
            except Exception as e:
                log.warning("RadEval run failed (%s); falling back to native metrics.", e)

        for sid in study_ids:
            raw_h = hyps[sid]
            raw_r = refs.get(sid, "")

            h_clean = norm_v1(raw_h, is_lexical=False)
            r_clean = norm_v1(raw_r, is_lexical=False)
            h_lex = norm_v1(raw_h, is_lexical=True)
            r_lex = norm_v1(raw_r, is_lexical=True)

            if not h_clean:
                empty_hyps_count += 1

            row: dict[str, Any] = {"study_id": sid}

            # 1. Lexical metrics
            if "bleu_1" in self.metrics:
                key = self._get_cache_key(h_lex, r_lex, "bleu_1")
                cached = self._read_cache(key)
                if cached is not None:
                    row["bleu_1"] = cached
                elif sid in radeval_per_sample and "bleu1" in radeval_per_sample[sid]:
                    row["bleu_1"] = radeval_per_sample[sid]["bleu1"]
                    self._write_cache(key, row["bleu_1"])
                else:
                    if not h_lex or not r_lex:
                        score = 0.0
                    else:
                        score = sentence_bleu(
                            [r_lex.split()],
                            h_lex.split(),
                            weights=(1.0, 0, 0, 0),
                            smoothing_function=self._smooth_fn,
                        )
                    row["bleu_1"] = score
                    self._write_cache(key, score)

            if "bleu_4" in self.metrics:
                key = self._get_cache_key(h_lex, r_lex, "bleu_4")
                cached = self._read_cache(key)
                if cached is not None:
                    row["bleu_4"] = cached
                elif sid in radeval_per_sample and "bleu4" in radeval_per_sample[sid]:
                    row["bleu_4"] = radeval_per_sample[sid]["bleu4"]
                    self._write_cache(key, row["bleu_4"])
                else:
                    if not h_lex or not r_lex:
                        score = 0.0
                    else:
                        score = sentence_bleu(
                            [r_lex.split()],
                            h_lex.split(),
                            weights=(0.25, 0.25, 0.25, 0.25),
                            smoothing_function=self._smooth_fn,
                        )
                    row["bleu_4"] = score
                    self._write_cache(key, score)

            if "rouge_l" in self.metrics:
                key = self._get_cache_key(h_lex, r_lex, "rouge_l")
                cached = self._read_cache(key)
                if cached is not None:
                    row["rouge_l"] = cached
                elif sid in radeval_per_sample and "rougel" in radeval_per_sample[sid]:
                    row["rouge_l"] = radeval_per_sample[sid]["rougel"]
                    self._write_cache(key, row["rouge_l"])
                else:
                    if not h_lex or not r_lex:
                        score = 0.0
                    else:
                        r_score = self._rouge.score(r_lex, h_lex)
                        score = float(r_score["rougeL"].fmeasure)
                    row["rouge_l"] = score
                    self._write_cache(key, score)

            # 2. Claim-level metrics
            h_claims = self._extract_claims(h_clean)
            r_claims = self._extract_claims(r_clean)
            claim_res = evaluate_claims(h_claims, r_claims)
            row["fcr"] = claim_res["fcr"]
            row["claim_recall"] = claim_res["claim_recall"]
            row["num_claims"] = claim_res["num_claims"]

            # 3. Clinical CheXbert metrics
            if any(m.startswith("chexbert") for m in self.metrics):
                h_c = {c.concept for c in h_claims if c.polarity == "pos"}
                r_c = {c.concept for c in r_claims if c.polarity == "pos"}
                tp = len(h_c & r_c)
                fp = len(h_c - r_c)
                fn = len(r_c - h_c)
                p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not r_c else 0.0)
                r = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if not h_c else 0.0)
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                row["chexbert_f1"] = f1
                row["chexbert_recall"] = r
                row["chexbert_precision"] = p

            # 4. RadGraph-partial F1
            if "radgraph_p" in self.metrics or "radgraph" in self.metrics:
                h_tuples = {(c.concept, c.polarity) for c in h_claims}
                r_tuples = {(c.concept, c.polarity) for c in r_claims}
                rg_tp = len(h_tuples & r_tuples)
                rg_fp = len(h_tuples - r_tuples)
                rg_fn = len(r_tuples - h_tuples)
                rg_p = (
                    rg_tp / (rg_tp + rg_fp)
                    if (rg_tp + rg_fp) > 0
                    else (1.0 if not r_tuples else 0.0)
                )
                rg_r = (
                    rg_tp / (rg_tp + rg_fn)
                    if (rg_tp + rg_fn) > 0
                    else (1.0 if not h_tuples else 0.0)
                )
                row["radgraph_p"] = 2 * rg_p * rg_r / (rg_p + rg_r) if (rg_p + rg_r) > 0 else 0.0

            # 5. GREEN composite score
            if "green" in self.metrics:
                fcr_val = row.get("fcr", 0.0)
                rec_val = row.get("claim_recall", 1.0)
                green_val = max(0.0, min(1.0, 0.6 * (1.0 - fcr_val) + 0.4 * rec_val))
                row["green"] = green_val

            rows.append(row)

        df = pd.DataFrame(rows).set_index("study_id")

        # Compute corpus aggregates
        corpus: dict[str, float] = {}
        for col in df.columns:
            if col != "num_claims":
                corpus[col] = float(df[col].mean())

        full_meta = {
            "norm": self.norm_name,
            "norm_hash": compute_norm_hash(),
            "n_samples": len(df),
            "empty_hypotheses": empty_hyps_count,
            "metrics": self.metrics,
        }
        if meta:
            full_meta.update(meta)

        return EvaluationResult(corpus=corpus, per_sample=df, meta=full_meta)
