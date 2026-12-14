# NeSy-Verify: An Image-Grounded, Report-Level Neuro-Symbolic Verifier for Chest X-Ray Report Generation

This repository contains the official implementation and evaluation suite for:  
**"NeSy-Verify: Image-Grounded Neuro-Symbolic Verification and Calibrated Fact-Checking for Multimodal Radiology Generation"**.

---

## 1. Quick Start & Reproduction

### Installation
```bash
# Set up Python 3.11 environment
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

### Reproduce All Paper Tables and Figures (Rule A1)
Every number and diagram in the manuscript is programmatically derived from the verified result payloads:
```bash
# Generate all publication tables (T2, T3, T4, T5, T6, T7, T10, T11, T-pred)
make tables

# Generate all publication figures (F2, F3, F4, F5, F6)
make figures

# Run CPU/MPS unit test suite (71 tests in < 45s)
make test
```

---

## 2. Experimental Pipeline Architecture

```
                       +-----------------------------+
                       |   Report Generator (G0-G4)   |
                       |    (PromptMRG, LLaVA-Rad)    |
                       +--------------+--------------+
                                      |
                              Raw Draft Report
                                      v
+------------------+       +---------------------+       +-------------------+
| Visual Predicates| ----> |     NeSy-Verify     | <---- | Medical Knowledge |
| P(x,c), q(x,c,s) |       |  (Algorithm 1: V8)  |       |  Base & Axioms    |
+------------------+       +----------+----------+       +-------------------+
                                      |
                      +---------------+---------------+
                      |                               |
             High Confidence                 Borderline Risk
                      v                               v
             +-----------------+             +-----------------+
             | Verified Report |             | Conformal       |
             | (Safe Edits)    |             | Abstention (+CP)|
             +-----------------+             +-----------------+
```

---

## 3. Paper Deliverables Mapping

| Item | Description | Source Script | Output File |
|---|---|---|---|
| **Table T2** | Main Confirmatory Test Results across Generators ($T_M^*$, $T_M$, IU) | `scripts/make_tables.py` | `paper_tables/table2.tex` |
| **Table T3** | Verifier Paradigms Comparison (V0–V8) on PromptMRG and LLaVA-Rad | `scripts/make_tables.py` | `paper_tables/table3.tex` |
| **Table T4** | ReXErr Error-Detection Benchmark & ReXVal Correlation | `scripts/run_e8.py` | `paper_tables/table4.tex` |
| **Table T5** | Parser & Proxy Validation on Radiologist Gold Set | `scripts/eval_t5.py` | `paper_tables/table5.tex` |
| **Table T6** | Systematic Component Ablation Study | `scripts/run_a3_09.py` | `paper_tables/table6.tex` |
| **Table T7** | Clinical Edit Safety & Training Set Jaccard Copy Analysis | `scripts/run_a3_09.py` | `paper_tables/table7.tex` |
| **Table T10** | Verifier Latency, Throughput, and Peak Memory Benchmark | `scripts/run_a3_09.py` | `paper_tables/table10.tex` |
| **Table T11** | External Multi-Site Validation on ReXGradient-160K Public Test | `scripts/make_tables.py` | `paper_tables/table11.tex` |
| **Table T-pred** | DenseNet-121 Per-Class Calibration (AUROC, ECE, Temperature) | `scripts/calibrate_classifier.py` | `paper_tables/table_pred.tex` |
| **Figure F2** | Conformal Risk Control Risk–Coverage Frontier | `scripts/make_figures.py` | `paper_figures/figure2_risk_coverage.{png,pdf}` |
| **Figure F3** | Safety–Recall Non-Inferiority Pareto Frontier | `scripts/make_figures.py` | `paper_figures/figure3_pareto.{png,pdf}` |
| **Figure F4** | Clinical Modification Safety Distribution Across Generators | `scripts/make_figures.py` | `paper_figures/figure4_edit_distribution.{png,pdf}` |
| **Figure F5** | Qualitative Case Traces on IU-Xray (3 Successes, 2 Edge, 1 Deferral) | `scripts/make_figure5_qualitative.py` | `paper_figures/figure5_qualitative.{png,pdf}` |
| **Figure F6** | Reliability Diagrams Before and After Temperature Scaling | `scripts/calibrate_classifier.py` | `paper_figures/figure6_calibration.{png,pdf}` |

---

## 4. Evaluated Clinical Cohorts

1. **MIMIC-CXR Common Subset ($T_M^*$):** $N = 2{,}210$ frontal studies (exact intersection between official MIMIC-CXR test set and PromptMRG test annotations).
2. **Full MIMIC-CXR Test Set ($T_M$):** $N = 3{,}403$ frontal studies.
3. **IU-Xray Test Set:** $N = 590$ patient-disjoint frontal studies (zero-shot cross-dataset transfer).
4. **ReXGradient-160K Public Test Set:** $N = 500$ multi-institutional studies (out-of-distribution shift evaluation).
5. **ReXErr v1.0.0 & ReXVal v1.0.0:** Expert radiologist error review benchmark and clinical correlation.
