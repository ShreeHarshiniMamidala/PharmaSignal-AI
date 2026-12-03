# PharmaSignal AI

### Machine Learning vs. Traditional Pharmacovigilance for Drug–Adverse-Event Signal Detection

PharmaSignal AI is an end-to-end pharmacovigilance research system that compares machine learning with traditional disproportionality methods using FDA Adverse Event Reporting System (FAERS) data and an external OMOP reference set. It integrates data processing, signal screening, model evaluation, interactive prioritization and an evidence-grounded AI Safety Review Agent.

**Research use only:** Reporting associations are hypothesis-generating, not evidence of causality, incidence or clinical risk. The system is not approved for clinical or regulatory decision-making.

## Research questions

**RQ1:** To what extent do machine-learning models improve the identification and prioritization of potential drug–adverse-event safety signals in FAERS compared with traditional disproportionality-based pharmacovigilance methods?

**RQ2:** How do logistic regression, random forest, and gradient-boosting models compare with ROR, PRR, and IC in terms of precision, recall, F1-score, AUROC, PR-AUC, and Top-K ranking performance for potential drug–adverse-event safety signals?

## Data availability and access

### FAERS (openFDA)

- [Official openFDA downloads](https://open.fda.gov/data/downloads/)
- [Drug adverse event documentation](https://open.fda.gov/apis/drug/event/)
- [Machine-readable download index](https://api.fda.gov/download.json)

Download the drug/event ZIP partitions for 2025 Q1–Q4 and 2026 Q1. The downloader places archives under `data/raw/faers/`; it also targets 2024 and 2026 partitions, so review its `TARGET_YEARS` and quarter-selection logic before downloading if storage is limited. Only the specified 2025 and 2026 Q1 periods are used in the final evaluation.

| Validated dataset statistic | 2025 development | 2026 Q1 temporal |
|---|---:|---:|
| Usable reports | 1,390,248 | 369,049 |
| Report-level drug–event rows | 16,296,363 | 4,420,077 |
| Unique suspect drugs | 11,188 | 7,456 |
| Unique adverse-event terms | 16,541 | 12,085 |
| Unique drug–event pairs | 1,476,886 | 702,328 |

Source: [`canonical_validation_summary.csv`](results/validation/canonical_validation_summary.csv). A report can contribute multiple drug–event co-occurrences.

### OMOP reference set

- [OHDSI MethodEvaluation reference-set documentation](https://ohdsi.github.io/MethodEvaluation/reference/omopReferenceSet.html)
- [OHDSI MethodEvaluation repository](https://github.com/OHDSI/MethodEvaluation)

The study uses 399 external reference controls (165 positive and 234 negative) spanning acute kidney injury, acute liver injury, acute myocardial infarction and gastrointestinal bleeding. Obtain the matching reference-set version from the source, export it to CSV and save it as `data/raw/reference/omop_reference_set.csv`. Required columns are `exposureName`, `outcomeName`, and `groundTruth` (1 = positive, 0 = negative). Preserve the original control identifiers and other source columns. Verify the control counts and source version before running the pipeline. The exact upstream release identifier is not recorded in the supplied repository snapshot.

The approved outcome mapping is `data/processed/reference/omop_faers_outcome_mapping_approved.csv`. Preserve this reviewed mapping when reproducing the study; candidate mappings are not automatically approved.

### Large files

Raw archives and large processed Parquet files are excluded from Git because of their size. Retrieve the source data using the links above and regenerate the required artifacts using the scripts below. The repository includes saved evaluation outputs, code and trained models. The raw OMOP CSV is not included in the supplied snapshot; obtain it from its source subject to applicable distribution terms. No private patient-level data is required.

## Methodology

1. Extract suspect drugs and adverse events, normalize fields, deduplicate within-report contributions and construct canonical drug–event co-occurrences.
2. Aggregate pair counts and calculate Reporting Odds Ratio (ROR), Proportional Reporting Ratio (PRR) and an observed-versus-expected Information Component (IC) measure. The final signal table uses a minimum reporting support of five; IC is not a full Bayesian BCPNN/IC025 implementation.
3. Match external OMOP controls through the approved outcome mapping. Reference labels are independent of the disproportionality scores.
4. Build 26 predictors from reporting counts, expected counts, support rates and log-transformed features; exclude ROR, PRR and IC from ML predictors.
5. Train Logistic Regression, Random Forest and Gradient Boosting; evaluate 2025 using stratified five-fold out-of-fold predictions and evaluate the fitted models on 2026 Q1.
6. Compare methods on aligned canonical control identifiers using classification and ranking metrics, including precision, recall, F1, AUROC, average precision (reported as PR-AUC) and Top-K.
7. Present findings through Streamlit and route evidence-grounded investigations through the AI Safety Review Agent.

## Final results

The matched evaluation contains 149 controls in 2025 (93 positive, 56 negative) and 103 in 2026 Q1 (75 positive, 28 negative).

### 2025 development — out-of-fold ML predictions

| Model | Accuracy | Precision | Recall | F1 | AUROC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | .6913 | .8310 | .6344 | .7195 | .8024 | .8882 |
| Random Forest | .7785 | .8191 | .8280 | .8235 | .8337 | .9028 |
| Gradient Boosting | .7718 | .8315 | .7957 | .8132 | .8110 | .8888 |

### 2026 Q1 temporal evaluation — fixed 0.50 threshold

| Model | Accuracy | Precision | Recall | F1 | AUROC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | .4078 | .9375 | .2000 | .3297 | .6452 | .8519 |
| Random Forest | .5922 | .8235 | .5600 | .6667 | .5990 | .8121 |
| Gradient Boosting | .7573 | .8125 | .8667 | .8387 | .7438 | .8846 |

Random Forest leads the development comparison on F1, AUROC and average precision. Gradient Boosting leads the temporal ML comparison on these metrics, although its temporal F1 is slightly below the always-positive baseline (.8427). Logistic Regression's temporal recall falls to .20 despite high precision.

### Aligned ranking — original maximum-score traditional comparator

| Method | 2025 precision@10 | 2026 Q1 precision@10 |
|---|---:|---:|
| Logistic Regression | 1.00 | 1.00 |
| Random Forest | 1.00 | .80 |
| Gradient Boosting | 1.00 | 1.00 |
| ROR | .60 | .40 |
| PRR | .60 | .50 |
| IC | .50 | .50 |
| Expected random precision | .6242 | .7282 |

These are benchmark-control rankings, not prospective discovery rates. Round 2 also evaluates alternative traditional scoring strategies: in 2025, outcome-level PRR reaches AUROC .6588 and average precision .7222, compared with .5344 and .6246 for original maximum-score PRR. Comparisons must identify the scoring strategy and coverage rather than treating all traditional scores as interchangeable.

Sources: [classification metrics](results/round2/tables/classification_metrics_all_groups.csv), [aligned comparison](results/round2/tables/final_aligned_compact_comparison.csv), [Top-K metrics](results/round2/tables/final_aligned_top_k_metrics.csv).

## Round 2 improvements

- Canonical control alignment across all six methods and reproduction audits for ranking metrics.
- Temporal overlap analysis: 87 of 103 temporal controls were seen during development (84.47%); 16 were unseen. This is temporal validation, not fully independent external validation.
- Seen/unseen evaluation, outcome-level errors, false-positive/false-negative analysis and model disagreement.
- Feature shift, correlation and Logistic Regression contribution diagnostics.
- Traditional formula audits, low-support sensitivity, support-aware scoring and outcome-level aggregation.
- Class-prevalence baselines, Top-K boundary-tie sensitivity and paired bootstrap uncertainty analysis.
- Governance and proxy-group fairness audits; these do not establish clinical fairness.

See [`src/round2/`](src/round2/) and [`results/round2/tables/`](results/round2/tables/).

## AI Safety Review Agent

The latest system adds an evidence-grounded investigation workflow using LangGraph, controlled drug identity matching, regulatory label retrieval, evidence packages, claim and action registries, deterministic report rendering, independent publication verification and mandatory human review. Optional Gemini assistance selects permitted claims/actions rather than serving as an unrestricted clinical authority. Offline execution is the default; external API use requires explicit authorization. Invalid selections can fall back to deterministic processing.

| Recorded validation result | Value |
|---|---:|
| Offline controls passed | 103/103 |
| Publication checks per valid report | 29 |
| Adversarial report mutations rejected | 20/20 |
| Simulated prompt-injection, response and authorization suite | 35/35 |
| Controls with regulatory labels | 82/103 |
| Candidate regulatory excerpts | 2,255 |
| Verified regulatory citations | 252 |

In one live Gemini case, claim count decreased by 46.15% and report length by 22.85%, with 100% mandatory claim and action retention. These are single-case results, not population-level evidence. The offline regression and simulated security tests do not establish live-model security or clinical accuracy. Post-period regulatory excerpts are identified and must not be treated as contemporaneous predictive evidence.

Sources: [final regression](results/agent/llm/final_regression/unified_graph_summary.json), [adversarial validation](results/agent/llm/adversarial/adversarial_hardened_summary.json), [authorization tests](results/agent/llm/adversarial/prompt_injection_authorization_summary.json), [regulatory store](results/agent/tables/regulatory_store_summary.json), [agent comparison](results/agent/comparative_evaluation/derived_comparison_metrics.json).

## Installation and execution

Use Python 3.11 (the supplied snapshot contains Python 3.11 artifacts). From a terminal:

```bash
git clone https://github.com/ShreeHarshiniMamidala/PharmaSignal-AI.git
cd PharmaSignal-AI
git switch round2-improvements
python -m venv .venv
```

If the improvements have been merged into `main`, use `main` instead. Activate the environment on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install scikit-learn joblib scipy matplotlib
```

The extra packages are used by research scripts but are not all listed in the supplied requirements file. Exact training environment versions are not fully pinned; dependency installation and a complete clean-environment rerun have not been independently verified for this README.

### Reproduce the data and model pipeline

Run from the repository root after obtaining the OMOP CSV and preserving the approved mapping. Allow substantial disk space and processing time. The commands below describe the script sequence; inspect script settings and existing output paths before rerunning or overwriting artifacts.

```bash
python src/data/download_faers.py
python src/data/check_downloads.py
python src/data/extract_fears.py
python src/data/validate_canonical_data.py
python src/data/build_signal_table_original.py
python src/data/build_reference_labels.py
python src/data/build_outcome_mapping.py
python src/data/build_mapped_reference_labels.py
python src/data/build_ml_features.py
python src/models/train_logistic_regression.py
python src/models/train_random_forest.py
python src/models/train_gradient_boosting.py
python src/models/build_full_traditional_baselines.py
python src/models/evaluate_full_traditional_baselines.py
python src/models/compare_ml_vs_traditional.py
python src/models/evaluate_top_k_ranking_aligned.py
python src/models/assemble_final_results.py
```

Expected canonical files: `data/processed/faers_2025_clean.parquet` and `data/processed/faers_2026_Q1_clean.parquet`. The dashboard also expects `data/processed/traditional_full/full_traditional_signals_2025.parquet` and `full_traditional_signals_2026_Q1.parquet` in that directory. Restore or regenerate missing files before opening data-dependent pages.

### Round 2 analyses

```bash
python src/round2/reference_overlap.py
python src/round2/classification_error_analysis.py
python src/round2/evaluate_seen_unseen.py
python src/round2/feature_shift_analysis.py
python src/round2/audit_traditional_baselines.py
python src/round2/final_aligned_comparison.py
python src/round2/uncertainty_analysis.py
```

### Launch the dashboard

```bash
python -m streamlit run app/Home.py
```

Pages: Home, Model Comparison, Statistical Signals, Priority Matrix and AI Safety Review Agent. The priority matrix combines reporting support and signal strength to help analysts prioritize further review; it does not measure clinical risk.

### Run the grounded agent

```bash
python -m src.agents.run_grounded_investigation --control-key 1333357__500000301
```

This example uses the saved Busulfan–acute liver injury control. To opt in to external Gemini processing, configure `GEMINI_API_KEY` and `GEMINI_MODEL` locally (never commit secrets), then explicitly add `--allow-external-api` to the command. Do not transmit research evidence without appropriate authorization. Offline mode requires the saved evidence artifacts.

## Repository layout

```text
PharmaSignal-AI/
├── app/                 # Streamlit interface and pages
├── data/                # Reference mappings and locally generated data
├── governance/          # Fairness audit
├── models/              # Saved trained estimators
├── results/
│   ├── validation/      # Canonical data validation
│   ├── final_results/   # Final study summary and outputs
│   ├── round2/          # Robustness and sensitivity analyses
│   └── agent/           # Agent evidence and validation artifacts
├── src/
│   ├── data/            # Acquisition, extraction, mapping and features
│   ├── models/          # Training and comparative evaluation
│   ├── round2/          # Robustness analysis scripts
│   └── agents/          # Grounded investigation workflow and tests
├── requirements.txt
└── README.md
```

## Limitations and future work

FAERS is subject to reporting bias, missing information, duplicate reports and inconsistent terminology; exposure denominators are unavailable. The matched OMOP benchmark is small, restricted to four outcomes and imbalanced. Temporal overlap, score ties, feature shift, coverage differences and uncertainty limit generalization. Future work should expand independent controls, evaluate additional periods, improve drug identity normalization and calibration, and validate workflow usefulness with qualified pharmacovigilance experts. Agent evidence retrieval and report verification are not substitutes for clinical review.

## Team and attribution

University of North Texas — DTSC 5082, Fall 2026.

- Shree Harshini Mamidala — Machine Learning / Production Lead
- Kundan Sai Yaruru — Data Infrastructure Lead
- Sai Kiran Naini — Product, Analytics & Governance Lead

## AI use and responsible use

ChatGPT assisted with development, debugging, documentation and research communication. Gemini was evaluated as an optional grounded claim-selection component. The team remains responsible for verifying code, results, citations and interpretation.

Project repository: https://github.com/ShreeHarshiniMamidala/PharmaSignal-AI

