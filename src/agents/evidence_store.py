
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TABLES = ROOT / "results" / "round2" / "tables"

AGENT_RESULTS = ROOT / "results" / "agent"

KEY = "canonical_control_key"

METHODS = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
]

MINIMUM_SUPPORT = 5


# ============================================================
# HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def clean_json(value):

    if isinstance(value, dict):

        return {
            str(k): clean_json(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [clean_json(v) for v in value]

    if isinstance(value, np.generic):

        return clean_json(value.item())

    if value is None or pd.isna(value):

        return None

    if isinstance(value, float):

        if not np.isfinite(value):
            return None

    return value


def read_table(filename, required_columns):

    path = TABLES / filename

    require(
        path.exists(),
        f"Missing evidence file: {path}",
    )

    df = pd.read_csv(
        path,
        dtype={KEY: str},
    )

    missing = set(required_columns) - set(df.columns)

    require(
        not missing,
        f"{filename}: missing columns {missing}",
    )

    return df


def source_reference(filename):

    return f"results/round2/tables/{filename}"


# ============================================================
# EVIDENCE STORE
# ============================================================

class EvidenceStore:

    def __init__(self):

        self.predictions = self.load_predictions()

        self.statistics = self.load_statistics()

        self.rankings = self.load_rankings()

        self.validate_evidence()

    # --------------------------------------------------------
    # LOAD MODEL PREDICTIONS
    # --------------------------------------------------------

    def load_predictions(self):

        filename = "classification_control_predictions.csv"

        df = read_table(
            filename,
            [
                KEY,
                "omop_drug",
                "omop_outcome",
                "evaluation_group",
                "method",
                "predicted_probability",
                "predicted_label",
            ],
        )

        df = df[
            df["evaluation_group"] == "2026 Q1 Full"
        ].copy()

        # Explicit allowlist prevents ground-truth leakage.

        allowed = [
            KEY,
            "omop_drug",
            "omop_outcome",
            "method",
            "predicted_probability",
            "predicted_label",
        ]

        return df[allowed].reset_index(drop=True)

    # --------------------------------------------------------
    # LOAD OUTCOME-LEVEL STATISTICS
    # --------------------------------------------------------

    def load_statistics(self):

        filename = "outcome_level_scores_2026_Q1.csv"

        allowed = [
            KEY,
            "drug",
            "outcome",
            "total_reports",
            "a",
            "b",
            "c",
            "d",
            "ror",
            "prr",
            "ic",
            "ror_ci_lower",
            "ror_ci_upper",
            "expected_pair_count",
            "meets_minimum_support",
        ]

        df = read_table(filename, allowed)

        return df[allowed].reset_index(drop=True)

    # --------------------------------------------------------
    # LOAD ALIGNED RANKINGS
    # --------------------------------------------------------

    def load_rankings(self):

        filename = "final_aligned_ranked_controls.csv"

        allowed = [
            KEY,
            "evaluation_group",
            "comparison_population",
            "strategy",
            "method",
            "score",
            "rank",
        ]

        df = read_table(filename, allowed)

        df = df[
            (
                df["evaluation_group"]
                == "2026 Q1 Full"
            )
            & (
                df["comparison_population"]
                == "Common_Full_Coverage"
            )
            & (
                df["strategy"].isin([
                    "ML_Existing",
                    "C_Outcome_Level",
                ])
            )
        ].copy()

        return df[allowed].reset_index(drop=True)

    # --------------------------------------------------------
    # VALIDATE DATA ALIGNMENT
    # --------------------------------------------------------

    def validate_evidence(self):

        require(
            len(self.predictions) == 309,
            "Expected 309 temporal model predictions.",
        )

        require(
            self.predictions[KEY].nunique() == 103,
            "Expected 103 unique temporal controls.",
        )

        require(
            not self.predictions.duplicated(
                [KEY, "method"]
            ).any(),
            "Duplicate model predictions.",
        )

        require(
            self.predictions[
                "predicted_probability"
            ].between(0, 1).all(),
            "Invalid prediction probabilities.",
        )

        require(
            self.predictions[
                "predicted_label"
            ].isin([0, 1]).all(),
            "Invalid model predictions.",
        )

        require(
            not self.statistics[KEY].duplicated().any(),
            "Duplicate statistical evidence keys.",
        )

        require(
            set(self.predictions[KEY])
            == set(self.statistics[KEY]),
            "Model and statistical control mismatch.",
        )

        require(
            set(self.predictions[KEY])
            == set(self.rankings[KEY]),
            "Ranking control mismatch.",
        )

        require(
            not self.rankings.duplicated(
                [KEY, "strategy", "method"]
            ).any(),
            "Duplicate aligned rankings.",
        )

        for key, group in self.predictions.groupby(KEY):

            require(
                set(group["method"]) == set(METHODS),
                f"Incomplete model evidence: {key}",
            )

            require(
                group["omop_drug"].nunique() == 1
                and group["omop_outcome"].nunique() == 1,
                f"Inconsistent control metadata: {key}",
            )

        for key, group in self.rankings.groupby(KEY):

            require(
                len(group) == 6,
                f"Incomplete ranking evidence: {key}",
            )

            ml = group[
                group["strategy"] == "ML_Existing"
            ]

            traditional = group[
                group["strategy"] == "C_Outcome_Level"
            ]

            require(
                set(ml["method"]) == set(METHODS),
                f"Missing ML rankings: {key}",
            )

            require(
                set(traditional["method"])
                == {"ROR", "PRR", "IC"},
                f"Missing statistical rankings: {key}",
            )

        # Verify ranking scores against the source evidence.

        ml_ranks = self.rankings[
            self.rankings["strategy"] == "ML_Existing"
        ]

        check = self.predictions.merge(
            ml_ranks[[KEY, "method", "score"]],
            on=[KEY, "method"],
            validate="one_to_one",
        )

        require(
            len(check) == 309,
            "Incomplete ML score verification.",
        )

        require(
            np.allclose(
                check["predicted_probability"],
                check["score"],
                rtol=1e-6,
                atol=1e-8,
            ),
            "ML ranking score mismatch.",
        )

        for method in ["ROR", "PRR", "IC"]:

            ranks = self.rankings[
                (
                    self.rankings["strategy"]
                    == "C_Outcome_Level"
                )
                & (self.rankings["method"] == method)
            ]

            check = self.statistics.merge(
                ranks[[KEY, "score"]],
                on=KEY,
                validate="one_to_one",
            )

            require(
                len(check) == 103,
                f"Incomplete {method} verification.",
            )

            require(
                np.allclose(
                    check[method.lower()],
                    check["score"],
                    rtol=1e-6,
                    atol=1e-8,
                    equal_nan=True,
                ),
                f"{method} ranking score mismatch.",
            )

        # Validate the statistical contingency tables.

        counts = self.statistics[["a", "b", "c", "d"]]

        require(
            counts.notna().all().all(),
            "Missing contingency counts.",
        )

        require(
            (counts >= 0).all().all(),
            "Negative contingency counts.",
        )

        require(
            (
                counts.sum(axis=1)
                == self.statistics["total_reports"]
            ).all(),
            "Invalid contingency table totals.",
        )

        print("Evidence alignment: PASS")
        print("ML ranking score verification: PASS")
        print("Statistical ranking verification: PASS")
        print("Contingency table validation: PASS")

    # --------------------------------------------------------
    # LIST AVAILABLE CONTROLS
    # --------------------------------------------------------

    def list_controls(self):

        return self.predictions[
            [
                KEY,
                "omop_drug",
                "omop_outcome",
            ]
        ].drop_duplicates().sort_values(
            ["omop_drug", "omop_outcome"]
        ).reset_index(drop=True)

    # --------------------------------------------------------
    # SEARCH CONTROLS
    # --------------------------------------------------------

    def search_controls(self, drug="", outcome=""):

        df = self.list_controls()

        if drug.strip():

            df = df[
                df["omop_drug"].str.contains(
                    drug.strip(),
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        if outcome.strip():

            df = df[
                df["omop_outcome"].str.contains(
                    outcome.strip(),
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        return clean_json(
            df.to_dict(orient="records")
        )

    # --------------------------------------------------------
    # MODEL EVIDENCE
    # --------------------------------------------------------

    def get_model_evidence(self, control_key):

        df = self.predictions[
            self.predictions[KEY] == control_key
        ]

        require(
            len(df) == 3,
            f"Model evidence unavailable: {control_key}",
        )

        evidence = []

        for _, row in df.iterrows():

            evidence.append({
                "method": row["method"],
                "model_score": row["predicted_probability"],
                "predicted_label": row["predicted_label"],
                "classification_threshold": 0.5,
                "source": source_reference(
                    "classification_control_predictions.csv"
                ),
            })

        return clean_json(evidence)

    # --------------------------------------------------------
    # STATISTICAL EVIDENCE
    # --------------------------------------------------------

    def get_statistical_evidence(self, control_key):

        df = self.statistics[
            self.statistics[KEY] == control_key
        ]

        require(
            len(df) == 1,
            f"Statistical evidence unavailable: {control_key}",
        )

        row = df.iloc[0]

        evidence = {
            "ror": row["ror"],
            "prr": row["prr"],
            "ic": row["ic"],
            "ror_ci_lower": row["ror_ci_lower"],
            "ror_ci_upper": row["ror_ci_upper"],
            "aggregation": (
                "Outcome-level union of unique reports"
            ),
            "ic_definition": (
                "Unshrunk log2 observed-to-expected ratio"
            ),
            "source": source_reference(
                "outcome_level_scores_2026_Q1.csv"
            ),
        }

        return clean_json(evidence)

    # --------------------------------------------------------
    # REPORTING SUPPORT
    # --------------------------------------------------------

    def get_reporting_support(self, control_key):

        df = self.statistics[
            self.statistics[KEY] == control_key
        ]

        require(
            len(df) == 1,
            f"Reporting support unavailable: {control_key}",
        )

        row = df.iloc[0]

        observed = int(row["a"])

        evidence = {
            "observed_pair_reports": observed,
            "expected_pair_count": row[
                "expected_pair_count"
            ],
            "total_reports": int(row["total_reports"]),
            "drug_report_count": int(row["a"] + row["b"]),
            "outcome_report_count": int(row["a"] + row["c"]),
            "minimum_support_threshold": MINIMUM_SUPPORT,
            "meets_minimum_support": (
                observed >= MINIMUM_SUPPORT
            ),
            "low_support_warning": (
                observed < MINIMUM_SUPPORT
            ),
            "contingency_table": {
                "a": int(row["a"]),
                "b": int(row["b"]),
                "c": int(row["c"]),
                "d": int(row["d"]),
            },
            "source": source_reference(
                "outcome_level_scores_2026_Q1.csv"
            ),
        }

        return clean_json(evidence)

    # --------------------------------------------------------
    # RANKING EVIDENCE
    # --------------------------------------------------------

    def get_ranking_evidence(self, control_key):

        df = self.rankings[
            self.rankings[KEY] == control_key
        ]

        require(
            len(df) == 6,
            f"Ranking evidence unavailable: {control_key}",
        )

        evidence = []

        for _, row in df.iterrows():

            evidence.append({
                "method": row["method"],
                "strategy": row["strategy"],
                "score": row["score"],
                "rank": int(row["rank"]),
                "ranking_population": 103,
                "source": source_reference(
                    "final_aligned_ranked_controls.csv"
                ),
            })

        return clean_json(evidence)

    # --------------------------------------------------------
    # MODEL DISAGREEMENT
    # --------------------------------------------------------

    def get_model_disagreement(self, control_key):

        models = self.get_model_evidence(control_key)

        labels = [
            item["predicted_label"]
            for item in models
        ]

        scores = [
            item["model_score"]
            for item in models
        ]

        positive_votes = int(sum(labels))

        return {
            "positive_model_votes": positive_votes,
            "negative_model_votes": 3 - positive_votes,
            "models_disagree": len(set(labels)) > 1,
            "minimum_model_score": min(scores),
            "maximum_model_score": max(scores),
            "score_range": max(scores) - min(scores),
            "interpretation": (
                "Model agreement does not establish "
                "clinical safety or causality."
            ),
        }

    # --------------------------------------------------------
    # COMPLETE EVIDENCE PACKAGE
    # --------------------------------------------------------

    def get_evidence_package(self, control_key):

        controls = self.list_controls()

        control = controls[
            controls[KEY] == control_key
        ]

        require(
            len(control) == 1,
            f"Unknown control: {control_key}",
        )

        row = control.iloc[0]

        package = {
            "control_key": control_key,
            "drug": row["omop_drug"],
            "outcome": row["omop_outcome"],
            "evaluation_period": "2026 Q1",
            "model_evidence": self.get_model_evidence(
                control_key
            ),
            "statistical_evidence": (
                self.get_statistical_evidence(control_key)
            ),
            "reporting_support": (
                self.get_reporting_support(control_key)
            ),
            "ranking_evidence": (
                self.get_ranking_evidence(control_key)
            ),
            "model_disagreement": (
                self.get_model_disagreement(control_key)
            ),
            "limitations": [
                "FAERS spontaneous reports do not establish causality.",
                "Model scores are not patient-level risk probabilities.",
                "Negative predictions do not establish drug safety.",
                "Low reporting support requires cautious interpretation.",
                "Rankings are relative to 103 evaluated reference controls.",
                "Human pharmacovigilance review is required.",
            ],
        }

        return clean_json(package)


# ============================================================
# SMOKE TEST
# ============================================================

def main():

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6A")
    print("AGENT EVIDENCE RETRIEVAL")
    print("=" * 78)

    store = EvidenceStore()

    controls = store.list_controls()

    print("\nAvailable controls:", len(controls))

    print("Model prediction records:", len(store.predictions))

    print("Statistical records:", len(store.statistics))

    print("Ranking records:", len(store.rankings))

    output_dir = AGENT_RESULTS / "tables"

    output_dir.mkdir(parents=True, exist_ok=True)

    controls.to_csv(
        output_dir / "agent_available_controls.csv",
        index=False,
    )

    packages = []

    disagreement_count = 0

    low_support_count = 0

    for control_key in controls[KEY]:

        evidence = store.get_evidence_package(control_key)

        # Strict JSON serialization rejects NaN and Infinity.

        serialized = json.dumps(
            evidence,
            allow_nan=False,
        )

        require(
            '"groundTruth"' not in serialized,
            "Ground-truth leakage detected.",
        )

        packages.append(evidence)

        disagreement_count += int(
            evidence["model_disagreement"][
                "models_disagree"
            ]
        )

        low_support_count += int(
            evidence["reporting_support"][
                "low_support_warning"
            ]
        )

    require(
        len(packages) == 103,
        "Incomplete evidence packages.",
    )

    require(
        disagreement_count == 69,
        "Model disagreement reproduction failed.",
    )

    with open(
        output_dir / "agent_evidence_packages.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            packages,
            f,
            indent=2,
            allow_nan=False,
        )

    # Select a disagreement case for the initial demonstration.

    sample = next(
        item for item in packages
        if item["model_disagreement"]["models_disagree"]
    )

    with open(
        output_dir / "sample_agent_evidence.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            sample,
            f,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 78)
    print("SAMPLE EVIDENCE PACKAGE")
    print("=" * 78)

    print(json.dumps(sample, indent=2, allow_nan=False))

    print("\n" + "=" * 78)
    print("EXPERIMENT 6A SUMMARY")
    print("=" * 78)

    print("Evidence packages:", len(packages))

    print("Controls with disagreement:", disagreement_count)

    print("Low-support controls:", low_support_count)

    print("Ground-truth exclusion: PASS")

    print("JSON serialization: PASS")

    print("No LLM calls performed.")

    print("No API keys required.")

    print("No models retrained.")

    print("Original research results preserved.")

    print("\nEXPERIMENT 6A COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
