
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    matthews_corrcoef,
)

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "round2" / "tables"
FIGURES = ROOT / "results" / "round2" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

EXPECTED = {
    "2025 Development": (149, 93),
    "2026 Q1 Full": (103, 75),
    "2026 Q1 Seen": (87, 70),
    "2026 Q1 Unseen": (16, 5),
}

KEY = "canonical_control_key"
LABEL = "groundTruth"

# ============================================================
# HELPERS
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def save(df, filename):
    path = TABLES / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def normalize_text(value):
    value = str(value).upper().strip()
    value = re.sub(r"[^A-Z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalize_key(value):
    parts = str(value).split("||")

    require(
        len(parts) == 2,
        f"Invalid reference key: {value}",
    )

    return " || ".join(
        normalize_text(p) for p in parts
    )


# ============================================================
# LOAD CANONICAL CROSSWALK
# ============================================================

def load_crosswalk():

    path = (
        ROOT
        / "results"
        / "top_k_ranking_aligned"
        / "diagnostics"
        / "omop_control_crosswalk.csv"
    )

    df = pd.read_csv(path, dtype={KEY: str})

    require(
        not df[KEY].duplicated().any(),
        "Duplicate canonical crosswalk keys.",
    )

    require(
        not df["ml_control_key_norm"].duplicated().any(),
        "Duplicate normalized ML keys.",
    )

    require(
        df[LABEL].isin([0, 1]).all(),
        "Invalid crosswalk labels.",
    )

    return df[
        [KEY, "ml_control_key_norm", LABEL]
    ].rename(columns={LABEL: "crosswalk_label"})


# ============================================================
# LOAD AND VALIDATE PREDICTIONS
# ============================================================

def load_predictions(slug, period, crosswalk):

    path = (
        ROOT
        / "results"
        / "ml"
        / slug
        / f"{slug}_predictions_{period}.csv"
    )

    df = pd.read_csv(path)

    required = [
        "reference_control_key",
        "omop_drug",
        "omop_outcome",
        LABEL,
        "predicted_probability",
        "predicted_label",
    ]

    require(
        set(required).issubset(df.columns),
        f"Missing columns: {path}",
    )

    require(
        df[required].notna().all().all(),
        f"Missing prediction values: {path}",
    )

    require(
        df[LABEL].isin([0, 1]).all(),
        f"Invalid ground truth: {path}",
    )

    require(
        df["predicted_label"].isin([0, 1]).all(),
        f"Invalid predicted labels: {path}",
    )

    require(
        df["predicted_probability"].between(0, 1).all(),
        f"Invalid probabilities: {path}",
    )

    df["ml_control_key_norm"] = (
        df["reference_control_key"].map(normalize_key)
    )

    df = df.merge(
        crosswalk,
        on="ml_control_key_norm",
        how="left",
        validate="one_to_one",
    )

    require(
        df[KEY].notna().all(),
        f"Unmatched canonical controls: {path}",
    )

    require(
        (df[LABEL] == df["crosswalk_label"]).all(),
        f"Crosswalk label mismatch: {path}",
    )

    require(
        not df[KEY].duplicated().any(),
        f"Duplicate canonical controls: {path}",
    )

    df["method"] = MODELS[slug]
    df["dataset"] = period

    # Audit threshold consistency without
    # modifying the original predicted labels.

    df["label_at_threshold_0_5"] = (
        df["predicted_probability"] >= 0.5
    ).astype(int)

    df["threshold_0_5_mismatch"] = (
        df["predicted_label"]
        != df["label_at_threshold_0_5"]
    )

    return df


# ============================================================
# VERIFY AGAINST EXPERIMENT 4
# ============================================================

def verify_ranking_scores(df, ranked, group, method):

    previous = ranked[
        (ranked["evaluation_group"] == group)
        & (ranked["method"] == method)
        & (ranked["strategy"] == "ML_Existing")
        & (
            ranked["comparison_population"]
            == "Common_Full_Coverage"
        )
    ][[KEY, LABEL, "score"]]

    require(
        set(df[KEY]) == set(previous[KEY]),
        f"Control universe mismatch: {group} | {method}",
    )

    check = df.merge(
        previous,
        on=KEY,
        suffixes=("_current", "_previous"),
        validate="one_to_one",
    )

    require(
        (
            check[f"{LABEL}_current"]
            == check[f"{LABEL}_previous"]
        ).all(),
        f"Label mismatch: {group} | {method}",
    )

    require(
        np.isclose(
            check["predicted_probability"],
            check["score"],
            rtol=1e-7,
            atol=1e-9,
        ).all(),
        f"Probability mismatch: {group} | {method}",
    )


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def evaluate(df, group, method):

    y = df[LABEL].to_numpy()
    pred = df["predicted_label"].to_numpy()

    n = len(y)
    positives = int(y.sum())
    negatives = n - positives

    require(
        (n, positives) == EXPECTED[group],
        f"Unexpected evaluation population: {group}",
    )

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "evaluation_group": group,
        "method": method,
        "total_controls": n,
        "positive_controls": positives,
        "negative_controls": negatives,
        "positive_prevalence": positives / n,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y, pred
        ),
        "mcc": matthews_corrcoef(y, pred),
        "specificity": tn / (tn + fp),
        "false_negative_rate": fn / (fn + tp),
        "false_positive_rate": fp / (fp + tn),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "predicted_positives": int(pred.sum()),
        "majority_class_accuracy": max(
            positives, negatives
        ) / n,
        "always_positive_accuracy": positives / n,
        "always_positive_recall": 1.0,
        "always_positive_f1": (
            2 * positives / (n + positives)
        ),
        "threshold_0_5_mismatches": int(
            df["threshold_0_5_mismatch"].sum()
        ),
    }


# ============================================================
# CONTROL-LEVEL ERROR CATEGORIES
# ============================================================

def categorize_errors(df):

    df = df.copy()

    conditions = [
        (df[LABEL] == 1)
        & (df["predicted_label"] == 1),

        (df[LABEL] == 0)
        & (df["predicted_label"] == 0),

        (df[LABEL] == 0)
        & (df["predicted_label"] == 1),

        (df[LABEL] == 1)
        & (df["predicted_label"] == 0),
    ]

    df["error_type"] = np.select(
        conditions,
        ["TP", "TN", "FP", "FN"],
        default="UNKNOWN",
    )

    return df


# ============================================================
# MODEL DISAGREEMENT
# ============================================================

def analyze_disagreement(predictions):

    temporal = predictions[
        predictions["evaluation_group"]
        == "2026 Q1 Full"
    ].copy()

    metadata = temporal[
        [
            KEY,
            "omop_drug",
            "omop_outcome",
            LABEL,
            "seen_in_2025",
        ]
    ].drop_duplicates(subset=KEY)

    labels = temporal.pivot(
        index=KEY,
        columns="method",
        values="predicted_label",
    ).reset_index()

    probabilities = temporal.pivot(
        index=KEY,
        columns="method",
        values="predicted_probability",
    ).reset_index()

    labels = labels.rename(columns={
        method: f"{slug}_label"
        for slug, method in MODELS.items()
    })

    probabilities = probabilities.rename(columns={
        method: f"{slug}_probability"
        for slug, method in MODELS.items()
    })

    result = metadata.merge(
        labels,
        on=KEY,
        validate="one_to_one",
    ).merge(
        probabilities,
        on=KEY,
        validate="one_to_one",
    )

    label_columns = [
        f"{slug}_label" for slug in MODELS
    ]

    probability_columns = [
        f"{slug}_probability" for slug in MODELS
    ]

    result["positive_model_votes"] = (
        result[label_columns].sum(axis=1)
    )

    result["models_disagree"] = (
        result[label_columns].nunique(axis=1) > 1
    )

    result["probability_range"] = (
        result[probability_columns].max(axis=1)
        - result[probability_columns].min(axis=1)
    )

    result["all_models_missed_positive"] = (
        (result[LABEL] == 1)
        & (result["positive_model_votes"] == 0)
    )

    result["all_models_detected_positive"] = (
        (result[LABEL] == 1)
        & (result["positive_model_votes"] == 3)
    )

    return result.sort_values(
        "probability_range",
        ascending=False,
    )


# ============================================================
# ERROR SUMMARY BY OUTCOME
# ============================================================

def summarize_outcomes(predictions):

    records = []

    for (group, method, outcome), df in (
        predictions.groupby([
            "evaluation_group",
            "method",
            "omop_outcome",
        ])
    ):

        positives = int(df[LABEL].sum())

        fn = int(
            (df["error_type"] == "FN").sum()
        )

        fp = int(
            (df["error_type"] == "FP").sum()
        )

        records.append({
            "evaluation_group": group,
            "method": method,
            "outcome": outcome,
            "total_controls": len(df),
            "positive_controls": positives,
            "false_negatives": fn,
            "false_positives": fp,
            "false_negative_rate": (
                fn / positives
                if positives else np.nan
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_confusion_figures(metrics):

    slugs = {
        "2025 Development": "2025",
        "2026 Q1 Full": "2026_Q1",
        "2026 Q1 Seen": "2026_Q1_seen",
        "2026 Q1 Unseen": "2026_Q1_unseen",
    }

    for group, group_slug in slugs.items():

        subset = metrics[
            metrics["evaluation_group"] == group
        ]

        for slug, method in MODELS.items():

            row = subset[
                subset["method"] == method
            ].iloc[0]

            matrix = np.array([
                [
                    row["true_negatives"],
                    row["false_positives"],
                ],
                [
                    row["false_negatives"],
                    row["true_positives"],
                ],
            ], dtype=int)

            fig, ax = plt.subplots(figsize=(5, 4))

            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=["Negative", "Positive"],
            )

            display.plot(
                ax=ax,
                cmap="Blues",
                colorbar=False,
                values_format="d",
            )

            ax.set_title(
                f"{method}\n{group}"
            )

            plt.tight_layout()

            plt.savefig(
                FIGURES
                / f"15_confusion_{slug}_{group_slug}.png",
                dpi=300,
                bbox_inches="tight",
            )

            plt.close()


def create_recall_figure(metrics):

    groups = list(EXPECTED)

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(groups))
    width = 0.24

    for i, method in enumerate(MODELS.values()):

        subset = metrics[
            metrics["method"] == method
        ].set_index(
            "evaluation_group"
        ).reindex(groups)

        bars = ax.bar(
            x + (i - 1) * width,
            subset["recall"],
            width,
            label=method,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=12)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall")
    ax.set_title("Classification Recall Across Populations")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "16_classification_recall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def create_false_negative_figure(metrics):

    subset = metrics[
        metrics["evaluation_group"] == "2026 Q1 Full"
    ]

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.barh(
        subset["method"],
        subset["false_negatives"],
    )

    ax.bar_label(bars, padding=4)

    ax.set_xlim(0, 82)
    ax.set_xlabel("Missed positive controls")
    ax.set_title("2026 Q1 False Negatives (75 positives)")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "17_temporal_false_negatives.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    header("PHARMASIGNAL AI - EXPERIMENT 5B")

    crosswalk = load_crosswalk()

    ranked = pd.read_csv(
        TABLES / "final_aligned_ranked_controls.csv",
        dtype={KEY: str},
    )

    metrics_records = []
    prediction_records = []

    for slug, method in MODELS.items():

        header(f"EVALUATING: {method}")

        development = load_predictions(
            slug, "2025_oof", crosswalk
        )

        temporal = load_predictions(
            slug, "2026_Q1", crosswalk
        )

        train_keys = set(development[KEY])

        computed_seen = temporal[KEY].isin(
            train_keys
        )

        require(
            "seen_in_2025" in temporal.columns,
            f"Missing temporal overlap flags: {method}",
        )

        stored_seen = (
            temporal["seen_in_2025"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        require(
            stored_seen.isin(["true", "false"]).all(),
            f"Invalid overlap flags: {method}",
        )

        require(
            (
                stored_seen.map({
                    "true": True,
                    "false": False,
                }) == computed_seen
            ).all(),
            f"Temporal overlap mismatch: {method}",
        )

        temporal["seen_in_2025"] = computed_seen
        development["seen_in_2025"] = pd.NA

        groups = {
            "2025 Development": development,
            "2026 Q1 Full": temporal,
            "2026 Q1 Seen": temporal[
                temporal["seen_in_2025"]
            ],
            "2026 Q1 Unseen": temporal[
                ~temporal["seen_in_2025"]
            ],
        }

        for group, df in groups.items():

            df = df.copy()

            verify_ranking_scores(
                df, ranked, group, method
            )

            metrics_records.append(
                evaluate(df, group, method)
            )

            df["evaluation_group"] = group

            df = categorize_errors(df)

            prediction_records.append(df)

            print(
                f"{group}: "
                f"N={len(df)}, "
                f"FN={(df['error_type'] == 'FN').sum()}, "
                f"FP={(df['error_type'] == 'FP').sum()}"
            )

    metrics = pd.DataFrame(metrics_records)

    predictions = pd.concat(
        prediction_records,
        ignore_index=True,
    )

    require(
        len(metrics) == 12,
        "Expected 12 classification metric rows.",
    )

    require(
        len(predictions) == 1065,
        "Unexpected prediction record count.",
    )

    # Reproduce known Logistic Regression results.

    lr = metrics[
        (metrics["method"] == "Logistic Regression")
        & (
            metrics["evaluation_group"]
            == "2026 Q1 Full"
        )
    ].iloc[0]

    require(
        lr["false_negatives"] == 60,
        "LR false-negative reproduction failed.",
    )

    require(
        lr["false_positives"] == 1,
        "LR false-positive reproduction failed.",
    )

    print("\nLogistic Regression reproduction: PASS")

    temporal = predictions[
        predictions["evaluation_group"]
        == "2026 Q1 Full"
    ].copy()

    false_negatives = temporal[
        temporal["error_type"] == "FN"
    ].sort_values(
        ["method", "predicted_probability"]
    )

    false_positives = temporal[
        temporal["error_type"] == "FP"
    ].sort_values(
        ["method", "predicted_probability"],
        ascending=[True, False],
    )

    disagreement = analyze_disagreement(
        predictions
    )

    outcome_summary = summarize_outcomes(
        predictions
    )

    missed_by_all = disagreement[
        disagreement["all_models_missed_positive"]
    ]

    save(
        metrics,
        "classification_metrics_all_groups.csv",
    )

    save(
        predictions,
        "classification_control_predictions.csv",
    )

    save(
        false_negatives,
        "temporal_false_negatives_all_models.csv",
    )

    save(
        false_positives,
        "temporal_false_positives_all_models.csv",
    )

    save(
        disagreement,
        "temporal_model_disagreement.csv",
    )

    save(
        missed_by_all,
        "positive_controls_missed_by_all_models.csv",
    )

    save(
        outcome_summary,
        "classification_errors_by_outcome.csv",
    )

    create_confusion_figures(metrics)
    create_recall_figure(metrics)
    create_false_negative_figure(metrics)

    columns = [
        "method",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "true_positives",
        "true_negatives",
        "false_positives",
        "false_negatives",
    ]

    for group in EXPECTED:

        header(f"CLASSIFICATION RESULTS: {group}")

        subset = metrics[
            metrics["evaluation_group"] == group
        ]

        print(
            subset[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    header("TEMPORAL MODEL DISAGREEMENT")

    print(
        "Controls with model disagreement:",
        int(disagreement["models_disagree"].sum()),
    )

    print(
        "Positive controls missed by all models:",
        len(missed_by_all),
    )

    print(
        "Positive controls detected by all models:",
        int(
            disagreement[
                "all_models_detected_positive"
            ].sum()
        ),
    )

    header("FALSE NEGATIVES BY OUTCOME")

    print(
        outcome_summary[
            outcome_summary["evaluation_group"]
            == "2026 Q1 Full"
        ][[
            "method",
            "outcome",
            "positive_controls",
            "false_negatives",
            "false_negative_rate",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("EXPERIMENT 5B COMPLETED SUCCESSFULLY")

    print("Classification metric rows:", len(metrics))
    print("Prediction records:", len(predictions))
    print("Temporal false-negative records:", len(false_negatives))
    print("Temporal false-positive records:", len(false_positives))

    print(
        "Threshold 0.5 consistency mismatches:",
        int(metrics["threshold_0_5_mismatches"].sum()),
    )

    print("Original predicted labels preserved.")
    print("Ranking probabilities verified.")
    print("No model retraining performed.")
    print("No classification thresholds changed.")

    print(f"\nTables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
