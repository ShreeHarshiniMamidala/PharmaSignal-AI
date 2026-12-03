
from pathlib import Path
from itertools import combinations
import json
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp
from scipy.special import expit
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TABLES = ROOT / "results" / "round2" / "tables"
FIGURES = ROOT / "results" / "round2" / "figures"

ML_DATA = ROOT / "data" / "processed" / "ml"

LR_RESULTS = (
    ROOT / "results" / "ml" / "logistic_regression"
)

MODEL_PATH = (
    ROOT / "models" / "logistic_regression"
    / "logistic_regression_2025.joblib"
)

CROSSWALK_PATH = (
    ROOT / "results" / "top_k_ranking_aligned"
    / "diagnostics" / "omop_control_crosswalk.csv"
)

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

KEY = "canonical_control_key"
LABEL = "groundTruth"

RATE_FEATURES = [
    "pair_support_rate",
    "drug_reporting_rate",
    "event_reporting_rate",
]

MAPPING_FEATURES = [
    "mapped_event_count",
    "mapped_pair_row_count",
]

CATEGORY_COLORS = {
    "Mapping": "#94A3B8",
    "Absolute Count": "#D97706",
    "Normalized Rate": "#0D9488",
    "Log-Transformed Count": "#5279B8",
}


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

    value = re.sub(
        r"[^A-Z0-9]+", " ", value
    )

    return re.sub(
        r"\s+", " ", value
    ).strip()


def normalize_key(value):

    parts = str(value).split("||")

    require(
        len(parts) == 2,
        f"Invalid reference key: {value}",
    )

    return " || ".join(
        normalize_text(p) for p in parts
    )


def feature_category(feature):

    if feature in MAPPING_FEATURES:
        return "Mapping"

    if feature in RATE_FEATURES:
        return "Normalized Rate"

    if feature.startswith("log1p_"):
        return "Log-Transformed Count"

    return "Absolute Count"


def load_predictors():

    path = (
        LR_RESULTS
        / "logistic_regression_predictors.json"
    )

    with open(path, encoding="utf-8") as f:

        predictors = json.load(f)

    require(
        isinstance(predictors, list),
        "Predictors must be a list.",
    )

    require(
        len(predictors) == 26,
        "Expected exactly 26 predictors.",
    )

    require(
        len(set(predictors)) == 26,
        "Duplicate predictors.",
    )

    return predictors


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_crosswalk():

    df = pd.read_csv(
        CROSSWALK_PATH,
        dtype={KEY: str},
    )

    require(
        df[KEY].notna().all(),
        "Missing canonical keys.",
    )

    require(
        not df[KEY].duplicated().any(),
        "Duplicate canonical keys.",
    )

    require(
        not df["ml_control_key_norm"].duplicated().any(),
        "Duplicate normalized keys.",
    )

    return df[
        [KEY, "ml_control_key_norm", LABEL]
    ].rename(
        columns={LABEL: "crosswalk_label"}
    )


def load_features(period, predictors, crosswalk):

    path = (
        ML_DATA / f"ml_features_{period}.csv"
    )

    df = pd.read_csv(path)

    required = [
        "reference_control_key",
        "omop_drug",
        "omop_outcome",
        LABEL,
    ] + predictors

    require(
        set(required).issubset(df.columns),
        f"Missing feature columns: {period}",
    )

    require(
        df[required].notna().all().all(),
        f"Missing feature values: {period}",
    )

    df[predictors] = df[predictors].apply(
        pd.to_numeric,
        errors="raise",
    )

    require(
        np.isfinite(
            df[predictors].to_numpy()
        ).all(),
        f"Non-finite predictors: {period}",
    )

    df["ml_control_key_norm"] = (
        df["reference_control_key"]
        .map(normalize_key)
    )

    df = df.merge(
        crosswalk,
        on="ml_control_key_norm",
        how="left",
        validate="one_to_one",
    )

    require(
        df[KEY].notna().all(),
        f"Unmatched controls: {period}",
    )

    require(
        (df[LABEL] == df["crosswalk_label"]).all(),
        f"Ground-truth mismatch: {period}",
    )

    require(
        df[LABEL].isin([0, 1]).all(),
        f"Invalid labels: {period}",
    )

    return df.sort_values(
        KEY
    ).reset_index(drop=True)


# ============================================================
# FEATURE DISTRIBUTION SHIFT
# ============================================================

def calculate_shift(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    std_x = np.std(x, ddof=1)
    std_y = np.std(y, ddof=1)

    difference = mean_y - mean_x

    standardized_shift = (
        difference / std_x
        if std_x > 0 else np.nan
    )

    pooled_std = np.sqrt(
        (std_x ** 2 + std_y ** 2) / 2
    )

    pooled_shift = (
        difference / pooled_std
        if pooled_std > 0 else np.nan
    )

    relative_change = (
        difference / mean_x
        if mean_x != 0 else np.nan
    )

    ks = ks_2samp(x, y)

    return {
        "mean_2025": mean_x,
        "mean_2026_Q1": mean_y,
        "median_2025": np.median(x),
        "median_2026_Q1": np.median(y),
        "std_2025": std_x,
        "std_2026_Q1": std_y,
        "mean_difference": difference,
        "standardized_mean_shift": standardized_shift,
        "absolute_standardized_mean_shift": (
            abs(standardized_shift)
        ),
        "pooled_standardized_shift": pooled_shift,
        "relative_mean_change": relative_change,
        "ks_statistic": ks.statistic,
        "constant_in_2025": std_x == 0,
        "constant_in_2026_Q1": std_y == 0,
    }


def distribution_analysis(
    development,
    temporal,
    predictors,
    population,
):

    records = []

    for feature in predictors:

        result = calculate_shift(
            development[feature],
            temporal[feature],
        )

        records.append({
            "comparison_population": population,
            "feature": feature,
            "feature_category": feature_category(feature),
            "controls_2025": len(development),
            "controls_2026_Q1": len(temporal),
            **result,
        })

    return pd.DataFrame(records).sort_values(
        "absolute_standardized_mean_shift",
        ascending=False,
    )


# ============================================================
# MATCHED-CONTROL ANALYSIS
# ============================================================

def matched_control_analysis(
    development,
    temporal,
    predictors,
):

    seen_keys = (
        set(development[KEY])
        & set(temporal[KEY])
    )

    require(
        len(seen_keys) == 87,
        "Expected 87 overlapping controls.",
    )

    dev = development[
        development[KEY].isin(seen_keys)
    ].sort_values(KEY).reset_index(drop=True)

    test = temporal[
        temporal[KEY].isin(seen_keys)
    ].sort_values(KEY).reset_index(drop=True)

    require(
        dev[KEY].equals(test[KEY]),
        "Matched controls are not aligned.",
    )

    require(
        dev[LABEL].equals(test[LABEL]),
        "Matched-control label mismatch.",
    )

    records = []

    for feature in predictors:

        delta = (
            test[feature].to_numpy()
            - dev[feature].to_numpy()
        )

        records.append({
            "feature": feature,
            "feature_category": feature_category(feature),
            "matched_controls": len(delta),
            "mean_paired_change": np.mean(delta),
            "median_paired_change": np.median(delta),
            "controls_increased": int((delta > 0).sum()),
            "controls_decreased": int((delta < 0).sum()),
            "controls_unchanged": int((delta == 0).sum()),
            "fraction_decreased": np.mean(delta < 0),
        })

    return dev, test, pd.DataFrame(records)


# ============================================================
# CATEGORY-LEVEL STABILITY
# ============================================================

def summarize_categories(shifts):

    return shifts.groupby(
        [
            "comparison_population",
            "feature_category",
        ],
        as_index=False,
    ).agg(
        feature_count=("feature", "size"),
        measurable_standardized_shifts=(
            "absolute_standardized_mean_shift",
            "count",
        ),
        median_absolute_shift=(
            "absolute_standardized_mean_shift",
            "median",
        ),
        mean_absolute_shift=(
            "absolute_standardized_mean_shift",
            "mean",
        ),
        maximum_absolute_shift=(
            "absolute_standardized_mean_shift",
            "max",
        ),
        median_ks_statistic=(
            "ks_statistic",
            "median",
        ),
    )


# ============================================================
# FEATURE REDUNDANCY
# ============================================================

def correlation_analysis(
    development,
    temporal,
    predictors,
):

    dev_corr = development[predictors].corr(
        method="pearson"
    )

    test_corr = temporal[predictors].corr(
        method="pearson"
    )

    records = []

    for a, b in combinations(predictors, 2):

        r_dev = dev_corr.loc[a, b]
        r_test = test_corr.loc[a, b]

        records.append({
            "feature_a": a,
            "feature_b": b,
            "pearson_2025": r_dev,
            "pearson_2026_Q1": r_test,
            "absolute_pearson_2025": abs(r_dev),
            "absolute_pearson_2026_Q1": abs(r_test),
            "correlation_change": r_test - r_dev,
            "high_correlation_2025": (
                pd.notna(r_dev)
                and abs(r_dev) >= 0.95
            ),
            "high_correlation_2026_Q1": (
                pd.notna(r_test)
                and abs(r_test) >= 0.95
            ),
        })

    dev_corr.to_csv(
        TABLES / "feature_correlation_2025.csv"
    )

    test_corr.to_csv(
        TABLES / "feature_correlation_2026_Q1.csv"
    )

    result = pd.DataFrame(records)

    return result.sort_values(
        "absolute_pearson_2025",
        ascending=False,
    )


# ============================================================
# EXISTING COEFFICIENT DIAGNOSTICS
# ============================================================

def load_coefficient_diagnostics(predictors):

    path = (
        LR_RESULTS / "diagnostics"
        / "feature_shift_coefficient_diagnostic.csv"
    )

    df = pd.read_csv(path)

    require(
        set(df["feature"]) == set(predictors),
        "Coefficient diagnostic predictor mismatch.",
    )

    require(
        not df["feature"].duplicated().any(),
        "Duplicate coefficient features.",
    )

    df["feature_category"] = (
        df["feature"].map(feature_category)
    )

    df["interpretation"] = (
        "Diagnostic proxy, not exact logit contribution"
    )

    return df.sort_values(
        "absolute_shift_x_coefficient",
        ascending=False,
    )


# ============================================================
# LOAD FITTED LOGISTIC REGRESSION
# ============================================================

def find_pipeline(artifact):

    if isinstance(artifact, Pipeline):

        if isinstance(
            artifact.steps[-1][1],
            LogisticRegression,
        ):
            return artifact

    if isinstance(artifact, dict):

        for value in artifact.values():

            pipeline = find_pipeline(value)

            if pipeline is not None:
                return pipeline

    return None


def fitted_model_analysis(
    matched_dev,
    matched_test,
    temporal,
    predictors,
):

    header("FITTED MODEL CONTRIBUTION ANALYSIS")

    # Only load a trusted, locally trained artifact.

    artifact = joblib.load(MODEL_PATH)

    pipeline = find_pipeline(artifact)

    if pipeline is None:

        print(
            "Saved artifact is not a supported "
            "Logistic Regression pipeline."
        )

        print(
            "Exact contribution analysis skipped. "
            "Other feature analyses will continue."
        )

        return None, None, None

    if len(pipeline.steps) < 2:

        print(
            "No fitted preprocessing pipeline found."
        )

        return None, None, None

    estimator = pipeline.steps[-1][1]

    preprocessing = pipeline[:-1]

    if hasattr(pipeline, "feature_names_in_"):

        require(
            list(pipeline.feature_names_in_)
            == predictors,
            "Fitted model feature order mismatch.",
        )

    if not hasattr(
        preprocessing, "get_feature_names_out"
    ):

        print(
            "Cannot verify transformed feature order."
        )

        return None, None, None

    try:

        transformed_names = list(
            preprocessing.get_feature_names_out(
                predictors
            )
        )

    except (AttributeError, ValueError, TypeError):

        print(
            "Transformed feature names unavailable."
        )

        return None, None, None

    if transformed_names != predictors:

        print(
            "Preprocessing changes feature names or order."
        )

        print(
            "Exact per-feature analysis requires "
            "additional pipeline inspection."
        )

        return None, None, None

    require(
        list(estimator.classes_) == [0, 1],
        "Unexpected fitted class ordering.",
    )

    coefficients = estimator.coef_.ravel()

    require(
        len(coefficients) == len(predictors),
        "Fitted coefficient count mismatch.",
    )

    def transform(df):

        values = preprocessing.transform(
            df[predictors]
        )

        if hasattr(values, "toarray"):
            values = values.toarray()

        values = np.asarray(
            values, dtype=float
        )

        require(
            values.shape[1] == len(predictors),
            "Transformed feature count mismatch.",
        )

        require(
            np.isfinite(values).all(),
            "Non-finite transformed values.",
        )

        return values

    # Verify the fitted pipeline against stored
    # temporal probabilities before interpreting it.

    prediction_path = (
        LR_RESULTS
        / "logistic_regression_predictions_2026_Q1.csv"
    )

    saved = pd.read_csv(prediction_path)

    check = temporal.merge(
        saved[[
            "reference_control_key",
            "predicted_probability",
        ]],
        on="reference_control_key",
        validate="one_to_one",
    )

    require(
        len(check) == 103,
        "Incomplete temporal prediction verification.",
    )

    calculated = pipeline.predict_proba(
        check[predictors]
    )[:, 1]

    matches = np.isclose(
        calculated,
        check["predicted_probability"],
        rtol=1e-6,
        atol=1e-8,
    )

    if not matches.all():

        print(
            "Fitted model does not reproduce "
            "all saved temporal probabilities."
        )

        print(
            "Exact contribution analysis skipped."
        )

        return None, None, None

    print(
        "Temporal fitted probabilities: PASS"
    )

    z_dev = transform(matched_dev)
    z_test = transform(matched_test)

    # Exact additive changes in the fitted
    # Logistic Regression decision function.

    contributions = (
        z_test - z_dev
    ) * coefficients

    logits_dev = pipeline.decision_function(
        matched_dev[predictors]
    )

    logits_test = pipeline.decision_function(
        matched_test[predictors]
    )

    actual_change = logits_test - logits_dev

    require(
        np.allclose(
            contributions.sum(axis=1),
            actual_change,
            rtol=1e-6,
            atol=1e-8,
        ),
        "Logit decomposition verification failed.",
    )

    print(
        "Additive logit decomposition: PASS"
    )

    feature_records = []

    for j, feature in enumerate(predictors):

        values = contributions[:, j]

        feature_records.append({
            "feature": feature,
            "feature_category": feature_category(feature),
            "fitted_coefficient": coefficients[j],
            "mean_transformed_feature_change": (
                np.mean(z_test[:, j] - z_dev[:, j])
            ),
            "mean_logit_contribution": np.mean(values),
            "median_logit_contribution": np.median(values),
            "mean_absolute_logit_contribution": (
                np.mean(np.abs(values))
            ),
            "controls_negative_contribution": (
                int((values < 0).sum())
            ),
        })

    feature_summary = pd.DataFrame(
        feature_records
    ).sort_values(
        "mean_absolute_logit_contribution",
        ascending=False,
    )

    control_summary = matched_test[[
        KEY,
        "omop_drug",
        "omop_outcome",
        LABEL,
    ]].copy()

    control_summary["fitted_logit_2025"] = logits_dev

    control_summary["fitted_logit_2026_Q1"] = logits_test

    control_summary["logit_change"] = actual_change

    control_summary["fitted_probability_2025"] = (
        expit(logits_dev)
    )

    control_summary["fitted_probability_2026_Q1"] = (
        expit(logits_test)
    )

    control_summary["probability_change"] = (
        expit(logits_test) - expit(logits_dev)
    )

    control_summary["fitted_2025_is_in_sample"] = True

    detail = pd.DataFrame(
        contributions,
        columns=predictors,
    )

    detail.insert(
        0,
        KEY,
        matched_test[KEY].to_numpy(),
    )

    return (
        feature_summary,
        control_summary,
        detail,
    )


# ============================================================
# FALSE-NEGATIVE FEATURE ANALYSIS
# ============================================================

def false_negative_analysis(temporal, predictors):

    predictions = pd.read_csv(
        TABLES
        / "classification_control_predictions.csv",
        dtype={KEY: str},
    )

    predictions = predictions[
        (
            predictions["evaluation_group"]
            == "2026 Q1 Full"
        )
        & (
            predictions["method"]
            == "Logistic Regression"
        )
    ][[
        KEY,
        LABEL,
        "error_type",
        "predicted_probability",
    ]]

    df = temporal.merge(
        predictions,
        on=KEY,
        suffixes=("", "_prediction"),
        validate="one_to_one",
    )

    require(
        len(df) == 103,
        "Temporal error analysis coverage mismatch.",
    )

    require(
        (df[LABEL] == df[f"{LABEL}_prediction"]).all(),
        "Error analysis label mismatch.",
    )

    fn = df[df["error_type"] == "FN"]
    tp = df[df["error_type"] == "TP"]

    require(
        len(fn) == 60 and len(tp) == 15,
        "Unexpected Logistic Regression error counts.",
    )

    records = []

    for feature in predictors:

        fn_values = fn[feature]
        tp_values = tp[feature]

        records.append({
            "feature": feature,
            "feature_category": feature_category(feature),
            "false_negative_controls": len(fn),
            "true_positive_controls": len(tp),
            "false_negative_mean": fn_values.mean(),
            "true_positive_mean": tp_values.mean(),
            "false_negative_median": fn_values.median(),
            "true_positive_median": tp_values.median(),
            "fn_minus_tp_mean": (
                fn_values.mean() - tp_values.mean()
            ),
            "ks_statistic": ks_2samp(
                fn_values,
                tp_values,
            ).statistic,
        })

    return pd.DataFrame(records).sort_values(
        "ks_statistic",
        ascending=False,
    )


def matched_error_summary(control_summary):

    predictions = pd.read_csv(
        TABLES
        / "classification_control_predictions.csv",
        dtype={KEY: str},
    )

    predictions = predictions[
        (
            predictions["evaluation_group"]
            == "2026 Q1 Seen"
        )
        & (
            predictions["method"]
            == "Logistic Regression"
        )
    ][[KEY, "error_type"]]

    df = control_summary.merge(
        predictions,
        on=KEY,
        validate="one_to_one",
    )

    require(
        len(df) == 87,
        "Matched error coverage mismatch.",
    )

    summary = df.groupby(
        "error_type",
        as_index=False,
    ).agg(
        controls=(KEY, "size"),
        mean_logit_change=("logit_change", "mean"),
        median_logit_change=("logit_change", "median"),
        mean_probability_change=(
            "probability_change", "mean"
        ),
    )

    return df, summary


# ============================================================
# VISUALIZATIONS
# ============================================================

def plot_feature_shifts(shifts, population, slug):

    df = shifts[
        shifts["comparison_population"] == population
    ].dropna(
        subset=["standardized_mean_shift"]
    ).copy()

    df = df.sort_values(
        "standardized_mean_shift"
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    colors = [
        CATEGORY_COLORS[c]
        for c in df["feature_category"]
    ]

    ax.barh(
        df["feature"],
        df["standardized_mean_shift"],
        color=colors,
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_xlabel(
        "Mean change / 2025 standard deviation"
    )

    ax.set_title(
        f"Feature Distribution Shift\n{population}"
    )

    ax.grid(axis="x", alpha=0.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"18_feature_shift_{slug}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_category_stability(summary):

    categories = list(CATEGORY_COLORS)

    populations = [
        "Full Populations",
        "Matched Controls",
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(categories))

    width = 0.35

    for i, population in enumerate(populations):

        df = summary[
            summary["comparison_population"]
            == population
        ].set_index(
            "feature_category"
        ).reindex(categories)

        bars = ax.bar(
            x + (i - 0.5) * width,
            df["median_ks_statistic"],
            width,
            label=population,
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        categories,
        rotation=12,
    )

    ax.set_ylim(0, 1.15)

    ax.set_ylabel("Median KS statistic")

    ax.set_title(
        "Temporal Feature Stability by Category"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "19_feature_category_stability.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_rate_distributions(
    development,
    temporal,
):

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5)
    )

    for ax, feature in zip(
        axes, RATE_FEATURES
    ):

        ax.boxplot(
            [
                development[feature],
                temporal[feature],
            ],
            showfliers=False,
        )

        ax.set_xticks([1, 2])

        ax.set_xticklabels(
            ["2025", "2026 Q1"]
        )

        ax.set_title(
            feature.replace("_", " ")
        )

        ax.grid(axis="y", alpha=0.15)

    fig.suptitle(
        "Normalized Reporting Rate Distributions"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "20_normalized_reporting_rates.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_logit_contributions(summary):

    df = summary.sort_values(
        "mean_logit_contribution"
    )

    colors = [
        "#DC6666" if x < 0 else "#0D9488"
        for x in df["mean_logit_contribution"]
    ]

    fig, ax = plt.subplots(figsize=(12, 10))

    ax.barh(
        df["feature"],
        df["mean_logit_contribution"],
        color=colors,
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_xlabel(
        "Mean contribution to temporal logit change"
    )

    ax.set_title(
        "Logistic Regression: Exact Fitted "
        "Feature Contributions\n87 matched controls"
    )

    ax.grid(axis="x", alpha=0.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "21_lr_exact_logit_contributions.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_matched_probabilities(df):

    fig, ax = plt.subplots(figsize=(7, 7))

    for label, color, name in [
        (0, "#5279B8", "Negative control"),
        (1, "#D97706", "Positive control"),
    ]:

        subset = df[df[LABEL] == label]

        ax.scatter(
            subset["fitted_probability_2025"],
            subset["fitted_probability_2026_Q1"],
            color=color,
            label=name,
            alpha=0.75,
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
    )

    ax.axhline(
        0.5,
        linestyle=":",
        color="black",
    )

    ax.axvline(
        0.5,
        linestyle=":",
        color="black",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel(
        "2025 fitted probability (in-sample)"
    )

    ax.set_ylabel(
        "2026 Q1 fitted probability"
    )

    ax.set_title(
        "Matched-Control Probability Shift"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / "22_matched_probability_shift.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    header(
        "PHARMASIGNAL AI - EXPERIMENT 5C"
    )

    predictors = load_predictors()

    crosswalk = load_crosswalk()

    development = load_features(
        "2025",
        predictors,
        crosswalk,
    )

    temporal = load_features(
        "2026_Q1",
        predictors,
        crosswalk,
    )

    require(
        len(development) == 149,
        "Expected 149 development controls.",
    )

    require(
        len(temporal) == 103,
        "Expected 103 temporal controls.",
    )

    require(
        development[LABEL].sum() == 93,
        "Development class count mismatch.",
    )

    require(
        temporal[LABEL].sum() == 75,
        "Temporal class count mismatch.",
    )

    print("Predictors:", len(predictors))

    print("Development controls:", len(development))

    print("Temporal controls:", len(temporal))

    header("FULL POPULATION FEATURE SHIFTS")

    full_shifts = distribution_analysis(
        development,
        temporal,
        predictors,
        "Full Populations",
    )

    header("MATCHED-CONTROL FEATURE SHIFTS")

    matched_dev, matched_test, paired = (
        matched_control_analysis(
            development,
            temporal,
            predictors,
        )
    )

    matched_shifts = distribution_analysis(
        matched_dev,
        matched_test,
        predictors,
        "Matched Controls",
    )

    shifts = pd.concat(
        [full_shifts, matched_shifts],
        ignore_index=True,
    )

    require(
        len(shifts) == 52,
        "Unexpected feature shift record count.",
    )

    category_summary = summarize_categories(
        shifts
    )

    header("FEATURE CORRELATION ANALYSIS")

    correlations = correlation_analysis(
        development,
        temporal,
        predictors,
    )

    high_correlations = correlations[
        correlations["high_correlation_2025"]
        | correlations["high_correlation_2026_Q1"]
    ]

    header("COEFFICIENT DIAGNOSTICS")

    coefficient_proxy = (
        load_coefficient_diagnostics(predictors)
    )

    header("FALSE-NEGATIVE FEATURE ANALYSIS")

    fn_analysis = false_negative_analysis(
        temporal,
        predictors,
    )

    save(
        shifts,
        "feature_shift_all_populations.csv",
    )

    save(
        paired,
        "matched_control_feature_changes.csv",
    )

    save(
        category_summary,
        "feature_category_stability.csv",
    )

    save(
        correlations,
        "feature_correlation_comparison.csv",
    )

    save(
        high_correlations,
        "highly_correlated_features.csv",
    )

    save(
        coefficient_proxy,
        "lr_feature_shift_coefficient_proxy.csv",
    )

    save(
        fn_analysis,
        "lr_false_negative_feature_comparison.csv",
    )

    plot_feature_shifts(
        shifts,
        "Full Populations",
        "full",
    )

    plot_feature_shifts(
        shifts,
        "Matched Controls",
        "matched",
    )

    plot_category_stability(
        category_summary
    )

    plot_rate_distributions(
        development,
        temporal,
    )

    feature_summary, control_summary, detail = (
        fitted_model_analysis(
            matched_dev,
            matched_test,
            temporal,
            predictors,
        )
    )

    exact_analysis_completed = (
        feature_summary is not None
    )

    if exact_analysis_completed:

        control_summary, error_summary = (
            matched_error_summary(
                control_summary
            )
        )

        save(
            feature_summary,
            "lr_exact_feature_logit_contributions.csv",
        )

        save(
            control_summary,
            "lr_matched_control_probability_shift.csv",
        )

        save(
            detail,
            "lr_control_level_logit_contributions.csv",
        )

        save(
            error_summary,
            "lr_matched_error_score_changes.csv",
        )

        plot_logit_contributions(
            feature_summary
        )

        plot_matched_probabilities(
            control_summary
        )

        header("LARGEST EXACT LOGIT CONTRIBUTIONS")

        print(
            feature_summary[[
                "feature",
                "fitted_coefficient",
                "mean_logit_contribution",
                "mean_absolute_logit_contribution",
            ]].head(10).to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        header("MATCHED ERROR SCORE CHANGES")

        print(
            error_summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    header("LARGEST FULL POPULATION SHIFTS")

    print(
        full_shifts[[
            "feature",
            "feature_category",
            "mean_2025",
            "mean_2026_Q1",
            "standardized_mean_shift",
            "ks_statistic",
        ]].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("LARGEST MATCHED-CONTROL SHIFTS")

    print(
        matched_shifts[[
            "feature",
            "feature_category",
            "standardized_mean_shift",
            "ks_statistic",
        ]].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("FEATURE CATEGORY STABILITY")

    print(
        category_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("HIGHLY CORRELATED FEATURES")

    print(
        high_correlations[[
            "feature_a",
            "feature_b",
            "pearson_2025",
            "pearson_2026_Q1",
        ]].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("FALSE NEGATIVE VS TRUE POSITIVE FEATURES")

    print(
        fn_analysis[[
            "feature",
            "false_negative_mean",
            "true_positive_mean",
            "ks_statistic",
        ]].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("EXPERIMENT 5C SUMMARY")

    print("Predictors:", len(predictors))

    print("Feature shift records:", len(shifts))

    print("Matched controls:", len(matched_dev))

    print("Correlation pairs:", len(correlations))

    print(
        "Highly correlated pairs:",
        len(high_correlations),
    )

    print(
        "Exact fitted contribution analysis:",
        "PASS" if exact_analysis_completed
        else "SKIPPED - pipeline inspection required",
    )

    print("No models retrained.")
    print("No features removed.")
    print("No thresholds changed.")
    print("Original datasets preserved.")

    print(
        "Feature shift and error comparisons "
        "are descriptive, not causal."
    )

    print(f"\nTables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
