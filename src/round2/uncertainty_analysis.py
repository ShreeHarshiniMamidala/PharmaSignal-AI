
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ROUND2 = ROOT / "results" / "round2"
TABLES = ROUND2 / "tables"
FIGURES = ROUND2 / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

INPUT_FILE = (
    TABLES / "final_aligned_ranked_controls.csv"
)

KEY = "canonical_control_key"
LABEL = "groundTruth"

N_BOOTSTRAP = 5000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

GROUPS = {
    "2025 Development": (149, 93),
    "2026 Q1 Full": (103, 75),
    "2026 Q1 Seen": (87, 70),
    "2026 Q1 Unseen": (16, 5),
}

ML_METHODS = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
]

TRADITIONAL_METHODS = [
    "ROR",
    "PRR",
    "IC",
]

STRATEGIES = [
    "ML_Existing",
    "A_Original_Maximum",
    "C_Outcome_Level",
]

METHOD_ORDER = [
    ("ML_Existing", method)
    for method in ML_METHODS
] + [
    (strategy, method)
    for strategy in STRATEGIES[1:]
    for method in TRADITIONAL_METHODS
]

STRATEGY_NAMES = {
    "ML_Existing": "ML",
    "A_Original_Maximum": "Original",
    "C_Outcome_Level": "Outcome-level",
}

COLORS = {
    "ML_Existing": "#0D9488",
    "A_Original_Maximum": "#94A3B8",
    "C_Outcome_Level": "#5279B8",
}


# ============================================================
# HELPERS
# ============================================================

def header(title):

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def save_table(df, filename):

    path = TABLES / filename

    df.to_csv(path, index=False)

    print(f"Saved: {path}")


def confidence_interval(values):

    alpha = 1 - CONFIDENCE_LEVEL

    lower = np.quantile(
        values,
        alpha / 2,
    )

    upper = np.quantile(
        values,
        1 - alpha / 2,
    )

    return float(lower), float(upper)


def method_name(strategy, method):

    if strategy == "ML_Existing":
        return method

    return (
        f"{method} - "
        f"{STRATEGY_NAMES[strategy]}"
    )


# ============================================================
# LOAD CONSOLIDATED RESULTS
# ============================================================

def load_data():

    header("LOADING CONSOLIDATED RANKING DATA")

    df = pd.read_csv(
        INPUT_FILE,
        dtype={KEY: str},
    )

    required_columns = [
        KEY,
        LABEL,
        "score",
        "evaluation_group",
        "comparison_population",
        "strategy",
        "method",
    ]

    require(
        set(required_columns).issubset(df.columns),
        "Missing required columns.",
    )

    df = df[
        (
            df["comparison_population"]
            == "Common_Full_Coverage"
        )
        & df["strategy"].isin(STRATEGIES)
    ].copy()

    require(
        df[LABEL].isin([0, 1]).all(),
        "Invalid ground-truth labels.",
    )

    require(
        df[KEY].notna().all(),
        "Missing canonical control keys.",
    )

    df["score"] = pd.to_numeric(
        df["score"],
        errors="raise",
    )

    require(
        np.isfinite(df["score"]).all(),
        "Non-finite scores detected.",
    )

    print(f"Loaded ranking rows: {len(df)}")

    return df


# ============================================================
# ALIGN IDENTICAL CONTROLS
# ============================================================

def align_group(df, group):

    subset = df[
        df["evaluation_group"] == group
    ].copy()

    reference = subset[
        (
            subset["strategy"]
            == "ML_Existing"
        )
        & (
            subset["method"]
            == "Logistic Regression"
        )
    ][[KEY, LABEL]].copy()

    require(
        not reference[KEY].duplicated().any(),
        f"Duplicate reference controls: {group}",
    )

    reference = reference.sort_values(
        KEY
    ).reset_index(drop=True)

    expected_n, expected_positive = GROUPS[group]

    require(
        len(reference) == expected_n,
        f"Unexpected control count: {group}",
    )

    require(
        int(reference[LABEL].sum())
        == expected_positive,
        f"Unexpected positive count: {group}",
    )

    score_matrix = []

    for strategy, method in METHOD_ORDER:

        method_df = subset[
            (
                subset["strategy"] == strategy
            )
            & (
                subset["method"] == method
            )
        ][[KEY, LABEL, "score"]].copy()

        require(
            not method_df[KEY].duplicated().any(),
            f"Duplicate keys: {group} | {method}",
        )

        require(
            set(method_df[KEY])
            == set(reference[KEY]),
            f"Control mismatch: "
            f"{group} | {strategy} | {method}",
        )

        aligned = reference.merge(
            method_df,
            on=KEY,
            suffixes=("_reference", "_method"),
            validate="one_to_one",
        )

        require(
            (
                aligned[f"{LABEL}_reference"]
                == aligned[f"{LABEL}_method"]
            ).all(),
            f"Label mismatch: {group} | {method}",
        )

        score_matrix.append(
            aligned["score"].to_numpy(dtype=float)
        )

    labels = reference[LABEL].to_numpy(dtype=int)

    scores = np.column_stack(score_matrix)

    print(
        f"{group}: "
        f"N={len(labels)}, "
        f"positive={labels.sum()}, "
        f"negative={len(labels) - labels.sum()}, "
        f"methods={scores.shape[1]}"
    )

    return reference, labels, scores


# ============================================================
# STRATIFIED PAIRED BOOTSTRAP
# ============================================================

def bootstrap_group(labels, scores, seed):

    rng = np.random.default_rng(seed)

    positive_indices = np.flatnonzero(
        labels == 1
    )

    negative_indices = np.flatnonzero(
        labels == 0
    )

    require(
        len(positive_indices) > 0
        and len(negative_indices) > 0,
        "Both classes are required.",
    )

    n_methods = scores.shape[1]

    auc_samples = np.empty(
        (N_BOOTSTRAP, n_methods),
        dtype=float,
    )

    ap_samples = np.empty(
        (N_BOOTSTRAP, n_methods),
        dtype=float,
    )

    for iteration in range(N_BOOTSTRAP):

        sampled_positive = rng.choice(
            positive_indices,
            size=len(positive_indices),
            replace=True,
        )

        sampled_negative = rng.choice(
            negative_indices,
            size=len(negative_indices),
            replace=True,
        )

        sampled_indices = np.concatenate([
            sampled_positive,
            sampled_negative,
        ])

        sampled_labels = labels[sampled_indices]

        # The same sampled controls are used
        # for every competing method.

        sampled_scores = scores[
            sampled_indices, :
        ]

        for j in range(n_methods):

            auc_samples[iteration, j] = (
                roc_auc_score(
                    sampled_labels,
                    sampled_scores[:, j],
                )
            )

            ap_samples[iteration, j] = (
                average_precision_score(
                    sampled_labels,
                    sampled_scores[:, j],
                )
            )

        if (iteration + 1) % 1000 == 0:

            print(
                f"Bootstrap progress: "
                f"{iteration + 1}/{N_BOOTSTRAP}"
            )

    return auc_samples, ap_samples


# ============================================================
# INDIVIDUAL METHOD CONFIDENCE INTERVALS
# ============================================================

def summarize_intervals(
    group,
    labels,
    scores,
    auc_samples,
    ap_samples,
):

    records = []

    n = len(labels)

    positives = int(labels.sum())

    prevalence = positives / n

    for j, (strategy, method) in enumerate(
        METHOD_ORDER
    ):

        point_auc = roc_auc_score(
            labels,
            scores[:, j],
        )

        point_ap = average_precision_score(
            labels,
            scores[:, j],
        )

        auc_lower, auc_upper = (
            confidence_interval(
                auc_samples[:, j]
            )
        )

        ap_lower, ap_upper = (
            confidence_interval(
                ap_samples[:, j]
            )
        )

        records.append({
            "evaluation_group": group,
            "strategy": strategy,
            "method": method,
            "total_controls": n,
            "positive_controls": positives,
            "negative_controls": n - positives,
            "positive_prevalence": prevalence,

            "auroc": point_auc,
            "auroc_ci_lower": auc_lower,
            "auroc_ci_upper": auc_upper,
            "auroc_ci_width": (
                auc_upper - auc_lower
            ),

            "average_precision": point_ap,
            "ap_ci_lower": ap_lower,
            "ap_ci_upper": ap_upper,
            "ap_ci_width": ap_upper - ap_lower,

            "random_auroc": 0.5,
            "pr_no_skill_reference": prevalence,

            "auroc_ci_above_random": (
                auc_lower > 0.5
            ),

            "ap_ci_above_prevalence": (
                ap_lower > prevalence
            ),

            "bootstrap_iterations": N_BOOTSTRAP,
            "confidence_level": CONFIDENCE_LEVEL,
            "small_sample_exploratory": (
                group == "2026 Q1 Unseen"
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# PAIRED METHOD COMPARISONS
# ============================================================

def comparison_pairs():

    pairs = []

    ml_indices = [
        i
        for i, (strategy, _) in enumerate(
            METHOD_ORDER
        )
        if strategy == "ML_Existing"
    ]

    traditional_indices = [
        i
        for i, (strategy, _) in enumerate(
            METHOD_ORDER
        )
        if strategy != "ML_Existing"
    ]

    # Every ML model versus every traditional
    # method under both aggregation strategies.

    for i in ml_indices:

        for j in traditional_indices:

            pairs.append((
                i,
                j,
                "ML_vs_Traditional",
            ))

    # ML versus ML comparisons.

    for i, j in combinations(ml_indices, 2):

        pairs.append((
            i,
            j,
            "ML_vs_ML",
        ))

    # Outcome-level versus original aggregation
    # for the same traditional measure.

    for method in TRADITIONAL_METHODS:

        i = METHOD_ORDER.index((
            "C_Outcome_Level",
            method,
        ))

        j = METHOD_ORDER.index((
            "A_Original_Maximum",
            method,
        ))

        pairs.append((
            i,
            j,
            "Outcome_Level_vs_Original",
        ))

    return pairs


def summarize_paired_comparisons(
    group,
    labels,
    scores,
    auc_samples,
    ap_samples,
):

    records = []

    for i, j, comparison_type in (
        comparison_pairs()
    ):

        strategy_a, method_a = METHOD_ORDER[i]

        strategy_b, method_b = METHOD_ORDER[j]

        metrics = [
            (
                "AUROC",
                roc_auc_score,
                auc_samples,
            ),
            (
                "Average Precision",
                average_precision_score,
                ap_samples,
            ),
        ]

        for metric, metric_function, samples in (
            metrics
        ):

            point_a = metric_function(
                labels,
                scores[:, i],
            )

            point_b = metric_function(
                labels,
                scores[:, j],
            )

            point_difference = point_a - point_b

            differences = (
                samples[:, i] - samples[:, j]
            )

            lower, upper = confidence_interval(
                differences
            )

            if lower > 0:

                interpretation = (
                    "Interval favors method A"
                )

            elif upper < 0:

                interpretation = (
                    "Interval favors method B"
                )

            else:

                interpretation = (
                    "Interval includes zero"
                )

            records.append({
                "evaluation_group": group,
                "comparison_type": comparison_type,
                "metric": metric,

                "strategy_a": strategy_a,
                "method_a": method_a,

                "strategy_b": strategy_b,
                "method_b": method_b,

                "total_controls": len(labels),

                "metric_a": point_a,
                "metric_b": point_b,

                "difference_a_minus_b": (
                    point_difference
                ),

                "difference_ci_lower": lower,
                "difference_ci_upper": upper,

                "bootstrap_fraction_a_greater_b": (
                    float(
                        np.mean(differences > 0)
                    )
                ),

                "bootstrap_fraction_equal": (
                    float(
                        np.mean(differences == 0)
                    )
                ),

                "ci_excludes_zero": (
                    lower > 0 or upper < 0
                ),

                "interpretation": interpretation,

                "bootstrap_iterations": N_BOOTSTRAP,

                "confidence_level": CONFIDENCE_LEVEL,

                "multiple_comparison_adjusted": False,

                "small_sample_exploratory": (
                    group == "2026 Q1 Unseen"
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# VERIFY POINT ESTIMATES
# ============================================================

def verify_point_estimates(intervals):

    header("VERIFYING EXPERIMENT 4 POINT ESTIMATES")

    previous = pd.read_csv(
        TABLES
        / "final_full_coverage_comparison.csv"
    )

    check = previous.merge(
        intervals,
        on=[
            "evaluation_group",
            "strategy",
            "method",
        ],
        suffixes=("_previous", "_current"),
        validate="one_to_one",
    )

    require(
        len(check) == len(previous)
        == len(intervals),
        "Point-estimate coverage mismatch.",
    )

    records = []

    for metric in [
        "auroc",
        "average_precision",
    ]:

        matches = np.isclose(
            check[f"{metric}_previous"],
            check[f"{metric}_current"],
            rtol=1e-7,
            atol=1e-9,
        )

        mismatches = int((~matches).sum())

        records.append({
            "metric": metric,
            "rows_checked": len(check),
            "mismatches": mismatches,
            "status": (
                "PASS"
                if mismatches == 0
                else "FAIL"
            ),
        })

        print(
            f"{metric}: "
            f"mismatches={mismatches}"
        )

    audit = pd.DataFrame(records)

    save_table(
        audit,
        "uncertainty_reproduction_audit.csv",
    )

    require(
        (audit["mismatches"] == 0).all(),
        "Previous point estimates not reproduced.",
    )


# ============================================================
# FOREST PLOTS: INDIVIDUAL METHOD INTERVALS
# ============================================================

def create_interval_figures(intervals):

    group_slugs = {
        "2025 Development": "2025",
        "2026 Q1 Full": "2026_Q1",
        "2026 Q1 Seen": "2026_Q1_seen",
        "2026 Q1 Unseen": "2026_Q1_unseen",
    }

    metrics = [
        (
            "auroc",
            "auroc_ci_lower",
            "auroc_ci_upper",
            "AUROC",
            "auroc",
        ),
        (
            "average_precision",
            "ap_ci_lower",
            "ap_ci_upper",
            "Average Precision",
            "ap",
        ),
    ]

    for group, slug in group_slugs.items():

        group_df = intervals[
            intervals["evaluation_group"] == group
        ].copy()

        for metric, low, high, title, metric_slug in (
            metrics
        ):

            df = group_df.sort_values(
                metric
            ).reset_index(drop=True)

            names = [
                method_name(strategy, method)
                for strategy, method in zip(
                    df["strategy"],
                    df["method"],
                )
            ]

            fig, ax = plt.subplots(
                figsize=(11, 6)
            )

            for i, row in df.iterrows():

                color = COLORS[row["strategy"]]

                ax.hlines(
                    y=i,
                    xmin=row[low],
                    xmax=row[high],
                    color=color,
                    linewidth=2.5,
                )

                ax.scatter(
                    row[metric],
                    i,
                    color=color,
                    s=55,
                    zorder=3,
                )

            baseline = (
                0.5
                if metric == "auroc"
                else df[
                    "positive_prevalence"
                ].iloc[0]
            )

            ax.axvline(
                baseline,
                linestyle="--",
                color="#64748B",
                label="No-skill reference",
            )

            ax.set_yticks(
                np.arange(len(df))
            )

            ax.set_yticklabels(names)

            ax.set_xlim(-0.02, 1.02)

            ax.set_xlabel(
                f"{title} with 95% bootstrap CI"
            )

            n = int(
                df["total_controls"].iloc[0]
            )

            ax.set_title(
                f"PharmaSignal AI - {group}\n"
                f"{title} uncertainty (N={n})"
            )

            ax.grid(
                axis="x",
                alpha=0.15,
            )

            ax.legend(loc="lower right")

            plt.tight_layout()

            path = (
                FIGURES
                / f"13_uncertainty_{metric_slug}_{slug}.png"
            )

            plt.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close()

            print(f"Saved: {path}")


# ============================================================
# FOREST PLOT: PAIRED DIFFERENCES
# ============================================================

def create_paired_figures(paired):

    groups = {
        "2025 Development": "2025",
        "2026 Q1 Full": "2026_Q1",
        "2026 Q1 Seen": "2026_Q1_seen",
        "2026 Q1 Unseen": "2026_Q1_unseen",
    }

    for group, slug in groups.items():

        df = paired[
            (
                paired["evaluation_group"]
                == group
            )
            & (
                paired["comparison_type"]
                == "ML_vs_Traditional"
            )
            & (
                paired["strategy_b"]
                == "C_Outcome_Level"
            )
            & (
                paired["metric"] == "AUROC"
            )
        ].copy()

        df = df.sort_values(
            "difference_a_minus_b"
        ).reset_index(drop=True)

        names = [
            f"{a} vs {b}"
            for a, b in zip(
                df["method_a"],
                df["method_b"],
            )
        ]

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        for i, row in df.iterrows():

            color = (
                "#0D9488"
                if row["difference_ci_lower"] > 0
                else "#D97706"
                if row["difference_ci_upper"] < 0
                else "#64748B"
            )

            ax.hlines(
                y=i,
                xmin=row["difference_ci_lower"],
                xmax=row["difference_ci_upper"],
                color=color,
                linewidth=2.5,
            )

            ax.scatter(
                row["difference_a_minus_b"],
                i,
                color=color,
                s=55,
                zorder=3,
            )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        ax.set_yticks(
            np.arange(len(df))
        )

        ax.set_yticklabels(names)

        ax.set_xlabel(
            "AUROC difference: ML minus traditional"
        )

        ax.set_title(
            f"Paired AUROC Comparison - {group}\n"
            "Outcome-level traditional baselines"
        )

        ax.grid(
            axis="x",
            alpha=0.15,
        )

        plt.tight_layout()

        path = (
            FIGURES
            / f"14_paired_auroc_difference_{slug}.png"
        )

        plt.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print(f"Saved: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    header(
        "PHARMASIGNAL AI - EXPERIMENT 5A"
    )

    print(
        f"Bootstrap iterations: {N_BOOTSTRAP}"
    )

    print(
        f"Random seed: {RANDOM_SEED}"
    )

    print(
        f"Confidence level: {CONFIDENCE_LEVEL}"
    )

    df = load_data()

    all_intervals = []
    all_paired = []

    for group_index, group in enumerate(GROUPS):

        header(f"BOOTSTRAP ANALYSIS: {group}")

        reference, labels, scores = (
            align_group(df, group)
        )

        auc_samples, ap_samples = (
            bootstrap_group(
                labels,
                scores,
                RANDOM_SEED + group_index,
            )
        )

        intervals = summarize_intervals(
            group,
            labels,
            scores,
            auc_samples,
            ap_samples,
        )

        paired = summarize_paired_comparisons(
            group,
            labels,
            scores,
            auc_samples,
            ap_samples,
        )

        all_intervals.append(intervals)

        all_paired.append(paired)

    intervals = pd.concat(
        all_intervals,
        ignore_index=True,
    )

    paired = pd.concat(
        all_paired,
        ignore_index=True,
    )

    require(
        len(intervals) == 36,
        "Unexpected confidence interval row count.",
    )

    require(
        len(paired) == 192,
        "Unexpected paired comparison row count.",
    )

    verify_point_estimates(intervals)

    save_table(
        intervals,
        "bootstrap_confidence_intervals.csv",
    )

    save_table(
        paired,
        "paired_bootstrap_comparisons.csv",
    )

    ml_vs_outcome = paired[
        (
            paired["comparison_type"]
            == "ML_vs_Traditional"
        )
        & (
            paired["strategy_b"]
            == "C_Outcome_Level"
        )
    ].copy()

    save_table(
        ml_vs_outcome,
        "paired_ml_vs_outcome_level.csv",
    )

    temporal = intervals[
        intervals["evaluation_group"]
        == "2026 Q1 Full"
    ].copy()

    save_table(
        temporal,
        "temporal_uncertainty_summary.csv",
    )

    unseen = intervals[
        intervals["evaluation_group"]
        == "2026 Q1 Unseen"
    ].copy()

    save_table(
        unseen,
        "unseen_uncertainty_summary.csv",
    )

    create_interval_figures(intervals)

    create_paired_figures(paired)

    columns = [
        "strategy",
        "method",
        "auroc",
        "auroc_ci_lower",
        "auroc_ci_upper",
        "average_precision",
        "ap_ci_lower",
        "ap_ci_upper",
    ]

    for group in GROUPS:

        header(f"CONFIDENCE INTERVALS: {group}")

        subset = intervals[
            intervals["evaluation_group"] == group
        ].sort_values(
            "auroc",
            ascending=False,
        )

        print(
            subset[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    header(
        "TEMPORAL ML VS OUTCOME-LEVEL COMPARISONS"
    )

    temporal_pairs = ml_vs_outcome[
        (
            ml_vs_outcome["evaluation_group"]
            == "2026 Q1 Full"
        )
        & (
            ml_vs_outcome["metric"] == "AUROC"
        )
    ]

    print(
        temporal_pairs[[
            "method_a",
            "method_b",
            "difference_a_minus_b",
            "difference_ci_lower",
            "difference_ci_upper",
            "interpretation",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header(
        "UNSEEN ML VS OUTCOME-LEVEL COMPARISONS"
    )

    unseen_pairs = ml_vs_outcome[
        (
            ml_vs_outcome["evaluation_group"]
            == "2026 Q1 Unseen"
        )
        & (
            ml_vs_outcome["metric"] == "AUROC"
        )
    ]

    print(
        unseen_pairs[[
            "method_a",
            "method_b",
            "difference_a_minus_b",
            "difference_ci_lower",
            "difference_ci_upper",
            "interpretation",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("EXPERIMENT 5A COMPLETED SUCCESSFULLY")

    print(
        "Confidence interval rows:",
        len(intervals),
    )

    print(
        "Paired comparison rows:",
        len(paired),
    )

    print(
        "Bootstrap iterations per group:",
        N_BOOTSTRAP,
    )

    print(
        "Total evaluation groups:",
        len(GROUPS),
    )

    print(
        "Previous point estimates verified."
    )

    print(
        "Original models and datasets unchanged."
    )

    print(
        "Intervals are conditional on fixed predictions."
    )

    print(
        "Pairwise intervals are exploratory "
        "and not adjusted for multiple comparisons."
    )

    print(
        "Unseen-control results require caution "
        "because of the small sample size."
    )

    print(f"\nTables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
