
from pathlib import Path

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

RANKINGS = (
    ROOT
    / "results"
    / "top_k_ranking_aligned"
    / "ranked_controls"
)

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

KEY = "canonical_control_key"
LABEL = "groundTruth"

PERIODS = ["2025", "2026_Q1"]
K_VALUES = [1, 3, 5, 10, 20, 50]

ML_METHODS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

TRADITIONAL_METHODS = {
    "ror": "ROR",
    "prr": "PRR",
    "ic": "IC",
}

STRATEGIES = {
    "A_Original_Maximum": "original_maximum_scores",
    "B_Support_Aware": "support_aware_scores",
    "C_Outcome_Level": "outcome_level_scores",
}

EXPECTED_GROUPS = {
    "2025 Development": (149, 93),
    "2026 Q1 Full": (103, 75),
    "2026 Q1 Seen": (87, 70),
    "2026 Q1 Unseen": (16, 5),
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


def validate_scores(df, name):

    require(
        not df[KEY].isna().any(),
        f"Missing canonical keys: {name}",
    )

    require(
        not df[KEY].duplicated().any(),
        f"Duplicate canonical keys: {name}",
    )

    require(
        df[LABEL].isin([0, 1]).all(),
        f"Invalid labels: {name}",
    )

    df = df.copy()

    df["score"] = pd.to_numeric(
        df["score"],
        errors="raise",
    )

    df["score"] = df["score"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


# ============================================================
# LOAD ALL METHOD-STRATEGY COMBINATIONS
# ============================================================

def load_scores(period):

    header(f"LOADING SCORES: {period}")

    score_tables = {}

    # Existing machine learning predictions

    for slug, method in ML_METHODS.items():

        path = (
            RANKINGS
            / period
            / f"{slug}_ranked_controls.csv"
        )

        df = pd.read_csv(
            path,
            dtype={KEY: str},
        )

        df = validate_scores(
            df[[KEY, LABEL, "score"]],
            method,
        )

        require(
            df["score"].notna().all(),
            f"Missing ML scores: {method}",
        )

        require(
            df["score"].between(0, 1).all(),
            f"Invalid ML probabilities: {method}",
        )

        score_tables[
            ("ML_Existing", method)
        ] = df

    # Traditional aggregation strategies

    for strategy, prefix in STRATEGIES.items():

        path = TABLES / f"{prefix}_{period}.csv"

        df = pd.read_csv(
            path,
            dtype={KEY: str},
        )

        for metric, method in (
            TRADITIONAL_METHODS.items()
        ):

            selected = df[
                [KEY, LABEL, metric]
            ].rename(
                columns={metric: "score"}
            )

            selected = validate_scores(
                selected,
                f"{strategy}: {method}",
            )

            score_tables[
                (strategy, method)
            ] = selected

    require(
        len(score_tables) == 12,
        "Expected 12 method-strategy combinations.",
    )

    reference = score_tables[
        ("ML_Existing", "Logistic Regression")
    ][[KEY, LABEL]].copy()

    expected_keys = set(reference[KEY])

    for (strategy, method), df in (
        score_tables.items()
    ):

        require(
            set(df[KEY]) == expected_keys,
            f"Control universe mismatch: "
            f"{strategy} | {method}",
        )

        check = reference.merge(
            df[[KEY, LABEL]],
            on=KEY,
            suffixes=("_ref", "_method"),
            validate="one_to_one",
        )

        require(
            (
                check[f"{LABEL}_ref"]
                == check[f"{LABEL}_method"]
            ).all(),
            f"Label mismatch: {strategy} | {method}",
        )

        print(
            f"{strategy:24s} "
            f"{method:22s} "
            f"valid={df['score'].notna().sum():3d}"
            f"/{len(df)}"
        )

    return reference, score_tables


# ============================================================
# BUILD EVALUATION GROUPS
# ============================================================

def build_groups(period, reference, train_keys):

    keys = set(reference[KEY])

    if period == "2025":

        groups = {
            "2025 Development": keys
        }

    else:

        groups = {
            "2026 Q1 Full": keys,
            "2026 Q1 Seen": keys & train_keys,
            "2026 Q1 Unseen": keys - train_keys,
        }

    for group, group_keys in groups.items():

        subset = reference[
            reference[KEY].isin(group_keys)
        ]

        n = len(subset)
        positives = int(subset[LABEL].sum())

        require(
            (n, positives) == EXPECTED_GROUPS[group],
            f"Unexpected population: {group}",
        )

        print(
            f"{group}: "
            f"N={n}, "
            f"positive={positives}, "
            f"negative={n - positives}"
        )

    return groups


# ============================================================
# DETERMINE COMPARABLE CONTROL POPULATIONS
# ============================================================

def get_evaluation_populations(
    group_keys,
    score_tables,
):

    # Original population, before filtering

    full_keys = set(group_keys)

    # Common population across every strategy,
    # including support-aware aggregation

    all_common = full_keys.copy()

    # Common population excluding support-aware
    # filtering. Expected to preserve full coverage.

    full_coverage_common = full_keys.copy()

    for (strategy, method), df in (
        score_tables.items()
    ):

        valid_keys = set(
            df.loc[
                df["score"].notna(),
                KEY,
            ]
        )

        all_common &= valid_keys

        if strategy != "B_Support_Aware":

            full_coverage_common &= valid_keys

    return {
        "Available_Controls": full_keys,
        "Common_All_Strategies": all_common,
        "Common_Full_Coverage": full_coverage_common,
    }


# ============================================================
# RANKING METRICS
# ============================================================

def evaluate_ranking(
    ranked,
    group,
    population,
    strategy,
    method,
    original_n,
):

    n = len(ranked)

    positives = int(ranked[LABEL].sum())
    negatives = n - positives

    prevalence = (
        positives / n
        if n else np.nan
    )

    auroc = np.nan
    ap = np.nan

    if positives > 0 and negatives > 0:

        auroc = roc_auc_score(
            ranked[LABEL],
            ranked["score"],
        )

        ap = average_precision_score(
            ranked[LABEL],
            ranked["score"],
        )

    return {
        "evaluation_group": group,
        "comparison_population": population,
        "strategy": strategy,
        "method": method,
        "original_controls": original_n,
        "evaluated_controls": n,
        "coverage": (
            n / original_n
            if original_n else np.nan
        ),
        "positive_controls": positives,
        "negative_controls": negatives,
        "positive_prevalence": prevalence,
        "auroc": auroc,
        "random_auroc": 0.5,
        "auroc_gain_over_random": auroc - 0.5,
        "average_precision": ap,
        "pr_no_skill_reference": prevalence,
        "ap_gain_over_prevalence": ap - prevalence,
        "unique_scores": ranked["score"].nunique(),
    }


# ============================================================
# TOP-K AND TIE SENSITIVITY
# ============================================================

def evaluate_top_k(
    ranked,
    group,
    population,
    strategy,
    method,
    original_n,
):

    records = []

    n = len(ranked)

    positives = int(ranked[LABEL].sum())

    prevalence = (
        positives / n
        if n else np.nan
    )

    for k in K_VALUES:

        if k > n:
            continue

        top = ranked.head(k)

        hits = int(top[LABEL].sum())

        precision = hits / k

        recall = (
            hits / positives
            if positives else np.nan
        )

        boundary = ranked.iloc[k - 1]["score"]

        above = ranked[
            ranked["score"] > boundary
        ]

        tied = ranked[
            ranked["score"] == boundary
        ]

        slots = k - len(above)

        above_hits = int(above[LABEL].sum())

        tied_hits = int(tied[LABEL].sum())

        tied_negatives = len(tied) - tied_hits

        expected_hits = (
            above_hits
            + slots * tied_hits / len(tied)
        )

        minimum_hits = (
            above_hits
            + max(0, slots - tied_negatives)
        )

        maximum_hits = (
            above_hits
            + min(slots, tied_hits)
        )

        records.append({
            "evaluation_group": group,
            "comparison_population": population,
            "strategy": strategy,
            "method": method,
            "k": k,
            "original_controls": original_n,
            "total_controls": n,
            "total_positives": positives,
            "coverage": n / original_n,
            "hits_at_k": hits,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "random_precision_at_k": prevalence,
            "random_recall_at_k": (
                k / n
                if positives else np.nan
            ),
            "expected_random_hits_at_k": (
                k * prevalence
            ),
            "precision_gain_over_random": (
                precision - prevalence
            ),
            "precision_lift_over_random": (
                precision / prevalence
                if prevalence > 0 else np.nan
            ),
            "maximum_possible_precision": (
                min(k, positives) / k
            ),
            "boundary_score": boundary,
            "boundary_tie_count": len(tied),
            "boundary_tie_slots": slots,
            "tie_crosses_cutoff": (
                len(tied) > slots
            ),
            "tie_expected_precision": (
                expected_hits / k
            ),
            "tie_min_precision": (
                minimum_hits / k
            ),
            "tie_max_precision": (
                maximum_hits / k
            ),
        })

    return records


# ============================================================
# EVALUATE ALL STRATEGIES
# ============================================================

def evaluate_period(
    period,
    reference,
    score_tables,
    train_keys,
):

    groups = build_groups(
        period,
        reference,
        train_keys,
    )

    ranking_records = []
    top_k_records = []
    ranked_outputs = []
    population_records = []

    for group, group_keys in groups.items():

        populations = get_evaluation_populations(
            group_keys,
            score_tables,
        )

        original_n = len(group_keys)

        for population, eligible_keys in (
            populations.items()
        ):

            population_reference = reference[
                reference[KEY].isin(eligible_keys)
            ]

            population_records.append({
                "evaluation_group": group,
                "comparison_population": population,
                "original_controls": original_n,
                "eligible_controls": len(eligible_keys),
                "positive_controls": int(
                    population_reference[LABEL].sum()
                ),
                "negative_controls": int(
                    len(population_reference)
                    - population_reference[LABEL].sum()
                ),
            })

            for (strategy, method), df in (
                score_tables.items()
            ):

                # Support-aware methods are not included
                # in the full-coverage comparison.

                if (
                    population == "Common_Full_Coverage"
                    and strategy == "B_Support_Aware"
                ):
                    continue

                ranked = df[
                    df[KEY].isin(eligible_keys)
                    & df["score"].notna()
                ].copy()

                ranked = ranked.sort_values(
                    ["score", KEY],
                    ascending=[False, True],
                    kind="mergesort",
                ).reset_index(drop=True)

                ranked["rank"] = (
                    np.arange(len(ranked)) + 1
                )

                ranking_records.append(
                    evaluate_ranking(
                        ranked,
                        group,
                        population,
                        strategy,
                        method,
                        original_n,
                    )
                )

                top_k_records.extend(
                    evaluate_top_k(
                        ranked,
                        group,
                        population,
                        strategy,
                        method,
                        original_n,
                    )
                )

                ranked["evaluation_group"] = group
                ranked["comparison_population"] = population
                ranked["strategy"] = strategy
                ranked["method"] = method

                ranked_outputs.append(ranked)

    return (
        pd.DataFrame(ranking_records),
        pd.DataFrame(top_k_records),
        pd.concat(ranked_outputs, ignore_index=True),
        pd.DataFrame(population_records),
    )


# ============================================================
# VERIFY ORIGINAL EXPERIMENT 2 RESULTS
# ============================================================

def verify_previous_top_k(top_k):

    header("VERIFYING PREVIOUS TOP-K RESULTS")

    previous = pd.read_csv(
        TABLES / "seen_unseen_top_k_metrics.csv"
    )

    current = top_k[
        (
            top_k["comparison_population"]
            == "Available_Controls"
        )
        & top_k["strategy"].isin([
            "ML_Existing",
            "A_Original_Maximum",
        ])
    ]

    join_columns = [
        "evaluation_group",
        "method",
        "k",
    ]

    check = previous.merge(
        current,
        on=join_columns,
        suffixes=("_previous", "_current"),
        validate="one_to_one",
    )

    require(
        len(check) == len(previous) == len(current),
        "Previous Top-K row coverage mismatch.",
    )

    metrics = [
        "total_controls",
        "total_positives",
        "hits_at_k",
        "precision_at_k",
        "recall_at_k",
        "random_precision_at_k",
        "random_recall_at_k",
        "tie_expected_precision",
        "tie_min_precision",
        "tie_max_precision",
    ]

    records = []

    for metric in metrics:

        matches = np.isclose(
            check[f"{metric}_previous"],
            check[f"{metric}_current"],
            rtol=1e-7,
            atol=1e-9,
            equal_nan=True,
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
            f"{metric:30s} "
            f"mismatches={mismatches}"
        )

    audit = pd.DataFrame(records)

    save_table(
        audit,
        "final_top_k_reproduction_audit.csv",
    )

    require(
        (audit["mismatches"] == 0).all(),
        "Previous Top-K results were not reproduced.",
    )

    print("\nPrevious Top-K results reproduced: PASS")


# ============================================================
# VERIFY EXPERIMENT 3 RANKING RESULTS
# ============================================================

def verify_previous_ranking(ranking):

    header("VERIFYING PREVIOUS RANKING RESULTS")

    group_map = {
        ("2025", "Full"): "2025 Development",
        ("2026_Q1", "Full"): "2026 Q1 Full",
        ("2026_Q1", "Seen"): "2026 Q1 Seen",
        ("2026_Q1", "Unseen"): "2026 Q1 Unseen",
    }

    sources = {
        "Available_Controls":
            "traditional_sensitivity_available_controls.csv",

        "Common_All_Strategies":
            "traditional_sensitivity_common_controls.csv",
    }

    records = []

    for population, filename in sources.items():

        previous = pd.read_csv(
            TABLES / filename,
            dtype={"dataset": str},
        )

        previous["evaluation_group"] = [
            group_map[(period, group)]
            for period, group in zip(
                previous["dataset"],
                previous["evaluation_group"],
            )
        ]

        current = ranking[
            ranking["comparison_population"]
            == population
        ]

        check = previous.merge(
            current,
            on=[
                "evaluation_group",
                "strategy",
                "method",
            ],
            suffixes=("_previous", "_current"),
            validate="one_to_one",
        )

        require(
            len(check) == len(previous) == len(current),
            f"Ranking coverage mismatch: {population}",
        )

        for metric in [
            "evaluated_controls",
            "coverage",
            "auroc",
            "average_precision",
        ]:

            matches = np.isclose(
                check[f"{metric}_previous"],
                check[f"{metric}_current"],
                rtol=1e-7,
                atol=1e-9,
                equal_nan=True,
            )

            mismatches = int((~matches).sum())

            records.append({
                "comparison_population": population,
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
                f"{population:25s} "
                f"{metric:20s} "
                f"mismatches={mismatches}"
            )

    audit = pd.DataFrame(records)

    save_table(
        audit,
        "final_ranking_reproduction_audit.csv",
    )

    require(
        (audit["mismatches"] == 0).all(),
        "Previous ranking results were not reproduced.",
    )


# ============================================================
# CREATE COMPACT FINAL COMPARISON
# ============================================================

def create_compact_comparison(ranking, top_k):

    precision10 = top_k[
        top_k["k"] == 10
    ][[
        "evaluation_group",
        "comparison_population",
        "strategy",
        "method",
        "hits_at_k",
        "precision_at_k",
        "recall_at_k",
        "random_precision_at_k",
        "precision_gain_over_random",
        "tie_expected_precision",
        "tie_min_precision",
        "tie_max_precision",
    ]]

    compact = ranking.merge(
        precision10,
        on=[
            "evaluation_group",
            "comparison_population",
            "strategy",
            "method",
        ],
        how="left",
        validate="one_to_one",
    )

    return compact


# ============================================================
# VISUALIZATION
# ============================================================

COLORS = {
    "ML_Existing": "#0D9488",
    "A_Original_Maximum": "#94A3B8",
    "B_Support_Aware": "#D97706",
    "C_Outcome_Level": "#5279B8",
}

SHORT_NAMES = {
    "ML_Existing": "ML",
    "A_Original_Maximum": "Original",
    "B_Support_Aware": "Support-aware",
    "C_Outcome_Level": "Outcome-level",
}


def display_name(row):

    if row["strategy"] == "ML_Existing":

        return row["method"]

    return (
        row["method"]
        + " — "
        + SHORT_NAMES[row["strategy"]]
    )


def create_auroc_figures(ranking):

    groups = {
        "2025 Development": "2025",
        "2026 Q1 Full": "2026_Q1",
        "2026 Q1 Seen": "2026_Q1_seen",
        "2026 Q1 Unseen": "2026_Q1_unseen",
    }

    for group, slug in groups.items():

        df = ranking[
            (
                ranking["comparison_population"]
                == "Common_Full_Coverage"
            )
            & (
                ranking["evaluation_group"]
                == group
            )
        ].dropna(subset=["auroc"]).copy()

        df["display_name"] = df.apply(
            display_name,
            axis=1,
        )

        df = df.sort_values("auroc")

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        bars = ax.barh(
            df["display_name"],
            df["auroc"],
            color=[
                COLORS[s]
                for s in df["strategy"]
            ],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
            fontsize=9,
        )

        ax.axvline(
            0.5,
            linestyle="--",
            color="#64748B",
            label="Random baseline",
        )

        ax.set_xlim(0, 1.08)
        ax.set_xlabel("AUROC")

        n = int(
            df["evaluated_controls"].iloc[0]
        )

        ax.set_title(
            f"PharmaSignal AI — {group}\n"
            f"Aligned comparison (N={n})"
        )

        ax.legend(loc="lower right")

        ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()

        plt.savefig(
            FIGURES / f"10_final_auroc_{slug}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def create_top_k_figures(top_k):

    groups = {
        "2025 Development": "2025",
        "2026 Q1 Full": "2026_Q1",
        "2026 Q1 Seen": "2026_Q1_seen",
        "2026 Q1 Unseen": "2026_Q1_unseen",
    }

    line_colors = {
        "Logistic Regression": "#2563EB",
        "Random Forest": "#0D9488",
        "Gradient Boosting": "#7C3AED",
        "ROR": "#DC2626",
        "PRR": "#D97706",
        "IC": "#64748B",
    }

    for group, slug in groups.items():

        df = top_k[
            (
                top_k["comparison_population"]
                == "Common_Full_Coverage"
            )
            & (
                top_k["evaluation_group"]
                == group
            )
            & top_k["strategy"].isin([
                "ML_Existing",
                "C_Outcome_Level",
            ])
        ].copy()

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for (strategy, method), subset in (
            df.groupby(["strategy", "method"])
        ):

            subset = subset.sort_values("k")

            ax.plot(
                subset["k"],
                subset["precision_at_k"],
                marker="o",
                linewidth=2,
                color=line_colors[method],
                linestyle=(
                    "-"
                    if strategy == "ML_Existing"
                    else "--"
                ),
                label=(
                    method
                    if strategy == "ML_Existing"
                    else f"{method} — Outcome-level"
                ),
            )

        baseline = df[
            ["k", "random_precision_at_k"]
        ].drop_duplicates().sort_values("k")

        ax.plot(
            baseline["k"],
            baseline["random_precision_at_k"],
            color="black",
            linestyle=":",
            linewidth=2,
            label="Expected random precision",
        )

        ceiling = df[
            ["k", "maximum_possible_precision"]
        ].drop_duplicates().sort_values("k")

        ax.plot(
            ceiling["k"],
            ceiling["maximum_possible_precision"],
            color="#94A3B8",
            linestyle="-.",
            label="Maximum possible precision",
        )

        ax.set_xticks(
            sorted(df["k"].unique())
        )

        ax.set_ylim(0, 1.05)

        ax.set_xlabel("K")
        ax.set_ylabel("Precision@K")

        ax.set_title(
            f"Top-K Signal Prioritization — {group}"
        )

        ax.legend(
            loc="best",
            fontsize=8,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES / f"11_final_top_k_{slug}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


def create_random_gain_figure(top_k):

    df = top_k[
        (
            top_k["comparison_population"]
            == "Common_Full_Coverage"
        )
        & (
            top_k["evaluation_group"]
            == "2026 Q1 Full"
        )
        & (top_k["k"] == 10)
    ].copy()

    df["display_name"] = df.apply(
        display_name,
        axis=1,
    )

    df["gain_pp"] = (
        df["precision_gain_over_random"] * 100
    )

    df = df.sort_values("gain_pp")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        df["display_name"],
        df["gain_pp"],
        color=[
            "#0D9488" if x >= 0 else "#D97706"
            for x in df["gain_pp"]
        ],
    )

    ax.bar_label(
        bars,
        fmt="%+.1f",
        padding=4,
        fontsize=9,
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.set_xlim(
        min(-10, df["gain_pp"].min() - 12),
        max(10, df["gain_pp"].max() + 12),
    )

    ax.set_xlabel(
        "Precision@10 gain over random "
        "(percentage points)"
    )

    ax.set_title(
        "Temporal Signal Prioritization\n"
        "Improvement Over Random Selection"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "12_final_random_gain.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    header(
        "PHARMASIGNAL AI — EXPERIMENT 4"
    )

    all_ranking = []
    all_top_k = []
    all_ranked = []
    all_populations = []

    train_keys = set()

    for period in PERIODS:

        reference, score_tables = load_scores(
            period
        )

        if period == "2025":

            train_keys = set(reference[KEY])

        ranking, top_k, ranked, populations = (
            evaluate_period(
                period,
                reference,
                score_tables,
                train_keys,
            )
        )

        all_ranking.append(ranking)
        all_top_k.append(top_k)
        all_ranked.append(ranked)
        all_populations.append(populations)

    ranking = pd.concat(
        all_ranking,
        ignore_index=True,
    )

    top_k = pd.concat(
        all_top_k,
        ignore_index=True,
    )

    ranked = pd.concat(
        all_ranked,
        ignore_index=True,
    )

    populations = pd.concat(
        all_populations,
        ignore_index=True,
    )

    # Verify earlier experiments before publishing
    # consolidated results.

    verify_previous_top_k(top_k)

    verify_previous_ranking(ranking)

    compact = create_compact_comparison(
        ranking,
        top_k,
    )

    # Consolidated result files

    save_table(
        ranking,
        "final_aligned_ranking_metrics.csv",
    )

    save_table(
        top_k,
        "final_aligned_top_k_metrics.csv",
    )

    save_table(
        ranked,
        "final_aligned_ranked_controls.csv",
    )

    save_table(
        populations,
        "final_aligned_population_summary.csv",
    )

    save_table(
        compact,
        "final_aligned_compact_comparison.csv",
    )

    save_table(
        top_k[top_k["tie_crosses_cutoff"]],
        "final_aligned_tie_sensitivity.csv",
    )

    # Full-coverage comparison, including original
    # and outcome-level traditional methods.

    full_coverage = compact[
        compact["comparison_population"]
        == "Common_Full_Coverage"
    ].copy()

    save_table(
        full_coverage,
        "final_full_coverage_comparison.csv",
    )

    # Common-control sensitivity analysis

    common_all = compact[
        compact["comparison_population"]
        == "Common_All_Strategies"
    ].copy()

    save_table(
        common_all,
        "final_common_control_sensitivity.csv",
    )

    # Dashboard-ready full-coverage Top-K results

    dashboard_top_k = top_k[
        (
            top_k["comparison_population"]
            == "Common_Full_Coverage"
        )
        & top_k["strategy"].isin([
            "ML_Existing",
            "C_Outcome_Level",
        ])
    ].copy()

    save_table(
        dashboard_top_k,
        "final_dashboard_top_k.csv",
    )

    # Figures

    create_auroc_figures(ranking)

    create_top_k_figures(top_k)

    create_random_gain_figure(top_k)

    # Print results

    columns = [
        "strategy",
        "method",
        "evaluated_controls",
        "auroc",
        "average_precision",
        "precision_at_k",
        "recall_at_k",
        "precision_gain_over_random",
    ]

    for group in EXPECTED_GROUPS:

        header(f"FINAL COMPARISON: {group}")

        df = full_coverage[
            full_coverage["evaluation_group"]
            == group
        ].sort_values(
            "auroc",
            ascending=False,
        )

        print(
            df[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    header("EVALUATION POPULATION SUMMARY")

    print(
        populations.to_string(index=False)
    )

    header("EXPERIMENT 4 COMPLETED SUCCESSFULLY")

    print(
        "Ranking metric rows:",
        len(ranking),
    )

    print(
        "Top-K metric rows:",
        len(top_k),
    )

    print(
        "Ranked control rows:",
        len(ranked),
    )

    print(
        "Boundary tie cases:",
        int(top_k["tie_crosses_cutoff"].sum()),
    )

    print("Previous Top-K results verified.")
    print("Previous ranking results verified.")
    print("All aggregation strategies preserved.")
    print("Original models and datasets unchanged.")

    print(f"\nTables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
