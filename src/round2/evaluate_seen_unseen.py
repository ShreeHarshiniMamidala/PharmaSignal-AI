
"""
PharmaSignal AI - Round 2
Experiment 2: Seen and Unseen Control Evaluation

Evaluates:
- Logistic Regression
- Random Forest
- Gradient Boosting
- ROR
- PRR
- IC

Uses existing predictions and canonical OMOP mappings.
No model retraining is performed.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results"

ALIGNED_DIR = RESULTS / "top_k_ranking_aligned"
RANKED_DIR = ALIGNED_DIR / "ranked_controls"

OUTPUT_DIR = RESULTS / "round2"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CROSSWALK_FILE = (
    ALIGNED_DIR / "diagnostics"
    / "omop_control_crosswalk.csv"
)

OVERLAP_FILE = (
    TABLE_DIR / "temporal_controls_with_overlap.csv"
)

TRAIN_FILE = (
    ROOT / "data" / "processed" / "ml"
    / "ml_features_2025.csv"
)

KEY = "canonical_control_key"
LABEL = "groundTruth"

METHODS = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
    "ROR": "ror",
    "PRR": "prr",
    "IC": "ic"
}

GROUPS = [
    "2025 Development",
    "2026 Q1 Full",
    "2026 Q1 Seen",
    "2026 Q1 Unseen"
]

EXPECTED_COUNTS = {
    "2025 Development": (149, 93, 56),
    "2026 Q1 Full": (103, 75, 28),
    "2026 Q1 Seen": (87, 70, 17),
    "2026 Q1 Unseen": (16, 5, 11)
}

K_VALUES = [1, 3, 5, 10, 20, 50]


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def header(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def norm_text(value):

    value = str(value).strip().upper()

    value = re.sub(
        r"[^A-Z0-9]+",
        " ",
        value
    )

    return " ".join(value.split())


def normalize_ml_key(value):

    value = str(value)

    if "||" not in value:
        raise ValueError(
            f"Invalid ML control key: {value}"
        )

    drug, outcome = value.split("||", 1)

    return (
        norm_text(drug)
        + " || "
        + norm_text(outcome)
    )


def validate_labels(df, name):

    df[LABEL] = pd.to_numeric(
        df[LABEL],
        errors="raise"
    )

    require(
        df[LABEL].isin([0, 1]).all(),
        f"{name}: invalid ground-truth labels"
    )

    df[LABEL] = df[LABEL].astype(int)

    return df


# =====================================================
# 3. LOAD AND VALIDATE CROSSWALK
# =====================================================

header("LOADING OMOP CONTROL CROSSWALK")

crosswalk = pd.read_csv(
    CROSSWALK_FILE,
    dtype={KEY: str}
)

crosswalk = validate_labels(
    crosswalk,
    "OMOP crosswalk"
)

for column in [KEY, "ml_control_key_norm"]:

    require(
        crosswalk[column].notna().all(),
        f"Missing values in crosswalk: {column}"
    )

    require(
        not crosswalk[column].duplicated().any(),
        f"Duplicate crosswalk values: {column}"
    )

print(f"OMOP crosswalk controls: {len(crosswalk)}")

lookup = crosswalk[
    [
        KEY,
        "ml_control_key_norm",
        LABEL
    ]
].copy()


# =====================================================
# 4. MAP ML CONTROLS TO CANONICAL OMOP IDS
# =====================================================

def map_reference_controls(df, name):

    df = df.copy()

    df = validate_labels(df, name)

    require(
        df["reference_control_key"].notna().all(),
        f"{name}: missing ML control keys"
    )

    df["ml_control_key_norm"] = (
        df["reference_control_key"]
        .map(normalize_ml_key)
    )

    require(
        not df["ml_control_key_norm"].duplicated().any(),
        f"{name}: duplicate normalized ML keys"
    )

    df = df.rename(
        columns={LABEL: "file_groundTruth"}
    )

    merged = df.merge(
        lookup,
        on="ml_control_key_norm",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = merged[
        merged["_merge"] != "both"
    ]

    if not unmatched.empty:

        unmatched.to_csv(
            TABLE_DIR / f"{name}_unmatched_controls.csv",
            index=False
        )

        raise ValueError(
            f"{name}: {len(unmatched)} unmatched controls"
        )

    require(
        (
            merged["file_groundTruth"]
            == merged[LABEL]
        ).all(),
        f"{name}: ground-truth disagreement"
    )

    return merged.drop(
        columns=["_merge", "file_groundTruth"]
    )


header("MAPPING DEVELOPMENT AND TEMPORAL CONTROLS")

train = pd.read_csv(
    TRAIN_FILE,
    usecols=["reference_control_key", LABEL]
)

temporal = pd.read_csv(OVERLAP_FILE)

train = map_reference_controls(
    train,
    "development"
)

temporal = map_reference_controls(
    temporal,
    "temporal"
)

train_keys = set(train[KEY])

temporal["canonical_seen_in_2025"] = (
    temporal[KEY].isin(train_keys)
)

# Independently verify the Experiment 1 seen/unseen flags.

original_seen = (
    temporal["seen_in_2025"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": True, "false": False})
)

require(
    original_seen.notna().all(),
    "Invalid seen_in_2025 values"
)

require(
    (
        original_seen
        == temporal["canonical_seen_in_2025"]
    ).all(),
    "Canonical overlap differs from Experiment 1"
)

seen = temporal[
    temporal["canonical_seen_in_2025"]
].copy()

unseen = temporal[
    ~temporal["canonical_seen_in_2025"]
].copy()

group_frames = {
    "2025 Development": train,
    "2026 Q1 Full": temporal,
    "2026 Q1 Seen": seen,
    "2026 Q1 Unseen": unseen
}

for group, frame in group_frames.items():

    n = len(frame)
    p = int(frame[LABEL].sum())
    neg = n - p

    require(
        (n, p, neg) == EXPECTED_COUNTS[group],
        f"Unexpected control distribution: {group}"
    )

    print(
        f"{group}: "
        f"N={n}, Positive={p}, Negative={neg}"
    )

temporal.to_csv(
    TABLE_DIR / "canonical_temporal_controls.csv",
    index=False
)


# =====================================================
# 5. LOAD EXISTING ALIGNED RANKING FILES
# =====================================================

def load_ranked_file(dataset, method, slug):

    path = (
        RANKED_DIR / dataset
        / f"{slug}_ranked_controls.csv"
    )

    df = pd.read_csv(
        path,
        dtype={KEY: str}
    )

    df = validate_labels(
        df,
        f"{dataset} {method}"
    )

    require(
        df[KEY].notna().all(),
        f"{method}: missing canonical identifiers"
    )

    require(
        not df[KEY].duplicated().any(),
        f"{method}: duplicate canonical identifiers"
    )

    df["score"] = pd.to_numeric(
        df["score"],
        errors="raise"
    )

    require(
        np.isfinite(df["score"]).all(),
        f"{method}: missing or non-finite scores"
    )

    require(
        df["method"].eq(method).all(),
        f"Incorrect method metadata: {path}"
    )

    require(
        df["dataset"].astype(str).eq(dataset).all(),
        f"Incorrect dataset metadata: {path}"
    )

    if method in [
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"
    ]:

        require(
            df["score"].between(0, 1).all(),
            f"{method}: probabilities outside [0, 1]"
        )

    return df


# =====================================================
# 6. VERIFY IDENTICAL EVALUATION UNIVERSE
# =====================================================

def validate_universe(df, reference, name):

    actual = set(df[KEY])
    expected = set(reference[KEY])

    missing = expected - actual
    extra = actual - expected

    if missing or extra:

        diagnostic = pd.DataFrame(
            [
                {
                    KEY: key,
                    "issue": "missing"
                }
                for key in sorted(missing)
            ]
            +
            [
                {
                    KEY: key,
                    "issue": "extra"
                }
                for key in sorted(extra)
            ]
        )

        diagnostic.to_csv(
            TABLE_DIR / f"{name}_universe_mismatch.csv",
            index=False
        )

        raise ValueError(
            f"{name}: "
            f"{len(missing)} missing controls, "
            f"{len(extra)} extra controls"
        )

    merged = df[[KEY, LABEL]].merge(
        reference[[KEY, LABEL]],
        on=KEY,
        validate="one_to_one",
        suffixes=("_method", "_reference")
    )

    require(
        (
            merged[f"{LABEL}_method"]
            == merged[f"{LABEL}_reference"]
        ).all(),
        f"{name}: ground-truth mismatch"
    )


header("VALIDATING ALL SIX METHODS")

method_frames = {}

for dataset in ["2025", "2026_Q1"]:

    reference = (
        train if dataset == "2025"
        else temporal
    )

    for method, slug in METHODS.items():

        df = load_ranked_file(
            dataset,
            method,
            slug
        )

        validate_universe(
            df,
            reference,
            f"{dataset}_{slug}"
        )

        method_frames[(dataset, method)] = df

        print(
            f"PASS: {dataset} | "
            f"{method} | {len(df)} controls"
        )


# =====================================================
# 7. EVALUATE AUROC AND AVERAGE PRECISION
# =====================================================

def evaluate_ranking(df, method, group):

    y = df[LABEL].to_numpy()
    scores = df["score"].to_numpy()

    n = len(df)
    positives = int(y.sum())
    negatives = n - positives

    prevalence = positives / n

    both_classes = (
        positives > 0 and negatives > 0
    )

    auroc = (
        roc_auc_score(y, scores)
        if both_classes else np.nan
    )

    ap = (
        average_precision_score(y, scores)
        if both_classes else np.nan
    )

    return {
        "evaluation_group": group,
        "method": method,
        "total_controls": n,
        "positive_controls": positives,
        "negative_controls": negatives,
        "positive_prevalence": prevalence,
        "auroc": auroc,
        "random_auroc": 0.5,
        "auroc_gain_over_random": auroc - 0.5,
        "average_precision": ap,
        "pr_no_skill_reference": prevalence,
        "ap_gain_over_prevalence": ap - prevalence,
        "ap_to_prevalence_ratio": (
            ap / prevalence
            if prevalence > 0 else np.nan
        ),
        "unique_scores": df["score"].nunique()
    }


# =====================================================
# 8. TOP-K AND TIE SENSITIVITY
# =====================================================

def evaluate_top_k(df, method, group):

    ranked = df.sort_values(
        ["score", KEY],
        ascending=[False, True],
        kind="mergesort"
    ).reset_index(drop=True)

    n = len(ranked)
    positives = int(ranked[LABEL].sum())

    prevalence = positives / n

    rows = []

    for k in K_VALUES:

        if k > n:
            continue

        top = ranked.head(k)

        hits = int(top[LABEL].sum())

        precision = hits / k

        recall = (
            hits / positives
            if positives > 0 else np.nan
        )

        max_precision = min(
            positives,
            k
        ) / k

        # Identify the score at the Top-K boundary.

        cutoff = ranked.iloc[k - 1]["score"]

        above = ranked[
            ranked["score"] > cutoff
        ]

        tied = ranked[
            ranked["score"] == cutoff
        ]

        slots = k - len(above)

        above_positives = int(
            above[LABEL].sum()
        )

        tied_positives = int(
            tied[LABEL].sum()
        )

        tied_negatives = (
            len(tied) - tied_positives
        )

        # Expected performance if tied controls
        # are ordered randomly.

        expected_tie_hits = (
            above_positives
            + slots * tied_positives / len(tied)
        )

        minimum_tie_hits = (
            above_positives
            + max(0, slots - tied_negatives)
        )

        maximum_tie_hits = (
            above_positives
            + min(slots, tied_positives)
        )

        rows.append({
            "evaluation_group": group,
            "method": method,
            "k": k,
            "total_controls": n,
            "total_positives": positives,
            "hits_at_k": hits,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "random_precision_at_k": prevalence,
            "random_recall_at_k": k / n,
            "expected_random_hits_at_k": k * prevalence,
            "precision_gain_over_random": (
                precision - prevalence
            ),
            "precision_lift_over_random": (
                precision / prevalence
                if prevalence > 0 else np.nan
            ),
            "maximum_possible_precision": max_precision,
            "boundary_score": cutoff,
            "boundary_tie_count": len(tied),
            "boundary_tie_slots": slots,
            "tie_crosses_cutoff": slots < len(tied),
            "tie_expected_precision": (
                expected_tie_hits / k
            ),
            "tie_min_precision": (
                minimum_tie_hits / k
            ),
            "tie_max_precision": (
                maximum_tie_hits / k
            )
        })

    return rows


# =====================================================
# 9. RUN ALL EVALUATIONS
# =====================================================

header("EVALUATING FULL, SEEN AND UNSEEN CONTROLS")

ranking_results = []
top_k_results = []
ranked_outputs = []

for group, reference in group_frames.items():

    dataset = (
        "2025"
        if group == "2025 Development"
        else "2026_Q1"
    )

    keys = set(reference[KEY])

    for method in METHODS:

        source = method_frames[(dataset, method)]

        subset = source[
            source[KEY].isin(keys)
        ].copy()

        validate_universe(
            subset,
            reference,
            f"{group}_{method}"
        )

        ranking_results.append(
            evaluate_ranking(
                subset,
                method,
                group
            )
        )

        top_k_results.extend(
            evaluate_top_k(
                subset,
                method,
                group
            )
        )

        subset = subset.sort_values(
            ["score", KEY],
            ascending=[False, True],
            kind="mergesort"
        ).reset_index(drop=True)

        subset["subset_rank"] = np.arange(
            1,
            len(subset) + 1
        )

        subset["evaluation_group"] = group

        ranked_outputs.append(subset)

ranking = pd.DataFrame(ranking_results)
top_k = pd.DataFrame(top_k_results)

all_ranked = pd.concat(
    ranked_outputs,
    ignore_index=True
)


# =====================================================
# 10. SAVE RESULTS
# =====================================================

ranking.to_csv(
    TABLE_DIR / "seen_unseen_ranking_metrics.csv",
    index=False
)

top_k.to_csv(
    TABLE_DIR / "seen_unseen_top_k_metrics.csv",
    index=False
)

all_ranked.to_csv(
    TABLE_DIR / "seen_unseen_ranked_controls.csv",
    index=False
)

precision_10 = top_k[
    top_k["k"] == 10
].copy()

precision_10.to_csv(
    TABLE_DIR / "precision_at_10_comparison.csv",
    index=False
)

ties = top_k[
    top_k["tie_crosses_cutoff"]
].copy()

ties.to_csv(
    TABLE_DIR / "top_k_tie_sensitivity.csv",
    index=False
)


# =====================================================
# 11. SEEN VS UNSEEN PERFORMANCE GAP
# =====================================================

seen_metrics = ranking[
    ranking["evaluation_group"] == "2026 Q1 Seen"
][
    ["method", "auroc", "average_precision"]
]

unseen_metrics = ranking[
    ranking["evaluation_group"] == "2026 Q1 Unseen"
][
    ["method", "auroc", "average_precision"]
]

gap = seen_metrics.merge(
    unseen_metrics,
    on="method",
    suffixes=("_seen", "_unseen"),
    validate="one_to_one"
)

gap["auroc_gap_seen_minus_unseen"] = (
    gap["auroc_seen"]
    - gap["auroc_unseen"]
)

gap["ap_gap_seen_minus_unseen"] = (
    gap["average_precision_seen"]
    - gap["average_precision_unseen"]
)

gap.to_csv(
    TABLE_DIR / "seen_unseen_performance_gap.csv",
    index=False
)


# =====================================================
# 12. PRINT RESULTS
# =====================================================

for group in GROUPS:

    header(group.upper())

    result = ranking[
        ranking["evaluation_group"] == group
    ]

    print(
        result[
            [
                "method",
                "total_controls",
                "auroc",
                "average_precision",
                "pr_no_skill_reference",
                "ap_gain_over_prevalence"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nPrecision@10 Comparison")

    p10 = precision_10[
        precision_10["evaluation_group"] == group
    ]

    print(
        p10[
            [
                "method",
                "hits_at_k",
                "precision_at_k",
                "random_precision_at_k",
                "precision_gain_over_random",
                "recall_at_k"
            ]
        ].round(4).to_string(index=False)
    )

header("SEEN VS UNSEEN PERFORMANCE GAP")

print(
    gap.round(4).to_string(index=False)
)

header("TOP-K TIE SENSITIVITY")

print(
    f"Number of evaluations with a tie "
    f"crossing the Top-K boundary: {len(ties)}"
)


# =====================================================
# 13. VISUALIZATION SETTINGS
# =====================================================

COLORS = {
    "Logistic Regression": "#2563EB",
    "Random Forest": "#0891B2",
    "Gradient Boosting": "#7C3AED",
    "ROR": "#D97706",
    "PRR": "#EA580C",
    "IC": "#64748B"
}

SHORT_NAMES = {
    "Logistic Regression": "LR",
    "Random Forest": "RF",
    "Gradient Boosting": "GB",
    "ROR": "ROR",
    "PRR": "PRR",
    "IC": "IC"
}


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================================
# 14. AUROC COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(GROUPS))
width = 0.12

for i, method in enumerate(METHODS):

    values = (
        ranking[ranking["method"] == method]
        .set_index("evaluation_group")
        .reindex(GROUPS)["auroc"]
    )

    ax.bar(
        x + (i - 2.5) * width,
        values,
        width,
        label=SHORT_NAMES[method],
        color=COLORS[method]
    )

ax.axhline(
    0.5,
    color="black",
    linestyle="--",
    label="Random AUROC"
)

ax.set_xticks(x)
ax.set_xticklabels(GROUPS)
ax.set_ylim(0, 1.08)
ax.set_ylabel("AUROC")

ax.set_title(
    "Discrimination Across Development and Temporal Groups",
    fontweight="bold"
)

ax.legend(ncol=4)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "04_seen_unseen_auroc.png"
)


# =====================================================
# 15. AVERAGE PRECISION COMPARISON
# =====================================================

fig, ax = plt.subplots(figsize=(13, 6))

for i, method in enumerate(METHODS):

    values = (
        ranking[ranking["method"] == method]
        .set_index("evaluation_group")
        .reindex(GROUPS)["average_precision"]
    )

    ax.bar(
        x + (i - 2.5) * width,
        values,
        width,
        label=SHORT_NAMES[method],
        color=COLORS[method]
    )

prevalence = [
    EXPECTED_COUNTS[g][1]
    / EXPECTED_COUNTS[g][0]
    for g in GROUPS
]

ax.scatter(
    x,
    prevalence,
    color="black",
    marker="D",
    s=65,
    zorder=5,
    label="Prevalence reference"
)

ax.set_xticks(x)
ax.set_xticklabels(GROUPS)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Average Precision")

ax.set_title(
    "Average Precision Relative to Class Prevalence",
    fontweight="bold"
)

ax.legend(ncol=4)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "05_seen_unseen_average_precision.png"
)


# =====================================================
# 16. PRECISION@10 GAIN OVER RANDOM
# =====================================================

fig, ax = plt.subplots(figsize=(13, 6))

for i, method in enumerate(METHODS):

    values = (
        precision_10[
            precision_10["method"] == method
        ]
        .set_index("evaluation_group")
        .reindex(GROUPS)[
            "precision_gain_over_random"
        ] * 100
    )

    ax.bar(
        x + (i - 2.5) * width,
        values,
        width,
        label=SHORT_NAMES[method],
        color=COLORS[method]
    )

ax.axhline(
    0,
    color="black",
    linewidth=1
)

ax.set_xticks(x)
ax.set_xticklabels(GROUPS)

ax.set_ylabel(
    "Gain over random (percentage points)"
)

ax.set_title(
    "Precision@10 Improvement Over Random Ranking",
    fontweight="bold"
)

ax.legend(ncol=3)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "06_precision_at_10_random_gain.png"
)


# =====================================================
# 17. UNSEEN TOP-K PERFORMANCE
# =====================================================

fig, ax = plt.subplots(figsize=(10, 6))

unseen_top_k = top_k[
    top_k["evaluation_group"] == "2026 Q1 Unseen"
]

for method in METHODS:

    subset = unseen_top_k[
        unseen_top_k["method"] == method
    ].sort_values("k")

    ax.plot(
        subset["k"],
        subset["precision_at_k"],
        marker="o",
        linewidth=2,
        label=SHORT_NAMES[method],
        color=COLORS[method]
    )

baseline = (
    unseen_top_k[unseen_top_k["method"] == "ROR"]
    .sort_values("k")
)

ax.axhline(
    5 / 16,
    color="black",
    linestyle="--",
    label="Random precision"
)

ax.plot(
    baseline["k"],
    baseline["maximum_possible_precision"],
    color="gray",
    linestyle=":",
    linewidth=2,
    label="Maximum possible precision"
)

ax.set_xticks([1, 3, 5, 10])
ax.set_ylim(0, 1.08)
ax.set_xlabel("K")
ax.set_ylabel("Precision@K")

ax.set_title(
    "Ranking Performance on Previously Unseen Controls",
    fontweight="bold"
)

ax.legend(ncol=2)

ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "07_unseen_top_k_performance.png"
)


# =====================================================
# 18. COMPLETION
# =====================================================

header("EXPERIMENT 2 COMPLETED SUCCESSFULLY")

print(f"Ranking evaluations: {len(ranking)}")
print(f"Top-K evaluations: {len(top_k)}")

print(f"\nTables saved to: {TABLE_DIR}")
print(f"Figures saved to: {FIGURE_DIR}")

print("\nAll six methods passed control-universe validation.")
print("No original datasets or models were modified.")

print(
    "\nNOTE: The unseen subset contains only "
    "16 controls and 5 positives. "
    "Results should be interpreted as exploratory."
)
