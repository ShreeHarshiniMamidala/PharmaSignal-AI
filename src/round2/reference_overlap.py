
"""
PharmaSignal AI - Round 2
Experiment 1: Reference Control Overlap and Prevalence

Objectives:
1. Verify reference control overlap.
2. Identify seen and unseen temporal controls.
3. Calculate positive and negative class distributions.
4. Establish expected random-ranking baselines.
5. Audit duplicate keys and inconsistent labels.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "ml"

OUTPUT_DIR = ROOT / "results" / "round2"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

KEY = "reference_control_key"
LABEL = "groundTruth"

COLUMNS = [
    KEY,
    "omop_drug",
    "omop_outcome",
    LABEL
]


# =====================================================
# 2. LOAD AND VALIDATE DATA
# =====================================================

def load_controls(path):

    df = pd.read_csv(path, usecols=COLUMNS)

    if df[KEY].isna().any():
        raise ValueError(f"Missing control keys in {path}")

    df[KEY] = (
        df[KEY]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if df[KEY].eq("").any():
        raise ValueError(f"Empty control keys in {path}")

    if not df[LABEL].isin([0, 1]).all():
        raise ValueError(f"Invalid ground truth in {path}")

    df[LABEL] = df[LABEL].astype(int)

    duplicates = df[df.duplicated(KEY, keep=False)]

    print(f"\nFile: {path.name}")
    print(f"Total rows: {len(df)}")
    print(f"Unique controls: {df[KEY].nunique()}")
    print(f"Duplicate-key rows: {len(duplicates)}")

    if not duplicates.empty:
        duplicates.to_csv(
            TABLE_DIR / f"duplicates_{path.stem}.csv",
            index=False
        )

        raise ValueError(
            f"Duplicate controls detected in {path.name}. "
            "Inspect duplicates before continuing."
        )

    return df


print("=" * 65)
print("PHARMASIGNAL AI - ROUND 2")
print("EXPERIMENT 1: REFERENCE OVERLAP")
print("=" * 65)

train = load_controls(
    DATA_DIR / "ml_features_2025.csv"
)

test = load_controls(
    DATA_DIR / "ml_features_2026_Q1.csv"
)


# =====================================================
# 3. CALCULATE CONTROL OVERLAP
# =====================================================

train_keys = set(train[KEY])
test_keys = set(test[KEY])

seen_keys = train_keys & test_keys
unseen_keys = test_keys - train_keys
train_only_keys = train_keys - test_keys

test["seen_in_2025"] = test[KEY].isin(train_keys)

seen = test[test["seen_in_2025"]].copy()
unseen = test[~test["seen_in_2025"]].copy()

train_only = train[
    train[KEY].isin(train_only_keys)
].copy()

overlap_fraction = len(seen_keys) / len(test_keys)

print("\n" + "=" * 65)
print("TEMPORAL CONTROL OVERLAP")
print("=" * 65)

print(f"2025 controls: {len(train_keys)}")
print(f"2026 Q1 controls: {len(test_keys)}")
print(f"Seen controls: {len(seen_keys)}")
print(f"Unseen controls: {len(unseen_keys)}")
print(f"2025-only controls: {len(train_only_keys)}")
print(f"Overlap percentage: {overlap_fraction:.2%}")
print(f"Unseen percentage: {1-overlap_fraction:.2%}")


# =====================================================
# 4. VERIFY GROUND-TRUTH CONSISTENCY
# =====================================================

matched = train[[KEY, LABEL]].merge(
    test[[KEY, LABEL]],
    on=KEY,
    how="inner",
    suffixes=("_2025", "_2026"),
    validate="one_to_one"
)

conflicts = matched[
    matched[f"{LABEL}_2025"] != matched[f"{LABEL}_2026"]
]

print("\nGround-truth conflicts:", len(conflicts))

conflicts.to_csv(
    TABLE_DIR / "ground_truth_conflicts.csv",
    index=False
)

if not conflicts.empty:
    raise ValueError(
        "Ground-truth conflicts detected. "
        "Resolve conflicts before evaluation."
    )


# =====================================================
# 5. CLASS DISTRIBUTION AND RANDOM BASELINES
# =====================================================

def summarize_group(name, df):

    total = len(df)
    positives = int((df[LABEL] == 1).sum())
    negatives = int((df[LABEL] == 0).sum())

    prevalence = positives / total if total else float("nan")

    both_classes = positives > 0 and negatives > 0

    k = 10

    return {
        "evaluation_group": name,
        "total_controls": total,
        "positive_controls": positives,
        "negative_controls": negatives,
        "positive_prevalence": prevalence,
        "negative_prevalence": (
            negatives / total if total else float("nan")
        ),
        "random_auroc": (
            0.5 if both_classes else float("nan")
        ),
        "pr_no_skill_reference": prevalence,
        "expected_random_precision_at_10": (
            prevalence if total >= k else float("nan")
        ),
        "expected_random_recall_at_10": (
            k / total
            if total >= k and positives > 0
            else float("nan")
        ),
        "expected_random_positives_at_10": (
            k * prevalence if total >= k else float("nan")
        )
    }


summary = pd.DataFrame([
    summarize_group("2025 Development", train),
    summarize_group("2026 Q1 Full", test),
    summarize_group("2026 Q1 Seen", seen),
    summarize_group("2026 Q1 Unseen", unseen),
    summarize_group("2025 Only", train_only)
])

print("\n" + "=" * 65)
print("CLASS DISTRIBUTION AND RANDOM BASELINES")
print("=" * 65)

print(summary.round(4).to_string(index=False))


# =====================================================
# 6. SAVE RESULTS
# =====================================================

overlap_summary = pd.DataFrame([{
    "controls_2025": len(train_keys),
    "controls_2026_Q1": len(test_keys),
    "seen_controls": len(seen_keys),
    "unseen_controls": len(unseen_keys),
    "train_only_controls": len(train_only_keys),
    "overlap_fraction": overlap_fraction,
    "unseen_fraction": 1 - overlap_fraction,
    "ground_truth_conflicts": len(conflicts)
}])

overlap_summary.to_csv(
    TABLE_DIR / "reference_overlap_summary.csv",
    index=False
)

summary.to_csv(
    TABLE_DIR / "class_prevalence_random_baselines.csv",
    index=False
)

test.to_csv(
    TABLE_DIR / "temporal_controls_with_overlap.csv",
    index=False
)

seen.to_csv(
    TABLE_DIR / "seen_controls_2026_Q1.csv",
    index=False
)

unseen.to_csv(
    TABLE_DIR / "unseen_controls_2026_Q1.csv",
    index=False
)

train_only.to_csv(
    TABLE_DIR / "train_only_controls_2025.csv",
    index=False
)


# =====================================================
# 7. VISUALIZATION - TEMPORAL OVERLAP
# =====================================================

plt.figure(figsize=(8, 6))

plt.pie(
    [len(seen), len(unseen)],
    labels=["Seen Controls", "Unseen Controls"],
    autopct="%1.2f%%",
    startangle=90,
    colors=["#2563EB", "#14B8A6"],
    wedgeprops={
        "width": 0.38,
        "edgecolor": "white"
    },
    textprops={"fontsize": 12}
)

plt.text(
    0, 0.05,
    str(len(test)),
    ha="center",
    fontsize=26,
    fontweight="bold"
)

plt.text(
    0, -0.13,
    "Test Controls",
    ha="center",
    fontsize=11
)

plt.title(
    "Temporal Reference Control Overlap",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_temporal_control_overlap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 8. VISUALIZATION - CLASS DISTRIBUTION
# =====================================================

plot_data = summary.iloc[:4].copy()

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    plot_data["evaluation_group"],
    plot_data["positive_controls"],
    label="Positive Controls",
    color="#2563EB"
)

ax.bar(
    plot_data["evaluation_group"],
    plot_data["negative_controls"],
    bottom=plot_data["positive_controls"],
    label="Negative Controls",
    color="#94A3B8"
)

for i, row in plot_data.reset_index(drop=True).iterrows():

    ax.text(
        i,
        row["total_controls"] + 2,
        f'N = {row["total_controls"]}',
        ha="center",
        fontweight="bold"
    )

ax.set_ylim(0, plot_data["total_controls"].max() * 1.15)
ax.set_ylabel("Number of Controls")

ax.set_title(
    "Reference Control Class Distribution",
    fontsize=15,
    fontweight="bold"
)

ax.legend()
ax.spines[["top", "right"]].set_visible(False)

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_reference_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 9. VISUALIZATION - RANDOM PRECISION BASELINE
# =====================================================

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    plot_data["evaluation_group"],
    plot_data["positive_prevalence"] * 100,
    color=["#2563EB", "#0891B2", "#D97706", "#14B8A6"]
)

for bar in bars:

    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 2,
        f"{height:.2f}%",
        ha="center",
        fontweight="bold"
    )

ax.set_ylim(0, 110)

ax.set_ylabel("Expected Random Precision@10 (%)")

ax.set_title(
    "Random Ranking Baseline by Evaluation Group",
    fontsize=15,
    fontweight="bold"
)

ax.spines[["top", "right"]].set_visible(False)

plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_random_precision_baseline.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 10. COMPLETION
# =====================================================

print("\n" + "=" * 65)
print("EXPERIMENT 1 COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"Tables saved to: {TABLE_DIR}")
print(f"Figures saved to: {FIGURE_DIR}")

print("\nNo original datasets or models were modified.")
