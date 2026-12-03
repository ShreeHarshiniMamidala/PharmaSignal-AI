
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"

ROUND2 = ROOT / "results" / "round2"

TABLES = ROUND2 / "tables"
FIGURES = ROUND2 / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

MAPPING_FILE = (
    PROCESSED
    / "reference"
    / "omop_faers_outcome_mapping_approved.csv"
)

CROSSWALK_FILE = (
    ROOT
    / "results"
    / "top_k_ranking_aligned"
    / "diagnostics"
    / "omop_control_crosswalk.csv"
)

RANKING_DIR = (
    ROOT
    / "results"
    / "top_k_ranking_aligned"
    / "ranked_controls"
)

MIN_SUPPORT = 5
KEY = "canonical_control_key"

PERIODS = ["2025", "2026_Q1"]

METHODS = {
    "ror": "ROR",
    "prr": "PRR",
    "ic": "IC",
}

ML_METHODS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


# ============================================================
# HELPERS
# ============================================================

def header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def normalize(series):
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def detect_column(columns, candidates):
    lookup = {
        str(c).lower(): c
        for c in columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Required column not found: {candidates}"
    )


def save_table(df, filename):
    path = TABLES / filename

    df.to_csv(path, index=False)

    print(f"Saved: {path}")


# ============================================================
# LOAD APPROVED MAPPING AND OMOP CONTROLS
# ============================================================

def load_reference():

    header("LOADING REFERENCE AND APPROVED MAPPING")

    crosswalk = pd.read_csv(
        CROSSWALK_FILE,
        dtype={KEY: str},
    )

    require(
        not crosswalk[KEY].duplicated().any(),
        "Duplicate canonical control keys.",
    )

    require(
        crosswalk["groundTruth"].isin([0, 1]).all(),
        "Invalid ground-truth labels.",
    )

    crosswalk["drug"] = normalize(
        crosswalk["exposureName"]
    )

    crosswalk["outcome"] = normalize(
        crosswalk["standardized_outcome"]
    )

    mapping = pd.read_csv(MAPPING_FILE)

    outcome_col = detect_column(
        mapping.columns,
        ["omop_outcome", "standardized_outcome"],
    )

    event_col = detect_column(
        mapping.columns,
        ["faers_adverse_event", "adverse_event"],
    )

    if "mapping_status" in mapping.columns:
        mapping = mapping[
            normalize(mapping["mapping_status"])
            .str.startswith("APPROVED", na=False)
        ].copy()

    mapping = mapping.rename(
        columns={
            outcome_col: "outcome",
            event_col: "event",
        }
    )

    mapping["outcome"] = normalize(
        mapping["outcome"]
    )

    mapping["event"] = normalize(
        mapping["event"]
    )

    mapping = (
        mapping[["outcome", "event"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    require(
        not mapping.isna().any().any(),
        "Missing approved mapping values.",
    )

    require(
        len(mapping) == 12,
        "Expected 12 approved mapping rows.",
    )

    require(
        mapping["outcome"].nunique() == 4,
        "Expected four standardized outcomes.",
    )

    print("OMOP controls:", len(crosswalk))

    print("\nApproved mapping:")
    print(mapping.to_string(index=False))

    return crosswalk, mapping


# ============================================================
# DISPROPORTIONALITY FORMULAS
# ============================================================

def calculate_scores(a, b, c, d):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)

    require(
        np.all(
            (a >= 0)
            & (b >= 0)
            & (c >= 0)
            & (d >= 0)
        ),
        "Negative contingency counts detected.",
    )

    correction = (
        (a == 0)
        | (b == 0)
        | (c == 0)
        | (d == 0)
    ).astype(float) * 0.5

    ar = a + correction
    br = b + correction
    cr = c + correction
    dr = d + correction

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):

        ror = (ar * dr) / (br * cr)

        se = np.sqrt(
            1 / ar
            + 1 / br
            + 1 / cr
            + 1 / dr
        )

        ror_lower = np.exp(
            np.log(ror) - 1.96 * se
        )

        ror_upper = np.exp(
            np.log(ror) + 1.96 * se
        )

        prr = (
            a / (a + b)
        ) / (
            c / (c + d)
        )

        expected = (
            (a + b) * (a + c)
            / (a + b + c + d)
        )

        ic = np.log2(a / expected)

    output = {
        "ror": ror,
        "prr": prr,
        "ic": ic,
        "ror_ci_lower": ror_lower,
        "ror_ci_upper": ror_upper,
        "expected_pair_count": expected,
    }

    return {
        name: np.where(
            np.isfinite(values),
            values,
            np.nan,
        )
        for name, values in output.items()
    }


# ============================================================
# INDEPENDENT NUMERICAL AUDIT
# ============================================================

def audit_saved_signals(signals, period):

    header(f"NUMERICAL FORMULA AUDIT: {period}")

    a = signals["pair_report_count"]

    b = (
        signals["drug_report_count"] - a
    )

    c = (
        signals["event_report_count"] - a
    )

    d = (
        signals["total_reports_in_signal_universe"]
        - a - b - c
    )

    calculated = calculate_scores(a, b, c, d)

    checks = {
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        **calculated,
        "continuity_correction_applied": (
            (a == 0)
            | (b == 0)
            | (c == 0)
            | (d == 0)
        ),
        "meets_minimum_support": (
            a >= MIN_SUPPORT
        ),
    }

    records = []

    for column, expected in checks.items():

        actual = signals[column].to_numpy()

        matches = np.isclose(
            actual,
            np.asarray(expected),
            rtol=1e-7,
            atol=1e-9,
            equal_nan=True,
        )

        mismatches = int((~matches).sum())

        records.append({
            "dataset": period,
            "check": column,
            "rows_checked": len(signals),
            "mismatches": mismatches,
            "status": (
                "PASS"
                if mismatches == 0
                else "FAIL"
            ),
        })

        print(
            f"{column:32s} "
            f"mismatches={mismatches:,}"
        )

    result = pd.DataFrame(records)

    save_table(
        result,
        f"formula_audit_{period}.csv",
    )

    require(
        (result["mismatches"] == 0).all(),
        f"Formula audit failed for {period}.",
    )

    return result


# ============================================================
# LOAD ALIGNED RANKINGS
# ============================================================

def load_rankings(period, crosswalk):

    rankings = {}

    slugs = {
        **ML_METHODS,
        "ror": "ROR",
        "prr": "PRR",
        "ic": "IC",
    }

    for slug, method in slugs.items():

        path = (
            RANKING_DIR
            / period
            / f"{slug}_ranked_controls.csv"
        )

        df = pd.read_csv(
            path,
            dtype={KEY: str},
        )

        require(
            not df[KEY].duplicated().any(),
            f"Duplicate ranking keys: {method}",
        )

        require(
            np.isfinite(df["score"]).all(),
            f"Non-finite ranking scores: {method}",
        )

        rankings[method] = df[
            [KEY, "groundTruth", "score"]
        ].copy()

    reference = rankings[
        "Logistic Regression"
    ][[KEY, "groundTruth"]]

    expected_keys = set(reference[KEY])

    for method, df in rankings.items():

        require(
            set(df[KEY]) == expected_keys,
            f"Control universe mismatch: {method}",
        )

        labels = reference.merge(
            df[[KEY, "groundTruth"]],
            on=KEY,
            suffixes=("_ref", "_method"),
            validate="one_to_one",
        )

        require(
            (
                labels["groundTruth_ref"]
                == labels["groundTruth_method"]
            ).all(),
            f"Label mismatch: {method}",
        )

    controls = crosswalk[
        crosswalk[KEY].isin(expected_keys)
    ].copy()

    require(
        len(controls) == len(reference),
        "Incomplete crosswalk coverage.",
    )

    label_check = controls.merge(
        reference,
        on=KEY,
        suffixes=("_crosswalk", "_ranking"),
        validate="one_to_one",
    )

    require(
        (
            label_check["groundTruth_crosswalk"]
            == label_check["groundTruth_ranking"]
        ).all(),
        "Crosswalk label mismatch.",
    )

    return controls, rankings


# ============================================================
# STRATEGIES A AND B
# ============================================================

def aggregate_event_scores(
    signals,
    controls,
    mapping,
    rankings,
    period,
):

    header(f"EVENT AGGREGATION AUDIT: {period}")

    expanded = controls.merge(
        mapping,
        on="outcome",
        how="left",
        validate="many_to_many",
    )

    selected = signals[
        [
            "suspect_drug",
            "adverse_event",
            "pair_report_count",
            "ror",
            "prr",
            "ic",
        ]
    ].copy()

    selected["drug"] = normalize(
        selected["suspect_drug"]
    )

    selected["event"] = normalize(
        selected["adverse_event"]
    )

    selected = selected[
        selected["drug"].isin(controls["drug"])
        & selected["event"].isin(mapping["event"])
    ]

    require(
        not selected.duplicated(
            ["drug", "event"]
        ).any(),
        "Duplicate normalized drug-event pairs.",
    )

    matched = expanded.merge(
        selected[
            [
                "drug",
                "event",
                "pair_report_count",
                "ror",
                "prr",
                "ic",
            ]
        ],
        on=["drug", "event"],
        how="inner",
        validate="many_to_one",
    )

    require(
        set(matched[KEY]) == set(controls[KEY]),
        "Original event coverage mismatch.",
    )

    base = controls[
        [KEY, "drug", "outcome", "groundTruth"]
    ].copy()

    original = base.merge(
        matched.groupby(KEY)[
            ["ror", "prr", "ic"]
        ].max().reset_index(),
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    supported = matched[
        matched["pair_report_count"]
        >= MIN_SUPPORT
    ]

    support_aware = base.merge(
        supported.groupby(KEY)[
            ["ror", "prr", "ic"]
        ].max().reset_index(),
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    diagnostics = []

    for metric, method in METHODS.items():

        verification = original.merge(
            rankings[method][[KEY, "score"]],
            on=KEY,
            validate="one_to_one",
        )

        require(
            np.allclose(
                verification[metric],
                verification["score"],
                rtol=1e-7,
                atol=1e-9,
            ),
            f"Original {method} scores "
            f"could not be reproduced.",
        )

        for control_key, group in matched.groupby(KEY):

            valid = group.dropna(subset=[metric])

            if valid.empty:
                continue

            maximum = valid[metric].max()

            winners = valid[
                valid[metric] == maximum
            ]

            diagnostics.append({
                "dataset": period,
                KEY: control_key,
                "method": method,
                "groundTruth": int(
                    group["groundTruth"].iloc[0]
                ),
                "maximum_score": maximum,
                "winning_events": " | ".join(
                    winners["event"].astype(str)
                ),
                "minimum_winner_support": int(
                    winners["pair_report_count"].min()
                ),
                "maximum_winner_support": int(
                    winners["pair_report_count"].max()
                ),
                "all_winners_below_min_support": bool(
                    (
                        winners["pair_report_count"]
                        < MIN_SUPPORT
                    ).all()
                ),
            })

    diagnostics = pd.DataFrame(diagnostics)

    save_table(
        matched,
        f"matched_event_audit_{period}.csv",
    )

    save_table(
        diagnostics,
        f"maximum_score_support_audit_{period}.csv",
    )

    print("\nOriginal scores reproduced: PASS")

    print("\nLow-support maximum-score controls:")

    print(
        diagnostics.groupby("method")[
            "all_winners_below_min_support"
        ].sum().to_string()
    )

    print("\nSupport-aware score coverage:")

    print(
        support_aware[
            ["ror", "prr", "ic"]
        ].notna().sum().to_string()
    )

    return original, support_aware, diagnostics


# ============================================================
# STRATEGY C: UNIQUE REPORT-LEVEL OUTCOMES
# ============================================================

def build_outcome_level_scores(
    controls,
    mapping,
    period,
):

    header(
        f"BUILDING OUTCOME-LEVEL COUNTS: {period}"
    )

    filename = (
        "faers_2025_clean.parquet"
        if period == "2025"
        else "faers_2026_Q1_clean.parquet"
    )

    path = PROCESSED / filename

    parquet = pq.ParquetFile(path)

    columns = parquet.schema_arrow.names

    report_col = detect_column(
        columns,
        [
            "safetyreportid",
            "safety_report_id",
            "report_id",
            "reportid",
        ],
    )

    drug_col = detect_column(
        columns,
        ["suspect_drug", "drug", "drug_name"],
    )

    event_col = detect_column(
        columns,
        [
            "adverse_event",
            "reaction",
            "reaction_pt",
            "event",
        ],
    )

    drugs = set(controls["drug"])
    events = set(mapping["event"])

    report_universe = set()

    drug_reports = {
        drug: set()
        for drug in drugs
    }

    outcome_reports = {
        outcome: set()
        for outcome in mapping["outcome"].unique()
    }

    pair_reports = {
        (drug, outcome): set()
        for drug, outcome in zip(
            controls["drug"],
            controls["outcome"],
        )
    }

    batches = parquet.iter_batches(
        batch_size=500_000,
        columns=[
            report_col,
            drug_col,
            event_col,
        ],
    )

    for i, batch in enumerate(batches, start=1):

        df = batch.to_pandas()

        df.columns = [
            "report_id",
            "drug",
            "event",
        ]

        df["report_id"] = (
            df["report_id"]
            .astype("string")
            .str.strip()
        )

        for column in ["drug", "event"]:

            df[column] = normalize(
                df[column]
            ).replace(
                {
                    "": pd.NA,
                    "NAN": pd.NA,
                    "NONE": pd.NA,
                    "<NA>": pd.NA,
                }
            )

        df = df.dropna(
            subset=["report_id", "drug", "event"]
        )

        report_universe.update(
            df["report_id"].unique()
        )

        # Drug-level unique reports

        drug_rows = df[
            df["drug"].isin(drugs)
        ]

        for drug, group in drug_rows.groupby("drug"):

            drug_reports[drug].update(
                group["report_id"].unique()
            )

        # Outcome-level unique reports

        outcome_rows = df[
            df["event"].isin(events)
        ].merge(
            mapping,
            on="event",
            how="inner",
        )

        for outcome, group in outcome_rows.groupby(
            "outcome"
        ):

            outcome_reports[outcome].update(
                group["report_id"].unique()
            )

        # Joint drug-outcome unique reports

        joint_rows = outcome_rows[
            outcome_rows["drug"].isin(drugs)
        ]

        for pair, group in joint_rows.groupby(
            ["drug", "outcome"]
        ):

            if pair in pair_reports:

                pair_reports[pair].update(
                    group["report_id"].unique()
                )

        if i % 10 == 0:

            print(
                f"Processed {i} batches; "
                f"unique reports so far: "
                f"{len(report_universe):,}"
            )

    total_reports = len(report_universe)

    print(
        f"\nTotal unique reports: "
        f"{total_reports:,}"
    )

    records = []

    for _, row in controls.iterrows():

        drug = row["drug"]
        outcome = row["outcome"]

        joint = pair_reports[(drug, outcome)]

        # Canonical extraction is expected to contain
        # all suspect-drug/event combinations per report.

        intersection = (
            drug_reports[drug]
            & outcome_reports[outcome]
        )

        require(
            joint == intersection,
            f"Incomplete report-level pairing: "
            f"{drug} | {outcome}",
        )

        a = len(joint)

        b = len(drug_reports[drug]) - a

        c = len(outcome_reports[outcome]) - a

        d = total_reports - a - b - c

        require(
            min(a, b, c, d) >= 0,
            "Invalid outcome contingency counts.",
        )

        require(
            a > 0,
            f"No observed outcome reports: "
            f"{drug} | {outcome}",
        )

        records.append({
            KEY: row[KEY],
            "drug": drug,
            "outcome": outcome,
            "groundTruth": row["groundTruth"],
            "total_reports": total_reports,
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "meets_minimum_support": (
                a >= MIN_SUPPORT
            ),
        })

    output = pd.DataFrame(records)

    scores = calculate_scores(
        output["a"],
        output["b"],
        output["c"],
        output["d"],
    )

    for name, values in scores.items():

        output[name] = values

    save_table(
        output,
        f"outcome_level_scores_{period}.csv",
    )

    return output


# ============================================================
# RANKING METRICS AND TIE SENSITIVITY
# ============================================================

def evaluate_scores(
    df,
    period,
    strategy,
    method,
    evaluation_group,
    universe_size,
):

    valid = df[
        np.isfinite(df["score"])
    ].copy()

    n = len(valid)

    positives = int(
        valid["groundTruth"].sum()
    )

    negatives = n - positives

    prevalence = (
        positives / n
        if n else np.nan
    )

    auroc = np.nan
    ap = np.nan

    if positives > 0 and negatives > 0:

        auroc = roc_auc_score(
            valid["groundTruth"],
            valid["score"],
        )

        ap = average_precision_score(
            valid["groundTruth"],
            valid["score"],
        )

    ranked = valid.sort_values(
        ["score", KEY],
        ascending=[False, True],
        kind="mergesort",
    )

    precision10 = np.nan
    recall10 = np.nan
    tie_expected10 = np.nan
    tie_min10 = np.nan
    tie_max10 = np.nan

    if n >= 10:

        hits = int(
            ranked.head(10)["groundTruth"].sum()
        )

        precision10 = hits / 10

        if positives > 0:

            recall10 = hits / positives

        boundary = ranked.iloc[9]["score"]

        above = ranked[
            ranked["score"] > boundary
        ]

        tied = ranked[
            ranked["score"] == boundary
        ]

        slots = 10 - len(above)

        above_hits = int(
            above["groundTruth"].sum()
        )

        tied_hits = int(
            tied["groundTruth"].sum()
        )

        tied_negatives = len(tied) - tied_hits

        tie_expected10 = (
            above_hits
            + slots * tied_hits / len(tied)
        ) / 10

        tie_min10 = (
            above_hits
            + max(0, slots - tied_negatives)
        ) / 10

        tie_max10 = (
            above_hits
            + min(slots, tied_hits)
        ) / 10

    return {
        "dataset": period,
        "evaluation_group": evaluation_group,
        "strategy": strategy,
        "method": method,
        "original_universe_size": universe_size,
        "evaluated_controls": n,
        "coverage": (
            n / universe_size
            if universe_size else np.nan
        ),
        "positive_controls": positives,
        "negative_controls": negatives,
        "positive_prevalence": prevalence,
        "auroc": auroc,
        "average_precision": ap,
        "random_auroc": 0.5,
        "random_precision_at_10": prevalence,
        "ap_gain_over_prevalence": (
            ap - prevalence
        ),
        "precision_at_10": precision10,
        "recall_at_10": recall10,
        "precision_gain_over_random": (
            precision10 - prevalence
        ),
        "tie_expected_precision_at_10": (
            tie_expected10
        ),
        "tie_min_precision_at_10": tie_min10,
        "tie_max_precision_at_10": tie_max10,
    }


# ============================================================
# COMPARISON ON AVAILABLE AND COMMON CONTROLS
# ============================================================

def compare_strategies(
    original,
    support_aware,
    outcome_level,
    rankings,
    period,
    train_keys,
):

    strategies = {
        "A_Original_Maximum": original,
        "B_Support_Aware": support_aware,
        "C_Outcome_Level": outcome_level,
    }

    score_tables = {}

    for strategy, df in strategies.items():

        for metric, method in METHODS.items():

            score_tables[(strategy, method)] = (
                df[
                    [KEY, "groundTruth", metric]
                ].rename(
                    columns={metric: "score"}
                )
            )

    for method in ML_METHODS.values():

        score_tables[("ML_Existing", method)] = (
            rankings[method].copy()
        )

    all_keys = set(original[KEY])

    groups = {
        "Full": all_keys,
    }

    if period == "2026_Q1":

        groups["Seen"] = all_keys & train_keys

        groups["Unseen"] = all_keys - train_keys

    available_results = []
    common_results = []

    for group_name, group_keys in groups.items():

        common_keys = group_keys.copy()

        for df in score_tables.values():

            finite_keys = set(
                df.loc[
                    np.isfinite(df["score"]),
                    KEY,
                ]
            )

            common_keys &= finite_keys

        print(
            f"\n{period} | {group_name}: "
            f"{len(group_keys)} original controls, "
            f"{len(common_keys)} common controls"
        )

        for (strategy, method), df in (
            score_tables.items()
        ):

            available = df[
                df[KEY].isin(group_keys)
            ]

            common = df[
                df[KEY].isin(common_keys)
            ]

            available_results.append(
                evaluate_scores(
                    available,
                    period,
                    strategy,
                    method,
                    group_name,
                    len(group_keys),
                )
            )

            common_results.append(
                evaluate_scores(
                    common,
                    period,
                    strategy,
                    method,
                    group_name,
                    len(group_keys),
                )
            )

    return (
        pd.DataFrame(available_results),
        pd.DataFrame(common_results),
    )


# ============================================================
# VISUALIZATION
# ============================================================

def create_figures(available, common):

    strategies = [
        "A_Original_Maximum",
        "B_Support_Aware",
        "C_Outcome_Level",
    ]

    labels = [
        "Original maximum",
        "Support-aware",
        "Outcome-level",
    ]

    for period in PERIODS:

        df = common[
            (common["dataset"] == period)
            & (common["evaluation_group"] == "Full")
            & common["strategy"].isin(strategies)
        ]

        pivot = df.pivot(
            index="method",
            columns="strategy",
            values="auroc",
        ).reindex(
            index=["ROR", "PRR", "IC"],
            columns=strategies,
        )

        pivot.columns = labels

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 6),
        )

        ax.axhline(
            0.5,
            linestyle="--",
            color="gray",
            label="Random AUROC",
        )

        ax.set_ylim(0, 1)
        ax.set_ylabel("AUROC")
        ax.set_xlabel("Traditional method")

        ax.set_title(
            f"Traditional Baseline Sensitivity — "
            f"{period}\nIdentical Eligible Controls"
        )

        ax.legend()
        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            FIGURES
            / f"08_traditional_sensitivity_{period}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    coverage = available[
        (available["evaluation_group"] == "Full")
        & (
            available["strategy"]
            == "B_Support_Aware"
        )
    ]

    pivot = coverage.pivot(
        index="method",
        columns="dataset",
        values="coverage",
    ) * 100

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 5),
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Control coverage (%)")
    ax.set_xlabel("Traditional method")

    ax.set_title(
        "Coverage After Minimum Support Filtering"
    )

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "09_support_aware_coverage.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    header(
        "PHARMASIGNAL AI - EXPERIMENT 3"
    )

    crosswalk, mapping = load_reference()

    audits = []
    diagnostics = []
    available_results = []
    common_results = []

    train_keys = set()

    for period in PERIODS:

        header(f"PROCESSING {period}")

        controls, rankings = load_rankings(
            period,
            crosswalk,
        )

        if period == "2025":

            train_keys = set(controls[KEY])

        path = (
            PROCESSED
            / "traditional_full"
            / f"full_traditional_signals_{period}.parquet"
        )

        signals = pd.read_parquet(path)

        print(
            f"Traditional signal rows: "
            f"{len(signals):,}"
        )

        universe_values = signals[
            "total_reports_in_signal_universe"
        ].unique()

        require(
            len(universe_values) == 1,
            "Inconsistent saved report universe.",
        )

        expected_reports = int(
            universe_values[0]
        )

        audit = audit_saved_signals(
            signals,
            period,
        )

        audits.append(audit)

        original, support_aware, diagnostic = (
            aggregate_event_scores(
                signals,
                controls,
                mapping,
                rankings,
                period,
            )
        )

        diagnostics.append(diagnostic)

        save_table(
            original,
            f"original_maximum_scores_{period}.csv",
        )

        save_table(
            support_aware,
            f"support_aware_scores_{period}.csv",
        )

        del signals
        gc.collect()

        outcome_level = build_outcome_level_scores(
            controls,
            mapping,
            period,
        )

        require(
            (
                outcome_level["total_reports"]
                == expected_reports
            ).all(),
            "Outcome-level report universe differs "
            "from original traditional universe.",
        )

        available, common = compare_strategies(
            original,
            support_aware,
            outcome_level,
            rankings,
            period,
            train_keys,
        )

        available_results.append(available)
        common_results.append(common)

        gc.collect()

    audit_summary = pd.concat(
        audits,
        ignore_index=True,
    )

    support_diagnostics = pd.concat(
        diagnostics,
        ignore_index=True,
    )

    available = pd.concat(
        available_results,
        ignore_index=True,
    )

    common = pd.concat(
        common_results,
        ignore_index=True,
    )

    save_table(
        audit_summary,
        "traditional_formula_audit_summary.csv",
    )

    save_table(
        support_diagnostics,
        "traditional_low_support_diagnostics.csv",
    )

    save_table(
        available,
        "traditional_sensitivity_available_controls.csv",
    )

    save_table(
        common,
        "traditional_sensitivity_common_controls.csv",
    )

    create_figures(available, common)

    header("AVAILABLE-CONTROL RESULTS")

    columns = [
        "dataset",
        "evaluation_group",
        "strategy",
        "method",
        "evaluated_controls",
        "coverage",
        "auroc",
        "average_precision",
        "precision_at_10",
    ]

    print(
        available[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("COMMON-CONTROL RESULTS")

    print(
        common[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    header("LOW-SUPPORT DIAGNOSTICS")

    print(
        support_diagnostics.groupby(
            ["dataset", "method"]
        )[
            "all_winners_below_min_support"
        ].agg(
            ["sum", "count"]
        ).to_string()
    )

    header("EXPERIMENT 3 COMPLETED SUCCESSFULLY")

    print("Original formulas verified.")
    print("Original ranking scores reproduced.")
    print("Three aggregation strategies evaluated.")
    print("Existing ML predictions preserved.")
    print("Original datasets and models unchanged.")

    print(f"\nTables: {TABLES}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
