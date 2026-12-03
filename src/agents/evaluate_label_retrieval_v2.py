
import json
import sys

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.agents import evaluate_label_retrieval as evaluator

from src.agents.label_retrieval_v2 import (
    retrieve_label_evidence,
    read_cache,
    normalize,
    match_drug_identity,
)

from src.agents.drug_identity import (
    identity_hold_reason,
)


ROOT = Path(__file__).resolve().parents[2]

AGENT_DIR = ROOT / "results" / "agent"

BASELINE_DIR = AGENT_DIR / "baseline_v1"

OUTPUT_DIR = AGENT_DIR / "retrieval_v2"

EXPECTED_CONTROLS = 103

KEY = "control_key"


# ============================================================
# CACHE-BASED DOCUMENT VERIFICATION
# ============================================================

def find_cached_records(drug, document):

    cached = read_cache(drug)

    if cached is None:
        return []

    return [
        item
        for item in cached.get("records", [])
        if (
            item["record"].get("id")
            == document.get("document_id")
            and item["record"].get("set_id")
            == document.get("set_id")
            and item["record"].get("effective_time")
            == document.get("effective_time")
        )
    ]


def verify_document_identity(drug, document):

    for item in find_cached_records(
        drug, document
    ):

        record = item["record"]

        recomputed = match_drug_identity(
            drug, record
        )

        if not recomputed:
            continue

        if recomputed != item.get(
            "identity_matches", []
        ):
            continue

        if recomputed != document.get(
            "identity_matches", []
        ):
            continue

        metadata = record.get("openfda", {})

        if document.get(
            "substance_names", []
        ) != metadata.get("substance_name", []):
            continue

        if document.get(
            "generic_names", []
        ) != metadata.get("generic_name", []):
            continue

        if document.get(
            "routes", []
        ) != metadata.get("route", []):
            continue

        if document.get(
            "identity_policy_version"
        ) != 2:
            continue

        return True

    return False


# ============================================================
# SOURCE METADATA VERIFICATION
# ============================================================

def verify_source(evidence):

    source_url = evidence.get("source_url") or ""

    parsed = urlparse(source_url)

    return (
        evidence.get("source")
        == "openFDA Drug Label API"

        and parsed.scheme == "https"

        and parsed.netloc == "api.fda.gov"

        and parsed.path == "/drug/label.json"

        and bool(parsed.query)

        and bool(evidence.get("document_id"))

        and bool(evidence.get("set_id"))

        and bool(evidence.get("section"))

        and evidence.get("daily_med_url") == (
            "https://dailymed.nlm.nih.gov/"
            "dailymed/drugInfo.cfm?setid="
            + str(evidence.get("set_id"))
        )
    )


def verify_source_against_cache(drug, evidence):

    if not verify_source(evidence):
        return False

    cached = read_cache(drug)

    if cached is None:
        return False

    if evidence.get("source_url") != cached.get(
        "source_url"
    ):
        return False

    records = find_cached_records(
        drug, evidence
    )

    return any(
        bool(
            match_drug_identity(
                drug,
                item["record"],
            )
        )
        for item in records
    )


# ============================================================
# VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_evaluation(path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        dtype={KEY: str},
    )

    require(
        len(df) == EXPECTED_CONTROLS,
        f"Unexpected control count in {path}",
    )

    require(
        df[KEY].notna().all(),
        f"Missing control keys in {path}",
    )

    require(
        not df[KEY].duplicated().any(),
        f"Duplicate controls in {path}",
    )

    for column in [
        "label_available",
        "candidate_evidence_available",
    ]:

        values = (
            df[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        require(
            values.isin(["true", "false"]).all(),
            f"Invalid boolean values: {column}",
        )

        df[column] = values.map({
            "true": True,
            "false": False,
        })

    return df


def transition(before, after):

    if before and after:
        return "RETAINED"

    if not before and after:
        return "GAINED"

    if before and not after:
        return "LOST"

    return "STILL_UNAVAILABLE"


def save_csv(df, filename):

    df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig",
    )


def save_json(data, filename):

    (OUTPUT_DIR / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# RUN EXISTING EVALUATION FRAMEWORK WITH V2
# ============================================================

def run_v2_evaluation():

    # Replace the dependencies used by the existing
    # evaluation framework in this Python process only.
    # The original V1 source file remains unchanged.

    evaluator.OUTPUT_DIR = OUTPUT_DIR

    evaluator.retrieve_label_evidence = (
        retrieve_label_evidence
    )

    evaluator.read_cache = read_cache

    evaluator.normalize = normalize

    evaluator.verify_document_identity = (
        verify_document_identity
    )

    evaluator.verify_source = verify_source

    evaluator.main()


# ============================================================
# ADDITIONAL V2 AUDIT
# ============================================================

def audit_v2_results():

    path = (
        OUTPUT_DIR
        / "external_label_evidence_all.json"
    )

    results = json.loads(
        path.read_text(encoding="utf-8")
    )

    require(
        len(results) == EXPECTED_CONTROLS,
        "Unexpected number of V2 result packages.",
    )

    keys = [
        str(result[KEY])
        for result in results
    ]

    require(
        len(set(keys)) == EXPECTED_CONTROLS,
        "Duplicate V2 result packages.",
    )

    document_rows = []

    excerpt_rows = []

    control_rows = []

    for result in results:

        control_key = str(result[KEY])

        drug = result["drug"]

        outcome = result["outcome"]

        documents = result.get("documents", [])

        excerpts = result.get("evidence", [])

        hold_reason = identity_hold_reason(drug)

        alias_documents = 0

        for document in documents:

            identity_verified = (
                verify_document_identity(
                    drug,
                    document,
                )
            )

            matches = document.get(
                "identity_matches", []
            )

            alias_used = any(
                match.get("match_type")
                == "CONTROLLED_ALIAS"
                for match in matches
            )

            alias_documents += int(alias_used)

            document_rows.append({
                KEY: control_key,
                "drug": drug,
                "outcome": outcome,

                "document_id":
                    document.get("document_id"),

                "set_id":
                    document.get("set_id"),

                "effective_time":
                    document.get("effective_time"),

                "identity_verified":
                    identity_verified,

                "controlled_alias_used":
                    alias_used,

                "identity_matches":
                    json.dumps(
                        matches,
                        ensure_ascii=False,
                    ),

                "generic_names":
                    json.dumps(
                        document.get(
                            "generic_names", []
                        ),
                        ensure_ascii=False,
                    ),

                "substance_names":
                    json.dumps(
                        document.get(
                            "substance_names", []
                        ),
                        ensure_ascii=False,
                    ),

                "brand_names":
                    json.dumps(
                        document.get(
                            "brand_names", []
                        ),
                        ensure_ascii=False,
                    ),

                "routes":
                    json.dumps(
                        document.get("routes", []),
                        ensure_ascii=False,
                    ),

                "manufacturer_names":
                    json.dumps(
                        document.get(
                            "manufacturer_names", []
                        ),
                        ensure_ascii=False,
                    ),

                "daily_med_url":
                    document.get("daily_med_url"),

                "temporal_status":
                    evaluator.date_status(
                        document.get(
                            "effective_time"
                        )
                    ),
            })

        for evidence in excerpts:

            excerpt_verified = (
                evaluator.verify_excerpt(
                    drug,
                    evidence,
                )
            )

            source_verified = (
                verify_source_against_cache(
                    drug,
                    evidence,
                )
            )

            excerpt_rows.append({
                KEY: control_key,
                "drug": drug,
                "outcome": outcome,

                **evidence,

                "excerpt_verified":
                    excerpt_verified,

                "source_metadata_verified":
                    source_verified,

                "temporal_status":
                    evaluator.date_status(
                        evidence.get(
                            "effective_time"
                        )
                    ),

                "clinical_relevance_review":
                    "NOT_MANUALLY_ASSESSED",
            })

        hold_respected = (
            not hold_reason
            or (
                not documents
                and not excerpts
                and result["status"]
                == "IDENTITY_NOT_VERIFIED"
                and result.get("api_calls", 0)
                == 0
            )
        )

        control_rows.append({
            KEY: control_key,
            "drug": drug,
            "outcome": outcome,

            "retrieval_status":
                result["status"],

            "documents_examined":
                len(documents),

            "alias_documents":
                alias_documents,

            "controlled_alias_used":
                alias_documents > 0,

            "identity_hold":
                bool(hold_reason),

            "identity_hold_reason":
                hold_reason,

            "identity_hold_respected":
                hold_respected,

            "human_review_required":
                True,
        })

    documents_df = pd.DataFrame(
        document_rows
    )

    excerpts_df = pd.DataFrame(
        excerpt_rows
    )

    controls_df = pd.DataFrame(
        control_rows
    )

    require(
        not documents_df.empty,
        "No V2 documents available for audit.",
    )

    require(
        not excerpts_df.empty,
        "No V2 excerpts available for audit.",
    )

    checks = {
        "All V2 documents match cached identity policy":
            bool(
                documents_df[
                    "identity_verified"
                ].all()
            ),

        "All excerpts match cached source text":
            bool(
                excerpts_df[
                    "excerpt_verified"
                ].all()
            ),

        "All source references match cached metadata":
            bool(
                excerpts_df[
                    "source_metadata_verified"
                ].all()
            ),

        "All formulation holds respected":
            bool(
                controls_df[
                    "identity_hold_respected"
                ].all()
            ),

        "All 103 controls audited":
            len(controls_df)
            == EXPECTED_CONTROLS,

        "No ground-truth field in evidence packages":
            '"groundTruth"' not in json.dumps(
                results
            ),
    }

    save_csv(
        documents_df,
        "external_label_documents.csv",
    )

    save_csv(
        excerpts_df,
        "external_label_excerpts.csv",
    )

    save_csv(
        controls_df,
        "controlled_identity_audit.csv",
    )

    alias_controls = controls_df[
        controls_df["controlled_alias_used"]
    ].copy()

    held_controls = controls_df[
        controls_df["identity_hold"]
    ].copy()

    save_csv(
        alias_controls,
        "controlled_alias_controls.csv",
    )

    save_csv(
        held_controls,
        "identity_hold_controls.csv",
    )

    summary = {
        "identity_policy_version": 2,

        "controls_audited":
            len(controls_df),

        "document_matches":
            len(documents_df),

        "verified_document_matches":
            int(
                documents_df[
                    "identity_verified"
                ].sum()
            ),

        "controls_using_controlled_aliases":
            len(alias_controls),

        "document_matches_using_aliases":
            int(
                documents_df[
                    "controlled_alias_used"
                ].sum()
            ),

        "held_controls":
            len(held_controls),

        "held_controls_respected":
            int(
                held_controls[
                    "identity_hold_respected"
                ].sum()
            ),

        "candidate_excerpts":
            len(excerpts_df),

        "verified_excerpts":
            int(
                excerpts_df[
                    "excerpt_verified"
                ].sum()
            ),

        "verified_source_metadata":
            int(
                excerpts_df[
                    "source_metadata_verified"
                ].sum()
            ),

        "clinical_identity_independently_validated":
            False,

        "clinical_relevance_manually_validated":
            False,

        "live_source_links_independently_verified":
            False,

        "validation_checks":
            checks,
    }

    save_json(
        summary,
        "controlled_identity_audit_summary.json",
    )

    print("\nV2 ADDITIONAL AUDIT")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "\nControls using aliases:",
        len(alias_controls),
    )

    print(
        "Controls held for identity review:",
        len(held_controls),
    )

    require(
        all(checks.values()),
        "V2 additional audit failed.",
    )

    return summary


# ============================================================
# PAIRED V1 VERSUS V2 COMPARISON
# ============================================================

def compare_versions():

    v1 = read_evaluation(
        BASELINE_DIR
        / "label_retrieval_evaluation.csv"
    )

    v2 = read_evaluation(
        OUTPUT_DIR
        / "label_retrieval_evaluation.csv"
    )

    require(
        set(v1[KEY]) == set(v2[KEY]),
        "V1 and V2 control populations differ.",
    )

    require(
        int(v1["label_available"].sum()) == 86,
        "Unexpected V1 label coverage.",
    )

    require(
        int(
            v1[
                "candidate_evidence_available"
            ].sum()
        ) == 65,
        "Unexpected V1 evidence coverage.",
    )

    columns = [
        KEY,
        "drug",
        "outcome",
        "retrieval_status",
        "label_available",
        "candidate_evidence_available",
        "documents_examined",
        "documents_identity_verified",
        "candidate_excerpts",
        "verified_excerpts",
        "verified_source_metadata",
        "post_period_documents",
        "post_period_excerpts",
        "unknown_date_documents",
        "api_calls",
        "execution_seconds",
        "from_cache",
        "retrieved_at",
    ]

    comparison = v1[columns].merge(
        v2[columns],
        on=KEY,
        suffixes=("_v1", "_v2"),
        validate="one_to_one",
    )

    require(
        (
            comparison["drug_v1"]
            == comparison["drug_v2"]
        ).all(),
        "Drug metadata mismatch.",
    )

    require(
        (
            comparison["outcome_v1"]
            == comparison["outcome_v2"]
        ).all(),
        "Outcome metadata mismatch.",
    )

    comparison["drug"] = comparison[
        "drug_v1"
    ]

    comparison["outcome"] = comparison[
        "outcome_v1"
    ]

    comparison["label_transition"] = [
        transition(before, after)

        for before, after in zip(
            comparison["label_available_v1"],
            comparison["label_available_v2"],
        )
    ]

    comparison["evidence_transition"] = [
        transition(before, after)

        for before, after in zip(
            comparison[
                "candidate_evidence_available_v1"
            ],
            comparison[
                "candidate_evidence_available_v2"
            ],
        )
    ]

    comparison["document_count_change"] = (
        comparison["documents_examined_v2"]
        - comparison["documents_examined_v1"]
    )

    comparison["excerpt_count_change"] = (
        comparison["candidate_excerpts_v2"]
        - comparison["candidate_excerpts_v1"]
    )

    identity = pd.read_csv(
        OUTPUT_DIR
        / "controlled_identity_audit.csv",
        dtype={KEY: str},
    )

    comparison = comparison.merge(
        identity[[
            KEY,
            "controlled_alias_used",
            "alias_documents",
            "identity_hold",
            "identity_hold_reason",
        ]],
        on=KEY,
        validate="one_to_one",
    )

    save_csv(
        comparison,
        "v1_vs_v2_control_comparison.csv",
    )

    for column, filename in [
        (
            "label_transition",
            "label_coverage_transitions.csv",
        ),
        (
            "evidence_transition",
            "evidence_coverage_transitions.csv",
        ),
    ]:

        transitions = (
            comparison[column]
            .value_counts()
            .reindex(
                [
                    "RETAINED",
                    "GAINED",
                    "LOST",
                    "STILL_UNAVAILABLE",
                ],
                fill_value=0,
            )
            .rename_axis("transition")
            .reset_index(name="controls")
        )

        save_csv(
            transitions,
            filename,
        )

        print("\n", column.upper())

        print(
            transitions.to_string(index=False)
        )

    gained = comparison[
        comparison["label_transition"]
        == "GAINED"
    ].copy()

    lost = comparison[
        comparison["label_transition"]
        == "LOST"
    ].copy()

    evidence_gained = comparison[
        comparison["evidence_transition"]
        == "GAINED"
    ].copy()

    evidence_lost = comparison[
        comparison["evidence_transition"]
        == "LOST"
    ].copy()

    save_csv(
        gained,
        "newly_resolved_controls.csv",
    )

    save_csv(
        lost,
        "lost_label_coverage_controls.csv",
    )

    save_csv(
        evidence_gained,
        "new_candidate_evidence_controls.csv",
    )

    save_csv(
        evidence_lost,
        "lost_candidate_evidence_controls.csv",
    )

    return comparison


# ============================================================
# SUMMARY METRICS
# ============================================================

def safe_percent(numerator, denominator):

    if denominator == 0:
        return None

    return 100 * numerator / denominator


def version_metrics(df):

    total = len(df)

    labels = int(
        df["label_available"].sum()
    )

    evidence = int(
        df["candidate_evidence_available"].sum()
    )

    documents = int(
        df["documents_examined"].sum()
    )

    excerpts = int(
        df["candidate_excerpts"].sum()
    )

    verified_documents = int(
        df["documents_identity_verified"].sum()
    )

    verified_excerpts = int(
        df["verified_excerpts"].sum()
    )

    verified_sources = int(
        df["verified_source_metadata"].sum()
    )

    return {
        "total_controls": total,

        "controls_with_labels": labels,

        "label_coverage_percent":
            safe_percent(labels, total),

        "controls_with_candidate_evidence":
            evidence,

        "candidate_evidence_coverage_percent":
            safe_percent(evidence, total),

        "control_document_matches":
            documents,

        "candidate_excerpts":
            excerpts,

        "identity_policy_consistency_percent":
            safe_percent(
                verified_documents,
                documents,
            ),

        "excerpt_fidelity_percent":
            safe_percent(
                verified_excerpts,
                excerpts,
            ),

        "source_metadata_verification_percent":
            safe_percent(
                verified_sources,
                excerpts,
            ),

        "post_period_document_matches":
            int(
                df[
                    "post_period_documents"
                ].sum()
            ),

        "post_period_excerpts":
            int(
                df[
                    "post_period_excerpts"
                ].sum()
            ),

        "unknown_date_document_matches":
            int(
                df[
                    "unknown_date_documents"
                ].sum()
            ),

        "api_error_controls":
            int(
                (
                    df["retrieval_status"]
                    == "API_ERROR"
                ).sum()
            ),

        "total_api_calls":
            int(df["api_calls"].sum()),

        "mean_execution_seconds":
            float(
                df["execution_seconds"].mean()
            ),

        "median_execution_seconds":
            float(
                df["execution_seconds"].median()
            ),
    }


def build_summary(comparison, audit):

    v1 = read_evaluation(
        BASELINE_DIR
        / "label_retrieval_evaluation.csv"
    )

    v2 = read_evaluation(
        OUTPUT_DIR
        / "label_retrieval_evaluation.csv"
    )

    v1_metrics = version_metrics(v1)

    v2_metrics = version_metrics(v2)

    metric_rows = []

    for metric, before in v1_metrics.items():

        after = v2_metrics[metric]

        change = (
            after - before
            if before is not None
            and after is not None
            else None
        )

        metric_rows.append({
            "metric": metric,
            "v1": before,
            "v2": after,
            "change_v2_minus_v1": change,
        })

    metrics = pd.DataFrame(
        metric_rows
    )

    save_csv(
        metrics,
        "v1_vs_v2_summary_metrics.csv",
    )

    outcome_rows = []

    for outcome, group in comparison.groupby(
        "outcome"
    ):

        n = len(group)

        labels_v1 = int(
            group["label_available_v1"].sum()
        )

        labels_v2 = int(
            group["label_available_v2"].sum()
        )

        evidence_v1 = int(
            group[
                "candidate_evidence_available_v1"
            ].sum()
        )

        evidence_v2 = int(
            group[
                "candidate_evidence_available_v2"
            ].sum()
        )

        outcome_rows.append({
            "outcome": outcome,

            "total_controls": n,

            "labels_v1": labels_v1,

            "labels_v2": labels_v2,

            "label_coverage_v1":
                safe_percent(labels_v1, n),

            "label_coverage_v2":
                safe_percent(labels_v2, n),

            "label_coverage_change_pp":
                100 * (labels_v2 - labels_v1) / n,

            "evidence_v1": evidence_v1,

            "evidence_v2": evidence_v2,

            "evidence_coverage_v1":
                safe_percent(evidence_v1, n),

            "evidence_coverage_v2":
                safe_percent(evidence_v2, n),

            "evidence_coverage_change_pp":
                100 * (
                    evidence_v2 - evidence_v1
                ) / n,
        })

    outcome_comparison = pd.DataFrame(
        outcome_rows
    )

    save_csv(
        outcome_comparison,
        "v1_vs_v2_by_outcome.csv",
    )

    summary = {
        "evaluation_controls":
            EXPECTED_CONTROLS,

        "v1": v1_metrics,

        "v2": v2_metrics,

        "label_coverage_change_pp":
            v2_metrics["label_coverage_percent"]
            - v1_metrics["label_coverage_percent"],

        "evidence_coverage_change_pp":
            v2_metrics[
                "candidate_evidence_coverage_percent"
            ]
            - v1_metrics[
                "candidate_evidence_coverage_percent"
            ],

        "label_controls_gained":
            int(
                (
                    comparison["label_transition"]
                    == "GAINED"
                ).sum()
            ),

        "label_controls_lost":
            int(
                (
                    comparison["label_transition"]
                    == "LOST"
                ).sum()
            ),

        "evidence_controls_gained":
            int(
                (
                    comparison["evidence_transition"]
                    == "GAINED"
                ).sum()
            ),

        "evidence_controls_lost":
            int(
                (
                    comparison["evidence_transition"]
                    == "LOST"
                ).sum()
            ),

        "identity_audit":
            audit,

        "llm_calls": 0,

        "models_retrained": False,

        "classification_thresholds_changed": False,

        "historical_results_modified": False,

        "clinical_relevance_manually_validated":
            False,

        "human_review_required": True,

        "limitations": [
            "V1 and V2 use different search queries "
            "and record limits.",

            "Coverage changes cannot be attributed "
            "solely to alias matching.",

            "API results may change between "
            "retrieval dates.",

            "Execution times depend on cache "
            "availability and network conditions.",

            "Identity verification establishes "
            "consistency with the implemented policy, "
            "not independent clinical validation.",

            "V1 and V2 identity verification "
            "criteria are not identical.",

            "Source verification uses cached records "
            "and does not independently validate "
            "live source links.",

            "Keyword matches do not establish "
            "clinical causality.",

            "Current labels may postdate "
            "the historical evaluation period.",
        ],
    }

    save_json(
        summary,
        "v1_vs_v2_comparison_summary.json",
    )

    print("\n" + "=" * 78)

    print("V1 VERSUS V2 FINAL COMPARISON")

    print("=" * 78)

    print(
        metrics.to_string(index=False)
    )

    print("\nOUTCOME-LEVEL COMPARISON")

    print(
        outcome_comparison.to_string(
            index=False
        )
    )

    print(
        "\nLabel coverage change:",
        round(
            summary[
                "label_coverage_change_pp"
            ],
            4,
        ),
        "percentage points",
    )

    print(
        "Candidate evidence coverage change:",
        round(
            summary[
                "evidence_coverage_change_pp"
            ],
            4,
        ),
        "percentage points",
    )

    print(
        "Newly resolved controls:",
        summary["label_controls_gained"],
    )

    print(
        "Lost label coverage controls:",
        summary["label_controls_lost"],
    )

    print(
        "New candidate evidence controls:",
        summary["evidence_controls_gained"],
    )

    print(
        "Lost candidate evidence controls:",
        summary["evidence_controls_lost"],
    )

    print(
        "\nV2 API error controls:",
        v2_metrics["api_error_controls"],
    )

    if v2_metrics["api_error_controls"]:

        print(
            "WARNING: Resolve API errors "
            "before interpreting coverage changes."
        )

    print("\nLLM calls: 0")

    print("No models retrained.")

    print("Original V1 results preserved.")

    print("Original research questions unchanged.")


# ============================================================
# MAIN
# ============================================================

def main():

    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    sys.stderr.reconfigure(
        encoding="utf-8"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline_path = (
        BASELINE_DIR
        / "label_retrieval_evaluation.csv"
    )

    # Check baseline availability before API requests.

    baseline = read_evaluation(
        baseline_path
    )

    require(
        int(
            baseline["label_available"].sum()
        ) == 86,
        "Unexpected baseline label coverage.",
    )

    require(
        int(
            baseline[
                "candidate_evidence_available"
            ].sum()
        ) == 65,
        "Unexpected baseline evidence coverage.",
    )

    print("=" * 78)

    print(
        "PHARMASIGNAL AI - EXPERIMENT 6C.7"
    )

    print(
        "FULL RETRIEVAL V1 VERSUS V2 EVALUATION"
    )

    print("=" * 78)

    print(
        "Baseline verified:",
        baseline_path,
    )

    print(
        "V2 output directory:",
        OUTPUT_DIR,
    )

    run_v2_evaluation()

    audit = audit_v2_results()

    comparison = compare_versions()

    build_summary(
        comparison,
        audit,
    )

    print("\nSaved results:", OUTPUT_DIR)

    print(
        "\nEXPERIMENT 6C.7 FINISHED"
    )


if __name__ == "__main__":
    main()
