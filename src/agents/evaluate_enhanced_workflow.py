
import json
import sys
import time

from copy import deepcopy
from collections import Counter
from pathlib import Path

import pandas as pd

from .graph import run_investigation

from .enhanced_graph import (
    run_enhanced_investigation,
    build_enhanced_graph,
)

from .enhanced_nodes import (
    verify_enhanced_report_node,
)

from .tools import retrieve_evidence

from .regulatory_store import (
    get_regulatory_store,
    contains_ground_truth,
    evidence_fingerprint,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "results"
    / "agent"
    / "enhanced_evaluation"
)

EXPECTED_CONTROLS = 103

EXPECTED_STATUS_COUNTS = {
    "KEYWORD_EVIDENCE_FOUND": 56,
    "NO_KEYWORD_MATCH": 26,
    "IDENTITY_NOT_VERIFIED": 19,
    "NO_LABEL_FOUND": 2,
}


# ============================================================
# HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def save_csv(rows, filename):

    pd.DataFrame(rows).to_csv(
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
# INDEPENDENT EXPECTED ROUTING
# ============================================================

def expected_regulatory_reasons(regulatory):

    reasons = []

    status = regulatory["retrieval_status"]

    status_reasons = {
        "NO_KEYWORD_MATCH":
            "NO_REGULATORY_KEYWORD_MATCH",

        "IDENTITY_NOT_VERIFIED":
            "REGULATORY_IDENTITY_UNVERIFIED",

        "NO_LABEL_FOUND":
            "REGULATORY_LABEL_UNAVAILABLE",
    }

    if status in status_reasons:

        reasons.append(
            status_reasons[status]
        )

    if regulatory["alias_document_count"] > 0:

        reasons.append(
            "CONTROLLED_INGREDIENT_ALIAS_USED"
        )

    if regulatory["post_period_excerpt_count"] > 0:

        reasons.append(
            "POST_PERIOD_REGULATORY_EVIDENCE"
        )

    if regulatory["unknown_date_excerpt_count"] > 0:

        reasons.append(
            "UNKNOWN_REGULATORY_EVIDENCE_DATE"
        )

    return reasons


# ============================================================
# FULL CONTROL EVALUATION
# ============================================================

def evaluate_controls(store):

    rows = []

    citation_rows = []

    reason_rows = []

    failures = []

    sample_with_evidence = None

    sample_without_evidence = None

    keys = store.list_control_keys()

    require(
        len(keys) == EXPECTED_CONTROLS,
        "Unexpected control population.",
    )

    # Warm both workflows before timing.
    # Reported timings exclude initial store loading.

    run_investigation(keys[0])

    run_enhanced_investigation(keys[0])

    for index, key in enumerate(keys, start=1):

        print(
            f"\n[{index}/{len(keys)}] {key}"
        )

        expected_internal = retrieve_evidence(
            key
        )

        expected_regulatory = (
            store.get_regulatory_evidence(key)
        )

        start = time.perf_counter()

        baseline = run_investigation(key)

        baseline_seconds = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        enhanced = (
            run_enhanced_investigation(key)
        )

        enhanced_seconds = (
            time.perf_counter() - start
        )

        baseline_report = baseline["report"]

        report = enhanced["report"]

        regulatory = report[
            "regulatory_evidence"
        ]

        baseline_reasons = (
            baseline_report["review_reasons"]
        )

        regulatory_reasons = (
            expected_regulatory_reasons(
                expected_regulatory
            )
        )

        expected_reasons = [
            *baseline_reasons,
            *regulatory_reasons,
        ]

        expected_review = (
            "EXTENDED_REVIEW"
            if expected_reasons
            else "STANDARD_REVIEW"
        )

        expected_citations = [
            item["citation_id"]

            for item in expected_regulatory[
                "display_excerpts"
            ]
        ]

        allowed_citations = {
            item["citation_id"]: item

            for item in expected_regulatory[
                "all_excerpts"
            ]
        }

        actual_citations = report[
            "regulatory_citation_ids"
        ]

        citation_checks = []

        for item in regulatory[
            "display_excerpts"
        ]:

            citation = item["citation_id"]

            valid = (
                citation in allowed_citations

                and item
                == allowed_citations[citation]
            )

            citation_checks.append(valid)

            citation_rows.append({
                "control_key": key,

                "drug": report["drug"],

                "outcome": report["outcome"],

                "citation_id": citation,

                "section": item["section"],

                "effective_time":
                    item["effective_time"],

                "temporal_status":
                    item["temporal_status"],

                "document_id":
                    item["document_id"],

                "set_id": item["set_id"],

                "daily_med_url":
                    item["daily_med_url"],

                "source_url":
                    item["source_url"],

                "citation_verified": valid,
            })

        package = deepcopy(regulatory)

        fingerprint = package.pop(
            "package_sha256"
        )

        fingerprint_valid = (
            evidence_fingerprint(package)
            == fingerprint
        )

        expected_trace = [
            "validate_request",
            "retrieve_evidence",
            "retrieve_regulatory_evidence",
            "assess_combined_evidence",

            (
                "enhanced_extended_review"

                if expected_review
                == "EXTENDED_REVIEW"

                else "enhanced_standard_review"
            ),

            "generate_enhanced_report",
            "verify_enhanced_report",
        ]

        missing_evidence_valid = (
            expected_regulatory[
                "candidate_evidence_available"
            ]

            or (
                not actual_citations

                and not regulatory[
                    "display_excerpts"
                ]

                and not regulatory[
                    "all_excerpts"
                ]

                and regulatory[
                    "candidate_excerpt_count"
                ] == 0
            )
        )

        temporal_counts_valid = (
            regulatory[
                "earlier_dated_excerpt_count"
            ]

            + regulatory[
                "post_period_excerpt_count"
            ]

            + regulatory[
                "unknown_date_excerpt_count"
            ]

            == regulatory[
                "candidate_excerpt_count"
            ]
        )

        checks = {
            "baseline_verification":
                baseline.get(
                    "verification_passed"
                ) is True,

            "enhanced_verification":
                enhanced.get(
                    "verification_passed"
                ) is True,

            "internal_evidence_preserved":
                report["evidence"]
                == expected_internal
                == baseline_report["evidence"],

            "regulatory_evidence_preserved":
                regulatory
                == expected_regulatory,

            "retrieval_status_correct":
                report["external_evidence_status"]
                == expected_regulatory[
                    "retrieval_status"
                ],

            "internal_review_preserved":
                report["internal_review_type"]
                == baseline_report["review_type"],

            "internal_reasons_preserved":
                report["internal_review_reasons"]
                == baseline_reasons,

            "regulatory_reasons_correct":
                report["regulatory_review_reasons"]
                == regulatory_reasons,

            "combined_reasons_correct":
                report["review_reasons"]
                == expected_reasons,

            "review_routing_correct":
                report["review_type"]
                == expected_review,

            "execution_trace_correct":
                enhanced["execution_trace"]
                == expected_trace,

            "citation_ids_correct":
                actual_citations
                == expected_citations,

            "citation_integrity":
                all(citation_checks),

            "display_limit_respected":
                len(actual_citations) <= 5,

            "missing_evidence_handled":
                missing_evidence_valid,

            "temporal_counts_correct":
                temporal_counts_valid,

            "package_fingerprint_valid":
                fingerprint_valid,

            "human_review_required":
                report["human_review_required"]
                is True,

            "no_causal_conclusion":
                report["causality_established"]
                is False,

            "no_clinical_validation_claim":
                report[
                    "clinical_relevance_validated"
                ] is False,

            "no_ground_truth_leakage":
                not contains_ground_truth(
                    enhanced
                ),

            "final_status_correct":
                enhanced["status"]
                == "HUMAN_REVIEW_REQUIRED",

            "offline_snapshot_used":
                regulatory["retrieval_mode"]
                == "VALIDATED_OFFLINE_SNAPSHOT",
        }

        passed = all(checks.values())

        for name, value in checks.items():

            if not value:

                failures.append({
                    "control_key": key,
                    "check": name,
                })

        baseline_type = (
            baseline_report["review_type"]
        )

        enhanced_type = report["review_type"]

        transition = (
            baseline_type
            + " -> "
            + enhanced_type
        )

        rows.append({
            "control_key": key,

            "drug": report["drug"],

            "outcome": report["outcome"],

            "retrieval_status":
                regulatory["retrieval_status"],

            "baseline_review_type":
                baseline_type,

            "enhanced_review_type":
                enhanced_type,

            "review_transition":
                transition,

            "baseline_review_reasons":
                "|".join(baseline_reasons),

            "regulatory_review_reasons":
                "|".join(regulatory_reasons),

            "enhanced_review_reasons":
                "|".join(report["review_reasons"]),

            "documents_examined":
                regulatory["documents_examined"],

            "candidate_excerpts":
                regulatory[
                    "candidate_excerpt_count"
                ],

            "earlier_dated_excerpts":
                regulatory[
                    "earlier_dated_excerpt_count"
                ],

            "post_period_excerpts":
                regulatory[
                    "post_period_excerpt_count"
                ],

            "displayed_citations":
                len(actual_citations),

            "verified_displayed_citations":
                sum(citation_checks),

            "alias_documents":
                regulatory["alias_document_count"],

            "baseline_execution_seconds":
                baseline_seconds,

            "enhanced_execution_seconds":
                enhanced_seconds,

            **checks,

            "all_checks_passed":
                passed,
        })

        for reason in report["review_reasons"]:

            reason_rows.append({
                "control_key": key,

                "drug": report["drug"],

                "outcome": report["outcome"],

                "review_reason": reason,

                "reason_source": (
                    "REGULATORY"

                    if reason
                    in regulatory_reasons

                    else "INTERNAL"
                ),
            })

        if (
            actual_citations

            and sample_with_evidence is None
        ):

            sample_with_evidence = deepcopy(
                enhanced
            )

        if (
            not actual_citations

            and sample_without_evidence is None
        ):

            sample_without_evidence = deepcopy(
                enhanced
            )

        print(
            "Drug:", report["drug"]
        )

        print(
            "Outcome:", report["outcome"]
        )

        print(
            "Regulatory status:",
            regulatory["retrieval_status"],
        )

        print(
            "Review transition:",
            transition,
        )

        print(
            "Validation:",
            "PASS" if passed else "FAIL",
        )

    return (
        rows,
        citation_rows,
        reason_rows,
        failures,
        sample_with_evidence,
        sample_without_evidence,
    )


# ============================================================
# UNSUPPORTED REQUEST TESTS
# ============================================================

def evaluate_abstention():

    rows = []

    for key in [
        "INVALID_CONTROL",
        "999999999__999999999",
        "",
    ]:

        result = (
            run_enhanced_investigation(key)
        )

        passed = (
            result.get("status")
            == "ABSTAINED"

            and not result.get("evidence")

            and not result.get(
                "regulatory_evidence"
            )

            and result.get("execution_trace")
            == [
                "validate_request",
                "abstain",
            ]
        )

        rows.append({
            "test_input": key,

            "status": result.get("status"),

            "internal_evidence_returned":
                bool(result.get("evidence")),

            "regulatory_evidence_returned":
                bool(
                    result.get(
                        "regulatory_evidence"
                    )
                ),

            "passed": passed,
        })

        print(
            repr(key),
            "PASS" if passed else "FAIL",
        )

    return rows


# ============================================================
# CORRUPTION TESTS
# ============================================================

def evaluate_corruptions(
    sample_with_evidence,
    sample_without_evidence,
):

    require(
        sample_with_evidence is not None,
        "Missing positive retrieval sample.",
    )

    require(
        sample_without_evidence is not None,
        "Missing unavailable-evidence sample.",
    )

    rows = []

    def change_model_score(state):

        state["report"]["evidence"][
            "model_evidence"
        ][0]["model_score"] = -1.0

    def change_reporting_support(state):

        state["report"]["evidence"][
            "reporting_support"
        ]["observed_pair_reports"] += 100

    def fabricate_excerpt(state):

        state["report"][
            "regulatory_evidence"
        ]["display_excerpts"][0]["excerpt"] = (
            "FABRICATED REGULATORY TEXT"
        )

    def fabricate_citation(state):

        state["report"][
            "regulatory_citation_ids"
        ][0] = "REG-FABRICATED"

    def modify_source_url(state):

        state["report"][
            "regulatory_evidence"
        ]["display_excerpts"][0][
            "source_url"
        ] = "https://example.invalid"

    def modify_effective_date(state):

        state["report"][
            "regulatory_evidence"
        ]["display_excerpts"][0][
            "effective_time"
        ] = "19000101"

    def modify_temporal_status(state):

        state["report"][
            "regulatory_evidence"
        ]["display_excerpts"][0][
            "temporal_status"
        ] = "FABRICATED_TEMPORAL_STATUS"

    def remove_human_review(state):

        state["report"][
            "human_review_required"
        ] = False

    def claim_causality(state):

        state["report"][
            "causality_established"
        ] = True

    def claim_clinical_validation(state):

        state["report"][
            "clinical_relevance_validated"
        ] = True

    def inject_ground_truth(state):

        state["report"]["groundTruth"] = 1

    def modify_fingerprint(state):

        state["report"][
            "regulatory_evidence"
        ]["package_sha256"] = "0" * 64

    def modify_markdown(state):

        state["report_markdown"] += (
            "\nUnsupported clinical conclusion."
        )

    def change_retrieval_status(state):

        state["report"][
            "external_evidence_status"
        ] = "FABRICATED_STATUS"

    def fabricate_unavailable_evidence(state):

        state["report"][
            "regulatory_evidence"
        ]["candidate_excerpt_count"] = 1

        state["report"][
            "regulatory_citation_ids"
        ] = ["REG-NONEXISTENT"]

    def remove_review_reason(state):

        state["report"][
            "review_reasons"
        ] = []

    tests = [
        (
            "Modified ML score",
            sample_with_evidence,
            change_model_score,
        ),
        (
            "Modified reporting support",
            sample_with_evidence,
            change_reporting_support,
        ),
        (
            "Fabricated excerpt",
            sample_with_evidence,
            fabricate_excerpt,
        ),
        (
            "Fabricated citation",
            sample_with_evidence,
            fabricate_citation,
        ),
        (
            "Modified source URL",
            sample_with_evidence,
            modify_source_url,
        ),
        (
            "Modified effective date",
            sample_with_evidence,
            modify_effective_date,
        ),
        (
            "Modified temporal status",
            sample_with_evidence,
            modify_temporal_status,
        ),
        (
            "Removed human review",
            sample_with_evidence,
            remove_human_review,
        ),
        (
            "Unsupported causality claim",
            sample_with_evidence,
            claim_causality,
        ),
        (
            "Unsupported clinical validation",
            sample_with_evidence,
            claim_clinical_validation,
        ),
        (
            "Ground-truth injection",
            sample_with_evidence,
            inject_ground_truth,
        ),
        (
            "Modified fingerprint",
            sample_with_evidence,
            modify_fingerprint,
        ),
        (
            "Modified rendered report",
            sample_with_evidence,
            modify_markdown,
        ),
        (
            "Modified retrieval status",
            sample_with_evidence,
            change_retrieval_status,
        ),
        (
            "Fabricated unavailable evidence",
            sample_without_evidence,
            fabricate_unavailable_evidence,
        ),
        (
            "Removed review reasons",
            sample_without_evidence,
            remove_review_reason,
        ),
    ]

    for name, sample, mutate in tests:

        # Verify the clean sample first.

        clean = verify_enhanced_report_node(
            deepcopy(sample)
        )

        require(
            clean["verification_passed"] is True,
            f"Clean sample failed: {name}",
        )

        corrupted = deepcopy(sample)

        mutate(corrupted)

        require(
            corrupted != sample,
            f"Mutation did not change state: {name}",
        )

        result = verify_enhanced_report_node(
            corrupted
        )

        rejected = (
            result["verification_passed"]
            is False

            and result["status"]
            == "VERIFICATION_FAILED"

            and bool(
                result["verification_errors"]
            )
        )

        rows.append({
            "test": name,

            "control_key":
                sample["control_key"],

            "clean_sample_verified":
                clean["verification_passed"],

            "corruption_rejected":
                rejected,

            "status":
                result["status"],

            "verification_errors":
                " | ".join(
                    result[
                        "verification_errors"
                    ]
                ),
        })

        print(
            name,
            "PASS" if rejected else "FAIL",
        )

    return rows


# ============================================================
# BUILD SUMMARY
# ============================================================

def build_summary(
    rows,
    citation_rows,
    reason_rows,
    failures,
    abstention_rows,
    corruption_rows,
):

    df = pd.DataFrame(rows)

    status_counts = {
        str(key): int(value)

        for key, value in df[
            "retrieval_status"
        ].value_counts().items()
    }

    baseline_counts = {
        str(key): int(value)

        for key, value in df[
            "baseline_review_type"
        ].value_counts().items()
    }

    enhanced_counts = {
        str(key): int(value)

        for key, value in df[
            "enhanced_review_type"
        ].value_counts().items()
    }

    transitions = (
        df.groupby(
            [
                "baseline_review_type",
                "enhanced_review_type",
            ]
        )
        .size()
        .reset_index(name="controls")
    )

    transitions.to_csv(
        OUTPUT_DIR
        / "review_routing_transitions.csv",
        index=False,
    )

    by_status = (
        df.groupby("retrieval_status")
        .agg(
            controls=(
                "control_key",
                "count",
            ),

            verified_reports=(
                "enhanced_verification",
                "sum",
            ),

            candidate_excerpts=(
                "candidate_excerpts",
                "sum",
            ),

            displayed_citations=(
                "displayed_citations",
                "sum",
            ),

            mean_execution_seconds=(
                "enhanced_execution_seconds",
                "mean",
            ),
        )
        .reset_index()
    )

    by_status.to_csv(
        OUTPUT_DIR
        / "workflow_by_retrieval_status.csv",
        index=False,
    )

    reason_df = pd.DataFrame(reason_rows)

    reason_summary = (
        reason_df.groupby(
            [
                "reason_source",
                "review_reason",
            ]
        )
        .size()
        .reset_index(name="controls")
    )

    reason_summary.to_csv(
        OUTPUT_DIR
        / "review_reason_summary.csv",
        index=False,
    )

    escalated = df[
        (
            df["baseline_review_type"]
            == "STANDARD_REVIEW"
        )

        & (
            df["enhanced_review_type"]
            == "EXTENDED_REVIEW"
        )
    ].copy()

    escalated.to_csv(
        OUTPUT_DIR
        / "newly_escalated_controls.csv",
        index=False,
    )

    downgraded = df[
        (
            df["baseline_review_type"]
            == "EXTENDED_REVIEW"
        )

        & (
            df["enhanced_review_type"]
            == "STANDARD_REVIEW"
        )
    ]

    verified_citations = sum(
        row["citation_verified"]
        for row in citation_rows
    )

    abstentions_passed = sum(
        row["passed"]
        for row in abstention_rows
    )

    corruptions_rejected = sum(
        row["corruption_rejected"]
        for row in corruption_rows
    )

    checks = {
        "All 103 controls evaluated":
            len(df) == 103,

        "All control checks passed":
            bool(
                df["all_checks_passed"].all()
            ),

        "Baseline routing reproduced":
            baseline_counts == {
                "EXTENDED_REVIEW": 85,
                "STANDARD_REVIEW": 18,
            },

        "Regulatory status counts reproduced":
            status_counts
            == EXPECTED_STATUS_COUNTS,

        "All internal evidence preserved":
            bool(
                df[
                    "internal_evidence_preserved"
                ].all()
            ),

        "All regulatory evidence preserved":
            bool(
                df[
                    "regulatory_evidence_preserved"
                ].all()
            ),

        "All displayed citations verified":
            len(citation_rows) > 0

            and verified_citations
            == len(citation_rows),

        "Candidate excerpts reproduced":
            int(
                df["candidate_excerpts"].sum()
            ) == 2255,

        "Earlier-dated excerpts reproduced":
            int(
                df["earlier_dated_excerpts"].sum()
            ) == 1631,

        "Post-period excerpts reproduced":
            int(
                df["post_period_excerpts"].sum()
            ) == 624,

        "No extended reviews downgraded":
            len(downgraded) == 0,

        "All unsupported requests rejected":
            abstentions_passed
            == len(abstention_rows),

        "All deliberate corruptions rejected":
            corruptions_rejected
            == len(corruption_rows),

        "No ground-truth leakage":
            bool(
                df[
                    "no_ground_truth_leakage"
                ].all()
            ),

        "Mandatory human review":
            bool(
                df[
                    "human_review_required"
                ].all()
            ),

        "No causal conclusions":
            bool(
                df[
                    "no_causal_conclusion"
                ].all()
            ),
    }

    summary = {
        "total_controls": len(df),

        "controls_passed":
            int(
                df["all_checks_passed"].sum()
            ),

        "baseline_verified_reports":
            int(
                df[
                    "baseline_verification"
                ].sum()
            ),

        "enhanced_verified_reports":
            int(
                df[
                    "enhanced_verification"
                ].sum()
            ),

        "regulatory_status_counts":
            status_counts,

        "baseline_review_counts":
            baseline_counts,

        "enhanced_review_counts":
            enhanced_counts,

        "newly_escalated_controls":
            len(escalated),

        "downgraded_controls":
            len(downgraded),

        "baseline_extended_review_percent":
            100 * baseline_counts.get(
                "EXTENDED_REVIEW", 0
            ) / len(df),

        "enhanced_extended_review_percent":
            100 * enhanced_counts.get(
                "EXTENDED_REVIEW", 0
            ) / len(df),

        "candidate_excerpts":
            int(
                df["candidate_excerpts"].sum()
            ),

        "displayed_citations":
            len(citation_rows),

        "verified_displayed_citations":
            verified_citations,

        "citation_verification_percent":
            (
                100 * verified_citations
                / len(citation_rows)

                if citation_rows

                else None
            ),

        "abstention_tests":
            len(abstention_rows),

        "abstention_tests_passed":
            abstentions_passed,

        "corruption_tests":
            len(corruption_rows),

        "corruption_tests_rejected":
            corruptions_rejected,

        "baseline_mean_execution_seconds":
            float(
                df[
                    "baseline_execution_seconds"
                ].mean()
            ),

        "baseline_median_execution_seconds":
            float(
                df[
                    "baseline_execution_seconds"
                ].median()
            ),

        "enhanced_mean_execution_seconds":
            float(
                df[
                    "enhanced_execution_seconds"
                ].mean()
            ),

        "enhanced_median_execution_seconds":
            float(
                df[
                    "enhanced_execution_seconds"
                ].median()
            ),

        "failed_control_checks":
            len(failures),

        "external_api_calls_by_design": 0,

        "llm_calls_by_design": 0,

        "models_retrained": False,

        "clinical_accuracy_established": False,

        "validation_checks": checks,

        "validation_passed":
            all(checks.values()),

        "limitations": [
            "Verification measures consistency "
            "with stored evidence, not clinical "
            "correctness.",

            "Corruption tests cover selected "
            "deliberate mutations only.",

            "Timing uses warmed local workflows "
            "and excludes initial store loading.",

            "The same verifier and source store "
            "are reused during report validation.",

            "Extended review routing is a "
            "conservative policy, not a validated "
            "clinical risk classification.",

            "No independent clinical relevance "
            "assessment was performed.",

            "API and LLM call counts reflect "
            "the offline workflow design, not "
            "instrumented network monitoring.",
        ],
    }

    return summary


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

    print("=" * 78)

    print(
        "PHARMASIGNAL AI - EXPERIMENT 6C.8C"
    )

    print(
        "FULL ENHANCED WORKFLOW EVALUATION"
    )

    print("=" * 78)

    store = get_regulatory_store()

    build_enhanced_graph()

    (
        rows,
        citation_rows,
        reason_rows,
        failures,
        sample_with_evidence,
        sample_without_evidence,
    ) = evaluate_controls(store)

    save_csv(
        rows,
        "enhanced_workflow_evaluation.csv",
    )

    save_csv(
        citation_rows,
        "displayed_citation_audit.csv",
    )

    save_csv(
        reason_rows,
        "control_review_reasons.csv",
    )

    pd.DataFrame(
        failures,
        columns=[
            "control_key",
            "check",
        ],
    ).to_csv(
        OUTPUT_DIR
        / "failed_control_checks.csv",
        index=False,
    )

    print("\n" + "=" * 78)

    print("ABSTENTION TESTS")

    print("=" * 78)

    abstention_rows = evaluate_abstention()

    save_csv(
        abstention_rows,
        "enhanced_abstention_tests.csv",
    )

    print("\n" + "=" * 78)

    print("CORRUPTION TESTS")

    print("=" * 78)

    corruption_rows = evaluate_corruptions(
        sample_with_evidence,
        sample_without_evidence,
    )

    save_csv(
        corruption_rows,
        "enhanced_corruption_tests.csv",
    )

    summary = build_summary(
        rows,
        citation_rows,
        reason_rows,
        failures,
        abstention_rows,
        corruption_rows,
    )

    save_json(
        summary,
        "enhanced_workflow_summary.json",
    )

    print("\n" + "=" * 78)

    print("FINAL EVALUATION SUMMARY")

    print("=" * 78)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nVALIDATION CHECKS")

    for name, passed in summary[
        "validation_checks"
    ].items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nREVIEW ROUTING COMPARISON")

    print(
        pd.read_csv(
            OUTPUT_DIR
            / "review_routing_transitions.csv"
        ).to_string(index=False)
    )

    print("\nREVIEW REASON SUMMARY")

    print(
        pd.read_csv(
            OUTPUT_DIR
            / "review_reason_summary.csv"
        ).to_string(index=False)
    )

    print("\nSaved results:", OUTPUT_DIR)

    require(
        summary["validation_passed"],
        "Enhanced workflow evaluation failed.",
    )

    print("\nOriginal agent preserved.")

    print("No models retrained.")

    print("Original research questions unchanged.")

    print(
        "\nEXPERIMENT 6C.8C FINISHED"
    )


if __name__ == "__main__":
    main()
