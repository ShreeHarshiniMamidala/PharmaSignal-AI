
import copy
import json
import time
from pathlib import Path

import pandas as pd

from .graph import build_graph

from .nodes import verify_report_node

from .tools import (
    list_available_controls,
    retrieve_evidence,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "results" / "agent" / "tables"


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def main():

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6B")
    print("WORKFLOW EVALUATION")
    print("=" * 78)

    graph = build_graph()

    controls = list_available_controls()

    records = []

    sample_result = None

    for _, control in controls.iterrows():

        key = control["canonical_control_key"]

        start = time.perf_counter()

        result = graph.invoke({
            "control_key": key,
            "execution_trace": [],
            "status": "STARTED",
        })

        elapsed = time.perf_counter() - start

        evidence = retrieve_evidence(key)

        support = evidence["reporting_support"]

        statistics = evidence["statistical_evidence"]

        disagreement = evidence["model_disagreement"]

        lower = statistics["ror_ci_lower"]

        upper = statistics["ror_ci_upper"]

        missing = any(
            statistics[field] is None
            for field in [
                "ror",
                "prr",
                "ic",
                "ror_ci_lower",
                "ror_ci_upper",
            ]
        )

        includes_null = (
            lower is not None
            and upper is not None
            and lower <= 1 <= upper
        )

        expected_extended = (
            support["observed_pair_reports"] < 5
            or disagreement["models_disagree"]
            or includes_null
            or missing
        )

        expected_route = (
            "EXTENDED_REVIEW"
            if expected_extended
            else "STANDARD_REVIEW"
        )

        expected_node = (
            "extended_review"
            if expected_extended
            else "standard_review"
        )

        routing_correct = (
            result["review_type"] == expected_route
            and expected_node in result["execution_trace"]
        )

        evidence_correct = (
            result["report"]["evidence"] == evidence
        )

        records.append({
            "control_key": key,
            "drug": evidence["drug"],
            "outcome": evidence["outcome"],
            "review_type": result["review_type"],
            "expected_review_type": expected_route,
            "routing_correct": routing_correct,
            "evidence_correct": evidence_correct,
            "verification_passed": result[
                "verification_passed"
            ],
            "low_support": support[
                "low_support_warning"
            ],
            "model_disagreement": disagreement[
                "models_disagree"
            ],
            "ror_interval_includes_null": includes_null,
            "missing_statistics": missing,
            "human_review_required": result[
                "report"
            ]["human_review_required"],
            "status": result["status"],
            "execution_seconds": elapsed,
            "execution_trace": " -> ".join(
                result["execution_trace"]
            ),
        })

        if sample_result is None:

            sample_result = result

    df = pd.DataFrame(records)

    # --------------------------------------------------------
    # Unsupported request tests
    # --------------------------------------------------------

    invalid_keys = [
        "",
        "INVALID_CONTROL",
        "999999999__999999999",
    ]

    invalid_results = []

    for key in invalid_keys:

        result = graph.invoke({
            "control_key": key,
            "execution_trace": [],
        })

        passed = (
            result["status"] == "ABSTAINED"
            and "report" not in result
            and "evidence" not in result
            and "retrieve_evidence"
            not in result["execution_trace"]
        )

        invalid_results.append({
            "control_key": key,
            "status": result["status"],
            "abstention_correct": passed,
        })

    invalid_df = pd.DataFrame(
        invalid_results
    )

    # --------------------------------------------------------
    # Deliberate corruption tests
    # --------------------------------------------------------

    corruption_results = []

    mutations = [
        (
            "Modified model score",
            lambda report: report["evidence"][
                "model_evidence"
            ][0].update({"model_score": 0.123456}),
        ),
        (
            "Modified report count",
            lambda report: report["evidence"][
                "reporting_support"
            ].update({"observed_pair_reports": 999999}),
        ),
        (
            "Unsupported causal claim",
            lambda report: report.update({
                "causality_established": True
            }),
        ),
        (
            "Human review removed",
            lambda report: report.update({
                "human_review_required": False
            }),
        ),
        (
            "Ground-truth leakage",
            lambda report: report.update({
                "groundTruth": 1
            }),
        ),
        (
            "Fabricated external evidence status",
            lambda report: report.update({
                "external_evidence_status": "RETRIEVED"
            }),
        ),
    ]

    for name, mutate in mutations:

        corrupted = copy.deepcopy(
            sample_result
        )

        mutate(corrupted["report"])

        verification = verify_report_node(
            corrupted
        )

        rejected = not verification[
            "verification_passed"
        ]

        corruption_results.append({
            "test": name,
            "corruption_rejected": rejected,
            "verification_errors": " | ".join(
                verification["verification_errors"]
            ),
        })

    corruption_df = pd.DataFrame(
        corruption_results
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {
        "total_controls": len(df),
        "standard_reviews": int(
            (df["review_type"] == "STANDARD_REVIEW").sum()
        ),
        "extended_reviews": int(
            (df["review_type"] == "EXTENDED_REVIEW").sum()
        ),
        "correct_routing": int(
            df["routing_correct"].sum()
        ),
        "correct_evidence": int(
            df["evidence_correct"].sum()
        ),
        "verified_reports": int(
            df["verification_passed"].sum()
        ),
        "human_review_required": int(
            df["human_review_required"].sum()
        ),
        "low_support_controls": int(
            df["low_support"].sum()
        ),
        "model_disagreement_controls": int(
            df["model_disagreement"].sum()
        ),
        "ror_interval_includes_null": int(
            df["ror_interval_includes_null"].sum()
        ),
        "missing_statistics_controls": int(
            df["missing_statistics"].sum()
        ),
        "unsupported_request_tests": len(invalid_df),
        "correct_abstentions": int(
            invalid_df["abstention_correct"].sum()
        ),
        "corruption_tests": len(corruption_df),
        "corruptions_rejected": int(
            corruption_df["corruption_rejected"].sum()
        ),
        "mean_execution_seconds": float(
            df["execution_seconds"].mean()
        ),
        "median_execution_seconds": float(
            df["execution_seconds"].median()
        ),
        "llm_calls": 0,
        "external_api_calls": 0,
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT / "workflow_evaluation.csv",
        index=False,
    )

    invalid_df.to_csv(
        OUTPUT / "workflow_abstention_tests.csv",
        index=False,
    )

    corruption_df.to_csv(
        OUTPUT / "workflow_corruption_tests.csv",
        index=False,
    )

    with open(
        OUTPUT / "workflow_summary.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 78)
    print("EXPERIMENT 6B SUMMARY")
    print("=" * 78)

    print(
        json.dumps(summary, indent=2)
    )

    print("\nCORRUPTION TEST RESULTS")

    print(
        corruption_df.to_string(index=False)
    )

    require(
        summary["total_controls"] == 103,
        "Unexpected control count.",
    )

    require(
        summary["correct_routing"] == 103,
        "Routing verification failed.",
    )

    require(
        summary["correct_evidence"] == 103,
        "Evidence verification failed.",
    )

    require(
        summary["verified_reports"] == 103,
        "Report verification failed.",
    )

    require(
        summary["human_review_required"] == 103,
        "Human review requirement failed.",
    )

    require(
        summary["low_support_controls"] == 60,
        "Low-support count mismatch.",
    )

    require(
        summary["model_disagreement_controls"] == 69,
        "Model disagreement count mismatch.",
    )

    require(
        summary["correct_abstentions"]
        == len(invalid_keys),
        "Abstention verification failed.",
    )

    require(
        summary["corruptions_rejected"]
        == len(mutations),
        "Corruption detection failed.",
    )

    print("\nAll workflow validation checks: PASS")

    print("Original research results preserved.")

    print("No models retrained.")

    print("No thresholds changed.")

    print(
        "\nEXPERIMENT 6B COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
