
import argparse
import json
import sys

from pathlib import Path

from .enhanced_graph import (
    run_enhanced_investigation,
)

from .tools import search_controls


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "results"
    / "agent"
    / "reports"
    / "enhanced"
)

DEFAULT_CONTROL = "1333357__500000301"


def main():

    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    sys.stderr.reconfigure(
        encoding="utf-8"
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control-key",
        default=DEFAULT_CONTROL,
    )

    parser.add_argument(
        "--drug",
        default="",
    )

    parser.add_argument(
        "--outcome",
        default="",
    )

    args = parser.parse_args()

    control_key = args.control_key

    if args.drug or args.outcome:

        matches = search_controls(
            drug=args.drug,
            outcome=args.outcome,
        )

        if len(matches) != 1:

            print(
                "Expected exactly one supported "
                "drug-outcome control."
            )

            print(
                json.dumps(
                    matches,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            return

        control_key = matches[0][
            "canonical_control_key"
        ]

    print("=" * 78)

    print(
        "PHARMASIGNAL AI - EXPERIMENT 6C.8B"
    )

    print(
        "ENHANCED SAFETY REVIEW AGENT"
    )

    print("=" * 78)

    result = run_enhanced_investigation(
        control_key
    )

    print("\nWORKFLOW STATUS")

    print(
        "Control:", control_key
    )

    print(
        "Status:", result["status"]
    )

    print(
        "Verification:",
        result.get("verification_passed"),
    )

    print(
        "Execution trace:",
        " -> ".join(
            result.get(
                "execution_trace", []
            )
        ),
    )

    if result["status"] == "ABSTAINED":

        print(
            result["report_markdown"]
        )

        return

    if not result.get(
        "verification_passed"
    ):

        print(
            json.dumps(
                result.get(
                    "verification_errors", []
                ),
                indent=2,
            )
        )

        raise RuntimeError(
            "Enhanced report verification failed."
        )

    report = result["report"]

    regulatory = report[
        "regulatory_evidence"
    ]

    print("\nINVESTIGATION SUMMARY")

    print("Drug:", report["drug"])

    print("Outcome:", report["outcome"])

    print(
        "Internal review type:",
        report["internal_review_type"],
    )

    print(
        "Enhanced review type:",
        report["review_type"],
    )

    print(
        "Review reasons:",
        report["review_reasons"],
    )

    print(
        "Regulatory status:",
        regulatory["retrieval_status"],
    )

    print(
        "Regulatory documents:",
        regulatory["documents_examined"],
    )

    print(
        "Candidate excerpts:",
        regulatory["candidate_excerpt_count"],
    )

    print(
        "Earlier-dated excerpts:",
        regulatory["earlier_dated_excerpt_count"],
    )

    print(
        "Post-period excerpts:",
        regulatory["post_period_excerpt_count"],
    )

    print(
        "Displayed citations:",
        report["regulatory_citation_ids"],
    )

    print(
        "Human review required:",
        report["human_review_required"],
    )

    print(
        "Causality established:",
        report["causality_established"],
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_DIR
        / f"{control_key}_enhanced_review.json"
    )

    markdown_path = (
        OUTPUT_DIR
        / f"{control_key}_enhanced_review.md"
    )

    json_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    markdown_path.write_text(
        result["report_markdown"],
        encoding="utf-8",
    )

    print("\nSaved:", json_path)

    print("Saved:", markdown_path)

    print("\nAPI calls: 0")

    print("LLM calls: 0")

    print("Original agent unchanged.")

    print(
        "\nEXPERIMENT 6C.8B SAMPLE FINISHED"
    )


if __name__ == "__main__":
    main()
