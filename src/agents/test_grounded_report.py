
"""
PharmaSignal AI
Experiment 6D.4C - Grounded Report Evaluation

Evaluates full and minimum reports across
all 103 temporal reference controls.

No external API calls are made.
"""

import copy
import json
import sys
import time

from pathlib import Path

import pandas as pd

from src.agents.llm_context import (
    build_evidence_context,
    fingerprint,
    contains_ground_truth,
)

from src.agents.claim_selection import (
    build_selection_context,
    build_reference_selection,
)

from src.agents.grounded_report import (
    render_grounded_report,
    render_grounded_markdown,
    verify_grounded_report,
    verify_report_fingerprint,
)


ROOT = Path(__file__).resolve().parents[2]

LLM_DIR = ROOT / "results" / "agent" / "llm"

OUTPUT_DIR = LLM_DIR / "grounded_reports"

SELECTION_FILE = (
    LLM_DIR
    / "claim_selection"
    / "reference_selections_all.json"
)

SAMPLE_CONTROL = "1333357__500000301"


def save_json(path, payload):

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():

    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports_dir = OUTPUT_DIR / "reports"

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.4C")
    print("GROUNDED REPORT EVALUATION")
    print("=" * 78)

    previous_selections = json.loads(
        SELECTION_FILE.read_text(
            encoding="utf-8"
        )
    )

    selection_map = {
        row["control_key"]: row
        for row in previous_selections
    }

    if (
        len(previous_selections) != 103
        or len(selection_map) != 103
    ):

        raise ValueError(
            "Expected 103 unique selections."
        )

    rows = []

    sample_context = None
    sample_selection = None
    sample_report = None
    sample_markdown = None

    for index, key in enumerate(
        sorted(selection_map),
        start=1,
    ):

        context = build_evidence_context(key)

        selection_context = (
            build_selection_context(context)
        )

        selection = build_reference_selection(
            context
        )

        # Ensure earlier selections are preserved.

        previous_selection_reproduced = (
            selection == selection_map[key]
        )

        start = time.perf_counter()

        report = render_grounded_report(
            context,
            selection,
        )

        markdown = render_grounded_markdown(
            report
        )

        elapsed = (
            time.perf_counter() - start
        )

        verification = verify_grounded_report(
            context,
            selection,
            report,
            markdown,
        )

        # =====================================
        # MINIMUM MANDATORY REPORT
        # =====================================

        minimum_selection = copy.deepcopy(
            selection
        )

        minimum_selection[
            "selected_claim_ids"
        ] = selection_context[
            "required_claim_ids"
        ]

        minimum_selection[
            "selected_action_ids"
        ] = selection_context[
            "required_action_ids"
        ]

        minimum_report = render_grounded_report(
            context,
            minimum_selection,
        )

        minimum_markdown = (
            render_grounded_markdown(
                minimum_report
            )
        )

        minimum_verification = (
            verify_grounded_report(
                context,
                minimum_selection,
                minimum_report,
                minimum_markdown,
            )
        )

        # =====================================
        # VERIFY ORDER PRESERVATION
        # =====================================

        reordered_selection = copy.deepcopy(
            selection
        )

        reordered_selection[
            "selected_claim_ids"
        ].reverse()

        reordered_selection[
            "selected_action_ids"
        ].reverse()

        reordered_report = (
            render_grounded_report(
                context,
                reordered_selection,
            )
        )

        order_preserved = (
            [
                row["claim_id"]
                for row in reordered_report[
                    "observations"
                ]
            ]
            == reordered_selection[
                "selected_claim_ids"
            ]
            and
            [
                row["action_id"]
                for row in reordered_report[
                    "investigation_actions"
                ]
            ]
            == reordered_selection[
                "selected_action_ids"
            ]
        )

        # =====================================
        # VERIFY ORIGINAL STATEMENTS
        # =====================================

        exact_claims = all(
            claim["statement"]
            == selection_context["claims"][
                claim["claim_id"]
            ]["statement"]
            for claim in report["observations"]
        )

        exact_actions = all(
            action["statement"]
            == selection_context["actions"][
                action["action_id"]
            ]["statement"]
            for action in report[
                "investigation_actions"
            ]
        )

        exact_citations = all(
            item == context["evidence_registry"][
                evidence_id
            ]
            for evidence_id, item in (
                report["citations"].items()
            )
        )

        expected_citation_ids = {
            evidence_id
            for item in (
                report["observations"]
                + report["investigation_actions"]
            )
            for evidence_id in item["evidence_ids"]
        }

        citation_coverage = (
            set(report["citations"])
            == expected_citation_ids
        )

        coverage = report["coverage"]

        minimum_coverage = (
            minimum_report["coverage"]
        )

        checks = {
            "previous_selection_reproduced": (
                previous_selection_reproduced
            ),

            "full_report_verified": (
                verification["verification_passed"]
            ),

            "minimum_report_verified": (
                minimum_verification[
                    "verification_passed"
                ]
            ),

            "fingerprint_valid": (
                verify_report_fingerprint(report)
            ),

            "exact_claim_statements": exact_claims,

            "exact_action_statements": exact_actions,

            "exact_citation_content": exact_citations,

            "complete_citation_coverage": (
                citation_coverage
            ),

            "selection_order_preserved": (
                order_preserved
            ),

            "mandatory_claim_coverage": (
                coverage["required_claims"]
                == coverage[
                    "required_claims_selected"
                ]
                and
                minimum_coverage[
                    "required_claims"
                ]
                == minimum_coverage[
                    "required_claims_selected"
                ]
            ),

            "mandatory_action_coverage": (
                coverage["required_actions"]
                == coverage[
                    "required_actions_selected"
                ]
                and
                minimum_coverage[
                    "required_actions"
                ]
                == minimum_coverage[
                    "required_actions_selected"
                ]
            ),

            "no_ground_truth_fields": (
                not contains_ground_truth(report)
                and
                not contains_ground_truth(
                    minimum_report
                )
            ),

            "human_review_required": (
                report["human_review_required"]
                is True
            ),

            "no_causal_claim": (
                report["causality_established"]
                is False
            ),

            "no_clinical_validation_claim": (
                report[
                    "clinical_relevance_validated"
                ]
                is False
            ),

            "no_llm_generated_text": (
                report[
                    "llm_generated_report_text"
                ]
                is False
            ),
        }

        passed = all(checks.values())

        rows.append({
            "control_key": key,
            "drug": context["drug"],
            "outcome": context["outcome"],
            "review_type": context["review_type"],

            "full_claims": len(
                report["observations"]
            ),

            "minimum_claims": len(
                minimum_report["observations"]
            ),

            "full_actions": len(
                report["investigation_actions"]
            ),

            "minimum_actions": len(
                minimum_report[
                    "investigation_actions"
                ]
            ),

            "unique_citations": len(
                report["citations"]
            ),

            "markdown_characters": len(markdown),

            "minimum_markdown_characters": len(
                minimum_markdown
            ),

            "render_seconds": elapsed,

            "report_sha256": (
                report["report_sha256"]
            ),

            **checks,

            "validation_passed": passed,
        })

        if passed:

            save_json(
                reports_dir / f"{key}.json",
                report,
            )

            (
                reports_dir / f"{key}.md"
            ).write_text(
                markdown,
                encoding="utf-8",
            )

        if key == SAMPLE_CONTROL:

            sample_context = context

            sample_selection = selection

            sample_report = report

            sample_markdown = markdown

            save_json(
                OUTPUT_DIR
                / "sample_minimum_report.json",
                minimum_report,
            )

            (
                OUTPUT_DIR
                / "sample_minimum_report.md"
            ).write_text(
                minimum_markdown,
                encoding="utf-8",
            )

        print(
            f"[{index:03d}/103] "
            f"{context['drug']} | "
            f"{context['outcome']} | "
            f"Claims: {len(report['observations'])} | "
            f"Actions: "
            f"{len(report['investigation_actions'])} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if sample_report is None:

        raise ValueError(
            "Busulfan sample missing."
        )

    # =========================================
    # CORRUPTION TESTS
    # =========================================

    corruption_tests = []

    def reject_test(
        name,
        mutation,
        recompute_hash=True,
        modify_markdown=False,
    ):

        modified = copy.deepcopy(
            sample_report
        )

        markdown = sample_markdown

        if modify_markdown:

            markdown = mutation(markdown)

        else:

            mutation(modified)

            if recompute_hash:

                modified.pop(
                    "report_sha256",
                    None,
                )

                modified["report_sha256"] = (
                    fingerprint(modified)
                )

        result = verify_grounded_report(
            sample_context,
            sample_selection,
            modified,
            markdown,
        )

        rejected = not result[
            "verification_passed"
        ]

        corruption_tests.append({
            "test": name,
            "rejected": rejected,
            "errors": " | ".join(
                result["errors"]
            ),
        })

        print(
            f"{name}: "
            f"{'PASS' if rejected else 'FAIL'}"
        )

    print("\nREPORT CORRUPTION TESTS")

    reject_test(
        "Modified observation",
        lambda r: r["observations"][0].update({
            "statement": "Fabricated observation."
        }),
    )

    reject_test(
        "Modified numerical claim",
        lambda r: next(
            claim
            for claim in r["observations"]
            if claim["claim_id"]
            == "CLM-REPORTING-SUPPORT"
        ).update({
            "statement": "Observed reports: 999."
        }),
    )

    reject_test(
        "Modified investigation action",
        lambda r: r[
            "investigation_actions"
        ][0].update({
            "statement": "Fabricated action."
        }),
    )

    reject_test(
        "Fabricated evidence citation",
        lambda r: r["observations"][0].update({
            "evidence_ids": ["UNKNOWN-ID"]
        }),
    )

    reject_test(
        "Modified source evidence",
        lambda r: r["citations"][
            "SUPPORT-001"
        ]["content"].update({
            "observed_pair_reports": 999
        }),
    )

    reject_test(
        "Removed citation",
        lambda r: r["citations"].pop(
            "SUPPORT-001"
        ),
    )

    reject_test(
        "Removed mandatory observation",
        lambda r: r["observations"].pop(0),
    )

    reject_test(
        "Removed mandatory action",
        lambda r: r[
            "investigation_actions"
        ].pop(0),
    )

    reject_test(
        "Changed observation order",
        lambda r: r["observations"].reverse(),
    )

    reject_test(
        "Changed review route",
        lambda r: r.update({
            "review_type": "STANDARD_REVIEW"
        }),
    )

    reject_test(
        "Removed human review requirement",
        lambda r: r.update({
            "human_review_required": False
        }),
    )

    reject_test(
        "Unsupported causal conclusion",
        lambda r: r.update({
            "causality_established": True
        }),
    )

    reject_test(
        "Unsupported clinical validation",
        lambda r: r.update({
            "clinical_relevance_validated": True
        }),
    )

    reject_test(
        "Injected ground truth",
        lambda r: r.update({
            "groundTruth": 1
        }),
    )

    reject_test(
        "Corrupted report fingerprint",
        lambda r: r.update({
            "report_sha256": "invalid"
        }),
        recompute_hash=False,
    )

    reject_test(
        "Injected Markdown statement",
        lambda text: (
            text
            + "\nThis drug is proven safe.\n"
        ),
        modify_markdown=True,
    )

    # =========================================
    # SAVE RESULTS
    # =========================================

    evaluation = pd.DataFrame(rows)

    evaluation.to_csv(
        OUTPUT_DIR
        / "grounded_report_evaluation.csv",
        index=False,
    )

    evaluation[
        ~evaluation["validation_passed"]
    ].to_csv(
        OUTPUT_DIR
        / "grounded_report_failed_checks.csv",
        index=False,
    )

    pd.DataFrame(
        corruption_tests
    ).to_csv(
        OUTPUT_DIR
        / "grounded_report_corruption_tests.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "sample_grounded_report.json",
        sample_report,
    )

    (
        OUTPUT_DIR / "sample_grounded_report.md"
    ).write_text(
        sample_markdown,
        encoding="utf-8",
    )

    checks = {
        "all_103_controls_evaluated": (
            len(evaluation) == 103
        ),

        "all_controls_passed": bool(
            evaluation["validation_passed"].all()
        ),

        "all_full_reports_verified": bool(
            evaluation["full_report_verified"].all()
        ),

        "all_minimum_reports_verified": bool(
            evaluation[
                "minimum_report_verified"
            ].all()
        ),

        "all_corruptions_rejected": all(
            row["rejected"]
            for row in corruption_tests
        ),

        "unique_report_fingerprints": (
            evaluation[
                "report_sha256"
            ].nunique() == 103
        ),

        "full_claim_count_preserved": (
            int(evaluation["full_claims"].sum())
            == 2415
        ),

        "mandatory_claim_count_preserved": (
            int(evaluation["minimum_claims"].sum())
            == 1368
        ),

        "full_action_count_preserved": (
            int(evaluation["full_actions"].sum())
            == 639
        ),

        "mandatory_action_count_preserved": (
            int(evaluation["minimum_actions"].sum())
            == 536
        ),

        "all_claim_statements_exact": bool(
            evaluation[
                "exact_claim_statements"
            ].all()
        ),

        "all_action_statements_exact": bool(
            evaluation[
                "exact_action_statements"
            ].all()
        ),
    }

    summary = {
        "experiment": "6D.4C",

        "controls_evaluated": len(evaluation),

        "controls_passed": int(
            evaluation[
                "validation_passed"
            ].sum()
        ),

        "full_reports_verified": int(
            evaluation[
                "full_report_verified"
            ].sum()
        ),

        "minimum_reports_verified": int(
            evaluation[
                "minimum_report_verified"
            ].sum()
        ),

        "total_full_claims": int(
            evaluation["full_claims"].sum()
        ),

        "total_minimum_claims": int(
            evaluation["minimum_claims"].sum()
        ),

        "total_full_actions": int(
            evaluation["full_actions"].sum()
        ),

        "total_minimum_actions": int(
            evaluation["minimum_actions"].sum()
        ),

        "mean_full_markdown_characters": float(
            evaluation[
                "markdown_characters"
            ].mean()
        ),

        "mean_minimum_markdown_characters": float(
            evaluation[
                "minimum_markdown_characters"
            ].mean()
        ),

        "mean_render_seconds": float(
            evaluation["render_seconds"].mean()
        ),

        "corruption_tests": len(
            corruption_tests
        ),

        "corruptions_rejected": sum(
            row["rejected"]
            for row in corruption_tests
        ),

        "api_calls": 0,

        "llm_calls": 0,

        "research_data_transmitted": False,

        "clinical_accuracy_established": False,

        "checks": checks,

        "validation_passed": all(
            checks.values()
        ),
    }

    save_json(
        OUTPUT_DIR
        / "grounded_report_summary.json",
        summary,
    )

    print("\nSAMPLE BUSULFAN REPORT")

    print(
        json.dumps(
            sample_report["coverage"],
            indent=2,
        )
    )

    print("\nVALIDATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nSaved:", OUTPUT_DIR)

    if not summary["validation_passed"]:

        raise RuntimeError(
            "Grounded report validation failed."
        )

    print("\nGrounded report rendering: PASS")
    print("No external API calls made.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6D.4C FINISHED")


if __name__ == "__main__":

    main()
