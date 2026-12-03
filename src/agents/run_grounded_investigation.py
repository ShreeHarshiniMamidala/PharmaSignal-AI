
"""
PharmaSignal AI
Experiment 6D.4E - Grounded Investigation

Runs the complete grounded investigation workflow.

Default: deterministic offline execution.
External API requires explicit authorization.
"""

import argparse
import json
import re
import sys

from pathlib import Path
from datetime import datetime, timezone

from src.agents.llm_context import (
    build_evidence_context,
    contains_ground_truth,
)

from src.agents.claim_selection import (
    build_selection_context,
    verify_selection,
)

from src.agents.grounded_report import (
    verify_grounded_report,
)

from src.agents.resilient_investigation import (
    run_resilient_investigation,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "results"
    / "agent"
    / "llm"
    / "grounded_investigations"
)

DEFAULT_CONTROL = "1333357__500000301"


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

    parser = argparse.ArgumentParser(
        description=(
            "PharmaSignal AI grounded investigation"
        )
    )

    parser.add_argument(
        "--control-key",
        default=DEFAULT_CONTROL,
    )

    parser.add_argument(
        "--allow-external-api",
        action="store_true",
        help=(
            "Authorize transmission of the "
            "research evidence selection context "
            "to Gemini."
        ),
    )

    args = parser.parse_args()

    control_key = args.control_key

    if not re.fullmatch(
        r"\d+__\d+",
        control_key,
    ):

        raise ValueError(
            "Invalid control key format."
        )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.4E")
    print("GROUNDED SAFETY INVESTIGATION")
    print("=" * 78)

    context = build_evidence_context(
        control_key
    )

    selection_context = (
        build_selection_context(context)
    )

    if contains_ground_truth(
        selection_context
    ):

        raise ValueError(
            "Ground-truth field detected."
        )

    print("\nINVESTIGATION DETAILS")

    print("Control:", control_key)
    print("Drug:", context["drug"])
    print("Outcome:", context["outcome"])
    print("Review:", context["review_type"])

    print(
        "Regulatory status:",
        context["regulatory_evidence_status"],
    )

    print(
        "Available claims:",
        len(selection_context["claims"]),
    )

    print(
        "Mandatory claims:",
        len(
            selection_context[
                "required_claim_ids"
            ]
        ),
    )

    print(
        "Available actions:",
        len(selection_context["actions"]),
    )

    print(
        "Mandatory actions:",
        len(
            selection_context[
                "required_action_ids"
            ]
        ),
    )

    print(
        "External API authorized:",
        args.allow_external_api,
    )

    # Separate directories preserve previous runs.

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    mode = (
        "live"
        if args.allow_external_api
        else "offline"
    )

    run_dir = (
        OUTPUT_DIR
        / control_key
        / f"{mode}_{run_id}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    save_json(
        run_dir / "selection_context.json",
        selection_context,
    )

    print("\nRUNNING INVESTIGATION")

    result = run_resilient_investigation(
        control_key,
        allow_external_api=(
            args.allow_external_api
        ),
    )

    selection = result["selection"]

    report = result["report"]

    markdown = result["report_markdown"]

    selection_verification = (
        verify_selection(
            context,
            selection,
        )
    )

    report_verification = (
        verify_grounded_report(
            context,
            selection,
            report,
            markdown,
        )
    )

    coverage = report["coverage"]

    source = result["selection_source"]

    metadata = (
        result["provider_metadata"]
        or {}
    )

    checks = {
        "selection_verified": (
            selection_verification[
                "verification_passed"
            ]
        ),

        "report_verified": (
            report_verification[
                "verification_passed"
            ]
        ),

        "workflow_verified": (
            result["verification_passed"]
            is True
        ),

        "mandatory_claims_preserved": (
            coverage["required_claims"]
            == coverage[
                "required_claims_selected"
            ]
        ),

        "mandatory_actions_preserved": (
            coverage["required_actions"]
            == coverage[
                "required_actions_selected"
            ]
        ),

        "no_ground_truth_fields": (
            not contains_ground_truth(
                report
            )
        ),

        "human_review_required": (
            report["human_review_required"]
            is True
        ),

        "causality_not_established": (
            report["causality_established"]
            is False
        ),

        "clinical_relevance_not_validated": (
            report[
                "clinical_relevance_validated"
            ]
            is False
        ),

        "no_llm_generated_report_text": (
            report[
                "llm_generated_report_text"
            ]
            is False
        ),

        "provider_attempt_limit_respected": (
            result["provider_invocations"]
            <= 3
        ),

        "external_authorization_respected": (
            args.allow_external_api
            or result["provider_invocations"] == 0
        ),

        "selection_source_consistent": (
            source in {
                "LLM_VERIFIED_SELECTION",
                "DETERMINISTIC_FALLBACK",
            }
            if args.allow_external_api
            else source == "DETERMINISTIC_OFFLINE"
        ),
    }

    summary = {
        "experiment": "6D.4E",

        "run_id": run_id,

        "control_key": control_key,

        "drug": context["drug"],

        "outcome": context["outcome"],

        "review_type": context["review_type"],

        "regulatory_evidence_status": (
            context["regulatory_evidence_status"]
        ),

        "selection_source": source,

        "actual_llm_selection_verified": (
            source == "LLM_VERIFIED_SELECTION"
            and all(checks.values())
        ),

        "fallback_used": result["fallback_used"],

        "fallback_reason": (
            result["fallback_reason"]
        ),

        "external_api_authorized": (
            args.allow_external_api
        ),

        "provider_invocations": (
            result["provider_invocations"]
        ),

        "external_transmission_possible": (
            args.allow_external_api
            and result["provider_invocations"] > 0
        ),

        "retry_delays_seconds": (
            result["retry_delays_seconds"]
        ),

        "provider_cleanup_failed": (
            result["provider_cleanup_failed"]
        ),

        "requested_model": metadata.get(
            "requested_model"
        ),

        "reported_model_version": metadata.get(
            "reported_model_version"
        ),

        "prompt_tokens": metadata.get(
            "prompt_tokens"
        ),

        "output_tokens": metadata.get(
            "output_tokens"
        ),

        "total_tokens": metadata.get(
            "total_tokens"
        ),

        "provider_execution_seconds": (
            metadata.get("execution_seconds")
        ),

        "total_execution_seconds": (
            result["execution_seconds"]
        ),

        "coverage": coverage,

        "report_sha256": report["report_sha256"],

        "human_review_required": True,

        "clinical_accuracy_established": False,

        "approved_for_operational_use": False,

        "checks": checks,

        "validation_passed": all(
            checks.values()
        ),
    }

    # Preserve audit information even when
    # combined verification fails.

    save_json(
        run_dir / "investigation_summary.json",
        summary,
    )

    save_json(
        run_dir / "attempt_log.json",
        result["attempt_log"],
    )

    save_json(
        run_dir / "selection_verification.json",
        selection_verification,
    )

    save_json(
        run_dir / "report_verification.json",
        report_verification,
    )

    if not summary["validation_passed"]:

        raise RuntimeError(
            "Combined verification failed. "
            "Report publication rejected."
        )

    save_json(
        run_dir / "verified_selection.json",
        selection,
    )

    save_json(
        run_dir / "grounded_report.json",
        report,
    )

    (
        run_dir / "grounded_report.md"
    ).write_text(
        markdown,
        encoding="utf-8",
    )

    save_json(
        run_dir / "provider_metadata.json",
        metadata,
    )

    # Raw provider text is not part of
    # the verified investigation report.

    if result["raw_response"] is not None:

        save_json(
            run_dir / "untrusted_provider_response.json",
            {
                "trusted_report_content": False,
                "raw_response": (
                    result["raw_response"]
                ),
            },
        )

    print("\nPROVIDER ATTEMPT LOG")

    print(
        json.dumps(
            result["attempt_log"],
            indent=2,
        )
    )

    print("\nSELECTED CLAIM IDS")

    for claim_id in selection[
        "selected_claim_ids"
    ]:

        print(claim_id)

    print("\nSELECTED ACTION IDS")

    for action_id in selection[
        "selected_action_ids"
    ]:

        print(action_id)

    print("\nVALIDATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nSaved:", run_dir)

    print("\nCombined verification: PASS")

    if source == "LLM_VERIFIED_SELECTION":

        print(
            "Actual constrained Gemini selection: PASS"
        )

    elif source == "DETERMINISTIC_FALLBACK":

        print(
            "Verified deterministic fallback: PASS"
        )

        print(
            "Actual Gemini selection: NOT VALIDATED"
        )

    else:

        print(
            "Offline grounded investigation: PASS"
        )

        print(
            "Actual Gemini selection: NOT TESTED"
        )

    print(
        "Original research questions unchanged."
    )

    print(
        "\nEXPERIMENT 6D.4E FINISHED"
    )


if __name__ == "__main__":

    main()
