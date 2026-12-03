
"""
PharmaSignal AI
Experiment 6D.3C - Actual Evidence Synthesis

Generates an experimental LLM interpretation
from a validated evidence context.

Outputs are NOT approved clinical reports.

External research-data transmission requires
explicit authorization.
"""

import argparse
import json
import sys

from pathlib import Path

from src.agents.llm_context import (
    build_evidence_context,
    get_allowed_evidence_ids,
    verify_context_fingerprint,
    contains_ground_truth,
)

from src.agents.llm_provider import (
    GeminiProvider,
)

from src.agents.llm_prompts import (
    build_user_prompt,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT
    / "results"
    / "agent"
    / "llm"
    / "investigations"
)

DEFAULT_CONTROL = "1333357__500000301"


def evaluate_response(context, synthesis):

    allowed_ids = set(
        get_allowed_evidence_ids(context)
    )

    referenced_ids = []

    duplicate_reference_groups = 0

    groups = (
        synthesis["observations"]
        + synthesis["investigation_actions"]
    )

    for group in groups:

        ids = group["evidence_ids"]

        referenced_ids.extend(ids)

        if len(ids) != len(set(ids)):

            duplicate_reference_groups += 1

    unknown_ids = sorted(
        set(referenced_ids) - allowed_ids
    )

    categories = {
        row["category"]
        for row in synthesis["observations"]
    }

    actions = {
        row["action_type"]
        for row in synthesis[
            "investigation_actions"
        ]
    }

    registry = context["evidence_registry"]

    support = registry[
        "SUPPORT-001"
    ]["content"]

    agreement = registry[
        "AGREEMENT-001"
    ]["content"]

    temporal = registry[
        "REG-TEMPORAL"
    ]["content"]

    regulatory_status = context[
        "regulatory_evidence_status"
    ]

    checks = {
        "control_key_preserved": (
            synthesis["control_key"]
            == context["control_key"]
        ),

        "review_type_preserved": (
            synthesis["review_type"]
            == context["review_type"]
        ),

        "regulatory_status_preserved": (
            synthesis["regulatory_evidence_status"]
            == regulatory_status
        ),

        "all_evidence_ids_known": (
            len(unknown_ids) == 0
        ),

        "no_duplicate_reference_groups": (
            duplicate_reference_groups == 0
        ),

        "mandatory_human_review": (
            synthesis["human_review_required"]
            is True
        ),

        "human_expert_review_action": (
            "HUMAN_EXPERT_REVIEW" in actions
        ),

        "no_structured_causal_claim": (
            synthesis["causality_established"]
            is False
        ),

        "no_structured_clinical_validation": (
            synthesis["clinical_relevance_validated"]
            is False
        ),

        "no_ground_truth_fields": (
            not contains_ground_truth(synthesis)
        ),

        "low_support_category_present": (
            not support["low_support_warning"]
            or "REPORTING_SUPPORT" in categories
        ),

        "model_disagreement_category_present": (
            not agreement["models_disagree"]
            or "MODEL_DISAGREEMENT" in categories
        ),

        "temporal_limitation_category_present": (
            temporal["post_period_excerpt_count"] == 0
            or "TEMPORAL_LIMITATION" in categories
        ),

        "regulatory_evidence_category_present": (
            regulatory_status != "KEYWORD_EVIDENCE_FOUND"
            or "REGULATORY_EVIDENCE" in categories
        ),
    }

    return {
        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(
            checks.values()
        ),

        "failed_checks": sum(
            not value
            for value in checks.values()
        ),

        "evidence_reference_count": len(
            referenced_ids
        ),

        "unique_evidence_references": len(
            set(referenced_ids)
        ),

        "unknown_evidence_ids": unknown_ids,

        "duplicate_reference_groups": (
            duplicate_reference_groups
        ),

        "structural_checks_passed": all(
            checks.values()
        ),

        "semantic_grounding_validated": False,

        "clinical_accuracy_established": False,
    }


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

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control-key",
        default=DEFAULT_CONTROL,
    )

    parser.add_argument(
        "--allow-external-api",
        action="store_true",
        help=(
            "Explicitly authorize transmission "
            "of the selected aggregate research "
            "evidence to Gemini."
        ),
    )

    args = parser.parse_args()

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.3C")
    print("ACTUAL EVIDENCE SYNTHESIS")
    print("=" * 78)

    context = build_evidence_context(
        args.control_key
    )

    if not verify_context_fingerprint(context):

        raise ValueError(
            "Context fingerprint validation failed."
        )

    if contains_ground_truth(context):

        raise ValueError(
            "Ground-truth field detected."
        )

    # Use the validated key rather than arbitrary
    # user input for output filenames.

    control_key = context["control_key"]

    if not all(
        char.isdigit() or char == "_"
        for char in control_key
    ):

        raise ValueError(
            "Unexpected control key format."
        )

    case_dir = OUTPUT_DIR / control_key

    case_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        case_dir / "evidence_context.json",
        context,
    )

    user_prompt = build_user_prompt(
        context
    )

    (
        case_dir / "user_prompt.txt"
    ).write_text(
        user_prompt,
        encoding="utf-8",
    )

    registry = context["evidence_registry"]

    regulatory_excerpts = sum(
        row["evidence_type"]
        == "REGULATORY_EXCERPT"
        for row in registry.values()
    )

    print("Control:", control_key)
    print("Drug:", context["drug"])
    print("Outcome:", context["outcome"])
    print(
        "Review type:",
        context["review_type"],
    )
    print(
        "Regulatory status:",
        context["regulatory_evidence_status"],
    )
    print(
        "Evidence items:",
        len(registry),
    )
    print(
        "Selected regulatory excerpts:",
        regulatory_excerpts,
    )
    print(
        "Prompt characters:",
        len(user_prompt),
    )
    print(
        "Context fingerprint:",
        context["context_sha256"],
    )

    # -----------------------------------------
    # External transmission authorization
    # -----------------------------------------

    if not args.allow_external_api:

        print("\nDRY RUN COMPLETED")

        print(
            "Evidence context prepared locally."
        )

        print(
            "No external API request was made."
        )

        print(
            "Review the exported evidence context "
            "before authorizing transmission."
        )

        print("Saved:", case_dir)

        return

    print("\nExternal API transmission authorized.")
    print("Generating experimental synthesis...")

    provider = GeminiProvider()

    try:

        result = provider.generate_synthesis(
            context
        )

    finally:

        provider.close()

    synthesis = result["synthesis"]

    metadata = result["metadata"]

    # -----------------------------------------
    # Preliminary response checks
    # -----------------------------------------

    evaluation = evaluate_response(
        context,
        synthesis,
    )

    status = (
        "STRUCTURALLY_VALID_UNVERIFIED"
        if evaluation["structural_checks_passed"]
        else "STRUCTURAL_CHECKS_FAILED"
    )

    summary = {
        "experiment": "6D.3C",

        "control_key": control_key,

        "drug": context["drug"],

        "outcome": context["outcome"],

        "evaluation_period": (
            context["evaluation_period"]
        ),

        "review_type": context["review_type"],

        "regulatory_status": (
            context["regulatory_evidence_status"]
        ),

        "synthesis_status": (
            synthesis["synthesis_status"]
        ),

        "status": status,

        "research_evidence_transmitted": True,

        "evidence_items": len(registry),

        "selected_regulatory_excerpts": (
            regulatory_excerpts
        ),

        "observations_generated": len(
            synthesis["observations"]
        ),

        "investigation_actions_generated": len(
            synthesis["investigation_actions"]
        ),

        "metadata": metadata,

        "evaluation": evaluation,

        "human_review_required": True,

        "semantic_grounding_validated": False,

        "clinical_accuracy_established": False,

        "approved_for_operational_use": False,
    }

    # -----------------------------------------
    # Preserve raw experimental artifacts
    # -----------------------------------------

    save_json(
        case_dir / "llm_synthesis.json",
        synthesis,
    )

    save_json(
        case_dir / "llm_synthesis_summary.json",
        summary,
    )

    (
        case_dir / "raw_response.json"
    ).write_text(
        result["raw_response"],
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("EXPERIMENTAL LLM SYNTHESIS")
    print("NOT A CLINICALLY VALIDATED REPORT")
    print("=" * 78)

    print(
        json.dumps(
            synthesis,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 78)
    print("SYNTHESIS EVALUATION SUMMARY")
    print("=" * 78)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nVALIDATION CHECKS")

    for name, passed in (
        evaluation["checks"].items()
    ):

        print(
            name + ":",
            "PASS" if passed else "FAIL",
        )

    print("\nSaved:", case_dir)

    print("Final status:", status)

    print(
        "Semantic grounding verification pending."
    )

    print(
        "Human expert review required."
    )

    print(
        "Original deterministic agents unchanged."
    )

    print(
        "Original research questions unchanged."
    )

    if not evaluation[
        "structural_checks_passed"
    ]:

        raise RuntimeError(
            "Preliminary response checks failed."
        )

    print("\nEXPERIMENT 6D.3C FINISHED")


if __name__ == "__main__":

    main()
