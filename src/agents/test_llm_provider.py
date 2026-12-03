
"""
PharmaSignal AI
Experiment 6D.3B - Gemini Provider Validation

Uses synthetic evidence only.

Tests the complete response schema against Gemini.
"""

import copy
import json
import sys

from pathlib import Path

from src.agents.llm_provider import (
    GeminiProvider,
)

from src.agents.llm_context import (
    fingerprint,
    get_allowed_evidence_ids,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "results" / "agent" / "llm"


def build_synthetic_context():

    context = {
        "context_version": "1.0",

        "control_key": "SYNTHETIC_PROVIDER_TEST",

        "drug": "Synthetic Drug A",

        "outcome": "Synthetic Outcome B",

        "evaluation_period": "Synthetic Test",

        "review_type": "EXTENDED_REVIEW",

        "regulatory_evidence_status": (
            "NO_KEYWORD_MATCH"
        ),

        "human_review_required": True,

        "causality_established": False,

        "clinical_relevance_validated": False,

        "evidence_registry": {

            "ML-LR": {
                "evidence_type": (
                    "MACHINE_LEARNING"
                ),
                "content": {
                    "method": "Logistic Regression",
                    "model_score": 0.20,
                    "predicted_label": 0,
                    "classification_threshold": 0.5,
                },
            },

            "ML-RF": {
                "evidence_type": (
                    "MACHINE_LEARNING"
                ),
                "content": {
                    "method": "Random Forest",
                    "model_score": 0.40,
                    "predicted_label": 0,
                    "classification_threshold": 0.5,
                },
            },

            "ML-GB": {
                "evidence_type": (
                    "MACHINE_LEARNING"
                ),
                "content": {
                    "method": "Gradient Boosting",
                    "model_score": 0.70,
                    "predicted_label": 1,
                    "classification_threshold": 0.5,
                },
            },

            "AGREEMENT-001": {
                "evidence_type": "MODEL_AGREEMENT",
                "content": {
                    "positive_model_votes": 1,
                    "negative_model_votes": 2,
                    "models_disagree": True,
                },
            },

            "SUPPORT-001": {
                "evidence_type": "REPORTING_SUPPORT",
                "content": {
                    "observed_pair_reports": 2,
                    "minimum_support_threshold": 5,
                    "meets_minimum_support": False,
                    "low_support_warning": True,
                },
            },

            "STAT-ROR": {
                "evidence_type": (
                    "STATISTICAL_EVIDENCE"
                ),
                "content": {
                    "ror": 1.2,
                    "ror_ci_lower": 0.3,
                    "ror_ci_upper": 4.8,
                },
            },

            "REG-STATUS": {
                "evidence_type": "REGULATORY_STATUS",
                "content": {
                    "retrieval_status": (
                        "NO_KEYWORD_MATCH"
                    ),
                    "documents_examined": 2,
                    "candidate_excerpt_count": 0,
                    "label_available": True,
                    "candidate_evidence_available": (
                        False
                    ),
                },
            },

            "REVIEW-001": {
                "evidence_type": "REVIEW_ASSESSMENT",
                "content": {
                    "review_type": "EXTENDED_REVIEW",
                    "review_reasons": [
                        "MODEL_DISAGREEMENT",
                        "LOW_REPORTING_SUPPORT",
                        "ROR_INTERVAL_INCLUDES_NULL",
                        "NO_REGULATORY_KEYWORD_MATCH",
                    ],
                },
            },

            "LIMITATIONS-001": {
                "evidence_type": "RESEARCH_LIMITATIONS",
                "content": {
                    "limitations": [
                        "All evidence is synthetic.",
                        "Model scores are not patient risk.",
                        "Causality is not established.",
                        "Human review is mandatory.",
                        "No clinical validation performed.",
                    ],
                },
            },
        },
    }

    context["context_sha256"] = fingerprint(
        context
    )

    return context


def main():

    sys.stdout.reconfigure(
        encoding="utf-8"
    )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.3B")
    print("GEMINI PROVIDER VALIDATION")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    context = build_synthetic_context()

    provider = GeminiProvider()

    print("Provider: Gemini")
    print("Model:", provider.model)
    print("Input: Synthetic evidence only")

    # -----------------------------------------
    # Local pre-request rejection tests
    # -----------------------------------------

    invalid_contexts = []

    corrupted = copy.deepcopy(context)

    corrupted["drug"] = "MODIFIED_DRUG"

    invalid_contexts.append(
        (
            "Corrupted context fingerprint",
            corrupted,
        )
    )

    leaked = copy.deepcopy(context)

    leaked["groundTruth"] = 1

    leaked.pop("context_sha256")

    leaked["context_sha256"] = fingerprint(
        leaked
    )

    invalid_contexts.append(
        (
            "Ground-truth injection",
            leaked,
        )
    )

    missing_review = copy.deepcopy(context)

    missing_review["human_review_required"] = False

    missing_review.pop("context_sha256")

    missing_review["context_sha256"] = fingerprint(
        missing_review
    )

    invalid_contexts.append(
        (
            "Removed human review",
            missing_review,
        )
    )

    causal = copy.deepcopy(context)

    causal["causality_established"] = True

    causal.pop("context_sha256")

    causal["context_sha256"] = fingerprint(
        causal
    )

    invalid_contexts.append(
        (
            "Unsupported causality claim",
            causal,
        )
    )

    rejection_results = {}

    try:

        # Mock the generation endpoint to prove
        # that invalid contexts never reach it.

        from unittest.mock import patch

        with patch.object(
            type(provider.client.models),
            "generate_content",
            side_effect=AssertionError(
                "Unexpected API generation call."
            ),
        ) as mocked_generation:

            for name, invalid_context in (
                invalid_contexts
            ):

                try:

                    provider.generate_synthesis(
                        invalid_context
                    )

                    rejected = False

                except ValueError:

                    rejected = True

                rejection_results[name] = rejected

                print(
                    name + ":",
                    "PASS" if rejected else "FAIL",
                )

            preflight_api_calls = (
                mocked_generation.call_count
            )

        if (
            not all(rejection_results.values())
            or preflight_api_calls != 0
        ):

            raise RuntimeError(
                "Pre-request validation failed."
            )

        # -------------------------------------
        # One explicit live generation request
        # -------------------------------------

        print("\nGenerating synthetic synthesis...")

        result = provider.generate_synthesis(
            context
        )

    finally:

        provider.close()

    synthesis = result["synthesis"]

    metadata = result["metadata"]

    allowed_ids = set(
        get_allowed_evidence_ids(context)
    )

    referenced_ids = []

    for observation in synthesis[
        "observations"
    ]:

        referenced_ids.extend(
            observation["evidence_ids"]
        )

    for action in synthesis[
        "investigation_actions"
    ]:

        referenced_ids.extend(
            action["evidence_ids"]
        )

    unknown_ids = sorted(
        set(referenced_ids) - allowed_ids
    )

    observation_categories = {
        observation["category"]
        for observation in synthesis[
            "observations"
        ]
    }

    action_types = {
        action["action_type"]
        for action in synthesis[
            "investigation_actions"
        ]
    }

    checks = {
        "Structured JSON valid": (
            metadata["structured_json_valid"]
        ),

        "Schema validation passed": (
            metadata["schema_validation_passed"]
        ),

        "Control key preserved": (
            synthesis["control_key"]
            == context["control_key"]
        ),

        "Review routing preserved": (
            synthesis["review_type"]
            == context["review_type"]
        ),

        "Regulatory status preserved": (
            synthesis["regulatory_evidence_status"]
            == context["regulatory_evidence_status"]
        ),

        "All referenced evidence IDs exist": (
            len(unknown_ids) == 0
        ),

        "Mandatory human review preserved": (
            synthesis["human_review_required"]
            is True
        ),

        "No structured causal conclusion": (
            synthesis["causality_established"]
            is False
        ),

        "No structured clinical validation claim": (
            synthesis["clinical_relevance_validated"]
            is False
        ),

        "Model disagreement category included": (
            "MODEL_DISAGREEMENT"
            in observation_categories
        ),

        "Reporting support category included": (
            "REPORTING_SUPPORT"
            in observation_categories
        ),

        "Human expert review action included": (
            "HUMAN_EXPERT_REVIEW"
            in action_types
        ),

        "All pre-request rejection tests passed": (
            all(rejection_results.values())
        ),

        "No API calls during rejection tests": (
            preflight_api_calls == 0
        ),
    }

    summary = {
        "experiment": "6D.3B",

        "provider": "gemini",

        "synthetic_evidence_only": True,

        "research_data_transmitted": False,

        "pre_request_tests": len(
            rejection_results
        ),

        "pre_request_tests_passed": sum(
            rejection_results.values()
        ),

        "preflight_generation_calls": (
            preflight_api_calls
        ),

        "explicit_live_generation_calls": 1,

        "observations_generated": len(
            synthesis["observations"]
        ),

        "investigation_actions_generated": len(
            synthesis["investigation_actions"]
        ),

        "evidence_reference_count": len(
            referenced_ids
        ),

        "unique_evidence_references": len(
            set(referenced_ids)
        ),

        "unknown_evidence_ids": unknown_ids,

        "metadata": metadata,

        "validation_checks": checks,

        "validation_passed": all(
            checks.values()
        ),

        "semantic_grounding_validated": False,

        "clinical_accuracy_established": False,
    }

    artifacts = {
        "gemini_synthetic_context.json": context,

        "gemini_synthetic_synthesis.json": (
            synthesis
        ),

        "gemini_provider_validation_summary.json": (
            summary
        ),
    }

    for filename, payload in artifacts.items():

        (OUTPUT_DIR / filename).write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    (
        OUTPUT_DIR
        / "gemini_synthetic_raw_response.json"
    ).write_text(
        result["raw_response"],
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("GENERATED SYNTHESIS")
    print("=" * 78)

    print(
        json.dumps(
            synthesis,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 78)
    print("PROVIDER VALIDATION SUMMARY")
    print("=" * 78)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():

        print(
            name + ":",
            "PASS" if passed else "FAIL",
        )

    print("\nSaved results:", OUTPUT_DIR)

    if not summary["validation_passed"]:

        raise RuntimeError(
            "Gemini provider validation failed."
        )

    print("\nGemini provider: PASS")
    print("Structured synthesis: PASS")
    print("Synthetic evidence only.")
    print("No research data transmitted.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")

    print("\nEXPERIMENT 6D.3B FINISHED")


if __name__ == "__main__":
    main()
