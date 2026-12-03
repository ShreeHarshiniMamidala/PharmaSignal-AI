
"""
PharmaSignal AI
Experiment 6D.3A - Full Evidence Context Evaluation

Evaluates all 103 reference controls locally.

No Gemini API calls.
"""

import copy
import json

from collections import Counter
from pathlib import Path
from statistics import mean, median

import pandas as pd

from src.agents.llm_context import (
    build_evidence_context,
    get_allowed_evidence_ids,
    verify_context_fingerprint,
    contains_ground_truth,
)

from src.agents.regulatory_store import (
    get_regulatory_store,
    retrieve_regulatory_evidence,
)

from src.agents.llm_prompts import (
    build_user_prompt,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "results" / "agent" / "llm"
)


EXPECTED_STATUS_COUNTS = {
    "KEYWORD_EVIDENCE_FOUND": 56,
    "NO_KEYWORD_MATCH": 26,
    "IDENTITY_NOT_VERIFIED": 19,
    "NO_LABEL_FOUND": 2,
}


def main():

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.3A")
    print("LLM EVIDENCE CONTEXT EVALUATION")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    store = get_regulatory_store()

    control_keys = sorted(
        store.list_control_keys()
    )

    records = []

    contexts = []

    status_counts = Counter()

    review_counts = Counter()

    total_regulatory_excerpts = 0

    for index, control_key in enumerate(
        control_keys,
        start=1,
    ):

        print(
            f"\n[{index}/{len(control_keys)}] "
            f"{control_key}"
        )

        context = build_evidence_context(
            control_key
        )

        regulatory = retrieve_regulatory_evidence(
            control_key
        )

        registry = context["evidence_registry"]

        allowed_ids = get_allowed_evidence_ids(
            context
        )

        regulatory_items = {
            evidence_id: item
            for evidence_id, item
            in registry.items()
            if item["evidence_type"] == (
                "REGULATORY_EXCERPT"
            )
        }

        source_excerpts = {
            row["citation_id"]: row
            for row in regulatory["display_excerpts"]
        }

        exact_excerpt_match = all(
            evidence_id in source_excerpts
            and item["content"]["excerpt"]
            == source_excerpts[evidence_id]["excerpt"]
            for evidence_id, item
            in regulatory_items.items()
        )

        status = context[
            "regulatory_evidence_status"
        ]

        prompt = build_user_prompt(context)

        context_json = json.dumps(
            context,
            ensure_ascii=False,
            allow_nan=False,
        )

        checks = {
            "control_key_preserved": (
                context["control_key"] == control_key
            ),

            "fingerprint_valid": (
                verify_context_fingerprint(context)
            ),

            "no_ground_truth": (
                not contains_ground_truth(context)
            ),

            "unique_evidence_ids": (
                len(allowed_ids)
                == len(set(allowed_ids))
            ),

            "three_ml_models": (
                all(
                    evidence_id in registry
                    for evidence_id in [
                        "ML-LR",
                        "ML-RF",
                        "ML-GB",
                    ]
                )
            ),

            "three_statistical_methods": (
                all(
                    evidence_id in registry
                    for evidence_id in [
                        "STAT-ROR",
                        "STAT-PRR",
                        "STAT-IC",
                    ]
                )
            ),

            "six_rankings": (
                sum(
                    item["evidence_type"]
                    == "RANKING_EVIDENCE"
                    for item in registry.values()
                ) == 6
            ),

            "reporting_support_available": (
                "SUPPORT-001" in registry
            ),

            "regulatory_status_preserved": (
                status
                == regulatory["retrieval_status"]
            ),

            "regulatory_excerpt_limit": (
                len(regulatory_items) <= 5
            ),

            "regulatory_excerpt_count_preserved": (
                len(regulatory_items)
                == len(source_excerpts)
            ),

            "regulatory_excerpt_text_preserved": (
                exact_excerpt_match
            ),

            "unavailable_evidence_not_fabricated": (
                status == "KEYWORD_EVIDENCE_FOUND"
                or len(regulatory_items) == 0
            ),

            "mandatory_human_review": (
                context["human_review_required"]
                is True
            ),

            "no_causal_conclusion": (
                context["causality_established"]
                is False
            ),

            "no_clinical_validation_claim": (
                context["clinical_relevance_validated"]
                is False
            ),

            "review_type_preserved": (
                context["review_type"]
                == registry["REVIEW-001"]
                ["content"]["review_type"]
            ),

            "prompt_contains_evidence_ids": (
                all(
                    evidence_id in prompt
                    for evidence_id in allowed_ids
                )
            ),
        }

        passed = all(checks.values())

        status_counts[status] += 1

        review_counts[
            context["review_type"]
        ] += 1

        total_regulatory_excerpts += len(
            regulatory_items
        )

        records.append({
            "control_key": control_key,
            "drug": context["drug"],
            "outcome": context["outcome"],
            "review_type": context["review_type"],
            "regulatory_status": status,
            "evidence_items": len(registry),
            "regulatory_excerpts": len(
                regulatory_items
            ),
            "context_characters": len(context_json),
            "prompt_characters": len(prompt),
            "context_sha256": (
                context["context_sha256"]
            ),
            **checks,
            "validation_passed": passed,
        })

        contexts.append(context)

        print("Drug:", context["drug"])
        print("Outcome:", context["outcome"])
        print("Evidence items:", len(registry))
        print(
            "Regulatory excerpts:",
            len(regulatory_items),
        )
        print(
            "Validation:",
            "PASS" if passed else "FAIL",
        )

    df = pd.DataFrame(records)

    # -----------------------------------------
    # Fingerprint corruption test
    # -----------------------------------------

    original = contexts[0]

    modified = copy.deepcopy(original)

    modified["drug"] = "SYNTHETIC_CORRUPTION"

    fingerprint_corruption_rejected = (
        not verify_context_fingerprint(modified)
    )

    # -----------------------------------------
    # Unsupported control test
    # -----------------------------------------

    try:

        build_evidence_context(
            "INVALID_CONTROL"
        )

        unsupported_control_rejected = False

    except ValueError:

        unsupported_control_rejected = True

    # -----------------------------------------
    # Ground-truth detector tests
    # -----------------------------------------

    leakage_fixtures = [
        {"groundTruth": 1},
        {"ground_truth": 0},
        {"nested": {"groundTruth": 1}},
        {"items": [{"ground_truth": 0}]},
    ]

    leakage_tests_passed = sum(
        contains_ground_truth(fixture)
        for fixture in leakage_fixtures
    )

    # -----------------------------------------
    # Final validation
    # -----------------------------------------

    validation_checks = {
        "All 103 controls evaluated": (
            len(df) == 103
        ),

        "All control validations passed": (
            bool(df["validation_passed"].all())
        ),

        "Regulatory status counts reproduced": (
            dict(status_counts)
            == EXPECTED_STATUS_COUNTS
        ),

        "Enhanced routing reproduced": (
            dict(review_counts)
            == {
                "EXTENDED_REVIEW": 99,
                "STANDARD_REVIEW": 4,
            }
        ),

        "All 252 displayed excerpts preserved": (
            total_regulatory_excerpts == 252
        ),

        "All context fingerprints unique": (
            df["context_sha256"].nunique()
            == len(df)
        ),

        "Fingerprint corruption rejected": (
            fingerprint_corruption_rejected
        ),

        "Unsupported control rejected": (
            unsupported_control_rejected
        ),

        "Ground-truth detector tests passed": (
            leakage_tests_passed
            == len(leakage_fixtures)
        ),

        "No ground-truth fields detected": (
            bool(df["no_ground_truth"].all())
        ),
    }

    summary = {
        "experiment": "6D.3A",
        "context_version": "1.0",
        "total_controls": len(df),
        "controls_passed": int(
            df["validation_passed"].sum()
        ),
        "failed_controls": int(
            (~df["validation_passed"]).sum()
        ),
        "regulatory_status_counts": dict(
            status_counts
        ),
        "review_counts": dict(review_counts),
        "total_evidence_items": int(
            df["evidence_items"].sum()
        ),
        "total_regulatory_excerpts": (
            total_regulatory_excerpts
        ),
        "mean_evidence_items": mean(
            df["evidence_items"]
        ),
        "mean_context_characters": mean(
            df["context_characters"]
        ),
        "median_context_characters": median(
            df["context_characters"]
        ),
        "maximum_context_characters": int(
            df["context_characters"].max()
        ),
        "mean_prompt_characters": mean(
            df["prompt_characters"]
        ),
        "ground_truth_detector_tests": len(
            leakage_fixtures
        ),
        "ground_truth_detector_tests_passed": (
            leakage_tests_passed
        ),
        "api_calls": 0,
        "llm_calls": 0,
        "research_data_transmitted": False,
        "semantic_grounding_validated": False,
        "clinical_accuracy_established": False,
        "validation_checks": validation_checks,
        "validation_passed": all(
            validation_checks.values()
        ),
    }

    # -----------------------------------------
    # Save results
    # -----------------------------------------

    df.to_csv(
        OUTPUT_DIR / "llm_context_evaluation.csv",
        index=False,
    )

    df.loc[
        ~df["validation_passed"]
    ].to_csv(
        OUTPUT_DIR / "llm_context_failed_checks.csv",
        index=False,
    )

    (
        OUTPUT_DIR
        / "llm_contexts_all.json"
    ).write_text(
        json.dumps(
            contexts,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    (
        OUTPUT_DIR
        / "llm_context_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # Preserve Busulfan as our consistent example.

    sample = next(
        context
        for context in contexts
        if context["control_key"]
        == "1333357__500000301"
    )

    (
        OUTPUT_DIR
        / "sample_llm_context.json"
    ).write_text(
        json.dumps(
            sample,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    (
        OUTPUT_DIR
        / "sample_llm_user_prompt.txt"
    ).write_text(
        build_user_prompt(sample),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("FINAL CONTEXT EVALUATION SUMMARY")
    print("=" * 78)

    print(json.dumps(summary, indent=2))

    print("\nVALIDATION CHECKS")

    for name, passed in validation_checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nSaved results:", OUTPUT_DIR)

    if not summary["validation_passed"]:

        raise RuntimeError(
            "LLM context evaluation failed."
        )

    print("\nNo Gemini API calls made.")
    print("No research data transmitted.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")

    print("\nEXPERIMENT 6D.3A FINISHED")


if __name__ == "__main__":
    main()
