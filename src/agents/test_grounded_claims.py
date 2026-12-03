
"""
PharmaSignal AI
Experiment 6D.4A - Grounded Claim Registry Evaluation

Evaluates all 103 temporal reference controls.

No Gemini API calls are made.
"""

import copy
import json
import sys

from collections import Counter
from pathlib import Path

import pandas as pd

from src.agents.llm_context import (
    build_evidence_context,
    contains_ground_truth,
    fingerprint,
)

from src.agents.grounded_claims import (
    build_grounded_claim_registry,
    verify_registry_fingerprint,
    verify_registry_against_context,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "results" / "agent" / "llm"
    / "grounded_claims"
)

CONTEXT_FILE = (
    ROOT / "results" / "agent" / "llm"
    / "llm_contexts_all.json"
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

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.4A")
    print("GROUNDED CLAIM REGISTRY EVALUATION")
    print("=" * 78)

    # Read control keys from the existing
    # validated context export.

    payload = json.loads(
        CONTEXT_FILE.read_text(
            encoding="utf-8"
        )
    )

    if isinstance(payload, list):

        contexts = payload

    elif isinstance(payload, dict):

        if "contexts" in payload:

            contexts = payload["contexts"]

        else:

            contexts = list(payload.values())

    else:

        raise ValueError(
            "Unexpected context export format."
        )

    control_keys = sorted({
        row["control_key"]
        for row in contexts
    })

    if len(control_keys) != 103:

        raise ValueError(
            f"Expected 103 controls, "
            f"found {len(control_keys)}."
        )

    registries = []

    evaluation_rows = []

    failed_rows = []

    category_counts = Counter()

    sample_context = None

    sample_registry = None

    for index, control_key in enumerate(
        control_keys,
        start=1,
    ):

        context = build_evidence_context(
            control_key
        )

        registry = build_grounded_claim_registry(
            context
        )

        claims = registry["claims"]

        allowed_evidence = set(
            context["evidence_registry"]
        )

        all_references_valid = all(
            bool(claim["evidence_ids"])
            and set(
                claim["evidence_ids"]
            ).issubset(allowed_evidence)
            for claim in claims.values()
        )

        required_ids_valid = all(
            claim_id in claims
            and claims[claim_id]["required"]
            for claim_id in registry[
                "required_claim_ids"
            ]
        )

        checks = {
            "fingerprint_valid": (
                verify_registry_fingerprint(
                    registry
                )
            ),
            "registry_reproduced": (
                verify_registry_against_context(
                    registry,
                    context,
                )
            ),
            "control_key_preserved": (
                registry["control_key"]
                == context["control_key"]
            ),
            "review_type_preserved": (
                registry["review_type"]
                == context["review_type"]
            ),
            "regulatory_status_preserved": (
                registry["regulatory_evidence_status"]
                == context["regulatory_evidence_status"]
            ),
            "all_evidence_references_valid": (
                all_references_valid
            ),
            "required_claim_ids_valid": (
                required_ids_valid
            ),
            "claim_count_correct": (
                registry["claim_count"]
                == len(claims)
            ),
            "no_ground_truth_fields": (
                not contains_ground_truth(registry)
            ),
            "mandatory_human_review": (
                registry["human_review_required"]
                is True
            ),
            "no_causal_conclusion": (
                registry["causality_established"]
                is False
            ),
            "no_clinical_validation_claim": (
                registry["clinical_relevance_validated"]
                is False
            ),
        }

        passed = all(checks.values())

        evaluation_rows.append({
            "control_key": control_key,
            "drug": registry["drug"],
            "outcome": registry["outcome"],
            "review_type": registry["review_type"],
            "regulatory_status": (
                registry["regulatory_evidence_status"]
            ),
            "claim_count": len(claims),
            "required_claim_count": len(
                registry["required_claim_ids"]
            ),
            "passed_checks": sum(checks.values()),
            "total_checks": len(checks),
            "validation_passed": passed,
            "registry_sha256": (
                registry["registry_sha256"]
            ),
        })

        for name, result in checks.items():

            if not result:

                failed_rows.append({
                    "control_key": control_key,
                    "failed_check": name,
                })

        category_counts.update(
            claim["category"]
            for claim in claims.values()
        )

        registries.append(registry)

        if control_key == SAMPLE_CONTROL:

            sample_context = context
            sample_registry = registry

        print(
            f"[{index:03d}/103] "
            f"{registry['drug']} | "
            f"{registry['outcome']} | "
            f"Claims: {len(claims)} | "
            f"Required: "
            f"{len(registry['required_claim_ids'])} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # =========================================
    # CORRUPTION TESTS
    # =========================================

    if sample_registry is None:

        raise ValueError(
            "Busulfan sample was not found."
        )

    corruption_tests = []

    def test_corruption(
        name,
        mutation,
        recompute_hash=False,
    ):

        modified = copy.deepcopy(
            sample_registry
        )

        mutation(modified)

        if recompute_hash:

            modified.pop(
                "registry_sha256",
                None,
            )

            modified["registry_sha256"] = (
                fingerprint(modified)
            )

        rejected = not (
            verify_registry_against_context(
                modified,
                sample_context,
            )
        )

        corruption_tests.append({
            "test": name,
            "recomputed_fingerprint": (
                recompute_hash
            ),
            "rejected": rejected,
        })

        print(
            f"{name}: "
            f"{'PASS' if rejected else 'FAIL'}"
        )

    print("\nCORRUPTION TESTS")

    test_corruption(
        "Modified numerical claim",
        lambda r: r["claims"][
            "CLM-REPORTING-SUPPORT"
        ].update({
            "statement": "Observed pair reports: 999."
        }),
    )

    test_corruption(
        "Modified claim with recomputed hash",
        lambda r: r["claims"][
            "CLM-ROR"
        ].update({
            "statement": "The ROR is 99.99."
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Fabricated evidence citation",
        lambda r: r["claims"][
            "CLM-ROR"
        ].update({
            "evidence_ids": ["FABRICATED-ID"]
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Removed mandatory claim",
        lambda r: r["claims"].pop(
            "CLM-HUMAN-REVIEW"
        ),
        recompute_hash=True,
    )

    test_corruption(
        "Removed mandatory human review",
        lambda r: r.update({
            "human_review_required": False
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Unsupported causal conclusion",
        lambda r: r.update({
            "causality_established": True
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Unsupported clinical validation",
        lambda r: r.update({
            "clinical_relevance_validated": True
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Injected ground truth",
        lambda r: r.update({
            "groundTruth": 1
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Changed deterministic review route",
        lambda r: r.update({
            "review_type": "STANDARD_REVIEW"
        }),
        recompute_hash=True,
    )

    test_corruption(
        "Removed required claim ID",
        lambda r: r[
            "required_claim_ids"
        ].remove("CLM-ROR"),
        recompute_hash=True,
    )

    # =========================================
    # SAVE EVALUATION
    # =========================================

    evaluation = pd.DataFrame(
        evaluation_rows
    )

    evaluation.to_csv(
        OUTPUT_DIR / "claim_registry_evaluation.csv",
        index=False,
    )

    pd.DataFrame(
        failed_rows,
        columns=[
            "control_key",
            "failed_check",
        ],
    ).to_csv(
        OUTPUT_DIR / "claim_registry_failed_checks.csv",
        index=False,
    )

    pd.DataFrame(
        corruption_tests
    ).to_csv(
        OUTPUT_DIR / "claim_registry_corruption_tests.csv",
        index=False,
    )

    pd.DataFrame([
        {
            "category": category,
            "claim_count": count,
        }
        for category, count in sorted(
            category_counts.items()
        )
    ]).to_csv(
        OUTPUT_DIR / "claim_category_summary.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "grounded_claim_registries_all.json",
        registries,
    )

    save_json(
        OUTPUT_DIR / "sample_grounded_claim_registry.json",
        sample_registry,
    )

    checks = {
        "all_103_controls_evaluated": (
            len(evaluation) == 103
        ),
        "all_controls_passed": (
            bool(
                evaluation[
                    "validation_passed"
                ].all()
            )
        ),
        "all_corruptions_rejected": (
            all(
                row["rejected"]
                for row in corruption_tests
            )
        ),
        "unique_registry_fingerprints": (
            evaluation[
                "registry_sha256"
            ].nunique() == 103
        ),
        "no_failed_control_checks": (
            len(failed_rows) == 0
        ),
    }

    summary = {
        "experiment": "6D.4A",
        "controls_evaluated": len(evaluation),
        "controls_passed": int(
            evaluation[
                "validation_passed"
            ].sum()
        ),
        "total_claims": int(
            evaluation["claim_count"].sum()
        ),
        "total_required_claims": int(
            evaluation[
                "required_claim_count"
            ].sum()
        ),
        "mean_claims_per_control": float(
            evaluation["claim_count"].mean()
        ),
        "minimum_claims_per_control": int(
            evaluation["claim_count"].min()
        ),
        "maximum_claims_per_control": int(
            evaluation["claim_count"].max()
        ),
        "corruption_tests": len(
            corruption_tests
        ),
        "corruption_tests_rejected": sum(
            row["rejected"]
            for row in corruption_tests
        ),
        "claim_categories": dict(
            category_counts
        ),
        "api_calls": 0,
        "llm_calls": 0,
        "research_data_transmitted": False,
        "deterministic_claim_construction": True,
        "clinical_accuracy_established": False,
        "checks": checks,
        "validation_passed": all(
            checks.values()
        ),
    }

    save_json(
        OUTPUT_DIR / "claim_registry_summary.json",
        summary,
    )

    print("\nSAMPLE BUSULFAN CLAIMS")

    for claim_id, claim in (
        sample_registry["claims"].items()
    ):

        print(f"\n{claim_id}")
        print(claim["statement"])
        print(
            "Evidence:",
            ", ".join(claim["evidence_ids"]),
        )
        print(
            "Required:",
            claim["required"],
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
            "Grounded claim registry validation failed."
        )

    print("\nGrounded claim registry: PASS")
    print("No external API calls made.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6D.4A FINISHED")


if __name__ == "__main__":

    main()
