
"""
PharmaSignal AI
Experiment 6D.4B - Claim Selection Validation

Evaluates deterministic selections across
all 103 temporal reference controls.

No external API calls are made.
"""

import copy
import json
import sys

from pathlib import Path
from collections import Counter

import pandas as pd

from src.agents.llm_context import (
    build_evidence_context,
    contains_ground_truth,
)

from src.agents.claim_selection import (
    build_selection_context,
    build_reference_selection,
    build_selection_prompt,
    verify_selection,
    get_selection_api_schema,
    SELECTION_SYSTEM_PROMPT,
)


ROOT = Path(__file__).resolve().parents[2]

LLM_DIR = ROOT / "results" / "agent" / "llm"

OUTPUT_DIR = LLM_DIR / "claim_selection"

REGISTRY_FILE = (
    LLM_DIR
    / "grounded_claims"
    / "grounded_claim_registries_all.json"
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
    print("PHARMASIGNAL AI - EXPERIMENT 6D.4B")
    print("CLAIM SELECTION VALIDATION")
    print("=" * 78)

    registries = json.loads(
        REGISTRY_FILE.read_text(
            encoding="utf-8"
        )
    )

    control_keys = sorted({
        row["control_key"]
        for row in registries
    })

    if len(control_keys) != 103:

        raise ValueError(
            "Expected 103 controls."
        )

    rows = []

    all_selections = []

    action_counts = Counter()

    required_action_counts = Counter()

    sample_context = None

    sample_selection = None

    sample_selection_context = None

    for index, key in enumerate(
        control_keys,
        start=1,
    ):

        context = build_evidence_context(key)

        selection_context = (
            build_selection_context(context)
        )

        selection = build_reference_selection(
            context
        )

        verification = verify_selection(
            context,
            selection,
        )

        # Verify that optional evidence can be
        # omitted without removing mandatory facts.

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

        minimum_verification = verify_selection(
            context,
            minimum_selection,
        )

        # Verify that the LLM may reorder IDs.

        reordered = copy.deepcopy(selection)

        reordered["selected_claim_ids"].reverse()

        reordered["selected_action_ids"].reverse()

        reorder_verification = verify_selection(
            context,
            reordered,
        )

        prompt = build_selection_prompt(
            selection_context
        )

        checks = {
            "full_selection_valid": (
                verification["verification_passed"]
            ),
            "minimum_selection_valid": (
                minimum_verification[
                    "verification_passed"
                ]
            ),
            "reordered_selection_valid": (
                reorder_verification[
                    "verification_passed"
                ]
            ),
            "no_ground_truth_fields": (
                not contains_ground_truth(
                    selection_context
                )
            ),
            "mandatory_human_action_present": (
                "ACT-HUMAN-REVIEW"
                in selection_context[
                    "required_action_ids"
                ]
            ),
            "prompt_created": bool(prompt),
        }

        passed = all(checks.values())

        rows.append({
            "control_key": key,
            "drug": context["drug"],
            "outcome": context["outcome"],
            "review_type": context["review_type"],
            "regulatory_status": (
                context[
                    "regulatory_evidence_status"
                ]
            ),
            "available_claims": len(
                selection_context["claims"]
            ),
            "required_claims": len(
                selection_context[
                    "required_claim_ids"
                ]
            ),
            "available_actions": len(
                selection_context["actions"]
            ),
            "required_actions": len(
                selection_context[
                    "required_action_ids"
                ]
            ),
            "prompt_characters": len(prompt),
            **checks,
            "validation_passed": passed,
        })

        action_counts.update(
            selection_context["actions"].keys()
        )

        required_action_counts.update(
            selection_context[
                "required_action_ids"
            ]
        )

        all_selections.append(selection)

        if key == SAMPLE_CONTROL:

            sample_context = context

            sample_selection = selection

            sample_selection_context = (
                selection_context
            )

        print(
            f"[{index:03d}/103] "
            f"{context['drug']} | "
            f"{context['outcome']} | "
            f"Claims: "
            f"{len(selection['selected_claim_ids'])} | "
            f"Actions: "
            f"{len(selection['selected_action_ids'])} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if sample_selection is None:

        raise ValueError(
            "Busulfan sample missing."
        )

    # =========================================
    # INVALID SELECTION TESTS
    # =========================================

    corruption_tests = []

    def reject_test(name, mutation):

        modified = copy.deepcopy(
            sample_selection
        )

        mutation(modified)

        result = verify_selection(
            sample_context,
            modified,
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

    print("\nINVALID SELECTION TESTS")

    reject_test(
        "Fabricated claim ID",
        lambda s: s[
            "selected_claim_ids"
        ].append("CLM-FABRICATED"),
    )

    reject_test(
        "Fabricated action ID",
        lambda s: s[
            "selected_action_ids"
        ].append("ACT-FABRICATED"),
    )

    reject_test(
        "Removed required claim",
        lambda s: s[
            "selected_claim_ids"
        ].remove("CLM-ROR"),
    )

    reject_test(
        "Removed human review action",
        lambda s: s[
            "selected_action_ids"
        ].remove("ACT-HUMAN-REVIEW"),
    )

    reject_test(
        "Removed temporal review action",
        lambda s: s[
            "selected_action_ids"
        ].remove("ACT-TEMPORAL-REVIEW"),
    )

    reject_test(
        "Duplicate claim ID",
        lambda s: s[
            "selected_claim_ids"
        ].append(
            s["selected_claim_ids"][0]
        ),
    )

    reject_test(
        "Duplicate action ID",
        lambda s: s[
            "selected_action_ids"
        ].append(
            s["selected_action_ids"][0]
        ),
    )

    reject_test(
        "Blank claim ID",
        lambda s: s[
            "selected_claim_ids"
        ].append(" "),
    )

    reject_test(
        "Wrong control key",
        lambda s: s.update({
            "control_key": "INVALID_CONTROL"
        }),
    )

    reject_test(
        "Wrong claim registry fingerprint",
        lambda s: s.update({
            "registry_sha256": "invalid"
        }),
    )

    reject_test(
        "Wrong action registry fingerprint",
        lambda s: s.update({
            "action_registry_sha256": "invalid"
        }),
    )

    reject_test(
        "Changed review route",
        lambda s: s.update({
            "review_type": "STANDARD_REVIEW"
        }),
    )

    reject_test(
        "Changed regulatory status",
        lambda s: s.update({
            "regulatory_evidence_status": (
                "NO_LABEL_FOUND"
            )
        }),
    )

    reject_test(
        "Removed human review requirement",
        lambda s: s.update({
            "human_review_required": False
        }),
    )

    reject_test(
        "Unsupported causal conclusion",
        lambda s: s.update({
            "causality_established": True
        }),
    )

    reject_test(
        "Unsupported clinical validation",
        lambda s: s.update({
            "clinical_relevance_validated": True
        }),
    )

    reject_test(
        "Injected free-text observation",
        lambda s: s.update({
            "observation": (
                "Observed pair reports: 999."
            )
        }),
    )

    reject_test(
        "Injected ground truth",
        lambda s: s.update({
            "groundTruth": 1
        }),
    )

    reject_test(
        "Empty claim selection",
        lambda s: s.update({
            "selected_claim_ids": []
        }),
    )

    reject_test(
        "Empty action selection",
        lambda s: s.update({
            "selected_action_ids": []
        }),
    )

    reject_test(
        "Wrong schema version",
        lambda s: s.update({
            "schema_version": "9.0"
        }),
    )

    reject_test(
        "Missing required schema field",
        lambda s: s.pop(
            "human_review_required"
        ),
    )

    reject_test(
        "Non-string claim ID",
        lambda s: s[
            "selected_claim_ids"
        ].append(123),
    )

    reject_test(
        "Unsupported action for this control",
        lambda s: s[
            "selected_action_ids"
        ].append("ACT-VERIFY-IDENTITY"),
    )

    # =========================================
    # SAVE RESULTS
    # =========================================

    evaluation = pd.DataFrame(rows)

    evaluation.to_csv(
        OUTPUT_DIR / "selection_evaluation.csv",
        index=False,
    )

    evaluation[
        ~evaluation["validation_passed"]
    ].to_csv(
        OUTPUT_DIR / "selection_failed_checks.csv",
        index=False,
    )

    pd.DataFrame(
        corruption_tests
    ).to_csv(
        OUTPUT_DIR / "selection_corruption_tests.csv",
        index=False,
    )

    pd.DataFrame([
        {
            "action_id": action_id,
            "available_controls": count,
            "required_controls": (
                required_action_counts[action_id]
            ),
        }
        for action_id, count in sorted(
            action_counts.items()
        )
    ]).to_csv(
        OUTPUT_DIR / "action_registry_summary.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "reference_selections_all.json",
        all_selections,
    )

    save_json(
        OUTPUT_DIR / "sample_selection_context.json",
        sample_selection_context,
    )

    save_json(
        OUTPUT_DIR / "sample_reference_selection.json",
        sample_selection,
    )

    save_json(
        OUTPUT_DIR / "selection_api_schema.json",
        get_selection_api_schema(),
    )

    (
        OUTPUT_DIR / "sample_selection_prompt.txt"
    ).write_text(
        SELECTION_SYSTEM_PROMPT
        + "\n\n"
        + build_selection_prompt(
            sample_selection_context
        ),
        encoding="utf-8",
    )

    checks = {
        "all_103_controls_evaluated": (
            len(evaluation) == 103
        ),
        "all_controls_passed": bool(
            evaluation["validation_passed"].all()
        ),
        "all_invalid_selections_rejected": all(
            row["rejected"]
            for row in corruption_tests
        ),
        "mandatory_human_action_for_all": bool(
            evaluation[
                "mandatory_human_action_present"
            ].all()
        ),
        "all_minimum_selections_valid": bool(
            evaluation[
                "minimum_selection_valid"
            ].all()
        ),
        "all_reordered_selections_valid": bool(
            evaluation[
                "reordered_selection_valid"
            ].all()
        ),
        "original_claim_count_preserved": (
            int(
                evaluation["available_claims"].sum()
            ) == 2415
        ),
        "required_claim_count_preserved": (
            int(
                evaluation["required_claims"].sum()
            ) == 1368
        ),
    }

    summary = {
        "experiment": "6D.4B",
        "controls_evaluated": len(evaluation),
        "controls_passed": int(
            evaluation[
                "validation_passed"
            ].sum()
        ),
        "total_available_claims": int(
            evaluation["available_claims"].sum()
        ),
        "total_required_claims": int(
            evaluation["required_claims"].sum()
        ),
        "total_available_actions": int(
            evaluation["available_actions"].sum()
        ),
        "total_required_actions": int(
            evaluation["required_actions"].sum()
        ),
        "minimum_actions_per_control": int(
            evaluation["available_actions"].min()
        ),
        "maximum_actions_per_control": int(
            evaluation["available_actions"].max()
        ),
        "mean_prompt_characters": float(
            evaluation["prompt_characters"].mean()
        ),
        "invalid_selection_tests": len(
            corruption_tests
        ),
        "invalid_selections_rejected": sum(
            row["rejected"]
            for row in corruption_tests
        ),
        "action_counts": dict(action_counts),
        "required_action_counts": dict(
            required_action_counts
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
        OUTPUT_DIR / "selection_summary.json",
        summary,
    )

    print("\nSAMPLE BUSULFAN SELECTION")

    print(
        json.dumps(
            sample_selection,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nSAMPLE INVESTIGATION ACTIONS")

    for action_id, action in (
        sample_selection_context[
            "actions"
        ].items()
    ):

        print(f"\n{action_id}")
        print(action["statement"])
        print("Required:", action["required"])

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
            "Claim selection validation failed."
        )

    print("\nClaim selection verification: PASS")
    print("No external API calls made.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6D.4B FINISHED")


if __name__ == "__main__":

    main()
