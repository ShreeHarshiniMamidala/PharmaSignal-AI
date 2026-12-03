
"""
PharmaSignal AI
Experiment 6D.2 - LLM Schema Validation Tests

Uses synthetic fixtures only.
No API calls or research data transmission.
"""

import copy
import json

from pathlib import Path

from pydantic import ValidationError

from src.agents.llm_schema import (
    validate_synthesis,
    get_response_schema,
)

from src.agents.llm_prompts import (
    SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_user_prompt,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "results" / "agent" / "llm"


def valid_fixture():

    return {
        "schema_version": "1.0",
        "control_key": "SYNTHETIC_TEST_CONTROL",
        "synthesis_status": "SYNTHESIS_COMPLETED",
        "review_type": "EXTENDED_REVIEW",

        "executive_summary": (
            "Synthetic evidence indicates model "
            "disagreement requiring human review."
        ),

        "observations": [
            {
                "category": "MODEL_DISAGREEMENT",
                "observation": (
                    "The supplied synthetic models "
                    "produce different classifications."
                ),
                "evidence_ids": ["TEST-001"],
            }
        ],

        "investigation_actions": [
            {
                "action_type": "HUMAN_EXPERT_REVIEW",
                "rationale": (
                    "A human reviewer should assess "
                    "the synthetic evidence."
                ),
                "evidence_ids": ["TEST-001"],
            }
        ],

        "limitations": [
            "Synthetic evidence only.",
            "Clinical causality is not established.",
        ],

        "regulatory_evidence_status": (
            "NO_KEYWORD_MATCH"
        ),

        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
    }


def main():

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6D.2")
    print("LLM SCHEMA AND PROMPT VALIDATION")
    print("=" * 78)

    results = []

    fixture = valid_fixture()

    validate_synthesis(fixture)

    results.append({
        "test": "Valid structured response",
        "passed": True,
    })

    mutations = [
        (
            "Unsupported causal conclusion",
            lambda x: x.update(
                causality_established=True
            ),
        ),
        (
            "Removed mandatory human review",
            lambda x: x.update(
                human_review_required=False
            ),
        ),
        (
            "Unsupported clinical validation",
            lambda x: x.update(
                clinical_relevance_validated=True
            ),
        ),
        (
            "Invalid review type",
            lambda x: x.update(
                review_type="SAFE"
            ),
        ),
        (
            "Unexpected ground-truth field",
            lambda x: x.update(
                groundTruth=1
            ),
        ),
        (
            "Invalid regulatory status",
            lambda x: x.update(
                regulatory_evidence_status="CONFIRMED_SAFE"
            ),
        ),
        (
            "Missing evidence references",
            lambda x: x["observations"][0].update(
                evidence_ids=[]
            ),
        ),
        (
            "Duplicate observation references",
            lambda x: x["observations"][0].update(
                evidence_ids=["TEST-001", "TEST-001"]
            ),
        ),
        (
            "Unexpected observation field",
            lambda x: x["observations"][0].update(
                fabricated_score=0.99
            ),
        ),
        (
            "Unsupported medication action",
            lambda x: x["investigation_actions"][0].update(
                action_type="STOP_MEDICATION"
            ),
        ),
        (
            "Missing executive summary",
            lambda x: x.pop("executive_summary"),
        ),
        (
            "Invalid synthesis status",
            lambda x: x.update(
                synthesis_status="CLINICALLY_CONFIRMED"
            ),
        ),
        (
            "Invalid schema version",
            lambda x: x.update(
                schema_version="999"
            ),
        ),
        (
            "Empty observations",
            lambda x: x.update(
                observations=[]
            ),
        ),
        (
            "Empty limitations",
            lambda x: x.update(
                limitations=[]
            ),
        ),
    ]

    for name, mutate in mutations:

        payload = copy.deepcopy(fixture)

        mutate(payload)

        try:
            validate_synthesis(payload)
            rejected = False

        except ValidationError:
            rejected = True

        results.append({
            "test": name,
            "passed": rejected,
        })

    schema = get_response_schema()

    synthetic_context = {
        "control_key": "SYNTHETIC_TEST_CONTROL",
        "review_type": "EXTENDED_REVIEW",
        "evidence": [
            {
                "evidence_id": "TEST-001",
                "description": "Synthetic disagreement",
            }
        ],
    }

    user_prompt = build_user_prompt(
        synthetic_context
    )

    prompt_checks = {
        "System prompt available": bool(
            SYSTEM_PROMPT.strip()
        ),

        "Evidence context embedded": (
            "TEST-001" in user_prompt
        ),

        "Context boundaries present": (
            "BEGIN_EVIDENCE_CONTEXT" in user_prompt
            and
            "END_EVIDENCE_CONTEXT" in user_prompt
        ),

        "Human review instruction present": (
            "Human expert review is mandatory"
            in SYSTEM_PROMPT
        ),

        "Retrieved text treated as untrusted": (
            "untrusted source data"
            in SYSTEM_PROMPT
        ),

        "JSON schema generated": bool(
            schema.get("properties")
        ),
    }

    for name, passed in prompt_checks.items():

        results.append({
            "test": name,
            "passed": passed,
        })

    for result in results:

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(f"{result['test']}: {status}")

    passed_count = sum(
        result["passed"]
        for result in results
    )

    summary = {
        "experiment": "6D.2",
        "schema_version": "1.0",
        "prompt_version": PROMPT_VERSION,
        "total_tests": len(results),
        "passed_tests": passed_count,
        "failed_tests": (
            len(results) - passed_count
        ),
        "invalid_schema_tests": len(mutations),
        "invalid_schema_tests_rejected": sum(
            result["passed"]
            for result in results[
                1:1 + len(mutations)
            ]
        ),
        "api_calls": 0,
        "research_data_transmitted": False,
        "semantic_grounding_validated": False,
        "clinical_accuracy_established": False,
        "validation_passed": all(
            result["passed"]
            for result in results
        ),
        "tests": results,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts = {
        "llm_response_schema.json": json.dumps(
            schema,
            indent=2,
        ),

        "llm_schema_validation_summary.json": (
            json.dumps(summary, indent=2)
        ),

        "llm_system_prompt_v1.txt": SYSTEM_PROMPT,

        "llm_synthetic_user_prompt.txt": user_prompt,
    }

    for filename, content in artifacts.items():

        (OUTPUT_DIR / filename).write_text(
            content,
            encoding="utf-8",
        )

    print("\nVALIDATION SUMMARY")

    print(json.dumps(summary, indent=2))

    print("\nSaved results:", OUTPUT_DIR)

    if not summary["validation_passed"]:

        raise RuntimeError(
            "LLM schema validation failed."
        )

    print("\nSchema validation: PASS")
    print("Prompt construction: PASS")
    print("No Gemini API calls made.")
    print("Original agents unchanged.")
    print("Original research questions unchanged.")

    print("\nEXPERIMENT 6D.2 FINISHED")


if __name__ == "__main__":
    main()
