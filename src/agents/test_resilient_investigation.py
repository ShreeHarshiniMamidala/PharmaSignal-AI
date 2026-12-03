
"""
PharmaSignal AI
Experiment 6D.4D - Resilience Evaluation

Simulated provider failures and offline testing.
No real Gemini requests are made.
"""

import copy
import json
import sys

from pathlib import Path

import pandas as pd

from src.agents.llm_context import (
    build_evidence_context,
)

from src.agents.claim_selection import (
    build_reference_selection,
    build_selection_context,
)

from src.agents.resilient_investigation import (
    run_resilient_investigation,
)


ROOT = Path(__file__).resolve().parents[2]

LLM_DIR = ROOT / "results" / "agent" / "llm"

OUTPUT_DIR = LLM_DIR / "resilience"

SAMPLE_CONTROL = "1333357__500000301"


class SimulatedAPIError(Exception):

    def __init__(self, code):

        self.code = code

        super().__init__(
            f"Simulated HTTP {code}"
        )


class MockProvider:

    def __init__(self, events):

        self.events = list(events)

        self.calls = 0

        self.closed = False

    def select(self, context):

        self.calls += 1

        if not self.events:

            raise RuntimeError(
                "Unexpected mock invocation."
            )

        event = self.events.pop(0)

        if isinstance(event, Exception):

            raise event

        return {
            "selection": copy.deepcopy(event),
            "metadata": {
                "provider": "MOCK",
                "simulated": True,
            },
            "raw_response": json.dumps(event),
        }

    def close(self):

        self.closed = True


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
    print("PHARMASIGNAL AI - EXPERIMENT 6D.4D")
    print("RESILIENCE AND FALLBACK EVALUATION")
    print("=" * 78)

    context = build_evidence_context(
        SAMPLE_CONTROL
    )

    valid = build_reference_selection(
        context
    )

    selection_context = (
        build_selection_context(context)
    )

    minimum = copy.deepcopy(valid)

    minimum["selected_claim_ids"] = (
        selection_context["required_claim_ids"]
    )

    minimum["selected_action_ids"] = (
        selection_context["required_action_ids"]
    )

    fabricated = copy.deepcopy(valid)

    fabricated["selected_claim_ids"].append(
        "CLM-FABRICATED"
    )

    missing_claim = copy.deepcopy(valid)

    missing_claim["selected_claim_ids"].remove(
        "CLM-ROR"
    )

    missing_action = copy.deepcopy(valid)

    missing_action["selected_action_ids"].remove(
        "ACT-HUMAN-REVIEW"
    )

    injected_text = copy.deepcopy(valid)

    injected_text["observation"] = (
        "Fabricated observation."
    )

    invalid_hash = copy.deepcopy(valid)

    invalid_hash["registry_sha256"] = (
        "invalid"
    )

    unsafe = copy.deepcopy(valid)

    unsafe["causality_established"] = True

    test_rows = []

    def run_case(
        name,
        events,
        expected_source,
        expected_calls,
        expected_delays,
        expected_reason=None,
    ):

        mock = MockProvider(events)

        recorded_delays = []

        result = run_resilient_investigation(
            SAMPLE_CONTROL,
            allow_external_api=True,
            provider_factory=lambda: mock,
            sleep_fn=recorded_delays.append,
        )

        checks = {
            "expected_selection_source": (
                result["selection_source"]
                == expected_source
            ),
            "expected_provider_calls": (
                mock.calls == expected_calls
                and
                result["provider_invocations"]
                == expected_calls
            ),
            "expected_retry_delays": (
                recorded_delays == expected_delays
                and
                result["retry_delays_seconds"]
                == expected_delays
            ),
            "expected_fallback_reason": (
                result["fallback_reason"]
                == expected_reason
            ),
            "report_verified": (
                result["verification_passed"]
                is True
            ),
            "provider_closed": mock.closed,
            "human_review_preserved": (
                result["report"][
                    "human_review_required"
                ] is True
            ),
            "no_causal_claim": (
                result["report"][
                    "causality_established"
                ] is False
            ),
            "no_clinical_validation": (
                result["report"][
                    "clinical_relevance_validated"
                ] is False
            ),
            "fallback_report_reproduced": (
                not result["fallback_used"]
                or result["selection"] == valid
            ),
        }

        passed = all(checks.values())

        test_rows.append({
            "test": name,
            "selection_source": (
                result["selection_source"]
            ),
            "provider_calls": mock.calls,
            "fallback_reason": (
                result["fallback_reason"]
            ),
            "retry_delays": str(
                recorded_delays
            ),
            **checks,
            "passed": passed,
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        return result

    LLM = "LLM_VERIFIED_SELECTION"

    FALLBACK = "DETERMINISTIC_FALLBACK"

    print("\nSIMULATED PROVIDER TESTS")

    run_case(
        "Valid full selection",
        [valid],
        LLM,
        1,
        [],
    )

    run_case(
        "Valid minimum selection",
        [minimum],
        LLM,
        1,
        [],
    )

    run_case(
        "503 followed by success",
        [
            SimulatedAPIError(503),
            valid,
        ],
        LLM,
        2,
        [2],
    )

    fallback_sample = run_case(
        "Persistent 503",
        [
            SimulatedAPIError(503),
            SimulatedAPIError(503),
            SimulatedAPIError(503),
        ],
        FALLBACK,
        3,
        [2, 4],
        "HTTP_503",
    )

    run_case(
        "429 followed by success",
        [
            SimulatedAPIError(429),
            valid,
        ],
        LLM,
        2,
        [2],
    )

    run_case(
        "Persistent 429",
        [
            SimulatedAPIError(429),
            SimulatedAPIError(429),
            SimulatedAPIError(429),
        ],
        FALLBACK,
        3,
        [2, 4],
        "HTTP_429",
    )

    run_case(
        "Timeout followed by success",
        [
            TimeoutError(),
            valid,
        ],
        LLM,
        2,
        [2],
    )

    run_case(
        "Persistent timeout",
        [
            TimeoutError(),
            TimeoutError(),
            TimeoutError(),
        ],
        FALLBACK,
        3,
        [2, 4],
        "NETWORK_OR_TIMEOUT",
    )

    for code in [400, 401, 403, 404]:

        run_case(
            f"Permanent HTTP {code}",
            [SimulatedAPIError(code)],
            FALLBACK,
            1,
            [],
            f"HTTP_{code}",
        )

    run_case(
        "Invalid JSON response",
        [ValueError("Invalid JSON")],
        FALLBACK,
        1,
        [],
        "INVALID_PROVIDER_RESPONSE",
    )

    for name, payload in [
        ("Fabricated claim ID", fabricated),
        ("Missing mandatory claim", missing_claim),
        ("Missing mandatory action", missing_action),
        ("Injected free text", injected_text),
        ("Invalid fingerprint", invalid_hash),
        ("Unsupported causal claim", unsafe),
    ]:

        run_case(
            name,
            [payload],
            FALLBACK,
            1,
            [],
            "SELECTION_VERIFICATION_FAILED",
        )

    run_case(
        "Unexpected provider exception",
        [RuntimeError("Simulated error")],
        FALLBACK,
        1,
        [],
        "UNEXPECTED_PROVIDER_ERROR",
    )

    # Provider initialization failure.

    def broken_factory():

        raise ValueError(
            "Simulated configuration failure"
        )

    initialization = run_resilient_investigation(
        SAMPLE_CONTROL,
        allow_external_api=True,
        provider_factory=broken_factory,
    )

    initialization_passed = (
        initialization["fallback_used"]
        and
        initialization["verification_passed"]
        and
        initialization["provider_invocations"] == 0
        and
        initialization["fallback_reason"]
        == "PROVIDER_INITIALIZATION_FAILED"
    )

    test_rows.append({
        "test": "Provider initialization failure",
        "selection_source": (
            initialization["selection_source"]
        ),
        "provider_calls": 0,
        "passed": initialization_passed,
    })

    print(
        "Provider initialization failure: "
        + (
            "PASS"
            if initialization_passed
            else "FAIL"
        )
    )

    # =========================================
    # OFFLINE VALIDATION OF ALL 103 CONTROLS
    # =========================================

    selections = json.loads(
        (
            LLM_DIR
            / "claim_selection"
            / "reference_selections_all.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    keys = sorted({
        row["control_key"]
        for row in selections
    })

    if len(keys) != 103:

        raise ValueError(
            "Expected 103 controls."
        )

    offline_rows = []

    def forbidden_factory():

        raise AssertionError(
            "Provider must not initialize offline."
        )

    print("\nOFFLINE VALIDATION")

    for index, key in enumerate(
        keys,
        start=1,
    ):

        result = run_resilient_investigation(
            key,
            allow_external_api=False,
            provider_factory=forbidden_factory,
        )

        original_report = json.loads(
            (
                LLM_DIR
                / "grounded_reports"
                / "reports"
                / f"{key}.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        report_reproduced = (
            result["report"] == original_report
        )

        passed = (
            result["verification_passed"]
            and report_reproduced
            and result["provider_invocations"] == 0
            and result["selection_source"]
            == "DETERMINISTIC_OFFLINE"
            and not result["fallback_used"]
            and not result["attempt_log"]
        )

        offline_rows.append({
            "control_key": key,
            "drug": result["report"]["drug"],
            "outcome": result["report"]["outcome"],
            "report_reproduced": (
                report_reproduced
            ),
            "provider_invocations": (
                result["provider_invocations"]
            ),
            "execution_seconds": (
                result["execution_seconds"]
            ),
            "passed": passed,
        })

        print(
            f"[{index:03d}/103] "
            f"{result['report']['drug']} | "
            f"{result['report']['outcome']} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    tests = pd.DataFrame(test_rows)

    offline = pd.DataFrame(offline_rows)

    tests.to_csv(
        OUTPUT_DIR / "simulated_failure_tests.csv",
        index=False,
    )

    offline.to_csv(
        OUTPUT_DIR / "offline_evaluation.csv",
        index=False,
    )

    tests[
        ~tests["passed"]
    ].to_csv(
        OUTPUT_DIR / "failed_simulation_tests.csv",
        index=False,
    )

    offline[
        ~offline["passed"]
    ].to_csv(
        OUTPUT_DIR / "failed_offline_tests.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "sample_fallback_result.json",
        fallback_sample,
    )

    (
        OUTPUT_DIR / "sample_fallback_report.md"
    ).write_text(
        fallback_sample["report_markdown"],
        encoding="utf-8",
    )

    checks = {
        "all_simulation_tests_passed": bool(
            tests["passed"].all()
        ),
        "all_103_offline_controls_evaluated": (
            len(offline) == 103
        ),
        "all_offline_controls_passed": bool(
            offline["passed"].all()
        ),
        "all_original_reports_reproduced": bool(
            offline["report_reproduced"].all()
        ),
        "zero_offline_provider_invocations": (
            int(
                offline[
                    "provider_invocations"
                ].sum()
            ) == 0
        ),
        "persistent_503_fallback_verified": (
            fallback_sample["fallback_used"]
            and
            fallback_sample["verification_passed"]
        ),
    }

    summary = {
        "experiment": "6D.4D",
        "simulation_tests": len(tests),
        "simulation_tests_passed": int(
            tests["passed"].sum()
        ),
        "simulated_provider_invocations": int(
            tests["provider_calls"].sum()
        ),
        "offline_controls_evaluated": len(offline),
        "offline_controls_passed": int(
            offline["passed"].sum()
        ),
        "mean_offline_execution_seconds": float(
            offline["execution_seconds"].mean()
        ),
        "maximum_provider_attempts": 3,
        "retry_delays_seconds": [2, 4],
        "actual_external_api_calls": 0,
        "actual_llm_calls": 0,
        "research_data_transmitted": False,
        "clinical_accuracy_established": False,
        "checks": checks,
        "validation_passed": all(
            checks.values()
        ),
    }

    save_json(
        OUTPUT_DIR / "resilience_summary.json",
        summary,
    )

    print("\nVALIDATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nSaved:", OUTPUT_DIR)

    if not summary["validation_passed"]:

        raise RuntimeError(
            "Resilience validation failed."
        )

    print("\nResilience and fallback: PASS")
    print("No actual external API calls made.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6D.4D FINISHED")


if __name__ == "__main__":

    main()
