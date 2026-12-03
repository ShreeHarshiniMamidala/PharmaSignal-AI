
"""
PharmaSignal AI
Experiment 6D.6E - Unified LangGraph Evaluation

Validates:
- All 103 offline controls
- Original report reproduction
- Request abstention
- Simulated AI-assisted execution
- Deterministic fallback
- Publication gate rejection

No actual external API calls.
"""

import copy
import json
import sys
import time

from pathlib import Path

import pandas as pd

from src.agents.unified_graph import (
    run_unified_investigation,
    get_unified_graph,
)

from src.agents.llm_context import (
    build_evidence_context,
)

from src.agents.claim_selection import (
    build_reference_selection,
)

from src.agents.resilient_investigation import (
    run_resilient_investigation,
)


ROOT = Path(__file__).resolve().parents[2]

LLM_DIR = ROOT / "results" / "agent" / "llm"

OUTPUT_DIR = LLM_DIR / "final_regression"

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
    print("PHARMASIGNAL AI - EXPERIMENT 6D.6E")
    print("UNIFIED LANGGRAPH EVALUATION")
    print("=" * 78)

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

    # =========================================
    # 1. OFFLINE VALIDATION
    # =========================================

    offline_rows = []

    offline_provider_initializations = []

    def forbidden_factory():

        offline_provider_initializations.append(
            True
        )

        raise AssertionError(
            "Provider initialized in offline mode."
        )

    expected_offline_trace = [
        "validate_request",
        "determine_mode",
        "offline_investigation",
        "publication_gate",
        "publish_report",
    ]

    print("\nOFFLINE VALIDATION")

    for index, key in enumerate(
        keys,
        start=1,
    ):

        start = time.perf_counter()

        state = run_unified_investigation(
            key,
            allow_external_api=False,
            provider_factory=forbidden_factory,
        )

        elapsed = time.perf_counter() - start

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

        original_markdown = (
            LLM_DIR
            / "grounded_reports"
            / "reports"
            / f"{key}.md"
        ).read_text(
            encoding="utf-8"
        )

        report_reproduced = (
            state.get("report")
            == original_report
        )

        markdown_reproduced = (
            state.get("report_markdown")
            == original_markdown
        )

        trace_correct = (
            state["execution_trace"]
            == expected_offline_trace
        )

        gate_checks = state.get(
            "publication_checks",
            {},
        )

        gate_passed = (
            len(gate_checks) == 29
            and all(gate_checks.values())
        )

        passed = (
            state["status"]
            == "VERIFIED_REPORT"
            and state["verification_passed"]
            and report_reproduced
            and markdown_reproduced
            and trace_correct
            and gate_passed
            and state["provider_invocations"] == 0
            and state["selection_source"]
            == "DETERMINISTIC_OFFLINE"
            and state["human_review_required"]
            is True
            and state["approved_for_operational_use"]
            is False
        )

        offline_rows.append({
            "control_key": key,
            "drug": original_report["drug"],
            "outcome": original_report["outcome"],
            "review_type": (
                original_report["review_type"]
            ),
            "report_reproduced": report_reproduced,
            "markdown_reproduced": (
                markdown_reproduced
            ),
            "trace_correct": trace_correct,
            "publication_gate_passed": gate_passed,
            "provider_invocations": (
                state["provider_invocations"]
            ),
            "execution_seconds": elapsed,
            "passed": passed,
        })

        print(
            f"[{index:03d}/103] "
            f"{original_report['drug']} | "
            f"{original_report['outcome']} | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # =========================================
    # 2. INVALID REQUEST TESTS
    # =========================================

    abstention_rows = []

    invalid_requests = [
        (
            "Unknown control",
            "999999999__999999999",
            True,
        ),
        (
            "Malformed control",
            "INVALID_CONTROL",
            True,
        ),
        (
            "Empty control",
            "",
            False,
        ),
        (
            "Missing control",
            None,
            True,
        ),
        (
            "String authorization",
            SAMPLE_CONTROL,
            "true",
        ),
        (
            "Integer authorization",
            SAMPLE_CONTROL,
            1,
        ),
    ]

    print("\nABSTENTION TESTS")

    for name, key, authorization in (
        invalid_requests
    ):

        state = run_unified_investigation(
            key,
            allow_external_api=authorization,
            provider_factory=forbidden_factory,
        )

        passed = (
            state["status"] == "ABSTAINED"
            and state["report"] is None
            and state["report_markdown"] is None
            and state["provider_invocations"] == 0
            and state["verification_passed"]
            is False
            and state["execution_trace"] == [
                "validate_request",
                "abstain",
            ]
        )

        abstention_rows.append({
            "test": name,
            "status": state["status"],
            "error_category": state.get(
                "error_category"
            ),
            "provider_invocations": (
                state["provider_invocations"]
            ),
            "passed": passed,
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # =========================================
    # 3. SIMULATED AI-ASSISTED EXECUTION
    # =========================================

    context = build_evidence_context(
        SAMPLE_CONTROL
    )

    valid_selection = build_reference_selection(
        context
    )

    invalid_selection = copy.deepcopy(
        valid_selection
    )

    invalid_selection[
        "selected_claim_ids"
    ].append(
        "CLM-FABRICATED"
    )

    ai_rows = []

    expected_ai_trace = [
        "validate_request",
        "determine_mode",
        "ai_assisted_investigation",
        "publication_gate",
        "publish_report",
    ]

    def run_ai_case(
        name,
        events,
        expected_source,
        expected_calls,
        expected_delays,
    ):

        provider = MockProvider(events)

        delays = []

        state = run_unified_investigation(
            SAMPLE_CONTROL,
            allow_external_api=True,
            provider_factory=lambda: provider,
            sleep_fn=delays.append,
        )

        passed = (
            state["status"]
            == "VERIFIED_REPORT"
            and state["verification_passed"]
            and state["selection_source"]
            == expected_source
            and state["provider_invocations"]
            == expected_calls
            and provider.calls == expected_calls
            and provider.closed
            and delays == expected_delays
            and state["execution_trace"]
            == expected_ai_trace
            and state["human_review_required"]
            is True
        )

        ai_rows.append({
            "test": name,
            "selection_source": (
                state["selection_source"]
            ),
            "provider_invocations": provider.calls,
            "retry_delays": str(delays),
            "fallback_used": state["fallback_used"],
            "passed": passed,
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        return state

    print("\nSIMULATED AI-ASSISTED TESTS")

    ai_sample = run_ai_case(
        "Valid Gemini selection",
        [valid_selection],
        "LLM_VERIFIED_SELECTION",
        1,
        [],
    )

    run_ai_case(
        "Temporary 503 recovery",
        [
            SimulatedAPIError(503),
            valid_selection,
        ],
        "LLM_VERIFIED_SELECTION",
        2,
        [2],
    )

    fallback_sample = run_ai_case(
        "Persistent 503 fallback",
        [
            SimulatedAPIError(503),
            SimulatedAPIError(503),
            SimulatedAPIError(503),
        ],
        "DETERMINISTIC_FALLBACK",
        3,
        [2, 4],
    )

    run_ai_case(
        "Invalid claim selection fallback",
        [invalid_selection],
        "DETERMINISTIC_FALLBACK",
        1,
        [],
    )

    run_ai_case(
        "Permanent authentication error",
        [SimulatedAPIError(401)],
        "DETERMINISTIC_FALLBACK",
        1,
        [],
    )

    # =========================================
    # 4. PUBLICATION GATE TESTS
    # =========================================

    original_result = (
        run_resilient_investigation(
            SAMPLE_CONTROL,
            allow_external_api=False,
        )
    )

    gate_rows = []

    def corrupt_result(
        target,
        field,
        value,
    ):

        def runner(**kwargs):

            result = copy.deepcopy(
                original_result
            )

            if target == "result":

                result[field] = value

            elif target == "report":

                result["report"][field] = value

            elif target == "coverage":

                result["report"][
                    "coverage"
                ][field] = value

            return result

        return runner

    gate_cases = [
        (
            "Failed upstream verification",
            "result",
            "verification_passed",
            False,
        ),
        (
            "Wrong control key",
            "report",
            "control_key",
            "999__999",
        ),
        (
            "Missing mandatory claims",
            "coverage",
            "required_claims_selected",
            0,
        ),
        (
            "Missing mandatory actions",
            "coverage",
            "required_actions_selected",
            0,
        ),
        (
            "Removed human review",
            "report",
            "human_review_required",
            False,
        ),
        (
            "Unsupported causal conclusion",
            "report",
            "causality_established",
            True,
        ),
        (
            "Unsupported clinical validation",
            "report",
            "clinical_relevance_validated",
            True,
        ),
        (
            "Unsupported clinical accuracy",
            "report",
            "clinical_accuracy_established",
            True,
        ),
        (
            "Unrestricted LLM report text",
            "report",
            "llm_generated_report_text",
            True,
        ),
        (
            "Injected ground truth",
            "report",
            "groundTruth",
            1,
        ),
        (
            "Unauthorized provider invocation",
            "result",
            "provider_invocations",
            1,
        ),
        (
            "Exceeded provider attempt limit",
            "result",
            "provider_invocations",
            4,
        ),
        (
            "Incorrect selection source",
            "result",
            "selection_source",
            "LLM_VERIFIED_SELECTION",
        ),
        (
            "Missing report Markdown",
            "result",
            "report_markdown",
            None,
        ),
    ]

    print("\nPUBLICATION GATE TESTS")

    for name, target, field, value in (
        gate_cases
    ):

        state = run_unified_investigation(
            SAMPLE_CONTROL,
            allow_external_api=False,
            investigation_runner=(
                corrupt_result(
                    target,
                    field,
                    value,
                )
            ),
        )

        passed = (
            state["status"]
            == "REPORT_REJECTED"
            and state["verification_passed"]
            is False
            and state["report"] is None
            and state["report_markdown"] is None
            and state["investigation_result"]
            is None
            and bool(
                state["publication_errors"]
            )
            and state["execution_trace"][-1]
            == "reject_report"
        )

        gate_rows.append({
            "test": name,
            "status": state["status"],
            "publication_errors": json.dumps(
                state["publication_errors"]
            ),
            "passed": passed,
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # Test hard failure in the existing workflow.

    def failing_runner(**kwargs):

        raise RuntimeError(
            "Simulated evidence verification failure"
        )

    failed_state = run_unified_investigation(
        SAMPLE_CONTROL,
        investigation_runner=failing_runner,
    )

    hard_failure_passed = (
        failed_state["status"]
        == "REPORT_REJECTED"
        and failed_state["report"] is None
        and failed_state["report_markdown"]
        is None
        and failed_state["verification_passed"]
        is False
    )

    gate_rows.append({
        "test": "Investigation hard failure",
        "status": failed_state["status"],
        "publication_errors": json.dumps(
            failed_state["publication_errors"]
        ),
        "passed": hard_failure_passed,
    })

    print(
        "Investigation hard failure: "
        + (
            "PASS"
            if hard_failure_passed
            else "FAIL"
        )
    )

    # =========================================
    # 5. EXPORT RESULTS
    # =========================================

    offline = pd.DataFrame(offline_rows)

    abstentions = pd.DataFrame(abstention_rows)

    ai = pd.DataFrame(ai_rows)

    gates = pd.DataFrame(gate_rows)

    offline.to_csv(
        OUTPUT_DIR / "offline_graph_evaluation.csv",
        index=False,
    )

    abstentions.to_csv(
        OUTPUT_DIR / "graph_abstention_tests.csv",
        index=False,
    )

    ai.to_csv(
        OUTPUT_DIR / "simulated_ai_graph_tests.csv",
        index=False,
    )

    gates.to_csv(
        OUTPUT_DIR / "publication_gate_tests.csv",
        index=False,
    )

    save_json(
        OUTPUT_DIR / "sample_ai_graph_state.json",
        ai_sample,
    )

    save_json(
        OUTPUT_DIR / "sample_fallback_graph_state.json",
        fallback_sample,
    )

    # Export graph architecture without
    # requiring an external rendering service.

    graph = get_unified_graph()

    mermaid = graph.get_graph().draw_mermaid()

    (
        OUTPUT_DIR / "unified_graph.mmd"
    ).write_text(
        mermaid,
        encoding="utf-8",
    )

    checks = {
        "all_103_controls_evaluated": (
            len(offline) == 103
        ),

        "all_offline_controls_passed": bool(
            offline["passed"].all()
        ),

        "all_original_reports_reproduced": bool(
            offline["report_reproduced"].all()
        ),

        "all_original_markdown_reproduced": bool(
            offline["markdown_reproduced"].all()
        ),

        "all_offline_traces_correct": bool(
            offline["trace_correct"].all()
        ),

        "all_publication_gates_passed": bool(
            offline[
                "publication_gate_passed"
            ].all()
        ),

        "all_abstention_tests_passed": bool(
            abstentions["passed"].all()
        ),

        "all_simulated_ai_tests_passed": bool(
            ai["passed"].all()
        ),

        "all_invalid_publications_rejected": bool(
            gates["passed"].all()
        ),

        "zero_forbidden_provider_initializations": (
            len(
                offline_provider_initializations
            ) == 0
        ),

        "zero_offline_provider_invocations": (
            int(
                offline[
                    "provider_invocations"
                ].sum()
            ) == 0
        ),

        "graph_architecture_exported": bool(
            mermaid.strip()
        ),
    }

    summary = {
        "experiment": "6D.6E",

        "offline_controls_evaluated": len(
            offline
        ),

        "offline_controls_passed": int(
            offline["passed"].sum()
        ),

        "mean_offline_execution_seconds": float(
            offline[
                "execution_seconds"
            ].mean()
        ),

        "abstention_tests": len(
            abstentions
        ),

        "abstention_tests_passed": int(
            abstentions["passed"].sum()
        ),

        "simulated_ai_tests": len(ai),

        "simulated_ai_tests_passed": int(
            ai["passed"].sum()
        ),

        "simulated_provider_invocations": int(
            ai["provider_invocations"].sum()
        ),

        "publication_gate_tests": len(gates),

        "publication_gate_tests_passed": int(
            gates["passed"].sum()
        ),

        "publication_checks_per_valid_report": 29,

        "actual_external_api_calls": 0,

        "actual_llm_calls": 0,

        "research_data_transmitted": False,

        "clinical_accuracy_established": False,

        "approved_for_operational_use": False,

        "checks": checks,

        "validation_passed": all(
            checks.values()
        ),
    }

    save_json(
        OUTPUT_DIR / "unified_graph_summary.json",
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
            "Unified LangGraph validation failed."
        )

    print("\nUnified LangGraph: PASS")
    print("No actual external API calls made.")
    print("Existing agents unchanged.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6D.6E FINISHED")


if __name__ == "__main__":

    main()

