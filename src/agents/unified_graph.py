
"""
PharmaSignal AI
Experiment 6D.5A - Unified LangGraph Agent

Reuses the validated resilient investigation
workflow without duplicating evidence retrieval.

External API access is disabled by default.
"""

import re
import time

from functools import lru_cache

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from src.agents.publication_verifier import (
    verify_publication,
)

from src.agents.unified_state import (
    UnifiedInvestigationState,
)

from src.agents.nodes import (
    validate_request,
)

from src.agents.llm_context import (
    contains_ground_truth,
)

from src.agents.resilient_investigation import (
    run_resilient_investigation,
)


UNIFIED_GRAPH_VERSION = "2.0"


def append_trace(state, node):

    return [
        *state.get("execution_trace", []),
        node,
    ]


def validate_unified_request(state):

    trace = append_trace(
        state,
        "validate_request",
    )

    control_key = state.get("control_key")

    authorization = state.get(
        "allow_external_api",
        False,
    )

    # Require an actual Boolean.
    # Strings such as "true" are not authorization.

    if type(authorization) is not bool:

        return {
            "valid_request": False,
            "error_category": (
                "INVALID_API_AUTHORIZATION"
            ),
            "execution_trace": trace,
        }

    if (
        not isinstance(control_key, str)
        or not re.fullmatch(
            r"\d+__\d+",
            control_key,
        )
    ):

        return {
            "valid_request": False,
            "error_category": (
                "INVALID_CONTROL_FORMAT"
            ),
            "execution_trace": trace,
        }

    # Reuse the existing validated request node.

    try:

        validation = validate_request({
            "control_key": control_key,
            "execution_trace": [],
            "status": "STARTED",
        })

    except Exception:

        return {
            "valid_request": False,
            "error_category": (
                "REQUEST_VALIDATION_ERROR"
            ),
            "execution_trace": trace,
        }

    valid = (
        validation.get("valid_request")
        is True
    )

    return {
        "valid_request": valid,
        "error_category": (
            None
            if valid
            else "UNSUPPORTED_CONTROL"
        ),
        "execution_trace": trace,
    }


def route_valid_request(state):

    if state.get("valid_request") is True:

        return "determine_mode"

    return "abstain"


def determine_mode(state):

    mode = (
        "AI_ASSISTED"
        if state.get(
            "allow_external_api"
        ) is True
        else "OFFLINE"
    )

    return {
        "execution_mode": mode,
        "execution_trace": append_trace(
            state,
            "determine_mode",
        ),
    }


def route_execution_mode(state):

    if state["execution_mode"] == "AI_ASSISTED":

        return "ai_assisted_investigation"

    return "offline_investigation"


def make_investigation_node(
    allow_external_api,
    provider_factory,
    sleep_fn,
    investigation_runner,
):

    node_name = (
        "ai_assisted_investigation"
        if allow_external_api
        else "offline_investigation"
    )

    def investigation_node(state):

        trace = append_trace(
            state,
            node_name,
        )

        # Never allow an AI-assisted node to
        # execute without explicit authorization.

        if (
            allow_external_api
            and state.get(
                "allow_external_api"
            ) is not True
        ):

            return {
                "status": "INVESTIGATION_FAILED",
                "error_category": (
                    "EXTERNAL_API_NOT_AUTHORIZED"
                ),
                "investigation_result": None,
                "execution_trace": trace,
            }

        try:

            result = investigation_runner(
                control_key=state["control_key"],
                allow_external_api=(
                    allow_external_api
                ),
                provider_factory=(
                    provider_factory
                ),
                sleep_fn=sleep_fn,
            )

        except Exception as exc:

            # Do not expose raw exception messages.

            return {
                "status": "INVESTIGATION_FAILED",
                "error_category": (
                    "INVESTIGATION_ERROR_"
                    + type(exc).__name__
                ),
                "investigation_result": None,
                "execution_trace": trace,
            }

        if not isinstance(result, dict):

            return {
                "status": "INVESTIGATION_FAILED",
                "error_category": (
                    "INVALID_INVESTIGATION_RESULT"
                ),
                "investigation_result": None,
                "execution_trace": trace,
            }

        return {
            "status": "INVESTIGATION_COMPLETED",
            "investigation_result": result,
            "selection_source": result.get(
                "selection_source"
            ),
            "fallback_used": result.get(
                "fallback_used",
                False,
            ),
            "fallback_reason": result.get(
                "fallback_reason"
            ),
            "provider_invocations": result.get(
                "provider_invocations",
                0,
            ),
            "execution_trace": trace,
        }

    return investigation_node


def publication_gate(state):

    result = state.get(
        "investigation_result"
    )

    trace = append_trace(
        state,
        "publication_gate",
    )

    if not isinstance(result, dict):

        return {
            "verification_passed": False,
            "publication_checks": {
                "investigation_result_available":
                    False,
            },
            "publication_errors": [
                "investigation_result_available"
            ],
            "execution_trace": trace,
        }

    report = result.get("report")

    markdown = result.get("report_markdown")

    if not isinstance(report, dict):

        return {
            "verification_passed": False,
            "publication_checks": {
                "report_available": False,
            },
            "publication_errors": [
                "report_available"
            ],
            "execution_trace": trace,
        }

    coverage = report.get("coverage", {})

    if not isinstance(coverage, dict):

        coverage = {}

    source = result.get("selection_source")

    calls = result.get("provider_invocations")

    authorized = (
        state.get("allow_external_api")
        is True
    )

    valid_calls = (
        type(calls) is int
        and 0 <= calls <= 3
    )

    required_claims = coverage.get(
        "required_claims"
    )

    required_actions = coverage.get(
        "required_actions"
    )

    checks = {
        "investigation_completed": (
            result.get("status")
            == "VERIFIED_REPORT"
        ),

        "upstream_verification_passed": (
            result.get("verification_passed")
            is True
        ),

        "control_key_consistent": (
            result.get("control_key")
            == state["control_key"]
            == report.get("control_key")
        ),

        "report_markdown_available": (
            isinstance(markdown, str)
            and bool(markdown.strip())
        ),

        "mandatory_claims_preserved": (
            type(required_claims) is int
            and required_claims > 0
            and required_claims
            == coverage.get(
                "required_claims_selected"
            )
        ),

        "mandatory_actions_preserved": (
            type(required_actions) is int
            and required_actions > 0
            and required_actions
            == coverage.get(
                "required_actions_selected"
            )
        ),

        "selection_verification_passed": (
            report.get(
                "selection_verification_passed"
            ) is True
        ),

        "no_ground_truth_fields": (
            not contains_ground_truth(report)
        ),

        "human_review_required": (
            report.get("human_review_required")
            is True
        ),

        "no_causality_established": (
            report.get("causality_established")
            is False
        ),

        "no_clinical_relevance_validation": (
            report.get(
                "clinical_relevance_validated"
            ) is False
        ),

        "no_clinical_accuracy_claim": (
            report.get(
                "clinical_accuracy_established"
            ) is False
        ),

        "no_unrestricted_llm_report_text": (
            report.get(
                "llm_generated_report_text"
            ) is False
        ),

        "provider_attempt_limit_respected": (
            valid_calls
        ),

        "external_authorization_consistent": (
            result.get(
                "external_api_authorized"
            ) is authorized
        ),

        "offline_provider_not_invoked": (
            authorized or calls == 0
        ),

        "selection_source_consistent": (
            source in {
                "LLM_VERIFIED_SELECTION",
                "DETERMINISTIC_FALLBACK",
            }
            if authorized
            else source
            == "DETERMINISTIC_OFFLINE"
        ),

        "fallback_status_consistent": (
            result.get("fallback_used")
            is (
                source
                == "DETERMINISTIC_FALLBACK"
            )
        ),

        "llm_invocation_recorded": (
            source != "LLM_VERIFIED_SELECTION"
            or (
                valid_calls
                and calls >= 1
            )
        ),
    }

        # =========================================
    # Independent publication verification
    # =========================================

    independent_verification = (
        verify_publication(
            state["control_key"],
            result,
        )
    )

    checks.update(
        independent_verification["checks"]
    )

    errors = [
        name
        for name, passed in checks.items()
        if passed is not True
    ]

    for error in independent_verification["errors"]:

        if error not in errors:

            errors.append(error)

    return {
        "verification_passed": not errors,
        "publication_checks": checks,
        "publication_errors": errors,
        "execution_trace": trace,
    }


def route_publication(state):

    if state.get(
        "verification_passed"
    ) is True:

        return "publish_report"

    return "reject_report"


def publish_report(state):

    result = state["investigation_result"]

    return {
        "status": "VERIFIED_REPORT",
        "report": result["report"],
        "report_markdown": (
            result["report_markdown"]
        ),
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
        "approved_for_operational_use": False,
        "execution_trace": append_trace(
            state,
            "publish_report",
        ),
    }


def reject_report(state):

    return {
        "status": "REPORT_REJECTED",
        "report": None,
        "report_markdown": None,
        "investigation_result": None,
        "verification_passed": False,
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
        "approved_for_operational_use": False,
        "execution_trace": append_trace(
            state,
            "reject_report",
        ),
    }


def abstain(state):

    return {
        "status": "ABSTAINED",
        "report": None,
        "report_markdown": None,
        "investigation_result": None,
        "verification_passed": False,
        "provider_invocations": 0,
        "fallback_used": False,
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
        "approved_for_operational_use": False,
        "execution_trace": append_trace(
            state,
            "abstain",
        ),
    }


def build_unified_graph(
    provider_factory=None,
    sleep_fn=time.sleep,
    investigation_runner=(
        run_resilient_investigation
    ),
):

    workflow = StateGraph(
        UnifiedInvestigationState
    )

    workflow.add_node(
        "validate_request",
        validate_unified_request,
    )

    workflow.add_node(
        "determine_mode",
        determine_mode,
    )

    workflow.add_node(
        "offline_investigation",
        make_investigation_node(
            False,
            provider_factory,
            sleep_fn,
            investigation_runner,
        ),
    )

    workflow.add_node(
        "ai_assisted_investigation",
        make_investigation_node(
            True,
            provider_factory,
            sleep_fn,
            investigation_runner,
        ),
    )

    workflow.add_node(
        "publication_gate",
        publication_gate,
    )

    workflow.add_node(
        "publish_report",
        publish_report,
    )

    workflow.add_node(
        "reject_report",
        reject_report,
    )

    workflow.add_node(
        "abstain",
        abstain,
    )

    workflow.add_edge(
        START,
        "validate_request",
    )

    workflow.add_conditional_edges(
        "validate_request",
        route_valid_request,
        {
            "determine_mode": "determine_mode",
            "abstain": "abstain",
        },
    )

    workflow.add_conditional_edges(
        "determine_mode",
        route_execution_mode,
        {
            "offline_investigation":
                "offline_investigation",

            "ai_assisted_investigation":
                "ai_assisted_investigation",
        },
    )

    workflow.add_edge(
        "offline_investigation",
        "publication_gate",
    )

    workflow.add_edge(
        "ai_assisted_investigation",
        "publication_gate",
    )

    workflow.add_conditional_edges(
        "publication_gate",
        route_publication,
        {
            "publish_report": "publish_report",
            "reject_report": "reject_report",
        },
    )

    workflow.add_edge(
        "publish_report",
        END,
    )

    workflow.add_edge(
        "reject_report",
        END,
    )

    workflow.add_edge(
        "abstain",
        END,
    )

    return workflow.compile()


@lru_cache(maxsize=1)
def get_unified_graph():

    return build_unified_graph()


def run_unified_investigation(
    control_key,
    allow_external_api=False,
    provider_factory=None,
    sleep_fn=time.sleep,
    investigation_runner=(
        run_resilient_investigation
    ),
):

    if (
        provider_factory is None
        and sleep_fn is time.sleep
        and investigation_runner
        is run_resilient_investigation
    ):

        graph = get_unified_graph()

    else:

        graph = build_unified_graph(
            provider_factory=provider_factory,
            sleep_fn=sleep_fn,
            investigation_runner=(
                investigation_runner
            ),
        )

    return graph.invoke({
        "control_key": control_key,
        "allow_external_api": (
            allow_external_api
        ),
        "status": "STARTED",
        "execution_trace": [],
        "provider_invocations": 0,
        "verification_passed": False,
        "report": None,
        "report_markdown": None,
        "approved_for_operational_use": False,
    })
