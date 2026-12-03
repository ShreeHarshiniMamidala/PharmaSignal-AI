
from functools import lru_cache

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from .enhanced_state import (
    EnhancedInvestigationState,
)

from .nodes import (
    validate_request,
    retrieve_node,
    abstain_node,
)

from .enhanced_nodes import (
    retrieve_regulatory_node,
    assess_combined_node,
    enhanced_standard_review_node,
    enhanced_extended_review_node,
    generate_enhanced_report_node,
    verify_enhanced_report_node,
)


def route_request(state):

    if state["valid_request"]:

        return "retrieve_evidence"

    return "abstain"


def route_review(state):

    if state["review_type"] == "EXTENDED_REVIEW":

        return "extended_review"

    return "standard_review"


@lru_cache(maxsize=1)
def build_enhanced_graph():

    workflow = StateGraph(
        EnhancedInvestigationState
    )

    workflow.add_node(
        "validate_request",
        validate_request,
    )

    workflow.add_node(
        "retrieve_evidence",
        retrieve_node,
    )

    workflow.add_node(
        "retrieve_regulatory_evidence",
        retrieve_regulatory_node,
    )

    workflow.add_node(
        "assess_combined_evidence",
        assess_combined_node,
    )

    workflow.add_node(
        "standard_review",
        enhanced_standard_review_node,
    )

    workflow.add_node(
        "extended_review",
        enhanced_extended_review_node,
    )

    workflow.add_node(
        "generate_report",
        generate_enhanced_report_node,
    )

    workflow.add_node(
        "verify_report",
        verify_enhanced_report_node,
    )

    workflow.add_node(
        "abstain",
        abstain_node,
    )

    workflow.add_edge(
        START,
        "validate_request",
    )

    workflow.add_conditional_edges(
        "validate_request",
        route_request,
        {
            "retrieve_evidence":
                "retrieve_evidence",

            "abstain":
                "abstain",
        },
    )

    workflow.add_edge(
        "retrieve_evidence",
        "retrieve_regulatory_evidence",
    )

    workflow.add_edge(
        "retrieve_regulatory_evidence",
        "assess_combined_evidence",
    )

    workflow.add_conditional_edges(
        "assess_combined_evidence",
        route_review,
        {
            "standard_review":
                "standard_review",

            "extended_review":
                "extended_review",
        },
    )

    workflow.add_edge(
        "standard_review",
        "generate_report",
    )

    workflow.add_edge(
        "extended_review",
        "generate_report",
    )

    workflow.add_edge(
        "generate_report",
        "verify_report",
    )

    workflow.add_edge(
        "verify_report",
        END,
    )

    workflow.add_edge(
        "abstain",
        END,
    )

    return workflow.compile()


def run_enhanced_investigation(control_key):

    graph = build_enhanced_graph()

    return graph.invoke({
        "control_key": control_key,

        "execution_trace": [],

        "status": "STARTED",
    })
