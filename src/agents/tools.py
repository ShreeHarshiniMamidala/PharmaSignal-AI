
from functools import lru_cache

from .evidence_store import EvidenceStore


@lru_cache(maxsize=1)
def get_store():

    return EvidenceStore()


def list_available_controls():

    return get_store().list_controls()


def search_controls(drug="", outcome=""):

    return get_store().search_controls(
        drug=drug,
        outcome=outcome,
    )


def validate_control(control_key):

    controls = list_available_controls()

    return control_key in set(
        controls["canonical_control_key"]
    )


def retrieve_evidence(control_key):

    return get_store().get_evidence_package(
        control_key
    )


def assess_evidence(evidence):

    reasons = []

    support = evidence["reporting_support"]

    disagreement = evidence["model_disagreement"]

    statistics = evidence["statistical_evidence"]

    if support["low_support_warning"]:

        reasons.append("LOW_REPORTING_SUPPORT")

    if disagreement["models_disagree"]:

        reasons.append("MODEL_DISAGREEMENT")

    lower = statistics["ror_ci_lower"]

    upper = statistics["ror_ci_upper"]

    required_statistics = [
        statistics["ror"],
        statistics["prr"],
        statistics["ic"],
        lower,
        upper,
    ]

    if any(
        value is None
        for value in required_statistics
    ):

        reasons.append(
            "MISSING_STATISTICAL_EVIDENCE"
        )

    if lower is not None and upper is not None:

        if lower <= 1 <= upper:

            reasons.append(
                "ROR_INTERVAL_INCLUDES_NULL"
            )

    review_type = (
        "EXTENDED_REVIEW"
        if reasons
        else "STANDARD_REVIEW"
    )

    return {
        "review_type": review_type,
        "review_reasons": reasons,
    }


def recommend_actions(review_type, reasons):

    actions = [
        "Review the underlying FAERS reports.",
        "Compare ML and statistical evidence.",
        "Obtain human pharmacovigilance assessment.",
    ]

    if "LOW_REPORTING_SUPPORT" in reasons:

        actions.append(
            "Investigate sparse reporting and "
            "avoid dismissing the signal solely "
            "because of low report counts."
        )

    if "MODEL_DISAGREEMENT" in reasons:

        actions.append(
            "Investigate conflicting model "
            "predictions and reporting features."
        )

    if "ROR_INTERVAL_INCLUDES_NULL" in reasons:

        actions.append(
            "Interpret disproportionality cautiously "
            "because the ROR interval includes 1."
        )

    if "MISSING_STATISTICAL_EVIDENCE" in reasons:

        actions.append(
            "Investigate missing statistical evidence "
            "before drawing conclusions."
        )

    if review_type == "EXTENDED_REVIEW":

        actions.append(
            "Retrieve relevant official drug-label "
            "evidence in a subsequent review stage."
        )

    return actions
