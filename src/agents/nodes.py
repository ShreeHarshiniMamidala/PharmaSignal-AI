
import json

from .state import InvestigationState

from .tools import (
    validate_control,
    retrieve_evidence,
    assess_evidence,
    recommend_actions,
)


def trace(state, node_name):

    return [
        *state.get("execution_trace", []),
        node_name,
    ]


# ============================================================
# REQUEST VALIDATION
# ============================================================

def validate_request(state: InvestigationState):

    control_key = state.get(
        "control_key", ""
    ).strip()

    valid = validate_control(control_key)

    return {
        "control_key": control_key,
        "valid_request": valid,
        "status": (
            "VALIDATED"
            if valid
            else "UNSUPPORTED_CONTROL"
        ),
        "error": (
            ""
            if valid
            else "Control is outside the evaluated population."
        ),
        "execution_trace": trace(
            state, "validate_request"
        ),
    }


# ============================================================
# EVIDENCE RETRIEVAL
# ============================================================

def retrieve_node(state: InvestigationState):

    evidence = retrieve_evidence(
        state["control_key"]
    )

    return {
        "evidence": evidence,
        "status": "EVIDENCE_RETRIEVED",
        "execution_trace": trace(
            state, "retrieve_evidence"
        ),
    }


# ============================================================
# EVIDENCE ASSESSMENT
# ============================================================

def assess_node(state: InvestigationState):

    assessment = assess_evidence(
        state["evidence"]
    )

    return {
        **assessment,
        "status": "EVIDENCE_ASSESSED",
        "execution_trace": trace(
            state, "assess_evidence"
        ),
    }


# ============================================================
# STANDARD REVIEW
# ============================================================

def standard_review_node(state: InvestigationState):

    actions = recommend_actions(
        state["review_type"],
        state["review_reasons"],
    )

    return {
        "investigation_actions": actions,
        "execution_trace": trace(
            state, "standard_review"
        ),
    }


# ============================================================
# EXTENDED REVIEW
# ============================================================

def extended_review_node(state: InvestigationState):

    actions = recommend_actions(
        state["review_type"],
        state["review_reasons"],
    )

    return {
        "investigation_actions": actions,
        "execution_trace": trace(
            state, "extended_review"
        ),
    }


# ============================================================
# REPORT FORMATTING
# ============================================================

def format_number(value, decimals=4):

    if value is None:
        return "Unavailable"

    return f"{value:.{decimals}f}"


def render_report(report):

    evidence = report["evidence"]

    support = evidence["reporting_support"]

    statistics = evidence["statistical_evidence"]

    disagreement = evidence["model_disagreement"]

    lines = [
        "# PharmaSignal AI - Safety Review",
        "",
        f"**Drug:** {report['drug']}",
        f"**Outcome:** {report['outcome']}",
        f"**Period:** {report['evaluation_period']}",
        f"**Control:** {report['control_key']}",
        f"**Review type:** {report['review_type']}",
        "",
        "## Machine Learning Evidence",
        "",
        "| Model | Score | Prediction |",
        "|---|---:|---|",
    ]

    for model in evidence["model_evidence"]:

        label = (
            "Positive"
            if model["predicted_label"] == 1
            else "Negative"
        )

        lines.append(
            f"| {model['method']} | "
            f"{model['model_score']:.4f} | "
            f"{label} |"
        )

    lines.extend([
        "",
        "## Statistical Evidence",
        "",
        f"- ROR: {format_number(statistics['ror'])}",
        f"- PRR: {format_number(statistics['prr'])}",
        f"- IC: {format_number(statistics['ic'])}",
        "- ROR 95% confidence interval: "
        f"{format_number(statistics['ror_ci_lower'])} "
        "to "
        f"{format_number(statistics['ror_ci_upper'])}",
        f"- Aggregation: {statistics['aggregation']}",
        f"- IC definition: {statistics['ic_definition']}",
        "",
        "## Reporting Support",
        "",
        f"- Observed reports: {support['observed_pair_reports']}",
        "- Expected reports: "
        f"{format_number(support['expected_pair_count'])}",
        f"- Total reports: {support['total_reports']}",
        f"- Minimum support: {support['minimum_support_threshold']}",
        f"- Low support: {support['low_support_warning']}",
        "",
        "## Signal Rankings",
        "",
        "| Method | Rank | Population |",
        "|---|---:|---:|",
    ])

    for item in evidence["ranking_evidence"]:

        lines.append(
            f"| {item['method']} | "
            f"{item['rank']} | "
            f"{item['ranking_population']} |"
        )

    lines.extend([
        "",
        "## Model Agreement",
        "",
        "- Positive model votes: "
        f"{disagreement['positive_model_votes']}/3",
        "- Negative model votes: "
        f"{disagreement['negative_model_votes']}/3",
        f"- Models disagree: {disagreement['models_disagree']}",
        "",
        "## Investigation Reasons",
        "",
    ])

    if report["review_reasons"]:

        for reason in report["review_reasons"]:

            lines.append(
                f"- {reason.replace('_', ' ').title()}"
            )

    else:

        lines.append(
            "- No extended-review triggers detected."
        )

    lines.extend([
        "",
        "## Recommended Investigation Actions",
        "",
    ])

    for action in report["investigation_actions"]:

        lines.append(f"- {action}")

    lines.extend([
        "",
        "## External Evidence",
        "",
        "Official drug-label retrieval has not "
        "been performed in this experiment.",
        "",
        "## Limitations",
        "",
    ])

    for limitation in evidence["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Evidence Sources",
        "",
    ])

    for source in report["sources"]:

        lines.append(f"- `{source}`")

    lines.extend([
        "",
        "## Final Review Status",
        "",
        "**Human review required.**",
        "",
        "This report supports signal investigation. "
        "It does not establish or exclude a causal "
        "drug-outcome relationship.",
    ])

    return "\n".join(lines)


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report_node(state: InvestigationState):

    evidence = state["evidence"]

    sources = sorted({
        *[
            model["source"]
            for model in evidence["model_evidence"]
        ],
        *[
            item["source"]
            for item in evidence["ranking_evidence"]
        ],
        evidence["statistical_evidence"]["source"],
        evidence["reporting_support"]["source"],
    })

    report = {
        "control_key": state["control_key"],
        "drug": evidence["drug"],
        "outcome": evidence["outcome"],
        "evaluation_period": evidence[
            "evaluation_period"
        ],
        "review_type": state["review_type"],
        "review_reasons": state["review_reasons"],
        "investigation_actions": state[
            "investigation_actions"
        ],
        "evidence": evidence,
        "sources": sources,
        "external_evidence_status": "NOT_RETRIEVED",
        "generation_method": "DETERMINISTIC_BASELINE",
        "human_review_required": True,
        "causality_established": False,
    }

    return {
        "report": report,
        "report_markdown": render_report(report),
        "status": "REPORT_GENERATED",
        "execution_trace": trace(
            state, "generate_report"
        ),
    }


# ============================================================
# REPORT VERIFICATION
# ============================================================

def verify_report_node(state: InvestigationState):

    report = state["report"]

    errors = []

    original = retrieve_evidence(
        state["control_key"]
    )

    if report["evidence"] != original:

        errors.append("Evidence mismatch.")

    if report["control_key"] != original["control_key"]:

        errors.append("Control identifier mismatch.")

    if report["drug"] != original["drug"]:

        errors.append("Drug name mismatch.")

    if report["outcome"] != original["outcome"]:

        errors.append("Outcome mismatch.")

    if (
        report["evaluation_period"]
        != original["evaluation_period"]
    ):

        errors.append("Evaluation period mismatch.")

    expected = assess_evidence(original)

    if report["review_type"] != expected["review_type"]:

        errors.append("Incorrect review routing.")

    if (
        report["review_reasons"]
        != expected["review_reasons"]
    ):

        errors.append("Incorrect investigation reasons.")

    expected_actions = recommend_actions(
        expected["review_type"],
        expected["review_reasons"],
    )

    if report["investigation_actions"] != expected_actions:

        errors.append("Investigation actions mismatch.")

    if not report["human_review_required"]:

        errors.append("Human review requirement missing.")

    if report["causality_established"]:

        errors.append("Unsupported causal conclusion.")

    if report["external_evidence_status"] != "NOT_RETRIEVED":

        errors.append("Unsupported external evidence claim.")

    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    if '"groundTruth"' in serialized:

        errors.append("Ground-truth leakage detected.")

    if state["report_markdown"] != render_report(report):

        errors.append("Rendered report mismatch.")

    passed = len(errors) == 0

    return {
        "verification_passed": passed,
        "verification_errors": errors,
        "status": (
            "HUMAN_REVIEW_REQUIRED"
            if passed
            else "VERIFICATION_FAILED"
        ),
        "execution_trace": trace(
            state, "verify_report"
        ),
    }


# ============================================================
# UNSUPPORTED REQUEST
# ============================================================

def abstain_node(state: InvestigationState):

    return {
        "status": "ABSTAINED",
        "report_markdown": (
            "Investigation unavailable. The requested "
            "control is outside the 103 evaluated "
            "reference controls. No safety conclusion "
            "can be provided."
        ),
        "verification_passed": False,
        "execution_trace": trace(
            state, "abstain"
        ),
    }
