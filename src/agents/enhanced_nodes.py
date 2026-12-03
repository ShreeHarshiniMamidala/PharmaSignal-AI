
import json

from copy import deepcopy

from .enhanced_state import (
    EnhancedInvestigationState,
)

from .nodes import (
    trace,
    render_report,
    generate_report_node,
)

from .tools import (
    retrieve_evidence,
    assess_evidence,
    recommend_actions,
)

from .regulatory_store import (
    retrieve_regulatory_evidence,
    contains_ground_truth,
    evidence_fingerprint,
)


# ============================================================
# REGULATORY EVIDENCE RETRIEVAL
# ============================================================

def retrieve_regulatory_node(
    state: EnhancedInvestigationState,
):

    regulatory = retrieve_regulatory_evidence(
        state["control_key"]
    )

    return {
        "regulatory_evidence": regulatory,

        "external_evidence_status":
            regulatory["retrieval_status"],

        "regulatory_retrieval_mode":
            regulatory["retrieval_mode"],

        "status":
            "REGULATORY_EVIDENCE_RETRIEVED",

        "execution_trace": trace(
            state,
            "retrieve_regulatory_evidence",
        ),
    }


# ============================================================
# COMBINED EVIDENCE ASSESSMENT
# ============================================================

def assess_combined_evidence(
    evidence,
    regulatory,
):

    internal = assess_evidence(evidence)

    regulatory_reasons = []

    status = regulatory["retrieval_status"]

    if status == "IDENTITY_NOT_VERIFIED":

        regulatory_reasons.append(
            "REGULATORY_IDENTITY_UNVERIFIED"
        )

    elif status == "NO_LABEL_FOUND":

        regulatory_reasons.append(
            "REGULATORY_LABEL_UNAVAILABLE"
        )

    elif status == "NO_KEYWORD_MATCH":

        regulatory_reasons.append(
            "NO_REGULATORY_KEYWORD_MATCH"
        )

    if regulatory["alias_document_count"] > 0:

        regulatory_reasons.append(
            "CONTROLLED_INGREDIENT_ALIAS_USED"
        )

    if regulatory["post_period_excerpt_count"] > 0:

        regulatory_reasons.append(
            "POST_PERIOD_REGULATORY_EVIDENCE"
        )

    if regulatory["unknown_date_excerpt_count"] > 0:

        regulatory_reasons.append(
            "UNKNOWN_REGULATORY_EVIDENCE_DATE"
        )

    reasons = [
        *internal["review_reasons"],
        *regulatory_reasons,
    ]

    review_type = (
        "EXTENDED_REVIEW"
        if reasons
        else "STANDARD_REVIEW"
    )

    return {
        "internal_review_type":
            internal["review_type"],

        "internal_review_reasons":
            internal["review_reasons"],

        "regulatory_review_reasons":
            regulatory_reasons,

        "review_type": review_type,

        "review_reasons": reasons,
    }


def assess_combined_node(
    state: EnhancedInvestigationState,
):

    assessment = assess_combined_evidence(
        state["evidence"],
        state["regulatory_evidence"],
    )

    return {
        **assessment,

        "status": "COMBINED_EVIDENCE_ASSESSED",

        "execution_trace": trace(
            state,
            "assess_combined_evidence",
        ),
    }


# ============================================================
# INVESTIGATION ACTIONS
# ============================================================

def recommend_enhanced_actions(
    review_type,
    reasons,
    regulatory,
):

    actions = recommend_actions(
        review_type,
        reasons,
    )

    # Remove the baseline action that defers
    # regulatory retrieval to a future stage.

    actions = [
        action
        for action in actions
        if action != (
            "Retrieve relevant official drug-label "
            "evidence in a subsequent review stage."
        )
    ]

    status = regulatory["retrieval_status"]

    if status == "KEYWORD_EVIDENCE_FOUND":

        actions.append(
            "Review the retrieved candidate label "
            "passages in their complete clinical "
            "and formulation-specific context."
        )

    elif status == "NO_KEYWORD_MATCH":

        actions.append(
            "Review the complete ingredient-matched "
            "labels and consider alternative "
            "clinical terminology. Missing keyword "
            "matches do not establish safety."
        )

    elif status == "IDENTITY_NOT_VERIFIED":

        actions.append(
            "Resolve the drug identity and "
            "formulation before interpreting "
            "regulatory evidence. Do not bypass "
            "the controlled identity policy."
        )

    elif status == "NO_LABEL_FOUND":

        actions.append(
            "Investigate alternative authoritative "
            "regulatory sources. No returned label "
            "does not establish drug safety."
        )

    if "CONTROLLED_INGREDIENT_ALIAS_USED" in reasons:

        actions.append(
            "Confirm ingredient, salt, formulation "
            "and administration-route equivalence "
            "with a qualified reviewer."
        )

    if "POST_PERIOD_REGULATORY_EVIDENCE" in reasons:

        actions.append(
            "Separate post-period regulatory "
            "evidence from historical model "
            "evaluation. Do not revise historical "
            "performance using later labels."
        )

    if "UNKNOWN_REGULATORY_EVIDENCE_DATE" in reasons:

        actions.append(
            "Resolve unknown label dates before "
            "making temporal interpretations."
        )

    return actions


def enhanced_standard_review_node(
    state: EnhancedInvestigationState,
):

    actions = recommend_enhanced_actions(
        state["review_type"],
        state["review_reasons"],
        state["regulatory_evidence"],
    )

    return {
        "investigation_actions": actions,

        "execution_trace": trace(
            state,
            "enhanced_standard_review",
        ),
    }


def enhanced_extended_review_node(
    state: EnhancedInvestigationState,
):

    actions = recommend_enhanced_actions(
        state["review_type"],
        state["review_reasons"],
        state["regulatory_evidence"],
    )

    return {
        "investigation_actions": actions,

        "execution_trace": trace(
            state,
            "enhanced_extended_review",
        ),
    }


# ============================================================
# REGULATORY REPORT FORMATTING
# ============================================================

def render_regulatory_section(regulatory):

    lines = [
        "## Regulatory Evidence",
        "",

        "**Retrieval version:** V2",

        "**Retrieval mode:** "
        + regulatory["retrieval_mode"],

        "**Retrieval status:** "
        + regulatory["retrieval_status"],

        "**Retrieved at:** "
        + str(regulatory["retrieved_at"]),

        "**Documents examined:** "
        + str(regulatory["documents_examined"]),

        "**Candidate excerpts:** "
        + str(regulatory["candidate_excerpt_count"]),

        "**Earlier-dated excerpts:** "
        + str(regulatory["earlier_dated_excerpt_count"]),

        "**Post-period excerpts:** "
        + str(regulatory["post_period_excerpt_count"]),

        "**Unknown-date excerpts:** "
        + str(regulatory["unknown_date_excerpt_count"]),

        "**Documents using controlled aliases:** "
        + str(regulatory["alias_document_count"]),

        "",
        regulatory["interpretation"],
        "",
    ]

    if regulatory.get("retrieval_error"):

        lines.extend([
            "**Retrieval note:** "
            + str(regulatory["retrieval_error"]),
            "",
        ])

    if regulatory["display_excerpts"]:

        lines.extend([
            "### Selected Candidate Label Passages",
            "",
            "These passages are selected by "
            "deterministic display rules. Their "
            "clinical relevance has not been "
            "independently validated.",
            "",
        ])

        for item in regulatory["display_excerpts"]:

            citation = item["citation_id"]

            routes = ", ".join(
                item.get("routes", [])
            ) or "Not available"

            lines.extend([
                f"#### {citation}",
                "",

                "**Label section:** "
                + item["section"],

                "**Matched keyword:** "
                + item["matched_keyword"],

                "**Effective date:** "
                + str(item["effective_time"]),

                "**Temporal status:** "
                + item["temporal_status"],

                "**Administration route:** "
                + routes,

                "**Document ID:** "
                + str(item["document_id"]),

                "",
            ])

            for line in item["excerpt"].splitlines():

                lines.append(
                    "> " + line
                )

            lines.extend([
                "",
                f"[DailyMed reference]({item['daily_med_url']})",
                "",
                f"[openFDA source query]({item['source_url']})",
                "",
            ])

    else:

        lines.extend([
            "No candidate label passages "
            "are available under the configured "
            "retrieval policy.",
            "",
            "This does not establish the absence "
            "of a drug-related safety concern.",
            "",
        ])

    lines.extend([
        "### Regulatory Evidence Limitations",
        "",
    ])

    for limitation in regulatory["limitations"]:

        lines.append(
            f"- {limitation}"
        )

    lines.extend([
        "",
        "**Snapshot fingerprint:**",
        "",
        f"`{regulatory['snapshot_sha256']}`",
        "",
    ])

    return "\n".join(lines)


def render_enhanced_report(report):

    # Reuse the existing internal evidence renderer.

    markdown = render_report(report)

    start_marker = "## External Evidence"

    end_marker = "## Limitations"

    if start_marker not in markdown:

        raise ValueError(
            "Baseline external evidence section missing."
        )

    start = markdown.index(start_marker)

    end = markdown.index(
        end_marker,
        start,
    )

    regulatory_section = render_regulatory_section(
        report["regulatory_evidence"]
    )

    return (
        markdown[:start]
        + regulatory_section
        + "\n"
        + markdown[end:]
    )


# ============================================================
# ENHANCED REPORT CONSTRUCTION
# ============================================================

def construct_enhanced_report(state):

    # Reuse baseline report construction.
    # No original module is modified.

    baseline = generate_report_node(state)

    report = deepcopy(
        baseline["report"]
    )

    regulatory = deepcopy(
        state["regulatory_evidence"]
    )

    report.update({
        "generation_method":
            "DETERMINISTIC_REGULATORY_ENHANCED",

        "external_evidence_status":
            regulatory["retrieval_status"],

        "internal_review_type":
            state["internal_review_type"],

        "internal_review_reasons":
            state["internal_review_reasons"],

        "regulatory_review_reasons":
            state["regulatory_review_reasons"],

        "regulatory_evidence":
            regulatory,

        "regulatory_citation_ids": [
            item["citation_id"]

            for item in regulatory[
                "display_excerpts"
            ]
        ],

        "clinical_relevance_validated":
            False,

        "human_review_required":
            True,

        "causality_established":
            False,
    })

    report["sources"] = sorted({
        *report["sources"],

        regulatory["snapshot_source"],
    })

    return report


def generate_enhanced_report_node(
    state: EnhancedInvestigationState,
):

    report = construct_enhanced_report(
        state
    )

    return {
        "report": report,

        "report_markdown":
            render_enhanced_report(report),

        "regulatory_citation_ids":
            report["regulatory_citation_ids"],

        "status": "ENHANCED_REPORT_GENERATED",

        "execution_trace": trace(
            state,
            "generate_enhanced_report",
        ),
    }


# ============================================================
# REPORT VERIFICATION
# ============================================================

def verify_enhanced_report_node(
    state: EnhancedInvestigationState,
):

    errors = []

    try:

        report = state["report"]

        original = retrieve_evidence(
            state["control_key"]
        )

        regulatory = retrieve_regulatory_evidence(
            state["control_key"]
        )

        assessment = assess_combined_evidence(
            original,
            regulatory,
        )

        expected_actions = (
            recommend_enhanced_actions(
                assessment["review_type"],
                assessment["review_reasons"],
                regulatory,
            )
        )

        expected_state = {
            "control_key":
                state["control_key"],

            "evidence":
                original,

            "regulatory_evidence":
                regulatory,

            **assessment,

            "investigation_actions":
                expected_actions,
        }

        expected_report = (
            construct_enhanced_report(
                expected_state
            )
        )

        if report != expected_report:

            errors.append(
                "Report differs from reconstructed "
                "source-grounded report."
            )

        if state.get("evidence") != original:

            errors.append(
                "Internal evidence mismatch."
            )

        if state.get(
            "regulatory_evidence"
        ) != regulatory:

            errors.append(
                "Regulatory evidence mismatch."
            )

        if report.get(
            "external_evidence_status"
        ) != regulatory["retrieval_status"]:

            errors.append(
                "Incorrect regulatory retrieval status."
            )

        if report.get(
            "human_review_required"
        ) is not True:

            errors.append(
                "Human review requirement missing."
            )

        if report.get(
            "causality_established"
        ) is not False:

            errors.append(
                "Unsupported causal conclusion."
            )

        if report.get(
            "clinical_relevance_validated"
        ) is not False:

            errors.append(
                "Unsupported clinical validation claim."
            )

        if contains_ground_truth(report):

            errors.append(
                "Ground-truth leakage detected."
            )

        # Verify the regulatory package fingerprint.

        package = deepcopy(
            report["regulatory_evidence"]
        )

        fingerprint = package.pop(
            "package_sha256"
        )

        if evidence_fingerprint(
            package
        ) != fingerprint:

            errors.append(
                "Regulatory package fingerprint mismatch."
            )

        # Verify displayed citations against the
        # complete validated regulatory package.

        allowed = {
            item["citation_id"]: item

            for item in regulatory[
                "all_excerpts"
            ]
        }

        for item in report[
            "regulatory_evidence"
        ]["display_excerpts"]:

            citation = item["citation_id"]

            if citation not in allowed:

                errors.append(
                    f"Unknown citation: {citation}"
                )

            elif item != allowed[citation]:

                errors.append(
                    f"Modified citation: {citation}"
                )

        if state.get(
            "regulatory_citation_ids"
        ) != expected_report[
            "regulatory_citation_ids"
        ]:

            errors.append(
                "State citation identifiers mismatch."
            )

        if state.get(
            "external_evidence_status"
        ) != regulatory["retrieval_status"]:

            errors.append(
                "State retrieval status mismatch."
            )

        if state.get(
            "report_markdown"
        ) != render_enhanced_report(
            expected_report
        ):

            errors.append(
                "Rendered report mismatch."
            )

        json.dumps(
            report,
            allow_nan=False,
        )

    except Exception as exc:

        errors.append(
            f"Verification exception: "
            f"{type(exc).__name__}: {exc}"
        )

    passed = not errors

    return {
        "verification_passed": passed,

        "verification_errors": errors,

        "status": (
            "HUMAN_REVIEW_REQUIRED"
            if passed
            else "VERIFICATION_FAILED"
        ),

        "execution_trace": trace(
            state,
            "verify_enhanced_report",
        ),
    }
