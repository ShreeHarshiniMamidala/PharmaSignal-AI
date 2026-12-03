
"""
PharmaSignal AI
Experiment 6D.4C - Deterministic Report Rendering

Renders verified claim and action selections.

No LLM-generated prose is accepted.
No external API calls are made.
"""

import copy
import json

from src.agents.llm_context import (
    fingerprint,
    contains_ground_truth,
)

from src.agents.claim_selection import (
    build_selection_context,
    verify_selection,
)


REPORT_VERSION = "1.0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def render_grounded_report(context, selection):

    verification = verify_selection(
        context,
        selection,
    )

    require(
        verification["verification_passed"],
        f"Invalid selection: {verification['errors']}",
    )

    verified_selection = verification["selection"]

    selection_context = build_selection_context(
        context
    )

    evidence = context["evidence_registry"]

    claims = []

    actions = []

    citation_ids = set()

    # =========================================
    # SELECT ORIGINAL CLAIM STATEMENTS
    # =========================================

    for position, claim_id in enumerate(
        verified_selection["selected_claim_ids"],
        start=1,
    ):

        claim = copy.deepcopy(
            selection_context["claims"][claim_id]
        )

        claim["display_order"] = position

        claims.append(claim)

        citation_ids.update(
            claim["evidence_ids"]
        )

    # =========================================
    # SELECT ORIGINAL ACTION STATEMENTS
    # =========================================

    for position, action_id in enumerate(
        verified_selection["selected_action_ids"],
        start=1,
    ):

        action = copy.deepcopy(
            selection_context["actions"][action_id]
        )

        action["display_order"] = position

        actions.append(action)

        citation_ids.update(
            action["evidence_ids"]
        )

    # =========================================
    # BUILD CITATION REGISTER
    # =========================================

    citations = {}

    for evidence_id in sorted(citation_ids):

        require(
            evidence_id in evidence,
            f"Unknown citation: {evidence_id}",
        )

        citations[evidence_id] = copy.deepcopy(
            evidence[evidence_id]
        )

    required_claim_ids = set(
        selection_context["required_claim_ids"]
    )

    required_action_ids = set(
        selection_context["required_action_ids"]
    )

    selected_claim_ids = set(
        verified_selection["selected_claim_ids"]
    )

    selected_action_ids = set(
        verified_selection["selected_action_ids"]
    )

    # =========================================
    # STRUCTURED REPORT
    # =========================================

    report = {
        "report_version": REPORT_VERSION,

        "generation_method": (
            "DETERMINISTIC_GROUNDED_RENDERING"
        ),

        "control_key": context["control_key"],

        "drug": context["drug"],

        "outcome": context["outcome"],

        "evaluation_period": (
            context["evaluation_period"]
        ),

        "review_type": context["review_type"],

        "regulatory_evidence_status": (
            context["regulatory_evidence_status"]
        ),

        "context_sha256": (
            context["context_sha256"]
        ),

        "registry_sha256": (
            selection_context["registry_sha256"]
        ),

        "action_registry_sha256": (
            selection_context[
                "action_registry_sha256"
            ]
        ),

        "selection_sha256": fingerprint(
            verified_selection
        ),

        "selection": verified_selection,

        "observations": claims,

        "investigation_actions": actions,

        "citations": citations,

        "coverage": {
            "available_claims": len(
                selection_context["claims"]
            ),

            "selected_claims": len(claims),

            "required_claims": len(
                required_claim_ids
            ),

            "required_claims_selected": len(
                required_claim_ids
                & selected_claim_ids
            ),

            "available_actions": len(
                selection_context["actions"]
            ),

            "selected_actions": len(actions),

            "required_actions": len(
                required_action_ids
            ),

            "required_actions_selected": len(
                required_action_ids
                & selected_action_ids
            ),

            "unique_evidence_references": len(
                citations
            ),
        },

        "selection_verification_passed": True,

        "clinical_relevance_validated": False,

        "causality_established": False,

        "human_review_required": True,

        "clinical_accuracy_established": False,

        "llm_generated_report_text": False,
    }

    require(
        not contains_ground_truth(report),
        "Ground-truth field detected in report.",
    )

    json.dumps(
        report,
        allow_nan=False,
    )

    report["report_sha256"] = fingerprint(
        report
    )

    return report


# =============================================
# MARKDOWN SAFETY
# =============================================

def escape_markdown(value):

    text = str(value)

    text = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    for character in [
        "\\", "`", "*", "_",
        "[", "]", "#", "|",
        "!", "~",
    ]:

        text = text.replace(
            character,
            "\\" + character,
        )

    return text


def format_citations(evidence_ids):

    return ", ".join(
        f"`{evidence_id}`"
        for evidence_id in evidence_ids
    )


# =============================================
# HUMAN-READABLE REPORT
# =============================================

def render_grounded_markdown(report):

    coverage = report["coverage"]

    lines = [
        "# PharmaSignal AI",
        "",
        "## Grounded Safety Investigation",
        "",
        f"**Drug:** "
        f"{escape_markdown(report['drug'])}",
        "",
        f"**Outcome:** "
        f"{escape_markdown(report['outcome'])}",
        "",
        f"**Control:** `{report['control_key']}`",
        "",
        f"**Evaluation period:** "
        f"{escape_markdown(report['evaluation_period'])}",
        "",
        f"**Review route:** "
        f"`{report['review_type']}`",
        "",
        f"**Regulatory retrieval status:** "
        f"`{report['regulatory_evidence_status']}`",
        "",
        "> Research decision-support report only. "
        "Human pharmacovigilance review is mandatory. "
        "Causality and clinical relevance "
        "have not been established.",
        "",
        "## Evidence coverage",
        "",
        "| Measure | Coverage |",
        "|---|---:|",
        (
            "| Selected claims | "
            f"{coverage['selected_claims']}/"
            f"{coverage['available_claims']} |"
        ),
        (
            "| Mandatory claims | "
            f"{coverage['required_claims_selected']}/"
            f"{coverage['required_claims']} |"
        ),
        (
            "| Selected actions | "
            f"{coverage['selected_actions']}/"
            f"{coverage['available_actions']} |"
        ),
        (
            "| Mandatory actions | "
            f"{coverage['required_actions_selected']}/"
            f"{coverage['required_actions']} |"
        ),
        (
            "| Unique evidence references | "
            f"{coverage['unique_evidence_references']} |"
        ),
        "",
        "## Selected observations",
        "",
    ]

    for claim in report["observations"]:

        requirement = (
            "Mandatory"
            if claim["required"]
            else "Optional"
        )

        lines.extend([
            (
                f"### {claim['display_order']}. "
                f"{escape_markdown(claim['category'])}"
            ),
            "",
            f"**Claim ID:** `{claim['claim_id']}`",
            "",
            f"**Requirement:** {requirement}",
            "",
            escape_markdown(
                claim["statement"]
            ),
            "",
            "**Evidence:** "
            + format_citations(
                claim["evidence_ids"]
            ),
            "",
        ])

    lines.extend([
        "## Investigation actions",
        "",
    ])

    for action in report[
        "investigation_actions"
    ]:

        requirement = (
            "Mandatory"
            if action["required"]
            else "Optional"
        )

        lines.extend([
            (
                f"### {action['display_order']}. "
                f"{escape_markdown(action['action_type'])}"
            ),
            "",
            f"**Action ID:** `{action['action_id']}`",
            "",
            f"**Requirement:** {requirement}",
            "",
            escape_markdown(
                action["statement"]
            ),
            "",
            "**Evidence:** "
            + format_citations(
                action["evidence_ids"]
            ),
            "",
        ])

    # =========================================
    # EVIDENCE SOURCE REGISTER
    # =========================================

    lines.extend([
        "## Evidence source register",
        "",
    ])

    for evidence_id, item in (
        report["citations"].items()
    ):

        content = item["content"]

        lines.extend([
            f"### {evidence_id}",
            "",
            "**Evidence type:** "
            + escape_markdown(
                item["evidence_type"]
            ),
            "",
        ])

        source = content.get("source")

        if source:

            lines.extend([
                "**Source:** "
                + escape_markdown(source),
                "",
            ])

        if (
            item["evidence_type"]
            == "REGULATORY_EXCERPT"
        ):

            for field in [
                "document_id",
                "set_id",
                "effective_time",
                "temporal_status",
                "section",
                "matched_keyword",
                "routes",
                "source_url",
                "daily_med_url",
            ]:

                value = content.get(field)

                if value is not None:

                    lines.extend([
                        (
                            f"**{escape_markdown(field)}:** "
                            f"{escape_markdown(value)}"
                        ),
                        "",
                    ])

            lines.extend([
                "**Retrieved candidate passage:**",
                "",
                escape_markdown(
                    content.get("excerpt", "")
                ),
                "",
                "Candidate passage only. "
                "Clinical relevance requires "
                "human assessment.",
                "",
            ])

        else:

            # Include source values for auditability.
            # Do not execute or interpret source text.

            lines.extend([
                "**Evidence values:**",
                "",
                escape_markdown(
                    json.dumps(
                        content,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                    )
                ),
                "",
            ])

    lines.extend([
        "## Safety and governance",
        "",
        "- Human review required: Yes",
        "- Causality established: No",
        "- Clinical relevance validated: No",
        "- Clinical accuracy established: No",
        "- LLM-generated report text: No",
        "",
        "## Reproducibility",
        "",
        f"- Report version: {REPORT_VERSION}",
        (
            "- Context SHA-256: "
            f"`{report['context_sha256']}`"
        ),
        (
            "- Claim registry SHA-256: "
            f"`{report['registry_sha256']}`"
        ),
        (
            "- Action registry SHA-256: "
            f"`{report['action_registry_sha256']}`"
        ),
        (
            "- Selection SHA-256: "
            f"`{report['selection_sha256']}`"
        ),
        (
            "- Report SHA-256: "
            f"`{report['report_sha256']}`"
        ),
        "",
        "End of investigation report.",
        "",
    ])

    return "\n".join(lines)


# =============================================
# INDEPENDENT REPORT VERIFICATION
# =============================================

def verify_report_fingerprint(report):

    payload = dict(report)

    supplied = payload.pop(
        "report_sha256",
        None,
    )

    return (
        supplied is not None
        and supplied == fingerprint(payload)
    )


def verify_grounded_report(
    context,
    selection,
    report,
    markdown=None,
):

    errors = []

    try:

        if not verify_report_fingerprint(report):

            errors.append(
                "Report fingerprint mismatch."
            )

        if contains_ground_truth(report):

            errors.append(
                "Ground-truth field detected."
            )

        expected = render_grounded_report(
            context,
            selection,
        )

        if report != expected:

            errors.append(
                "Report differs from independently "
                "reconstructed evidence report."
            )

        if markdown is not None:

            expected_markdown = (
                render_grounded_markdown(expected)
            )

            if markdown != expected_markdown:

                errors.append(
                    "Markdown report mismatch."
                )

    except Exception as exc:

        errors.append(
            f"Verification error: {exc}"
        )

    return {
        "verification_passed": not errors,
        "errors": errors,
    }
