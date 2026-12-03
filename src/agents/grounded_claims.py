
"""
PharmaSignal AI
Experiment 6D.4A - Grounded Claim Registry

Constructs deterministic factual claims from
validated PharmaSignal AI evidence.

No LLM or external API calls are made.
"""

import json
import math

from src.agents.llm_context import (
    build_evidence_context,
    verify_context_fingerprint,
    contains_ground_truth,
    fingerprint,
)


CLAIM_REGISTRY_VERSION = "1.0"


def require(condition, message):

    if not condition:
        raise ValueError(message)


def fmt(value, decimals=4):

    if value is None:
        return "Unavailable"

    number = float(value)

    if not math.isfinite(number):
        return "Unavailable"

    return f"{number:.{decimals}f}"


def build_grounded_claim_registry(context):

    require(
        verify_context_fingerprint(context),
        "Invalid evidence context fingerprint.",
    )

    require(
        not contains_ground_truth(context),
        "Ground-truth field detected.",
    )

    require(
        context["human_review_required"] is True,
        "Mandatory human review missing.",
    )

    require(
        context["causality_established"] is False,
        "Unsupported causal conclusion.",
    )

    require(
        context["clinical_relevance_validated"] is False,
        "Unsupported clinical validation.",
    )

    evidence = context["evidence_registry"]

    claims = {}

    def get(evidence_id):

        require(
            evidence_id in evidence,
            f"Missing evidence: {evidence_id}",
        )

        return evidence[evidence_id]["content"]

    def add(
        claim_id,
        category,
        statement,
        evidence_ids,
        required=False,
    ):

        require(
            claim_id not in claims,
            f"Duplicate claim ID: {claim_id}",
        )

        require(
            bool(evidence_ids),
            "Claim must contain evidence references.",
        )

        require(
            len(evidence_ids) == len(set(evidence_ids)),
            "Duplicate evidence references.",
        )

        for evidence_id in evidence_ids:

            require(
                evidence_id in evidence,
                f"Unknown evidence ID: {evidence_id}",
            )

        claims[claim_id] = {
            "claim_id": claim_id,
            "category": category,
            "statement": statement,
            "evidence_ids": evidence_ids,
            "required": required,
        }

    # =========================================
    # 1. MACHINE LEARNING CLAIMS
    # =========================================

    for evidence_id in [
        "ML-LR",
        "ML-RF",
        "ML-GB",
    ]:

        row = get(evidence_id)

        add(
            f"CLM-{evidence_id}",
            "MACHINE_LEARNING",
            (
                f"{row['method']} produced a model "
                f"score of {fmt(row['model_score'])} "
                f"and predicted label "
                f"{row['predicted_label']} at a "
                f"classification threshold of "
                f"{fmt(row['classification_threshold'], 2)}."
            ),
            [evidence_id],
            required=True,
        )

    # =========================================
    # 2. MODEL AGREEMENT
    # =========================================

    agreement = get("AGREEMENT-001")

    agreement_text = (
        "The models disagree."
        if agreement["models_disagree"]
        else "The models agree on the predicted label."
    )

    add(
        "CLM-MODEL-AGREEMENT",
        "MODEL_AGREEMENT",
        (
            f"{agreement_text} "
            f"Positive model votes: "
            f"{agreement['positive_model_votes']}; "
            f"negative model votes: "
            f"{agreement['negative_model_votes']}. "
            f"The model score range is "
            f"{fmt(agreement['score_range'])}. "
            "Agreement or disagreement does not "
            "establish clinical safety or causality."
        ),
        [
            "AGREEMENT-001",
            "ML-LR",
            "ML-RF",
            "ML-GB",
        ],
        required=True,
    )

    # =========================================
    # 3. REPORTING SUPPORT
    # =========================================

    support = get("SUPPORT-001")

    support_text = (
        "Reporting support is below the study's "
        "minimum support threshold."
        if support["low_support_warning"]
        else
        "Reporting support meets the study's "
        "minimum support threshold."
    )

    add(
        "CLM-REPORTING-SUPPORT",
        "REPORTING_SUPPORT",
        (
            f"Observed pair reports: "
            f"{support['observed_pair_reports']}. "
            f"Expected pair reports: "
            f"{fmt(support['expected_pair_count'])}. "
            f"Minimum support threshold: "
            f"{support['minimum_support_threshold']}. "
            f"{support_text}"
        ),
        ["SUPPORT-001"],
        required=True,
    )

    add(
        "CLM-REPORTING-UNIVERSE",
        "REPORTING_SUPPORT",
        (
            f"The analysis universe contains "
            f"{support['total_reports']:,} reports. "
            f"Drug report count: "
            f"{support['drug_report_count']:,}. "
            f"Outcome report count: "
            f"{support['outcome_report_count']:,}."
        ),
        ["SUPPORT-001"],
    )

    # =========================================
    # 4. STATISTICAL CLAIMS
    # =========================================

    ror = get("STAT-ROR")

    lower = ror["ror_ci_lower"]
    upper = ror["ror_ci_upper"]

    if lower is None or upper is None:

        interval_text = (
            "The ROR confidence interval "
            "is unavailable."
        )

    elif lower <= 1 <= upper:

        interval_text = (
            "The confidence interval includes "
            "the null value of 1."
        )

    else:

        interval_text = (
            "The confidence interval does not "
            "include the null value of 1. "
            "This does not establish causality."
        )

    add(
        "CLM-ROR",
        "STATISTICAL_EVIDENCE",
        (
            f"The outcome-level ROR is "
            f"{fmt(ror['ror'])}, with confidence "
            f"limits of {fmt(lower)} and "
            f"{fmt(upper)}. "
            f"{interval_text}"
        ),
        ["STAT-ROR"],
        required=True,
    )

    prr = get("STAT-PRR")

    add(
        "CLM-PRR",
        "STATISTICAL_EVIDENCE",
        (
            f"The outcome-level PRR is "
            f"{fmt(prr['prr'])}. "
            "This is a reporting disproportionality "
            "measure, not an estimate of patient risk."
        ),
        ["STAT-PRR"],
        required=True,
    )

    ic = get("STAT-IC")

    add(
        "CLM-IC",
        "STATISTICAL_EVIDENCE",
        (
            f"The outcome-level IC is "
            f"{fmt(ic['ic'])}. "
            f"The implemented IC definition is: "
            f"{ic['ic_definition']}."
        ),
        ["STAT-IC"],
        required=True,
    )

    # =========================================
    # 5. RANKING CLAIMS
    # =========================================

    for evidence_id, item in sorted(
        evidence.items()
    ):

        if item["evidence_type"] != "RANKING_EVIDENCE":
            continue

        row = item["content"]

        add(
            f"CLM-{evidence_id}",
            "RANKING_EVIDENCE",
            (
                f"{row['method']} ranked this "
                f"drug-outcome pair "
                f"{row['rank']} out of "
                f"{row['ranking_population']} "
                f"evaluated reference controls "
                f"using strategy "
                f"{row['strategy']}. "
                "This is a relative research ranking, "
                "not a clinical severity ranking."
            ),
            [evidence_id],
        )

    # =========================================
    # 6. REGULATORY RETRIEVAL STATUS
    # =========================================

    regulatory = get("REG-STATUS")

    status = regulatory["retrieval_status"]

    require(
        status == context["regulatory_evidence_status"],
        "Regulatory status mismatch.",
    )

    status_messages = {
        "KEYWORD_EVIDENCE_FOUND": (
            "Candidate regulatory keyword matches "
            "were retrieved. Clinical relevance "
            "requires human assessment."
        ),
        "NO_KEYWORD_MATCH": (
            "No matching keywords were identified "
            "in the examined label documents. "
            "This does not establish drug safety."
        ),
        "IDENTITY_NOT_VERIFIED": (
            "Regulatory drug identity could not "
            "be verified under the controlled "
            "identity policy."
        ),
        "NO_LABEL_FOUND": (
            "No matching label was retrieved "
            "under the configured search policy. "
            "This does not establish drug safety."
        ),
    }

    require(
        status in status_messages,
        f"Unsupported regulatory status: {status}",
    )

    add(
        "CLM-REGULATORY-STATUS",
        "REGULATORY_EVIDENCE",
        (
            f"Regulatory retrieval status: {status}. "
            f"Documents examined: "
            f"{regulatory['documents_examined']}. "
            f"Candidate excerpts retrieved: "
            f"{regulatory['candidate_excerpt_count']}. "
            f"{status_messages[status]}"
        ),
        ["REG-STATUS"],
        required=True,
    )

    # =========================================
    # 7. TEMPORAL LIMITATIONS
    # =========================================

    temporal = get("REG-TEMPORAL")

    selected_excerpts = [
        item["content"]
        for item in evidence.values()
        if item["evidence_type"] == "REGULATORY_EXCERPT"
    ]

    selected_post_period = sum(
        row["temporal_status"]
        == "AFTER_EVALUATION_PERIOD"
        for row in selected_excerpts
    )

    add(
        "CLM-REGULATORY-TEMPORAL",
        "TEMPORAL_LIMITATION",
        (
            f"The evaluation cutoff is "
            f"{temporal['temporal_cutoff']}. "
            f"The complete retrieval contains "
            f"{temporal['earlier_dated_excerpt_count']} "
            "earlier-dated candidate excerpts, "
            f"{temporal['post_period_excerpt_count']} "
            "post-period candidate excerpts and "
            f"{temporal['unknown_date_excerpt_count']} "
            "excerpts with unknown dates. "
            f"Of the {len(selected_excerpts)} selected "
            f"excerpts, {selected_post_period} are "
            "dated after the evaluation period. "
            "Earlier effective dates do not establish "
            "historical availability. Post-period "
            "evidence must not validate historical "
            "model performance."
        ),
        [
            "REG-TEMPORAL",
            "REG-STATUS",
        ] + [
            row["citation_id"]
            for row in selected_excerpts
        ],
        required=True,
    )

    # =========================================
    # 8. DRUG IDENTITY
    # =========================================

    identity = get("REG-IDENTITY")

    add(
        "CLM-DRUG-IDENTITY",
        "DRUG_IDENTITY",
        (
            f"Controlled identity policy version: "
            f"{identity['identity_policy_version']}. "
            f"Documents matched through approved "
            f"ingredient aliases: "
            f"{identity['alias_document_count']}. "
            "Ingredient matching does not establish "
            "formulation or administration-route "
            "equivalence."
        ),
        ["REG-IDENTITY"],
        required=(
            identity["alias_document_count"] > 0
            or status == "IDENTITY_NOT_VERIFIED"
        ),
    )

    # =========================================
    # 9. REGULATORY EXCERPT CLAIMS
    # =========================================

    for row in selected_excerpts:

        citation_id = row["citation_id"]

        routes = ", ".join(
            row.get("routes") or []
        ) or "Not specified"

        add(
            f"CLM-{citation_id}",
            "REGULATORY_EXCERPT",
            (
                f"Candidate label passage "
                f"{citation_id} contains the matched "
                f"keyword '{row['matched_keyword']}' "
                f"in the {row['section']} section. "
                f"Label effective date: "
                f"{row['effective_time']}. "
                f"Administration route: {routes}. "
                f"Temporal status: "
                f"{row['temporal_status']}. "
                "Clinical relevance has not been "
                "manually assessed."
            ),
            [citation_id],
        )

    # =========================================
    # 10. REVIEW ROUTING
    # =========================================

    review = get("REVIEW-001")

    require(
        review["review_type"] == context["review_type"],
        "Review routing mismatch.",
    )

    reasons = ", ".join(
        review["review_reasons"]
    ) or "No extended-review triggers identified"

    add(
        "CLM-REVIEW-ROUTING",
        "REVIEW_ASSESSMENT",
        (
            f"The deterministic review route is "
            f"{review['review_type']}. "
            f"Review reasons: {reasons}. "
            "This route is a research workflow "
            "decision, not a clinical diagnosis."
        ),
        ["REVIEW-001"],
        required=True,
    )

    # =========================================
    # 11. MANDATORY LIMITATIONS
    # =========================================

    limitations = get("LIMITATIONS-001")

    all_limitations = list(
        dict.fromkeys(
            limitations["internal_limitations"]
            + limitations["regulatory_limitations"]
        )
    )

    add(
        "CLM-RESEARCH-LIMITATIONS",
        "RESEARCH_LIMITATIONS",
        " ".join(all_limitations),
        ["LIMITATIONS-001"],
        required=True,
    )

    add(
        "CLM-HUMAN-REVIEW",
        "HUMAN_REVIEW",
        (
            "Human pharmacovigilance review is "
            "mandatory. Causality has not been "
            "established. Clinical relevance "
            "has not been validated."
        ),
        [
            "LIMITATIONS-001",
            "REVIEW-001",
        ],
        required=True,
    )

    # =========================================
    # FINAL REGISTRY
    # =========================================

    registry = {
        "registry_version": CLAIM_REGISTRY_VERSION,
        "control_key": context["control_key"],
        "drug": context["drug"],
        "outcome": context["outcome"],
        "evaluation_period": context["evaluation_period"],
        "review_type": context["review_type"],
        "regulatory_evidence_status": status,
        "context_sha256": context["context_sha256"],
        "claims": claims,
        "claim_count": len(claims),
        "required_claim_ids": sorted(
            claim_id
            for claim_id, claim in claims.items()
            if claim["required"]
        ),
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
    }

    require(
        not contains_ground_truth(registry),
        "Ground-truth leakage in claim registry.",
    )

    json.dumps(
        registry,
        allow_nan=False,
    )

    registry["registry_sha256"] = fingerprint(
        registry
    )

    return registry


def verify_registry_fingerprint(registry):

    payload = dict(registry)

    supplied = payload.pop(
        "registry_sha256",
        None,
    )

    return (
        supplied is not None
        and supplied == fingerprint(payload)
    )


def verify_registry_against_context(
    registry,
    context,
):

    if not verify_registry_fingerprint(registry):
        return False

    expected = build_grounded_claim_registry(
        context
    )

    return registry == expected


def get_grounded_claim_registry(control_key):

    context = build_evidence_context(
        control_key
    )

    return build_grounded_claim_registry(
        context
    )
