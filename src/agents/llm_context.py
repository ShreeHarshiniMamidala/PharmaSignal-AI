
"""
PharmaSignal AI
Experiment 6D.3A - LLM Evidence Context Builder

Builds a restricted evidence context from the
validated regulatory-enhanced agent.

No LLM calls are performed in this module.
"""

import hashlib
import json

from src.agents.enhanced_graph import (
    run_enhanced_investigation,
)


CONTEXT_VERSION = "1.0"

MAX_REGULATORY_EXCERPTS = 5


MODEL_IDS = {
    "Logistic Regression": "ML-LR",
    "Random Forest": "ML-RF",
    "Gradient Boosting": "ML-GB",
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def contains_ground_truth(value):

    if isinstance(value, dict):

        for key, item in value.items():

            normalized = (
                str(key)
                .lower()
                .replace("_", "")
                .replace("-", "")
            )

            if normalized == "groundtruth":
                return True

            if contains_ground_truth(item):
                return True

    elif isinstance(value, (list, tuple)):

        return any(
            contains_ground_truth(item)
            for item in value
        )

    return False


def select_fields(data, fields):

    return {
        field: data[field]
        for field in fields
        if field in data
    }


def fingerprint(data):

    serialized = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def build_evidence_context(control_key):

    state = run_enhanced_investigation(
        control_key
    )

    require(
        state.get("verification_passed") is True,
        "Enhanced investigation did not pass verification.",
    )

    require(
        state.get("status") == "HUMAN_REVIEW_REQUIRED",
        "Unexpected enhanced investigation status.",
    )

    internal = state["evidence"]

    regulatory = state["regulatory_evidence"]

    require(
        internal["control_key"] == control_key,
        "Internal evidence control mismatch.",
    )

    require(
        regulatory["control_key"] == control_key,
        "Regulatory evidence control mismatch.",
    )

    require(
        not contains_ground_truth(internal),
        "Ground-truth field found in internal evidence.",
    )

    require(
        not contains_ground_truth(regulatory),
        "Ground-truth field found in regulatory evidence.",
    )

    registry = {}

    def add_evidence(
        evidence_id,
        evidence_type,
        content,
    ):

        require(
            evidence_id not in registry,
            f"Duplicate evidence ID: {evidence_id}",
        )

        registry[evidence_id] = {
            "evidence_type": evidence_type,
            "content": content,
        }

    # -----------------------------------------
    # Machine learning evidence
    # -----------------------------------------

    model_evidence = internal["model_evidence"]

    require(
        len(model_evidence) == 3,
        "Expected exactly three ML models.",
    )

    for model in model_evidence:

        method = model["method"]

        require(
            method in MODEL_IDS,
            f"Unexpected model: {method}",
        )

        add_evidence(
            MODEL_IDS[method],
            "MACHINE_LEARNING",
            select_fields(
                model,
                [
                    "method",
                    "model_score",
                    "predicted_label",
                    "classification_threshold",
                    "source",
                ],
            ),
        )

    # -----------------------------------------
    # Statistical evidence
    # -----------------------------------------

    statistical = internal["statistical_evidence"]

    add_evidence(
        "STAT-ROR",
        "STATISTICAL_EVIDENCE",
        select_fields(
            statistical,
            [
                "ror",
                "ror_ci_lower",
                "ror_ci_upper",
                "aggregation",
                "source",
            ],
        ),
    )

    add_evidence(
        "STAT-PRR",
        "STATISTICAL_EVIDENCE",
        select_fields(
            statistical,
            [
                "prr",
                "aggregation",
                "source",
            ],
        ),
    )

    add_evidence(
        "STAT-IC",
        "STATISTICAL_EVIDENCE",
        select_fields(
            statistical,
            [
                "ic",
                "ic_definition",
                "aggregation",
                "source",
            ],
        ),
    )

    # -----------------------------------------
    # Reporting support
    # -----------------------------------------

    support = internal["reporting_support"]

    add_evidence(
        "SUPPORT-001",
        "REPORTING_SUPPORT",
        select_fields(
            support,
            [
                "observed_pair_reports",
                "expected_pair_count",
                "total_reports",
                "drug_report_count",
                "outcome_report_count",
                "minimum_support_threshold",
                "meets_minimum_support",
                "low_support_warning",
                "contingency_table",
                "source",
            ],
        ),
    )

    # -----------------------------------------
    # Model agreement
    # -----------------------------------------

    add_evidence(
        "AGREEMENT-001",
        "MODEL_AGREEMENT",
        select_fields(
            internal["model_disagreement"],
            [
                "positive_model_votes",
                "negative_model_votes",
                "models_disagree",
                "minimum_model_score",
                "maximum_model_score",
                "score_range",
                "interpretation",
            ],
        ),
    )

    # -----------------------------------------
    # Ranking evidence
    # -----------------------------------------

    rankings = sorted(
        internal["ranking_evidence"],
        key=lambda row: (
            row["strategy"],
            row["method"],
        ),
    )

    require(
        len(rankings) == 6,
        "Expected six ranking records.",
    )

    for index, ranking in enumerate(
        rankings,
        start=1,
    ):

        add_evidence(
            f"RANK-{index:03d}",
            "RANKING_EVIDENCE",
            select_fields(
                ranking,
                [
                    "method",
                    "strategy",
                    "score",
                    "rank",
                    "ranking_population",
                    "source",
                ],
            ),
        )

    # -----------------------------------------
    # Deterministic review assessment
    # -----------------------------------------

    add_evidence(
        "REVIEW-001",
        "REVIEW_ASSESSMENT",
        {
            "review_type": state["review_type"],
            "review_reasons": state["review_reasons"],
            "internal_review_type": (
                state["internal_review_type"]
            ),
            "internal_review_reasons": (
                state["internal_review_reasons"]
            ),
            "regulatory_review_reasons": (
                state["regulatory_review_reasons"]
            ),
            "investigation_actions": (
                state["investigation_actions"]
            ),
        },
    )

    # -----------------------------------------
    # Regulatory retrieval status
    # -----------------------------------------

    add_evidence(
        "REG-STATUS",
        "REGULATORY_STATUS",
        select_fields(
            regulatory,
            [
                "retrieval_status",
                "retrieval_mode",
                "retrieval_version",
                "identity_policy_version",
                "retrieved_at",
                "source",
                "source_url",
                "documents_examined",
                "candidate_excerpt_count",
                "label_available",
                "candidate_evidence_available",
                "interpretation",
            ],
        ),
    )

    # -----------------------------------------
    # Regulatory temporal limitations
    # -----------------------------------------

    add_evidence(
        "REG-TEMPORAL",
        "TEMPORAL_LIMITATION",
        {
            **select_fields(
                regulatory,
                [
                    "temporal_cutoff",
                    "earlier_dated_excerpt_count",
                    "post_period_excerpt_count",
                    "unknown_date_excerpt_count",
                ],
            ),
            "interpretation": (
                "Earlier-dated excerpts do not prove "
                "historical availability. Post-period "
                "evidence must not be represented as "
                "contemporaneous validation."
            ),
        },
    )

    # -----------------------------------------
    # Drug identity information
    # -----------------------------------------

    add_evidence(
        "REG-IDENTITY",
        "DRUG_IDENTITY",
        {
            "identity_policy_version": (
                regulatory["identity_policy_version"]
            ),
            "alias_document_count": (
                regulatory["alias_document_count"]
            ),
            "retrieval_status": (
                regulatory["retrieval_status"]
            ),
            "interpretation": (
                "Controlled ingredient matching does "
                "not establish clinical interchangeability."
            ),
        },
    )

    # -----------------------------------------
    # Selected regulatory excerpts
    # -----------------------------------------

    excerpts = regulatory["display_excerpts"]

    require(
        len(excerpts) <= MAX_REGULATORY_EXCERPTS,
        "Regulatory excerpt limit exceeded.",
    )

    allowed_excerpt_ids = {
        row["citation_id"]
        for row in regulatory["all_excerpts"]
    }

    for excerpt in excerpts:

        citation_id = excerpt["citation_id"]

        require(
            citation_id in allowed_excerpt_ids,
            "Excerpt not present in validated evidence.",
        )

        add_evidence(
            citation_id,
            "REGULATORY_EXCERPT",
            select_fields(
                excerpt,
                [
                    "citation_id",
                    "document_id",
                    "set_id",
                    "effective_time",
                    "temporal_status",
                    "section",
                    "matched_keyword",
                    "excerpt",
                    "source",
                    "source_url",
                    "daily_med_url",
                    "routes",
                    "identity_matches",
                    "clinical_relevance_review",
                ],
            ),
        )

    if regulatory["retrieval_status"] != (
        "KEYWORD_EVIDENCE_FOUND"
    ):

        require(
            len(excerpts) == 0,
            "Unexpected excerpts for unavailable evidence.",
        )

    # -----------------------------------------
    # Research limitations
    # -----------------------------------------

    add_evidence(
        "LIMITATIONS-001",
        "RESEARCH_LIMITATIONS",
        {
            "internal_limitations": (
                internal["limitations"]
            ),
            "regulatory_limitations": (
                regulatory["limitations"]
            ),
            "human_review_required": True,
            "causality_established": False,
            "clinical_relevance_validated": False,
        },
    )

    # -----------------------------------------
    # Final restricted LLM context
    # -----------------------------------------

    context = {
        "context_version": CONTEXT_VERSION,
        "control_key": control_key,
        "drug": internal["drug"],
        "outcome": internal["outcome"],
        "evaluation_period": (
            internal["evaluation_period"]
        ),
        "review_type": state["review_type"],
        "regulatory_evidence_status": (
            regulatory["retrieval_status"]
        ),
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
        "evidence_registry": registry,
    }

    require(
        not contains_ground_truth(context),
        "Ground-truth leakage detected.",
    )

    expected_registry_size = 19 + len(excerpts)

    require(
    len(registry) == expected_registry_size,
    (
        "Unexpected evidence registry size. "
        f"Expected: {expected_registry_size}, "
        f"Actual: {len(registry)}"
    ),
    )

    # Strict JSON serialization validation.
    json.dumps(
        context,
        allow_nan=False,
        ensure_ascii=False,
    )

    context["context_sha256"] = fingerprint(
        context
    )

    return context


def get_allowed_evidence_ids(context):

    return sorted(
        context["evidence_registry"].keys()
    )


def verify_context_fingerprint(context):

    payload = dict(context)

    stored_hash = payload.pop(
        "context_sha256",
        None,
    )

    return (
        stored_hash is not None
        and stored_hash == fingerprint(payload)
    )
