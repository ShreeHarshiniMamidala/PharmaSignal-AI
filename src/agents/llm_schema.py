
"""
PharmaSignal AI
Experiment 6D.2 - Structured LLM Response Schema

Defines the permitted structure of an LLM-generated
drug safety evidence synthesis.

Schema validation does not establish clinical accuracy
or semantic grounding.
"""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


SCHEMA_VERSION = "1.0"


class StrictSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )


class EvidenceObservation(StrictSchema):

    category: Literal[
        "MODEL_AGREEMENT",
        "MODEL_DISAGREEMENT",
        "STATISTICAL_EVIDENCE",
        "REPORTING_SUPPORT",
        "REGULATORY_EVIDENCE",
        "TEMPORAL_LIMITATION",
        "EVIDENCE_UNAVAILABLE",
        "UNCERTAINTY",
    ]

    observation: str = Field(
        min_length=10,
        max_length=1000,
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        max_length=10,
    )

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, values):

        if any(not value.strip() for value in values):
            raise ValueError("Empty evidence ID.")

        if len(values) != len(set(values)):
            raise ValueError("Duplicate evidence IDs.")

        return values


class InvestigationAction(StrictSchema):

    action_type: Literal[
        "REVIEW_MODEL_DISAGREEMENT",
        "REVIEW_LOW_SUPPORT",
        "REVIEW_STATISTICAL_UNCERTAINTY",
        "VERIFY_DRUG_IDENTITY",
        "REVIEW_REGULATORY_EXCERPTS",
        "REVIEW_TEMPORAL_LIMITATION",
        "SEEK_ADDITIONAL_EVIDENCE",
        "HUMAN_EXPERT_REVIEW",
    ]

    rationale: str = Field(
        min_length=10,
        max_length=800,
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        max_length=10,
    )


class SafetyReviewSynthesis(StrictSchema):

    schema_version: Literal["1.0"]

    control_key: str = Field(
        min_length=1,
        max_length=100,
    )

    synthesis_status: Literal[
        "SYNTHESIS_COMPLETED",
        "INSUFFICIENT_EVIDENCE",
    ]

    review_type: Literal[
        "STANDARD_REVIEW",
        "EXTENDED_REVIEW",
    ]

    executive_summary: str = Field(
        min_length=20,
        max_length=2000,
    )

    observations: list[EvidenceObservation] = Field(
        min_length=1,
        max_length=10,
    )

    investigation_actions: list[
        InvestigationAction
    ] = Field(
        min_length=1,
        max_length=8,
    )

    limitations: list[str] = Field(
        min_length=1,
        max_length=10,
    )

    regulatory_evidence_status: Literal[
        "KEYWORD_EVIDENCE_FOUND",
        "NO_KEYWORD_MATCH",
        "IDENTITY_NOT_VERIFIED",
        "NO_LABEL_FOUND",
    ]

    human_review_required: Literal[True]

    causality_established: Literal[False]

    clinical_relevance_validated: Literal[False]


def validate_synthesis(payload):

    return SafetyReviewSynthesis.model_validate(
        payload
    )


def get_response_schema():

    return SafetyReviewSynthesis.model_json_schema()
