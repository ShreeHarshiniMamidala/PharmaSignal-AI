
"""
PharmaSignal AI
Experiment 6D.5A - Unified Investigation State
"""

from typing import Any, TypedDict


class UnifiedInvestigationState(
    TypedDict,
    total=False,
):

    # Investigation request

    control_key: str

    allow_external_api: bool

    valid_request: bool

    execution_mode: str

    # Workflow tracking

    status: str

    execution_trace: list[str]

    error_category: str | None

    # Investigation results

    investigation_result: dict[str, Any] | None

    selection_source: str | None

    fallback_used: bool

    fallback_reason: str | None

    provider_invocations: int

    # Verified report

    report: dict[str, Any] | None

    report_markdown: str | None

    verification_passed: bool

    publication_checks: dict[str, bool]

    publication_errors: list[str]

    # Governance

    human_review_required: bool

    causality_established: bool

    clinical_relevance_validated: bool

    approved_for_operational_use: bool
