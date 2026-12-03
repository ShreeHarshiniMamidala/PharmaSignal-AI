
from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):

    # User request
    control_key: str

    # Request validation
    valid_request: bool
    error: str

    # Retrieved evidence
    evidence: dict[str, Any]

    # Investigation assessment
    review_type: str
    review_reasons: list[str]
    investigation_actions: list[str]

    # Generated report
    report: dict[str, Any]
    report_markdown: str

    # Verification
    verification_passed: bool
    verification_errors: list[str]

    # Workflow audit
    execution_trace: list[str]
    status: str
