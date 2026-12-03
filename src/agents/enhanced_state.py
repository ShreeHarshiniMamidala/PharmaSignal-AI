
from typing import Any

from .state import InvestigationState


class EnhancedInvestigationState(
    InvestigationState,
    total=False,
):

    regulatory_evidence: dict[str, Any]

    external_evidence_status: str

    regulatory_review_reasons: list[str]

    internal_review_type: str

    internal_review_reasons: list[str]

    regulatory_retrieval_mode: str

    regulatory_citation_ids: list[str]
