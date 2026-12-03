
"""
PharmaSignal AI
Experiment 6D.6B - Independent Publication Verification

Reconstructs the trusted evidence context and
independently verifies the final investigation.

No external API calls.
"""

import time

from src.agents.llm_context import (
    build_evidence_context,
    contains_ground_truth,
    verify_context_fingerprint,
)

from src.agents.claim_selection import (
    verify_selection,
)

from src.agents.grounded_report import (
    verify_report_fingerprint,
    verify_grounded_report,
)


PUBLICATION_VERIFIER_VERSION = "2.0"


CHECK_NAMES = [
    "trusted_context_reconstructed",
    "trusted_context_fingerprint_valid",
    "trusted_context_control_consistent",
    "trusted_context_ground_truth_excluded",
    "independent_selection_verified",
    "report_selection_consistent",
    "report_context_fingerprint_consistent",
    "report_fingerprint_valid",
    "independent_report_reconstruction_verified",
    "independent_markdown_verification_passed",
]


def verify_publication(control_key, result):

    start = time.perf_counter()

    checks = {
        name: False
        for name in CHECK_NAMES
    }

    error_category = None

    try:

        if not isinstance(result, dict):

            raise ValueError(
                "Invalid investigation result."
            )

        report = result.get("report")

        selection = result.get("selection")

        markdown = result.get(
            "report_markdown"
        )

        if not isinstance(report, dict):

            raise ValueError(
                "Invalid report."
            )

        if not isinstance(selection, dict):

            raise ValueError(
                "Invalid selection."
            )

        if (
            not isinstance(markdown, str)
            or not markdown.strip()
        ):

            raise ValueError(
                "Invalid Markdown report."
            )

        # Reconstruct trusted evidence locally.
        # Never use a context supplied by the
        # external provider or investigation result.

        context = build_evidence_context(
            control_key
        )

        checks[
            "trusted_context_reconstructed"
        ] = isinstance(context, dict)

        checks[
            "trusted_context_fingerprint_valid"
        ] = verify_context_fingerprint(
            context
        )

        checks[
            "trusted_context_control_consistent"
        ] = (
            context.get("control_key")
            == control_key
            == result.get("control_key")
            == report.get("control_key")
        )

        checks[
            "trusted_context_ground_truth_excluded"
        ] = (
            not contains_ground_truth(context)
            and not contains_ground_truth(selection)
            and not contains_ground_truth(report)
        )

        selection_verification = verify_selection(
            context,
            selection,
        )

        checks[
            "independent_selection_verified"
        ] = (
            selection_verification.get(
                "verification_passed"
            ) is True
        )

        checks[
            "report_selection_consistent"
        ] = (
            checks[
                "independent_selection_verified"
            ]
            and report.get("selection")
            == selection_verification.get(
                "selection"
            )
        )

        checks[
            "report_context_fingerprint_consistent"
        ] = (
            report.get("context_sha256")
            == context.get("context_sha256")
        )

        checks[
            "report_fingerprint_valid"
        ] = verify_report_fingerprint(
            report
        )

        # Independently verify structured report.

        report_verification = (
            verify_grounded_report(
                context,
                selection,
                report,
            )
        )

        checks[
            "independent_report_reconstruction_verified"
        ] = (
            report_verification.get(
                "verification_passed"
            ) is True
        )

        # Independently verify structured report
        # and human-readable Markdown together.

        markdown_verification = (
            verify_grounded_report(
                context,
                selection,
                report,
                markdown,
            )
        )

        checks[
            "independent_markdown_verification_passed"
        ] = (
            markdown_verification.get(
                "verification_passed"
            ) is True
        )

    except Exception as exc:

        # Fail closed without exposing raw errors.

        error_category = (
            "PUBLICATION_VERIFICATION_ERROR_"
            + type(exc).__name__
        )

    errors = [
        name
        for name, passed in checks.items()
        if passed is not True
    ]

    if error_category is not None:

        errors.append(error_category)

    return {
        "publication_verifier_version": (
            PUBLICATION_VERIFIER_VERSION
        ),

        "verification_passed": (
            not errors
        ),

        "checks": checks,

        "errors": errors,

        "error_category": error_category,

        "execution_seconds": (
            time.perf_counter() - start
        ),
    }
