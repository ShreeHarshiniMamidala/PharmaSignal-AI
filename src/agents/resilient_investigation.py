
"""
PharmaSignal AI
Experiment 6D.4D - Resilient Investigation

Bounded API retries, verified selection,
deterministic fallback and final verification.
"""

import time

import httpx

from src.agents.llm_context import (
    build_evidence_context,
    contains_ground_truth,
    verify_context_fingerprint,
)

from src.agents.claim_selection import (
    build_reference_selection,
    verify_selection,
)

from src.agents.grounded_report import (
    render_grounded_report,
    render_grounded_markdown,
    verify_grounded_report,
)


WORKFLOW_VERSION = "1.0"

MAX_ATTEMPTS = 3

RETRYABLE_STATUS_CODES = {
    429,
    500,
    502,
    503,
    504,
}


def classify_provider_error(exc):

    code = getattr(exc, "code", None)

    if code is None:

        code = getattr(
            exc,
            "status_code",
            None,
        )

    try:

        code = int(code)

    except (ValueError, TypeError):

        code = None

    if code in RETRYABLE_STATUS_CODES:

        return {
            "category": f"HTTP_{code}",
            "retryable": True,
        }

    if code is not None:

        return {
            "category": f"HTTP_{code}",
            "retryable": False,
        }

    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.NetworkError,
        ),
    ):

        return {
            "category": "NETWORK_OR_TIMEOUT",
            "retryable": True,
        }

    if isinstance(exc, ValueError):

        return {
            "category": "INVALID_PROVIDER_RESPONSE",
            "retryable": False,
        }

    return {
        "category": "UNEXPECTED_PROVIDER_ERROR",
        "retryable": False,
    }


def run_resilient_investigation(
    control_key,
    allow_external_api=False,
    provider_factory=None,
    sleep_fn=time.sleep,
):

    start = time.perf_counter()

    context = build_evidence_context(
        control_key
    )

    if not verify_context_fingerprint(context):

        raise ValueError(
            "Evidence context fingerprint invalid."
        )

    if contains_ground_truth(context):

        raise ValueError(
            "Ground-truth field detected."
        )

    # Build the local fallback before
    # making any external request.

    reference_selection = (
        build_reference_selection(context)
    )

    selection = reference_selection

    selection_source = (
        "DETERMINISTIC_OFFLINE"
    )

    fallback_reason = None

    attempt_log = []

    retry_delays = []

    provider_metadata = None

    raw_response = None

    provider = None

    provider_invocations = 0

    provider_cleanup_failed = False

    if allow_external_api:

        selection_source = (
            "DETERMINISTIC_FALLBACK"
        )

        try:

            if provider_factory is None:

                from src.agents.grounded_provider import (
                    GroundedGeminiProvider,
                )

                provider_factory = (
                    GroundedGeminiProvider
                )

            provider = provider_factory()

        except Exception as exc:

            failure = classify_provider_error(exc)

            fallback_reason = (
                "PROVIDER_INITIALIZATION_FAILED"
            )

            attempt_log.append({
                "attempt": 0,
                "status": "INITIALIZATION_FAILED",
                "error_category": (
                    failure["category"]
                ),
                "exception_type": (
                    type(exc).__name__
                ),
            })

        if provider is not None:

            try:

                for attempt in range(
                    1,
                    MAX_ATTEMPTS + 1,
                ):

                    attempt_start = (
                        time.perf_counter()
                    )

                    provider_invocations += 1

                    try:

                        result = provider.select(
                            context
                        )

                    except Exception as exc:

                        failure = (
                            classify_provider_error(
                                exc
                            )
                        )

                        attempt_log.append({
                            "attempt": attempt,
                            "status": "PROVIDER_FAILED",
                            "error_category": (
                                failure["category"]
                            ),
                            "exception_type": (
                                type(exc).__name__
                            ),
                            "retryable": (
                                failure["retryable"]
                            ),
                            "execution_seconds": (
                                time.perf_counter()
                                - attempt_start
                            ),
                        })

                        fallback_reason = (
                            failure["category"]
                        )

                        if (
                            failure["retryable"]
                            and attempt < MAX_ATTEMPTS
                        ):

                            delay = 2 ** attempt

                            retry_delays.append(
                                delay
                            )

                            sleep_fn(delay)

                            continue

                        break

                    # Reject malformed provider envelopes.

                    if (
                        not isinstance(result, dict)
                        or "selection" not in result
                    ):

                        fallback_reason = (
                            "INVALID_PROVIDER_ENVELOPE"
                        )

                        attempt_log.append({
                            "attempt": attempt,
                            "status": "SELECTION_REJECTED",
                            "error_category": (
                                fallback_reason
                            ),
                        })

                        break

                    provider_metadata = result.get(
                        "metadata"
                    )

                    raw_response = result.get(
                        "raw_response"
                    )

                    candidate = result["selection"]

                    verification = verify_selection(
                        context,
                        candidate,
                    )

                    if not verification[
                        "verification_passed"
                    ]:

                        fallback_reason = (
                            "SELECTION_VERIFICATION_FAILED"
                        )

                        attempt_log.append({
                            "attempt": attempt,
                            "status": "SELECTION_REJECTED",
                            "error_category": (
                                fallback_reason
                            ),
                            "verification_error_count": len(
                                verification["errors"]
                            ),
                        })

                        break

                    selection = verification[
                        "selection"
                    ]

                    selection_source = (
                        "LLM_VERIFIED_SELECTION"
                    )

                    fallback_reason = None

                    attempt_log.append({
                        "attempt": attempt,
                        "status": "SELECTION_ACCEPTED",
                        "execution_seconds": (
                            time.perf_counter()
                            - attempt_start
                        ),
                    })

                    break

            finally:

                try:

                    provider.close()

                except Exception:

                    provider_cleanup_failed = True

    # Final rendering is always deterministic,
    # regardless of the selection source.

    report = render_grounded_report(
        context,
        selection,
    )

    markdown = render_grounded_markdown(
        report
    )

    verification = verify_grounded_report(
        context,
        selection,
        report,
        markdown,
    )

    if not verification["verification_passed"]:

        raise RuntimeError(
            "Final grounded report verification failed."
        )

    return {
        "workflow_version": WORKFLOW_VERSION,
        "control_key": control_key,
        "status": "VERIFIED_REPORT",
        "selection_source": selection_source,
        "fallback_used": (
            selection_source
            == "DETERMINISTIC_FALLBACK"
        ),
        "fallback_reason": fallback_reason,
        "external_api_authorized": (
            allow_external_api
        ),
        "provider_invocations": (
            provider_invocations
        ),
        "attempt_log": attempt_log,
        "retry_delays_seconds": retry_delays,
        "provider_cleanup_failed": (
            provider_cleanup_failed
        ),
        "provider_metadata": provider_metadata,
        "raw_response": raw_response,
        "selection": selection,
        "report": report,
        "report_markdown": markdown,
        "verification_passed": True,
        "human_review_required": True,
        "causality_established": False,
        "clinical_relevance_validated": False,
        "execution_seconds": (
            time.perf_counter() - start
        ),
    }
