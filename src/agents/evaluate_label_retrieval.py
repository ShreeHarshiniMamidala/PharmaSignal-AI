
import json
import re
import sys
import time

from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.agents.evidence_store import EvidenceStore

from src.agents.label_retrieval import (
    retrieve_label_evidence,
    read_cache,
    normalize,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "results" / "agent" / "tables"

TEMPORAL_CUTOFF = "20260331"

EXPECTED_CONTROLS = 103

REQUEST_DELAY = 0.5


def date_status(effective_time):

    try:

        date = datetime.strptime(
            str(effective_time),
            "%Y%m%d",
        )

        cutoff = datetime.strptime(
            TEMPORAL_CUTOFF,
            "%Y%m%d",
        )

        if date > cutoff:
            return "AFTER_EVALUATION_PERIOD"

        return "ON_OR_BEFORE_CUTOFF"

    except (ValueError, TypeError):

        return "UNKNOWN_DATE"


def verify_excerpt(drug, evidence):

    cached = read_cache(drug)

    if cached is None:
        return False

    for item in cached.get("records", []):

        record = item["record"]

        if (
            record.get("id")
            != evidence.get("document_id")
        ):
            continue

        if (
            record.get("set_id")
            != evidence.get("set_id")
        ):
            continue

        if (
            record.get("effective_time")
            != evidence.get("effective_time")
        ):
            continue

        section = evidence["section"]

        values = record.get(section, [])

        if isinstance(values, str):
            values = [values]

        index = evidence["section_index"]

        if not 0 <= index < len(values):
            continue

        original_text = values[index]

        if not isinstance(original_text, str):
            continue

        start = evidence["start_offset"]

        end = evidence["end_offset"]

        if not 0 <= start < end <= len(original_text):
            continue

        original_excerpt = original_text[start:end]

        if original_excerpt != evidence["excerpt"]:
            continue

        keyword = evidence["matched_keyword"]

        pattern = (
            r"\b" + re.escape(keyword) + r"\b"
        )

        if not re.search(
            pattern,
            original_excerpt,
            flags=re.IGNORECASE,
        ):
            continue

        return True

    return False


def verify_document_identity(drug, document):

    target = normalize(drug)

    return any(
        normalize(match.get("name", "")) == target
        for match in document.get(
            "identity_matches", []
        )
    )


def verify_source(evidence):

    source_url = evidence.get("source_url") or ""

    return (
        evidence.get("source")
        == "openFDA Drug Label API"
        and source_url.startswith(
            "https://api.fda.gov/drug/label.json?"
        )
        and bool(evidence.get("document_id"))
        and bool(evidence.get("set_id"))
        and bool(evidence.get("section"))
    )


def main():

    sys.stdout.reconfigure(encoding="utf-8")

    sys.stderr.reconfigure(encoding="utf-8")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6C")
    print("FULL EXTERNAL EVIDENCE EVALUATION")
    print("=" * 78)

    store = EvidenceStore()

    controls = store.list_controls()

    if len(controls) != EXPECTED_CONTROLS:

        raise ValueError(
            f"Expected {EXPECTED_CONTROLS} controls, "
            f"found {len(controls)}."
        )

    evaluation_rows = []

    evidence_rows = []

    document_rows = []

    all_results = []

    total_start = time.perf_counter()

    for position, (_, control) in enumerate(
        controls.iterrows(),
        start=1,
    ):

        control_key = str(
            control["canonical_control_key"]
        )

        drug = str(control["omop_drug"])

        outcome = str(control["omop_outcome"])

        start = time.perf_counter()

        result = retrieve_label_evidence(
            drug=drug,
            outcome=outcome,
        )

        elapsed = time.perf_counter() - start

        documents = result.get("documents", [])

        excerpts = result.get("evidence", [])

        verified_documents = 0

        verified_excerpts = 0

        verified_sources = 0

        post_period_documents = 0

        unknown_date_documents = 0

        post_period_excerpts = 0

        for document in documents:

            identity_verified = (
                verify_document_identity(
                    drug,
                    document,
                )
            )

            temporal_status = date_status(
                document.get("effective_time")
            )

            verified_documents += int(
                identity_verified
            )

            post_period_documents += int(
                temporal_status
                == "AFTER_EVALUATION_PERIOD"
            )

            unknown_date_documents += int(
                temporal_status == "UNKNOWN_DATE"
            )

            document_rows.append({
                "control_key": control_key,
                "drug": drug,
                "outcome": outcome,
                "document_id": document.get(
                    "document_id"
                ),
                "set_id": document.get("set_id"),
                "effective_time": document.get(
                    "effective_time"
                ),
                "identity_verified": identity_verified,
                "temporal_status": temporal_status,
                "daily_med_url": document.get(
                    "daily_med_url"
                ),
                "generic_names": json.dumps(
                    document.get("generic_names", []),
                    ensure_ascii=False,
                ),
                "brand_names": json.dumps(
                    document.get("brand_names", []),
                    ensure_ascii=False,
                ),
                "manufacturer_names": json.dumps(
                    document.get(
                        "manufacturer_names", []
                    ),
                    ensure_ascii=False,
                ),
            })

        for evidence in excerpts:

            excerpt_verified = verify_excerpt(
                drug,
                evidence,
            )

            source_verified = verify_source(
                evidence
            )

            temporal_status = date_status(
                evidence.get("effective_time")
            )

            verified_excerpts += int(
                excerpt_verified
            )

            verified_sources += int(
                source_verified
            )

            post_period_excerpts += int(
                temporal_status
                == "AFTER_EVALUATION_PERIOD"
            )

            evidence_rows.append({
                "control_key": control_key,
                "drug": drug,
                "outcome": outcome,
                **evidence,
                "excerpt_verified": excerpt_verified,
                "source_metadata_verified":
                    source_verified,
                "temporal_status": temporal_status,
                "clinical_relevance_review":
                    "NOT_MANUALLY_ASSESSED",
            })

        status = result["status"]

        evaluation_rows.append({
            "control_key": control_key,
            "drug": drug,
            "outcome": outcome,
            "retrieval_status": status,
            "documents_examined": len(documents),
            "documents_identity_verified":
                verified_documents,
            "candidate_excerpts": len(excerpts),
            "verified_excerpts": verified_excerpts,
            "verified_source_metadata":
                verified_sources,
            "post_period_documents":
                post_period_documents,
            "unknown_date_documents":
                unknown_date_documents,
            "post_period_excerpts":
                post_period_excerpts,
            "label_available": bool(documents),
            "candidate_evidence_available":
                bool(excerpts),
            "from_cache": result.get(
                "from_cache", False
            ),
            "api_calls": result.get("api_calls", 0),
            "execution_seconds": elapsed,
            "retrieved_at": result.get(
                "retrieved_at"
            ),
            "error": result.get("error"),
            "human_review_required": True,
        })

        all_results.append({
            "control_key": control_key,
            **result,
        })

        print(
            f"[{position:03d}/{EXPECTED_CONTROLS}] "
            f"{drug} | {outcome} | "
            f"{status} | "
            f"Documents: {len(documents)} | "
            f"Excerpts: {len(excerpts)} | "
            f"API calls: {result.get('api_calls', 0)}",
            flush=True,
        )

        if result.get("api_calls", 0) > 0:

            time.sleep(REQUEST_DELAY)

    evaluation = pd.DataFrame(evaluation_rows)

    evidence_df = pd.DataFrame(evidence_rows)

    documents_df = pd.DataFrame(document_rows)

    total_controls = len(evaluation)

    label_controls = int(
        evaluation["label_available"].sum()
    )

    evidence_controls = int(
        evaluation[
            "candidate_evidence_available"
        ].sum()
    )

    total_excerpts = int(
        evaluation["candidate_excerpts"].sum()
    )

    total_verified_excerpts = int(
        evaluation["verified_excerpts"].sum()
    )

    total_documents = int(
        evaluation["documents_examined"].sum()
    )

    total_verified_documents = int(
        evaluation[
            "documents_identity_verified"
        ].sum()
    )

    status_counts = dict(
        Counter(evaluation["retrieval_status"])
    )

    summary = {
        "total_controls": total_controls,

        "unique_drugs": int(
            evaluation["drug"].map(
                normalize
            ).nunique()
        ),

        "controls_with_labels": label_controls,

        "label_coverage_percent":
            100 * label_controls / total_controls,

        "controls_with_candidate_evidence":
            evidence_controls,

        "candidate_evidence_coverage_percent":
            100 * evidence_controls / total_controls,

        "retrieval_status_counts": status_counts,

        "control_document_matches":
            total_documents,

        "identity_verified_document_matches":
            total_verified_documents,

        "unique_label_documents": (
            int(documents_df["document_id"].nunique())
            if not documents_df.empty
            else 0
        ),

        "total_candidate_excerpts": total_excerpts,

        "verified_excerpts": total_verified_excerpts,

        "excerpt_fidelity_percent": (
            100 * total_verified_excerpts
            / total_excerpts
            if total_excerpts
            else None
        ),

        "verified_source_metadata": int(
            evaluation[
                "verified_source_metadata"
            ].sum()
        ),

        "post_period_document_matches": int(
            evaluation[
                "post_period_documents"
            ].sum()
        ),

        "unknown_date_document_matches": int(
            evaluation[
                "unknown_date_documents"
            ].sum()
        ),

        "post_period_excerpts": int(
            evaluation[
                "post_period_excerpts"
            ].sum()
        ),

        "controls_with_post_period_documents": int(
            (
                evaluation[
                    "post_period_documents"
                ] > 0
            ).sum()
        ),

        "cache_hits": int(
            evaluation["from_cache"].sum()
        ),

        "total_api_calls": int(
            evaluation["api_calls"].sum()
        ),

        "api_error_controls": int(
            (
                evaluation["retrieval_status"]
                == "API_ERROR"
            ).sum()
        ),

        "mean_execution_seconds": float(
            evaluation["execution_seconds"].mean()
        ),

        "median_execution_seconds": float(
            evaluation["execution_seconds"].median()
        ),

        "total_runtime_seconds":
            time.perf_counter() - total_start,

        "llm_calls": 0,

        "clinical_relevance_manually_validated":
            False,

        "historical_model_results_modified":
            False,

        "human_review_required": True,
    }

    outcome_summary = (
        evaluation.groupby("outcome")
        .agg(
            total_controls=(
                "control_key", "count"
            ),
            controls_with_labels=(
                "label_available", "sum"
            ),
            controls_with_candidate_evidence=(
                "candidate_evidence_available", "sum"
            ),
            candidate_excerpts=(
                "candidate_excerpts", "sum"
            ),
            verified_excerpts=(
                "verified_excerpts", "sum"
            ),
            api_calls=(
                "api_calls", "sum"
            ),
        )
        .reset_index()
    )

    outcome_summary["label_coverage_percent"] = (
        100
        * outcome_summary["controls_with_labels"]
        / outcome_summary["total_controls"]
    )

    outcome_summary[
        "candidate_evidence_coverage_percent"
    ] = (
        100
        * outcome_summary[
            "controls_with_candidate_evidence"
        ]
        / outcome_summary["total_controls"]
    )

    unavailable = evaluation[
        ~evaluation["candidate_evidence_available"]
    ].copy()

    evaluation.to_csv(
        OUTPUT_DIR / "label_retrieval_evaluation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    evidence_df.to_csv(
        OUTPUT_DIR / "external_label_excerpts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    documents_df.to_csv(
        OUTPUT_DIR / "external_label_documents.csv",
        index=False,
        encoding="utf-8-sig",
    )

    outcome_summary.to_csv(
        OUTPUT_DIR / "label_retrieval_by_outcome.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unavailable.to_csv(
        OUTPUT_DIR / "label_evidence_unavailable.csv",
        index=False,
        encoding="utf-8-sig",
    )

    serialized_results = json.dumps(
        all_results,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    (OUTPUT_DIR / "external_label_evidence_all.json").write_text(
        serialized_results,
        encoding="utf-8",
    )

    (OUTPUT_DIR / "label_retrieval_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)

    print("EXPERIMENT 6C EVALUATION SUMMARY")

    print("=" * 78)

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nOUTCOME-LEVEL RETRIEVAL COVERAGE")

    print(
        outcome_summary.to_string(index=False)
    )

    checks = {
        "All 103 controls evaluated": (
            total_controls == EXPECTED_CONTROLS
        ),

        "No duplicate controls": (
            not evaluation[
                "control_key"
            ].duplicated().any()
        ),

        "At least one label retrieved": (
            total_documents > 0
        ),

        "At least one excerpt retrieved": (
            total_excerpts > 0
        ),

        "Document name matching": (
            total_documents > 0
            and total_documents
            == total_verified_documents
        ),

        "Excerpt fidelity": (
            total_excerpts > 0
            and total_excerpts
            == total_verified_excerpts
        ),

        "Source metadata completeness": (
            total_excerpts > 0
            and total_excerpts
            == summary["verified_source_metadata"]
        ),

        "No ground-truth field in results": (
            '"groundTruth"' not in serialized_results
        ),

        "Mandatory human review": (
            bool(
                evaluation[
                    "human_review_required"
                ].all()
            )
        ),
    }

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nSaved evaluation files:", OUTPUT_DIR)

    print("No models retrained.")

    print("No classification thresholds changed.")

    print("Original research results preserved.")

    if not all(checks.values()):

        raise RuntimeError(
            "One or more validation checks failed."
        )

    if summary["api_error_controls"] > 0:

        print(
            "\nWARNING: Some API requests failed. "
            "Review these before integration."
        )

    print(
        "\nEXPERIMENT 6C EVALUATION FINISHED"
    )


if __name__ == "__main__":
    main()
