
import json
import sys
import time

from pathlib import Path

import pandas as pd
import requests

from src.agents.label_retrieval import (
    normalize,
    API_URL,
)


ROOT = Path(__file__).resolve().parents[2]

TABLES = ROOT / "results" / "agent" / "tables"

AUDIT_DIR = (
    ROOT / "results" / "agent" / "identity_audit"
)

BASELINE = (
    ROOT / "results" / "agent" / "baseline_v1"
    / "label_retrieval_evaluation.csv"
)


def main():

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6C.5")
    print("DRUG IDENTITY RESOLUTION AUDIT")
    print("=" * 78)

    evaluation = pd.read_csv(BASELINE)

    failed = evaluation[
        evaluation["retrieval_status"].isin([
            "IDENTITY_NOT_VERIFIED",
            "NO_LABEL_FOUND",
        ])
    ].copy()

    drugs = sorted(
        failed["drug"].unique(),
        key=str.casefold,
    )

    print("Affected controls:", len(failed))
    print("Unique drugs to audit:", len(drugs))

    rows = []
    raw_results = []
    query_results = []

    for position, drug in enumerate(
        drugs,
        start=1,
    ):

        target = normalize(drug)

        print(
            f"\n[{position}/{len(drugs)}] {drug}",
            flush=True,
        )

        search = (
            f'openfda.generic_name:"{target}" OR '
            f'openfda.substance_name:"{target}" OR '
            f'openfda.brand_name:"{target}"'
        )

        try:

            response = requests.get(
                API_URL,
                params={
                    "search": search,
                    "limit": 25,
                },
                timeout=30,
            )

            if response.status_code == 404:

                print("No records returned.")

                query_results.append({
                    "drug": drug,
                    "status": "NO_RECORDS",
                    "records_returned": 0,
                    "total_api_matches": 0,
                })

                continue

            response.raise_for_status()

            body = response.json()

            records = body.get("results", [])

            total_matches = (
                body.get("meta", {})
                .get("results", {})
                .get("total")
            )

            raw_results.append({
                "drug": drug,
                "source_url": response.url,
                "response": body,
            })

            query_results.append({
                "drug": drug,
                "status": "RECORDS_RETURNED",
                "records_returned": len(records),
                "total_api_matches": total_matches,
            })

            print("Records returned:", len(records))
            print("Total API matches:", total_matches)

            unique_names = set()

            for record in records:

                metadata = record.get(
                    "openfda", {}
                )

                generic_names = metadata.get(
                    "generic_name", []
                )

                substance_names = metadata.get(
                    "substance_name", []
                )

                brand_names = metadata.get(
                    "brand_name", []
                )

                routes = metadata.get(
                    "route", []
                )

                for field in [
                    "generic_name",
                    "substance_name",
                    "brand_name",
                ]:

                    for name in metadata.get(
                        field, []
                    ):

                        normalized_name = normalize(
                            name
                        )

                        unique_names.add(
                            (field, name)
                        )

                        rows.append({
                            "original_drug": drug,
                            "candidate_name": name,
                            "metadata_field": field,
                            "exact_normalized_match":
                                normalized_name == target,
                            "generic_names": " | ".join(
                                generic_names
                            ),
                            "substance_names": " | ".join(
                                substance_names
                            ),
                            "brand_names": " | ".join(
                                brand_names
                            ),
                            "routes": " | ".join(
                                routes
                            ),
                            "document_id": record.get(
                                "id"
                            ),
                            "set_id": record.get(
                                "set_id"
                            ),
                            "effective_time": record.get(
                                "effective_time"
                            ),
                            "source_url": response.url,
                            "approval_status":
                                "PENDING_REVIEW",
                        })

            for field, name in sorted(unique_names):

                print(f"  {field}: {name}")

        except (
            requests.RequestException,
            ValueError,
        ) as exc:

            print("API error:", str(exc))

            query_results.append({
                "drug": drug,
                "status": "API_ERROR",
                "error": str(exc),
                "records_returned": 0,
            })

        finally:

            time.sleep(0.5)

    audit = pd.DataFrame(rows)

    if not audit.empty:

        audit = audit.drop_duplicates()

        candidates = audit[[
            "original_drug",
            "candidate_name",
            "metadata_field",
            "exact_normalized_match",
            "approval_status",
        ]].drop_duplicates()

        candidates = candidates.sort_values([
            "original_drug",
            "metadata_field",
            "candidate_name",
        ])

    else:

        candidates = pd.DataFrame(columns=[
            "original_drug",
            "candidate_name",
            "metadata_field",
            "exact_normalized_match",
            "approval_status",
        ])

    audit.to_csv(
        TABLES / "drug_identity_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    candidates.to_csv(
        TABLES / "drug_identity_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(query_results).to_csv(
        TABLES / "drug_identity_query_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (AUDIT_DIR / "raw_identity_responses.json").write_text(
        json.dumps(
            raw_results,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("IDENTITY AUDIT SUMMARY")
    print("=" * 78)

    print("Affected controls:", len(failed))
    print("Unique drugs audited:", len(drugs))
    print("Candidate identity rows:", len(candidates))

    print("\nQUERY RESULTS")

    print(
        pd.DataFrame(query_results)
        .to_string(index=False)
    )

    print("\nCANDIDATE DRUG IDENTITIES")

    print(
        candidates.to_string(index=False)
    )

    print("\nNo aliases automatically approved.")
    print("Original retrieval cache unchanged.")
    print("Original research results preserved.")
    print("No models retrained.")

    print("\nDRUG IDENTITY AUDIT FINISHED")


if __name__ == "__main__":
    main()
