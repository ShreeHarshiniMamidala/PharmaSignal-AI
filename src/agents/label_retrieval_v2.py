import hashlib
import json
import re
import time
import unicodedata
import sys

from datetime import datetime, timezone
from pathlib import Path

import requests

from src.agents.drug_identity import (
    APPROVED_ALIASES,
    allowed_ingredient_names,
    identity_hold_reason,
    match_controlled_identity,
    build_search_query,
)


ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = (
    ROOT / "results" / "agent" / "cache" / "openfda_v2"
)

API_URL = "https://api.fda.gov/drug/label.json"

CACHE_VERSION = 2
MAX_RECORDS = 10
ALIAS_MAX_RECORDS = 25
REQUEST_TIMEOUT = 30


LABEL_SECTIONS = [
    "boxed_warning",
    "warnings",
    "warnings_and_precautions",
    "adverse_reactions",
    "contraindications",
    "precautions",
    "drug_interactions",
    "use_in_specific_populations",
]


OUTCOME_KEYWORDS = {
    "ACUTE KIDNEY INJURY": [
        "acute kidney injury",
        "acute renal failure",
        "renal failure",
        "renal impairment",
        "nephrotoxicity",
        "renal tubular necrosis",
    ],

    "ACUTE LIVER INJURY": [
        "acute liver injury",
        "drug-induced liver injury",
        "liver injury",
        "hepatic injury",
        "hepatotoxicity",
        "hepatic failure",
        "liver failure",
        "hepatic dysfunction",
        "veno-occlusive disease",
        "sinusoidal obstruction syndrome",
    ],

    "ACUTE MYOCARDIAL INFARCTION": [
        "acute myocardial infarction",
        "myocardial infarction",
        "heart attack",
        "myocardial ischemia",
        "cardiogenic shock",
        "myocardial stunning",
    ],

    "GASTROINTESTINAL BLEED": [
        "gastrointestinal bleeding",
        "gastrointestinal hemorrhage",
        "gastrointestinal haemorrhage",
        "gastric hemorrhage",
        "gastric bleeding",
        "hematemesis",
        "haematemesis",
        "melena",
        "melaena",
        "peptic ulcer hemorrhage",
    ],
}


def normalize(value):

    value = unicodedata.normalize(
        "NFKC", str(value)
    ).upper()

    value = re.sub(
        r"[^A-Z0-9]+", " ", value
    )

    return " ".join(value.split())


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def get_outcome_keywords(outcome):

    normalized = normalize(outcome)

    aliases = {
        "GI BLEED": "GASTROINTESTINAL BLEED",
        "GASTROINTESTINAL BLEEDING":
            "GASTROINTESTINAL BLEED",
        "GASTROINTESTINAL HEMORRHAGE":
            "GASTROINTESTINAL BLEED",
    }

    normalized = aliases.get(
        normalized, normalized
    )

    return OUTCOME_KEYWORDS.get(
        normalized, []
    )


def cache_path(drug):

    key = hashlib.sha256(
        normalize(drug).encode("utf-8")
    ).hexdigest()

    return CACHE_DIR / f"{key}.json"


def read_cache(drug):

    path = cache_path(drug)

    if not path.exists():
        return None

    try:

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if data.get("cache_version") != CACHE_VERSION:
            return None

        if data.get("normalized_drug") != normalize(drug):
            return None

        return data

    except (OSError, ValueError):

        return None


def write_cache(drug, payload):

    CACHE_DIR.mkdir(
        parents=True, exist_ok=True
    )

    path = cache_path(drug)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def get_identity_names(record):

    metadata = record.get("openfda", {})

    names = []

    for field in [
        "generic_name",
        "brand_name",
        "substance_name",
    ]:

        for name in metadata.get(field, []):

            names.append({
                "field": field,
                "name": name,
                "normalized": normalize(name),
            })

    return names


def match_drug_identity(drug, record):

    return match_controlled_identity(
        drug, record
    )


def fetch_labels(drug, refresh=False):

    drug = str(drug).strip()

    if not normalize(drug):

        return {
            "status": "INVALID_DRUG",
            "records": [],
            "api_calls": 0,
        }

    if not refresh:

        cached = read_cache(drug)

        if cached is not None:

            return {
                **cached,
                "from_cache": True,
                "api_calls": 0,
            }

    query_drug = normalize(drug)

    hold_reason = identity_hold_reason(drug)

    if hold_reason:

        return {
            "status": "IDENTITY_NOT_VERIFIED",
            "error": hold_reason,
            "records": [],
            "from_cache": False,
            "api_calls": 0,
            "retrieved_at": utc_now(),
        }

    search = build_search_query(drug)

    params = {
        "search": search,
        "limit": (
            ALIAS_MAX_RECORDS
            if query_drug in APPROVED_ALIASES
            else MAX_RECORDS
        ),
    }

    calls = 0

    for attempt in range(3):

        calls += 1

        try:

            response = requests.get(
                API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 404:

                payload = {
                    "cache_version": CACHE_VERSION,
                    "normalized_drug": query_drug,
                    "status": "NO_LABEL_FOUND",
                    "retrieved_at": utc_now(),
                    "source_url": response.url,
                    "records": [],
                }

                write_cache(drug, payload)

                return {
                    **payload,
                    "from_cache": False,
                    "api_calls": calls,
                }

            if response.status_code in [
                429, 500, 502, 503, 504
            ]:

                if attempt < 2:

                    time.sleep(2 ** attempt)

                    continue

            response.raise_for_status()

            body = response.json()

            records = body.get("results", [])

            matched = []

            for record in records:

                matches = match_drug_identity(
                    drug, record
                )

                if matches:

                    matched.append({
                        "identity_matches": matches,
                        "record": record,
                    })

            status = (
                "LABEL_FOUND"
                if matched
                else "IDENTITY_NOT_VERIFIED"
            )

            payload = {
                "cache_version": CACHE_VERSION,
                "normalized_drug": query_drug,
                "status": status,
                "retrieved_at": utc_now(),
                "source_url": response.url,
                "returned_records": len(records),
                "total_api_matches": (
                    body.get("meta", {})
                    .get("results", {})
                    .get("total")
                ),
                "records": matched,
            }

            write_cache(drug, payload)

            return {
                **payload,
                "from_cache": False,
                "api_calls": calls,
            }

        except (
            requests.RequestException,
            ValueError,
        ) as exc:

            if attempt < 2:

                time.sleep(2 ** attempt)

                continue

            return {
                "status": "API_ERROR",
                "error": str(exc),
                "retrieved_at": utc_now(),
                "records": [],
                "from_cache": False,
                "api_calls": calls,
            }


def extract_excerpts(text, keywords):

    excerpts = []

    for keyword in keywords:

        pattern = (
            r"\b"
            + re.escape(keyword)
            + r"\b"
        )

        for match in re.finditer(
            pattern, text, flags=re.IGNORECASE
        ):

            start = max(
                0, match.start() - 220
            )

            end = min(
                len(text), match.end() + 220
            )

            excerpts.append({
                "matched_keyword": keyword,
                "excerpt": text[start:end],
                "start_offset": start,
                "end_offset": end,
            })

    return excerpts


def retrieve_label_evidence(
    drug,
    outcome,
    refresh=False,
):

    keywords = get_outcome_keywords(outcome)

    if not keywords:

        return {
            "drug": drug,
            "outcome": outcome,
            "status": "UNSUPPORTED_OUTCOME",
            "evidence": [],
            "api_calls": 0,
        }

    fetched = fetch_labels(
        drug,
        refresh=refresh,
    )

    evidence = []

    documents = []

    seen_excerpts = set()

    for item in fetched.get("records", []):

        record = item["record"]

        set_id = record.get("set_id")

        document_id = record.get("id")

        effective_time = record.get(
            "effective_time"
        )

        metadata = record.get("openfda", {})

        daily_med_url = (
            "https://dailymed.nlm.nih.gov/"
            "dailymed/drugInfo.cfm?setid="
            + set_id
            if set_id
            else None
        )

        documents.append({
            "set_id": set_id,
            "document_id": document_id,
            "effective_time": effective_time,
            "identity_matches": item[
                "identity_matches"
            ],
            "generic_names": metadata.get(
                "generic_name", []
            ),
            "brand_names": metadata.get(
                "brand_name", []
            ),
            "substance_names": metadata.get(
                "substance_name", []
            ),
            "routes": metadata.get(
                "route", []
            ),
            "identity_policy_version": 2,
            "manufacturer_names": metadata.get(
                "manufacturer_name", []
            ),
            "daily_med_url": daily_med_url,
        })

        for section in LABEL_SECTIONS:

            values = record.get(section, [])

            if isinstance(values, str):

                values = [values]

            for index, text in enumerate(values):

                if not isinstance(text, str):
                    continue

                matches = extract_excerpts(
                    text,
                    keywords,
                )

                for match in matches:

                    fingerprint = (
                        document_id,
                        section,
                        match["excerpt"],
                    )

                    if fingerprint in seen_excerpts:

                        continue

                    seen_excerpts.add(
                        fingerprint
                    )

                    evidence.append({
                        **match,
                        "section": section,
                        "section_index": index,
                        "set_id": set_id,
                        "document_id": document_id,
                        "effective_time": effective_time,
                        "source": "openFDA Drug Label API",
                        "source_url": fetched.get(
                            "source_url"
                        ),
                        "daily_med_url": daily_med_url,
                    })

    status = fetched["status"]

    if status == "LABEL_FOUND":

        status = (
            "KEYWORD_EVIDENCE_FOUND"
            if evidence
            else "NO_KEYWORD_MATCH"
        )

    return {
        "drug": drug,
        "outcome": outcome,
        "status": status,
        "source": "openFDA Drug Label API",
        "retrieved_at": fetched.get(
            "retrieved_at"
        ),
        "source_url": fetched.get(
            "source_url"
        ),
        "from_cache": fetched.get(
            "from_cache", False
        ),
        "api_calls": fetched.get(
            "api_calls", 0
        ),
        "error": fetched.get("error"),
        "keywords": keywords,
        "documents": documents,
        "documents_examined": len(documents),
        "evidence_count": len(evidence),
        "evidence": evidence,
        "limitations": [
            "Keyword matches are candidate evidence, "
            "not confirmed clinical associations.",

            "A missing keyword match does not establish "
            "absence of a drug safety concern.",

            "Controlled ingredient matching does not "
            "establish formulation or route equivalence.",

            "Combination products and missing ingredient "
            "metadata are excluded by the identity policy.",

            "Only a limited number of returned labels "
            "were examined.",

            "Current labeling may postdate the "
            "FAERS evaluation period.",

            "External label evidence must not be used "
            "to revise historical model evaluation.",

            "Human pharmacovigilance review is required.",
        ],
    }


def main():

    # Ensure Unicode-safe console and redirected output.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6C")
    print("EXTERNAL DRUG LABEL RETRIEVAL V2")
    print("=" * 78)

    result = retrieve_label_evidence(
        drug="Busulfan",
        outcome="Acute Liver Injury",
    )

    output = (
        ROOT / "results" / "agent" / "tables"
        / "sample_external_label_evidence_v2.json"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nDrug:", result["drug"])
    print("Outcome:", result["outcome"])
    print("Status:", result["status"])

    print(
        "Documents examined:",
        result.get("documents_examined", 0),
    )

    print(
        "Evidence excerpts:",
        result.get("evidence_count", 0),
    )

    print(
        "API calls:",
        result["api_calls"],
    )

    print(
        "From cache:",
        result.get("from_cache"),
    )

    print("\nDOCUMENT IDENTITIES")

    for document in result.get("documents", []):

        print(
            json.dumps(
                document,
                indent=2,
                ensure_ascii=False,
            )
        )

    print("\nSAMPLE EXTERNAL EVIDENCE")

    for item in result.get("evidence", [])[:5]:

        print(
            json.dumps(
                item,
                indent=2,
                ensure_ascii=False,
            )
        )

    print("\nSaved evidence:", output)

    print("LLM calls: 0")
    print("No models retrained.")
    print("Original research results preserved.")

    if result["status"] == "API_ERROR":

        raise RuntimeError(
            result.get("error")
        )

    print("\nLABEL RETRIEVAL TEST FINISHED")


if __name__ == "__main__":
    main()
