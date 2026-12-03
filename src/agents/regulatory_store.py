
import json
import hashlib

from copy import deepcopy
from collections import Counter
from datetime import datetime
from pathlib import Path
from functools import lru_cache

from .evidence_store import EvidenceStore
from .drug_identity import normalize


ROOT = Path(__file__).resolve().parents[2]

AGENT_DIR = ROOT / "results" / "agent"

V2_DIR = AGENT_DIR / "retrieval_v2"

OUTPUT_DIR = AGENT_DIR / "tables"

EVIDENCE_FILE = (
    V2_DIR / "external_label_evidence_all.json"
)

AUDIT_FILE = (
    V2_DIR / "controlled_identity_audit_summary.json"
)

COMPARISON_FILE = (
    V2_DIR / "v1_vs_v2_comparison_summary.json"
)

EXPECTED_CONTROLS = 103

TEMPORAL_CUTOFF = datetime(2026, 3, 31)

ALLOWED_STATUSES = {
    "KEYWORD_EVIDENCE_FOUND",
    "NO_KEYWORD_MATCH",
    "IDENTITY_NOT_VERIFIED",
    "NO_LABEL_FOUND",
}

MAX_DISPLAY_EXCERPTS = 5

SECTION_PRIORITY = {
    "boxed_warning": 0,
    "warnings_and_precautions": 1,
    "warnings": 2,
    "adverse_reactions": 3,
    "contraindications": 4,
    "precautions": 5,
    "drug_interactions": 6,
    "use_in_specific_populations": 7,
}


# ============================================================
# VALIDATION HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def contains_ground_truth(value):

    if isinstance(value, dict):

        for key, item in value.items():

            if key.lower() in {
                "groundtruth",
                "ground_truth",
            }:
                return True

            if contains_ground_truth(item):
                return True

    elif isinstance(value, list):

        return any(
            contains_ground_truth(item)
            for item in value
        )

    return False


def temporal_status(effective_time):

    try:

        date = datetime.strptime(
            str(effective_time),
            "%Y%m%d",
        )

    except (ValueError, TypeError):

        return "UNKNOWN_DATE"

    if date > TEMPORAL_CUTOFF:

        return "AFTER_EVALUATION_PERIOD"

    return "ON_OR_BEFORE_CUTOFF"


def document_key(document):

    return (
        document.get("document_id"),
        document.get("set_id"),
        document.get("effective_time"),
    )


def evidence_fingerprint(value):

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ============================================================
# REGULATORY EVIDENCE STORE
# ============================================================

class RegulatoryEvidenceStore:

    def __init__(self):

        self.internal_store = EvidenceStore()

        self.raw_results = read_json(
            EVIDENCE_FILE
        )

        self.audit = read_json(
            AUDIT_FILE
        )

        self.comparison = read_json(
            COMPARISON_FILE
        )

        self.snapshot_sha256 = hashlib.sha256(
            EVIDENCE_FILE.read_bytes()
        ).hexdigest()

        self.packages = {}

        self.validate_snapshot()

        self.build_packages()

    # --------------------------------------------------------
    # SNAPSHOT VALIDATION
    # --------------------------------------------------------

    def validate_snapshot(self):

        require(
            isinstance(self.raw_results, list),
            "Invalid regulatory evidence snapshot.",
        )

        require(
            len(self.raw_results)
            == EXPECTED_CONTROLS,
            "Expected 103 regulatory packages.",
        )

        checks = self.audit.get(
            "validation_checks", {}
        )

        require(
            bool(checks)
            and all(
                value is True
                for value in checks.values()
            ),
            "Regulatory identity audit failed.",
        )

        require(
            self.audit.get(
                "identity_policy_version"
            ) == 2,
            "Unexpected identity policy version.",
        )

        require(
            self.comparison["v2"][
                "api_error_controls"
            ] == 0,
            "Unresolved API errors in snapshot.",
        )

        require(
            not contains_ground_truth(
                self.raw_results
            ),
            "Ground-truth leakage detected.",
        )

        controls = (
            self.internal_store.list_controls()
        )

        internal = {
            str(row["canonical_control_key"]): {
                "drug": str(row["omop_drug"]),
                "outcome": str(row["omop_outcome"]),
            }

            for _, row in controls.iterrows()
        }

        external_keys = [
            str(result["control_key"])

            for result in self.raw_results
        ]

        require(
            len(set(external_keys))
            == EXPECTED_CONTROLS,
            "Duplicate regulatory controls.",
        )

        require(
            set(external_keys) == set(internal),
            "Internal and external controls differ.",
        )

        for result in self.raw_results:

            key = str(result["control_key"])

            expected = internal[key]

            require(
                normalize(result["drug"])
                == normalize(expected["drug"]),
                f"Drug mismatch: {key}",
            )

            require(
                normalize(result["outcome"])
                == normalize(expected["outcome"]),
                f"Outcome mismatch: {key}",
            )

            require(
                result["status"]
                in ALLOWED_STATUSES,
                f"Unexpected retrieval status: {key}",
            )

            self.validate_result(result)

        print(
            "Regulatory snapshot alignment: PASS"
        )

        print(
            "V2 audit validation: PASS"
        )

    # --------------------------------------------------------
    # CONTROL-LEVEL VALIDATION
    # --------------------------------------------------------

    def validate_result(self, result):

        key = result["control_key"]

        status = result["status"]

        documents = result.get(
            "documents", []
        )

        excerpts = result.get(
            "evidence", []
        )

        require(
            result.get("documents_examined", 0)
            == len(documents),
            f"Document count mismatch: {key}",
        )

        require(
            result.get("evidence_count", 0)
            == len(excerpts),
            f"Excerpt count mismatch: {key}",
        )

        if status == "KEYWORD_EVIDENCE_FOUND":

            require(
                bool(documents) and bool(excerpts),
                f"Missing candidate evidence: {key}",
            )

        elif status == "NO_KEYWORD_MATCH":

            require(
                bool(documents) and not excerpts,
                f"Invalid no-keyword status: {key}",
            )

        else:

            require(
                not documents and not excerpts,
                f"Unexpected evidence: {key}",
            )

        document_index = {}

        for document in documents:

            identifier = document_key(
                document
            )

            require(
                all(identifier[:2]),
                f"Missing document identifier: {key}",
            )

            require(
                document.get(
                    "identity_policy_version"
                ) == 2,
                f"Invalid identity version: {key}",
            )

            require(
                bool(
                    document.get(
                        "identity_matches"
                    )
                ),
                f"Missing identity metadata: {key}",
            )

            require(
                document.get("daily_med_url")
                == (
                    "https://dailymed.nlm.nih.gov/"
                    "dailymed/drugInfo.cfm?setid="
                    + str(document["set_id"])
                ),
                f"Invalid DailyMed reference: {key}",
            )

            document_index[identifier] = document

        for excerpt in excerpts:

            identifier = document_key(
                excerpt
            )

            require(
                identifier in document_index,
                f"Unmatched excerpt document: {key}",
            )

            require(
                bool(excerpt.get("excerpt")),
                f"Empty excerpt: {key}",
            )

            require(
                bool(excerpt.get("section")),
                f"Missing label section: {key}",
            )

            require(
                excerpt.get("source")
                == "openFDA Drug Label API",
                f"Invalid evidence source: {key}",
            )

            require(
                excerpt.get("source_url")
                == result.get("source_url"),
                f"Source URL mismatch: {key}",
            )

            require(
                excerpt.get("daily_med_url")
                == document_index[
                    identifier
                ].get("daily_med_url"),
                f"Document URL mismatch: {key}",
            )

    # --------------------------------------------------------
    # EVIDENCE PRIORITIZATION
    # --------------------------------------------------------

    def select_display_excerpts(self, excerpts):

        ordered = sorted(
            excerpts,
            key=lambda item: (
                {
                    "ON_OR_BEFORE_CUTOFF": 0,
                    "AFTER_EVALUATION_PERIOD": 1,
                    "UNKNOWN_DATE": 2,
                }.get(
                    item["temporal_status"], 3
                ),

                SECTION_PRIORITY.get(
                    item["section"], 99
                ),

                item["citation_id"],
            ),
        )

        selected = []

        seen_text = set()

        for item in ordered:

            normalized_text = " ".join(
                item["excerpt"].lower().split()
            )

            if normalized_text in seen_text:
                continue

            selected.append(
                deepcopy(item)
            )

            seen_text.add(normalized_text)

            if len(selected) >= MAX_DISPLAY_EXCERPTS:
                break

        return selected

    # --------------------------------------------------------
    # PACKAGE CONSTRUCTION
    # --------------------------------------------------------

    def build_packages(self):

        for result in self.raw_results:

            key = str(
                result["control_key"]
            )

            documents = deepcopy(
                result.get("documents", [])
            )

            document_index = {}

            for document in documents:

                document["temporal_status"] = (
                    temporal_status(
                        document.get(
                            "effective_time"
                        )
                    )
                )

                document_index[
                    document_key(document)
                ] = document

            excerpts = []

            for position, raw in enumerate(
                result.get("evidence", []),
                start=1,
            ):

                item = deepcopy(raw)

                item["citation_id"] = (
                    f"REG-{key}-{position:04d}"
                )

                item["temporal_status"] = (
                    temporal_status(
                        item.get(
                            "effective_time"
                        )
                    )
                )

                document = document_index[
                    document_key(item)
                ]

                item["routes"] = deepcopy(
                    document.get("routes", [])
                )

                item["identity_matches"] = (
                    deepcopy(
                        document.get(
                            "identity_matches", []
                        )
                    )
                )

                item["clinical_relevance_review"] = (
                    "NOT_MANUALLY_ASSESSED"
                )

                excerpts.append(item)

            post_period = sum(
                item["temporal_status"]
                == "AFTER_EVALUATION_PERIOD"

                for item in excerpts
            )

            earlier_dated = sum(
                item["temporal_status"]
                == "ON_OR_BEFORE_CUTOFF"

                for item in excerpts
            )

            unknown_date = sum(
                item["temporal_status"]
                == "UNKNOWN_DATE"

                for item in excerpts
            )

            alias_documents = sum(
                any(
                    match.get("match_type")
                    == "CONTROLLED_ALIAS"

                    for match in document.get(
                        "identity_matches", []
                    )
                )

                for document in documents
            )

            status = result["status"]

            interpretation = {
                "KEYWORD_EVIDENCE_FOUND": (
                    "Candidate label passages were "
                    "retrieved. Clinical relevance "
                    "requires human assessment."
                ),

                "NO_KEYWORD_MATCH": (
                    "Ingredient-matched labels were "
                    "retrieved, but no predefined "
                    "outcome keywords were found."
                ),

                "IDENTITY_NOT_VERIFIED": (
                    "Regulatory evidence interpretation "
                    "is withheld because the drug "
                    "identity could not be verified "
                    "under the V2 policy."
                ),

                "NO_LABEL_FOUND": (
                    "No label was returned by the "
                    "configured retrieval query."
                ),
            }[status]

            package = {
                "control_key": key,

                "drug": result["drug"],

                "outcome": result["outcome"],

                "retrieval_version": 2,

                "identity_policy_version": 2,

                "retrieval_mode":
                    "VALIDATED_OFFLINE_SNAPSHOT",

                "retrieval_status": status,

                "retrieved_at":
                    result.get("retrieved_at"),

                "source":
                    "openFDA Drug Label API",

                "source_url":
                    result.get("source_url"),

                "documents_examined":
                    len(documents),

                "candidate_excerpt_count":
                    len(excerpts),

                "alias_document_count":
                    alias_documents,

                "label_available":
                    bool(documents),

                "candidate_evidence_available":
                    bool(excerpts),

                "earlier_dated_excerpt_count":
                    earlier_dated,

                "post_period_excerpt_count":
                    post_period,

                "unknown_date_excerpt_count":
                    unknown_date,

                "temporal_cutoff":
                    "2026-03-31",

                "documents": documents,

                "all_excerpts": excerpts,

                "display_excerpts":
                    self.select_display_excerpts(
                        excerpts
                    ),

                "interpretation":
                    interpretation,

                "retrieval_error":
                    result.get("error"),

                "snapshot_sha256":
                    self.snapshot_sha256,

                "snapshot_source": (
                    "results/agent/retrieval_v2/"
                    "external_label_evidence_all.json"
                ),

                "clinical_relevance_validated":
                    False,

                "causality_established":
                    False,

                "human_review_required":
                    True,

                "limitations": [
                    "Keyword matches are candidate "
                    "evidence, not clinical conclusions.",

                    "Missing evidence does not "
                    "establish drug safety.",

                    "Ingredient identity matching "
                    "does not establish formulation "
                    "or route equivalence.",

                    "Label effective dates do not "
                    "independently establish historical "
                    "availability.",

                    "Post-period evidence must not "
                    "be used to revise historical "
                    "model performance.",

                    "Displayed excerpts are selected "
                    "by deterministic rules, not "
                    "clinical relevance scoring.",

                    "The snapshot is not refreshed "
                    "during an investigation.",

                    "Human pharmacovigilance review "
                    "is mandatory.",
                ],
            }

            package["package_sha256"] = (
                evidence_fingerprint(package)
            )

            self.packages[key] = package

    # --------------------------------------------------------
    # PUBLIC METHODS
    # --------------------------------------------------------

    def get_regulatory_evidence(
        self,
        control_key,
    ):

        key = str(control_key).strip()

        if key not in self.packages:

            raise KeyError(
                f"Unsupported control: {key}"
            )

        return deepcopy(
            self.packages[key]
        )

    def list_control_keys(self):

        return sorted(
            self.packages.keys()
        )

    def get_summary(self):

        packages = list(
            self.packages.values()
        )

        return {
            "total_controls":
                len(packages),

            "retrieval_status_counts":
                dict(
                    Counter(
                        item["retrieval_status"]
                        for item in packages
                    )
                ),

            "controls_with_labels":
                sum(
                    item["label_available"]
                    for item in packages
                ),

            "controls_with_candidate_evidence":
                sum(
                    item[
                        "candidate_evidence_available"
                    ]
                    for item in packages
                ),

            "control_document_matches":
                sum(
                    item["documents_examined"]
                    for item in packages
                ),

            "total_candidate_excerpts":
                sum(
                    item[
                        "candidate_excerpt_count"
                    ]
                    for item in packages
                ),

            "earlier_dated_excerpts":
                sum(
                    item[
                        "earlier_dated_excerpt_count"
                    ]
                    for item in packages
                ),

            "post_period_excerpts":
                sum(
                    item[
                        "post_period_excerpt_count"
                    ]
                    for item in packages
                ),

            "unknown_date_excerpts":
                sum(
                    item[
                        "unknown_date_excerpt_count"
                    ]
                    for item in packages
                ),

            "controls_using_aliases":
                sum(
                    item["alias_document_count"] > 0
                    for item in packages
                ),

            "snapshot_sha256":
                self.snapshot_sha256,

            "api_calls": 0,

            "llm_calls": 0,

            "clinical_relevance_validated":
                False,

            "human_review_required":
                True,
        }


# ============================================================
# SHARED STORE INSTANCE
# ============================================================

@lru_cache(maxsize=1)
def get_regulatory_store():

    return RegulatoryEvidenceStore()


def retrieve_regulatory_evidence(control_key):

    return (
        get_regulatory_store()
        .get_regulatory_evidence(control_key)
    )


# ============================================================
# SMOKE TEST
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)

    print(
        "PHARMASIGNAL AI - EXPERIMENT 6C.8A"
    )

    print(
        "REGULATORY EVIDENCE STORE VALIDATION"
    )

    print("=" * 78)

    store = get_regulatory_store()

    summary = store.get_summary()

    checks = {
        "All 103 controls loaded":
            summary["total_controls"] == 103,

        "Label coverage reproduced":
            summary["controls_with_labels"] == 82,

        "Candidate evidence coverage reproduced":
            summary[
                "controls_with_candidate_evidence"
            ] == 56,

        "Document matches reproduced":
            summary[
                "control_document_matches"
            ] == 721,

        "Candidate excerpts reproduced":
            summary[
                "total_candidate_excerpts"
            ] == 2255,

        "Post-period excerpts reproduced":
            summary["post_period_excerpts"] == 624,

        "Earlier-dated excerpts reproduced":
            summary["earlier_dated_excerpts"] == 1631,

        "Controlled aliases reproduced":
            summary["controls_using_aliases"] == 10,

        "Unknown date excerpts":
            summary["unknown_date_excerpts"] == 0,

        "Retrieval status counts reproduced":
            summary["retrieval_status_counts"] == {
                "KEYWORD_EVIDENCE_FOUND": 56,
                "NO_KEYWORD_MATCH": 26,
                "IDENTITY_NOT_VERIFIED": 19,
                "NO_LABEL_FOUND": 2,
            },
    }

    all_citations = []

    for key in store.list_control_keys():

        package = (
            store.get_regulatory_evidence(key)
        )

        fingerprint = package.pop(
            "package_sha256"
        )

        require(
            evidence_fingerprint(package)
            == fingerprint,
            f"Package fingerprint mismatch: {key}",
        )

        require(
            not contains_ground_truth(package),
            f"Ground-truth leakage: {key}",
        )

        require(
            package["human_review_required"]
            is True,
            f"Human review missing: {key}",
        )

        require(
            package["causality_established"]
            is False,
            f"Unsupported causality: {key}",
        )

        require(
            len(package["display_excerpts"])
            <= MAX_DISPLAY_EXCERPTS,
            f"Display limit exceeded: {key}",
        )

        for item in package["all_excerpts"]:

            all_citations.append(
                item["citation_id"]
            )

    checks["Unique citation identifiers"] = (
        len(all_citations) == 2255
        and len(set(all_citations)) == 2255
    )

    checks["Package fingerprints verified"] = True

    checks["No ground-truth leakage"] = True

    checks["Mandatory human review"] = True

    checks["No causal conclusions"] = True

    try:

        store.get_regulatory_evidence(
            "INVALID_CONTROL"
        )

        checks[
            "Unsupported control rejected"
        ] = False

    except KeyError:

        checks[
            "Unsupported control rejected"
        ] = True

    # Representative control

    sample = store.get_regulatory_evidence(
        "1333357__500000301"
    )

    checks["Busulfan sample reproduced"] = (
        sample["documents_examined"] == 9
        and sample["candidate_excerpt_count"] == 32
    )

    summary["validation_checks"] = checks

    summary["validation_passed"] = (
        all(checks.values())
    )

    summary_path = (
        OUTPUT_DIR
        / "regulatory_store_summary.json"
    )

    sample_path = (
        OUTPUT_DIR
        / "sample_regulatory_package.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    sample_path.write_text(
        json.dumps(
            sample,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nREGULATORY STORE SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nBUSULFAN SAMPLE")

    print("Drug:", sample["drug"])

    print("Outcome:", sample["outcome"])

    print(
        "Status:",
        sample["retrieval_status"],
    )

    print(
        "Documents:",
        sample["documents_examined"],
    )

    print(
        "Candidate excerpts:",
        sample["candidate_excerpt_count"],
    )

    print(
        "Selected display excerpts:",
        len(sample["display_excerpts"]),
    )

    print("\nSaved:", summary_path)

    print("Saved:", sample_path)

    require(
        all(checks.values()),
        "Regulatory store validation failed.",
    )

    print("\nAPI calls: 0")

    print("LLM calls: 0")

    print("Original agent unchanged.")

    print("Original research results preserved.")

    print(
        "\nEXPERIMENT 6C.8A FINISHED"
    )


if __name__ == "__main__":
    main()
