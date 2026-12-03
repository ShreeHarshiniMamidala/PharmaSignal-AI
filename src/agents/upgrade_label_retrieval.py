
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "results" / "agent" / "baseline_v1"
    / "label_retrieval_v1.py"
)

DESTINATION = (
    ROOT / "src" / "agents"
    / "label_retrieval_v2.py"
)


def replace_once(text, old, new):

    count = text.count(old)

    if count != 1:

        raise RuntimeError(
            f"Expected exactly one match, "
            f"found {count}: {old[:100]}"
        )

    return text.replace(old, new, 1)


def replace_function(text, name, replacement):

    tree = ast.parse(text)

    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    if len(functions) != 1:

        raise RuntimeError(
            f"Cannot uniquely locate {name}"
        )

    node = functions[0]

    lines = text.splitlines(keepends=True)

    return "".join(
        lines[:node.lineno - 1]
        + [replacement.strip() + "\n"]
        + lines[node.end_lineno:]
    )


def main():

    if not SOURCE.exists():

        raise FileNotFoundError(SOURCE)

    text = SOURCE.read_text(
        encoding="utf-8-sig"
    )

    text = replace_once(
        text,
        "import requests",
        """import requests

from src.agents.drug_identity import (
    APPROVED_ALIASES,
    allowed_ingredient_names,
    identity_hold_reason,
    match_controlled_identity,
    build_search_query,
)""",
    )

    text = replace_once(
        text,
        'ROOT / "results" / "agent" / "cache" / "openfda"',
        'ROOT / "results" / "agent" / "cache" / "openfda_v2"',
    )

    text = replace_once(
        text,
        "CACHE_VERSION = 1",
        "CACHE_VERSION = 2",
    )

    text = replace_once(
        text,
        "MAX_RECORDS = 10",
        "MAX_RECORDS = 10\nALIAS_MAX_RECORDS = 25",
    )

    text = replace_function(
        text,
        "match_drug_identity",
        """
def match_drug_identity(drug, record):

    return match_controlled_identity(
        drug, record
    )
""",
    )

    old_query = """    query_drug = normalize(drug)

    search = (
        f'openfda.generic_name:"{query_drug}" OR '
        f'openfda.brand_name:"{query_drug}" OR '
        f'openfda.substance_name:"{query_drug}"'
    )

    params = {
        "search": search,
        "limit": MAX_RECORDS,
    }"""

    new_query = """    query_drug = normalize(drug)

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
    }"""

    text = replace_once(
        text,
        old_query,
        new_query,
    )

    text = replace_once(
        text,
        '''            "manufacturer_names": metadata.get(''',
        '''            "substance_names": metadata.get(
                "substance_name", []
            ),
            "routes": metadata.get(
                "route", []
            ),
            "identity_policy_version": 2,
            "manufacturer_names": metadata.get(''',
    )

    text = replace_once(
        text,
        '''            "Exact name matching does not establish "
            "formulation or route equivalence.",''',
        '''            "Controlled ingredient matching does not "
            "establish formulation or route equivalence.",

            "Combination products and missing ingredient "
            "metadata are excluded by the identity policy.",''',
    )

    text = replace_once(
        text,
        '"sample_external_label_evidence.json"',
        '"sample_external_label_evidence_v2.json"',
    )

    text = replace_once(
        text,
        'print("EXTERNAL DRUG LABEL RETRIEVAL")',
        'print("EXTERNAL DRUG LABEL RETRIEVAL V2")',
    )

    # Validate Python syntax before saving.

    compile(
        text,
        str(DESTINATION),
        "exec",
    )

    DESTINATION.write_text(
        text,
        encoding="utf-8",
    )

    print("Retrieval V2 generated successfully.")
    print("Saved:", DESTINATION)
    print("Python syntax validation: PASS")
    print("Original V1 module unchanged.")
    print("Original V1 cache unchanged.")


if __name__ == "__main__":
    main()
