
import re
import unicodedata


IDENTITY_POLICY_VERSION = 2


# Explicit, project-specific ingredient mappings.
# These are retrieval mappings, not clinical
# equivalence or therapeutic interchangeability claims.

APPROVED_ALIASES = {
    "AMLODIPINE": [
        "AMLODIPINE BESYLATE",
    ],
    "CASPOFUNGIN": [
        "CASPOFUNGIN ACETATE",
    ],
    "DICYCLOMINE": [
        "DICYCLOMINE HYDROCHLORIDE",
    ],
    "DILTIAZEM": [
        "DILTIAZEM HYDROCHLORIDE",
        "DILTIAZEM HCL",
    ],
    "KETOROLAC": [
        "KETOROLAC TROMETHAMINE",
    ],
    "NELFINAVIR": [
        "NELFINAVIR MESYLATE",
    ],
    "NORTRIPTYLINE": [
        "NORTRIPTYLINE HYDROCHLORIDE",
        "NORTRIPTYLINE HCL",
    ],
    "RIZATRIPTAN": [
        "RIZATRIPTAN BENZOATE",
    ],
    "TAMOXIFEN": [
        "TAMOXIFEN CITRATE",
    ],
}


UNRESOLVED_IDENTITIES = {
    "CLINDAMYCIN":
        "Multiple salt and route-specific formulations.",

    "FLUTICASONE":
        "Propionate and furoate formulations are distinct.",

    "VALPROATE":
        "Valproate sodium and divalproex require "
        "formulation-specific review.",

    "SODIUM PHOSPHATE MONOBASIC":
        "Multiple combination products and "
        "administration contexts.",
}


def normalize(value):

    value = unicodedata.normalize(
        "NFKC", str(value)
    ).upper()

    value = re.sub(
        r"[^A-Z0-9]+", " ", value
    )

    return " ".join(value.split())


def allowed_ingredient_names(drug):

    target = normalize(drug)

    if not target:
        return set()

    return {
        target,
        *APPROVED_ALIASES.get(target, []),
    }


def get_metadata_names(record, field):

    metadata = record.get("openfda", {})

    values = metadata.get(field, [])

    if isinstance(values, str):
        values = [values]

    return [
        str(value).strip()
        for value in values
        if str(value).strip()
    ]


def identity_hold_reason(drug):

    return UNRESOLVED_IDENTITIES.get(
        normalize(drug)
    )


def match_controlled_identity(drug, record):

    target = normalize(drug)

    if not target:
        return []

    if identity_hold_reason(drug):
        return []

    allowed = allowed_ingredient_names(drug)

    substances = get_metadata_names(
        record,
        "substance_name",
    )

    normalized_substances = {
        normalize(name)
        for name in substances
    }

    # Require one identifiable active substance.
    # Reject missing metadata and combination products.

    if len(normalized_substances) != 1:
        return []

    if not normalized_substances.issubset(
        allowed
    ):
        return []

    # Require compatible generic-name metadata.
    # Do not accept brand-name matching alone.

    generic_names = get_metadata_names(
        record,
        "generic_name",
    )

    normalized_generics = {
        normalize(name)
        for name in generic_names
    }

    if not normalized_generics:
        return []

    if not normalized_generics.issubset(
        allowed
    ):
        return []

    matches = []

    for field in [
        "generic_name",
        "substance_name",
    ]:

        for name in get_metadata_names(
            record, field
        ):

            normalized_name = normalize(name)

            if normalized_name not in allowed:
                continue

            matches.append({
                "field": field,
                "name": name,
                "match_type": (
                    "EXACT_INGREDIENT"
                    if normalized_name == target
                    else "CONTROLLED_ALIAS"
                ),
                "original_drug": drug,
                "identity_policy_version":
                    IDENTITY_POLICY_VERSION,
            })

    return matches


def build_search_query(drug):

    names = sorted(
        allowed_ingredient_names(drug)
    )

    clauses = []

    for name in names:

        for field in [
            "generic_name",
            "substance_name",
        ]:

            clauses.append(
                f'openfda.{field}:"{name}"'
            )

    return " OR ".join(clauses)
