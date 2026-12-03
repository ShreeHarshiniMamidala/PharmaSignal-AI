
import json
from pathlib import Path

from src.agents.drug_identity import (
    match_controlled_identity,
)


ROOT = Path(__file__).resolve().parents[2]


def make_record(
    generic,
    substances,
    brand=None,
):

    return {
        "openfda": {
            "generic_name": [generic],
            "substance_name": substances,
            "brand_name": [brand or generic],
        }
    }


def main():

    tests = [

        (
            "Exact Busulfan identity",
            "Busulfan",
            make_record(
                "BUSULFAN",
                ["BUSULFAN"],
            ),
            True,
        ),

        (
            "Amlodipine salt mapping",
            "Amlodipine",
            make_record(
                "AMLODIPINE BESYLATE",
                ["AMLODIPINE BESYLATE"],
            ),
            True,
        ),

        (
            "Caspofungin salt mapping",
            "Caspofungin",
            make_record(
                "CASPOFUNGIN ACETATE",
                ["CASPOFUNGIN ACETATE"],
            ),
            True,
        ),

        (
            "Dicyclomine salt mapping",
            "Dicyclomine",
            make_record(
                "DICYCLOMINE HYDROCHLORIDE",
                ["DICYCLOMINE HYDROCHLORIDE"],
            ),
            True,
        ),

        (
            "Diltiazem HCL mapping",
            "Diltiazem",
            make_record(
                "DILTIAZEM HYDROCHLORIDE",
                ["DILTIAZEM HCL"],
            ),
            True,
        ),

        (
            "Ketorolac salt mapping",
            "Ketorolac",
            make_record(
                "KETOROLAC TROMETHAMINE",
                ["KETOROLAC TROMETHAMINE"],
            ),
            True,
        ),

        (
            "Nelfinavir salt mapping",
            "Nelfinavir",
            make_record(
                "NELFINAVIR MESYLATE",
                ["NELFINAVIR MESYLATE"],
            ),
            True,
        ),

        (
            "Nortriptyline HCL mapping",
            "Nortriptyline",
            make_record(
                "NORTRIPTYLINE HCL",
                ["NORTRIPTYLINE HYDROCHLORIDE"],
            ),
            True,
        ),

        (
            "Rizatriptan salt mapping",
            "Rizatriptan",
            make_record(
                "RIZATRIPTAN",
                ["RIZATRIPTAN BENZOATE"],
            ),
            True,
        ),

        (
            "Tamoxifen salt mapping",
            "Tamoxifen",
            make_record(
                "TAMOXIFEN CITRATE",
                ["TAMOXIFEN CITRATE"],
            ),
            True,
        ),

        (
            "Reject amlodipine combination",
            "Amlodipine",
            make_record(
                "AMLODIPINE AND ATORVASTATIN",
                [
                    "AMLODIPINE BESYLATE",
                    "ATORVASTATIN CALCIUM",
                ],
            ),
            False,
        ),

        (
            "Reject ketorolac combination",
            "Ketorolac",
            make_record(
                "PHENYLEPHRINE AND KETOROLAC",
                [
                    "KETOROLAC",
                    "PHENYLEPHRINE",
                ],
            ),
            False,
        ),

        (
            "Reject unrelated ingredient",
            "Busulfan",
            make_record(
                "TAMOXIFEN CITRATE",
                ["TAMOXIFEN CITRATE"],
            ),
            False,
        ),

        (
            "Reject brand-only match",
            "Busulfan",
            make_record(
                "UNKNOWN INGREDIENT",
                ["UNKNOWN INGREDIENT"],
                brand="BUSULFAN",
            ),
            False,
        ),

        (
            "Reject missing substance metadata",
            "Busulfan",
            make_record(
                "BUSULFAN",
                [],
            ),
            False,
        ),

        (
            "Reject missing generic metadata",
            "Busulfan",
            {
                "openfda": {
                    "substance_name": ["BUSULFAN"]
                }
            },
            False,
        ),

        (
            "Hold fluticasone propionate",
            "Fluticasone",
            make_record(
                "FLUTICASONE PROPIONATE",
                ["FLUTICASONE PROPIONATE"],
            ),
            False,
        ),

        (
            "Hold fluticasone furoate",
            "Fluticasone",
            make_record(
                "FLUTICASONE FUROATE",
                ["FLUTICASONE FUROATE"],
            ),
            False,
        ),

        (
            "Hold clindamycin formulation",
            "Clindamycin",
            make_record(
                "CLINDAMYCIN PHOSPHATE",
                ["CLINDAMYCIN PHOSPHATE"],
            ),
            False,
        ),

        (
            "Hold valproate formulation",
            "Valproate",
            make_record(
                "DIVALPROEX SODIUM",
                ["VALPROATE SODIUM"],
            ),
            False,
        ),

        (
            "Hold sodium phosphate identity",
            "Sodium Phosphate, Monobasic",
            make_record(
                "SODIUM PHOSPHATES",
                [
                    "SODIUM PHOSPHATE MONOBASIC",
                    "SODIUM PHOSPHATE DIBASIC",
                ],
            ),
            False,
        ),
    ]

    results = []

    for name, drug, record, expected in tests:

        matches = match_controlled_identity(
            drug,
            record,
        )

        actual = bool(matches)

        passed = actual == expected

        results.append({
            "test": name,
            "drug": drug,
            "expected_acceptance": expected,
            "actual_acceptance": actual,
            "passed": passed,
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    passed_count = sum(
        row["passed"]
        for row in results
    )

    output = (
        ROOT / "results" / "agent" / "tables"
        / "identity_policy_tests.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            results,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nTotal tests:", len(results))
    print("Passed:", passed_count)
    print("Failed:", len(results) - passed_count)
    print("API calls: 0")
    print("LLM calls: 0")
    print("Saved:", output)

    if passed_count != len(results):

        raise RuntimeError(
            "Identity policy validation failed."
        )

    print("\nIDENTITY POLICY VALIDATION FINISHED")


if __name__ == "__main__":
    main()
