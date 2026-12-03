
import argparse
import json
from pathlib import Path

from .graph import run_investigation

from .tools import search_controls


ROOT = Path(__file__).resolve().parents[2]

REPORTS = ROOT / "results" / "agent" / "reports"


def main():

    parser = argparse.ArgumentParser(
        description="PharmaSignal AI Safety Review"
    )

    parser.add_argument(
        "--control-key",
        default="1333357__500000301",
    )

    parser.add_argument(
        "--drug",
        default=None,
    )

    parser.add_argument(
        "--outcome",
        default=None,
    )

    args = parser.parse_args()

    control_key = args.control_key

    if args.drug or args.outcome:

        matches = search_controls(
            drug=args.drug or "",
            outcome=args.outcome or "",
        )

        if len(matches) != 1:

            print(
                "Select exactly one evaluated control."
            )

            print(
                json.dumps(matches, indent=2)
            )

            return

        control_key = matches[0][
            "canonical_control_key"
        ]

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6B")
    print("DETERMINISTIC INVESTIGATION WORKFLOW")
    print("=" * 78)

    result = run_investigation(
        control_key
    )

    print("\nExecution trace:")

    for node in result["execution_trace"]:

        print(f"  -> {node}")

    print("\nStatus:", result["status"])

    print(
        "Verification:",
        result.get("verification_passed"),
    )

    if result["status"] == "ABSTAINED":

        print(result["report_markdown"])

        return

    if not result.get("verification_passed"):

        print(
            "Report verification failed:",
            result.get("verification_errors"),
        )

        raise RuntimeError(
            "Unverified report withheld."
        )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        REPORTS / f"{control_key}_review.json"
    )

    md_path = (
        REPORTS / f"{control_key}_review.md"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            allow_nan=False,
        )

    md_path.write_text(
        result["report_markdown"],
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print(result["report_markdown"])
    print("=" * 78)

    print("\nSaved JSON:", json_path)
    print("Saved report:", md_path)

    print("\nLLM calls: 0")
    print("External API calls: 0")
    print("Human review required: True")


if __name__ == "__main__":
    main()
