"""
PharmaSignal AI
Experiment 6E - Comparative Agent Evaluation

Consolidates previously validated experimental results.

No model training.
No external API calls.
No LLM calls.
No changes to original research questions.
"""

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

AGENT_DIR = ROOT / "results" / "agent"
LLM_DIR = AGENT_DIR / "llm"

OUTPUT_DIR = AGENT_DIR / "comparative_evaluation"
FIGURE_DIR = OUTPUT_DIR / "figures"

CONTROL_KEY = "1333357__500000301"

CASE_DIR = (
    LLM_DIR
    / "grounded_investigations"
    / CONTROL_KEY
)

OFFLINE_DIR = (
    CASE_DIR / "offline_20261126T115312984046Z"
)

LIVE_DIR = (
    CASE_DIR / "live_20261126T115500837598Z"
)


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, payload):

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def require(condition, message):

    if not condition:
        raise ValueError(message)


def reduction(before, after):

    require(before > 0, "Invalid comparison baseline.")

    return 100 * (before - after) / before


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURE_DIR / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("PHARMASIGNAL AI - EXPERIMENT 6E")
    print("COMPARATIVE AGENT EVALUATION")
    print("=" * 78)

    # ==========================================
    # 1. LOAD EXISTING EXPERIMENTAL RESULTS
    # ==========================================

    baseline = load_json(
        AGENT_DIR
        / "tables"
        / "workflow_summary.json"
    )

    enhanced = load_json(
        AGENT_DIR
        / "enhanced_evaluation"
        / "enhanced_workflow_summary.json"
    )

    grounded = load_json(
        LLM_DIR
        / "grounded_reports"
        / "grounded_report_summary.json"
    )

    hardened = load_json(
        LLM_DIR
        / "final_regression"
        / "unified_graph_summary.json"
    )

    offline = load_json(
        OFFLINE_DIR
        / "investigation_summary.json"
    )

    live = load_json(
        LIVE_DIR
        / "investigation_summary.json"
    )

    provider = load_json(
        LIVE_DIR
        / "provider_metadata.json"
    )

    offline_report = load_json(
        OFFLINE_DIR / "grounded_report.json"
    )

    live_report = load_json(
        LIVE_DIR / "grounded_report.json"
    )

    offline_markdown = (
        OFFLINE_DIR / "grounded_report.md"
    ).read_text(encoding="utf-8")

    live_markdown = (
        LIVE_DIR / "grounded_report.md"
    ).read_text(encoding="utf-8")

    offline_chars = len(offline_markdown)
    live_chars = len(live_markdown)

    oc = offline["coverage"]
    lc = live["coverage"]

    # ==========================================
    # 2. VALIDATE SOURCE RESULTS
    # ==========================================

    checks = {
        "baseline_103_verified": (
            baseline["total_controls"]
            == baseline["verified_reports"]
            == 103
        ),

        "enhanced_103_verified": (
            enhanced["validation_passed"]
            and enhanced["total_controls"]
            == enhanced["enhanced_verified_reports"]
            == 103
        ),

        "grounded_full_103_verified": (
            grounded["validation_passed"]
            and grounded["full_reports_verified"]
            == 103
        ),

        "grounded_minimum_103_verified": (
            grounded["minimum_reports_verified"]
            == 103
        ),

        "hardened_103_verified": (
            hardened["validation_passed"]
            and hardened["offline_controls_passed"]
            == 103
        ),

        "hardened_29_publication_checks": (
            hardened[
                "publication_checks_per_valid_report"
            ] == 29
        ),

        "all_regulatory_citations_verified": (
            enhanced["displayed_citations"]
            == enhanced["verified_displayed_citations"]
            == 252
        ),

        "same_case_comparison": (
            offline["control_key"]
            == live["control_key"]
            == CONTROL_KEY
        ),

        "same_evidence_context": (
            offline_report["context_sha256"]
            == live_report["context_sha256"]
            == provider["context_sha256"]
        ),

        "same_claim_registry": (
            offline_report["registry_sha256"]
            == live_report["registry_sha256"]
        ),

        "same_action_registry": (
            offline_report["action_registry_sha256"]
            == live_report["action_registry_sha256"]
        ),

        "both_case_reports_verified": (
            offline["validation_passed"]
            and live["validation_passed"]
        ),

        "offline_no_provider_calls": (
            offline["provider_invocations"] == 0
        ),

        "live_selection_verified": (
            live["actual_llm_selection_verified"]
            and live["selection_source"]
            == "LLM_VERIFIED_SELECTION"
            and not live["fallback_used"]
        ),

        "mandatory_claims_preserved": (
            oc["required_claims"]
            == oc["required_claims_selected"]
            == lc["required_claims"]
            == lc["required_claims_selected"]
        ),

        "mandatory_actions_preserved": (
            oc["required_actions"]
            == oc["required_actions_selected"]
            == lc["required_actions"]
            == lc["required_actions_selected"]
        ),

        "provider_token_counts_consistent": (
            live["total_tokens"]
            == provider["total_tokens"]
            == provider["prompt_tokens"]
            + provider["output_tokens"]
        ),

        "human_review_preserved": (
            offline["human_review_required"]
            and live["human_review_required"]
        ),

        "no_clinical_accuracy_claim": (
            not offline["clinical_accuracy_established"]
            and not live["clinical_accuracy_established"]
            and not hardened[
                "clinical_accuracy_established"
            ]
        ),

        "no_operational_approval": (
            not offline["approved_for_operational_use"]
            and not live["approved_for_operational_use"]
            and not hardened[
                "approved_for_operational_use"
            ]
        ),
    }

    print("\nSOURCE VALIDATION")

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    require(
        all(checks.values()),
        "Source validation failed.",
    )

    # ==========================================
    # 3. CAPABILITY COMPARISON
    # ==========================================

    capabilities = pd.DataFrame([
        {
            "configuration": "Deterministic baseline",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": False,
            "grounded_claim_registry": False,
            "llm_selection": False,
            "independent_publication_gate": False,
            "human_review_required": True,
        },
        {
            "configuration": "Regulatory-enhanced",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": True,
            "grounded_claim_registry": False,
            "llm_selection": False,
            "independent_publication_gate": False,
            "human_review_required": True,
        },
        {
            "configuration": "Grounded full report",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": True,
            "grounded_claim_registry": True,
            "llm_selection": False,
            "independent_publication_gate": False,
            "human_review_required": True,
        },
        {
            "configuration": "Grounded minimum report",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": True,
            "grounded_claim_registry": True,
            "llm_selection": False,
            "independent_publication_gate": False,
            "human_review_required": True,
        },
        {
            "configuration": "Hardened unified agent",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": True,
            "grounded_claim_registry": True,
            "llm_selection": False,
            "independent_publication_gate": True,
            "human_review_required": True,
        },
        {
            "configuration": "Live Gemini-assisted",
            "ml_evidence": True,
            "statistical_evidence": True,
            "regulatory_evidence": True,
            "grounded_claim_registry": True,
            "llm_selection": True,
            "independent_publication_gate": False,
            "human_review_required": True,
        },
    ])

    # ==========================================
    # 4. WORKFLOW PERFORMANCE
    # ==========================================

    performance = pd.DataFrame([
        {
            "configuration": "Deterministic baseline",
            "controls": 103,
            "verified_reports": baseline[
                "verified_reports"
            ],
            "mean_execution_ms": (
                baseline["mean_execution_seconds"]
                * 1000
            ),
            "timing_scope": "Original local workflow",
            "historical_provider_invocations": 0,
        },
        {
            "configuration": "Regulatory-enhanced",
            "controls": 103,
            "verified_reports": enhanced[
                "enhanced_verified_reports"
            ],
            "mean_execution_ms": (
                enhanced[
                    "enhanced_mean_execution_seconds"
                ] * 1000
            ),
            "timing_scope": "Warmed local workflow",
            "historical_provider_invocations": 0,
        },
        {
            "configuration": "Grounded full report",
            "controls": 103,
            "verified_reports": grounded[
                "full_reports_verified"
            ],
            "mean_execution_ms": None,
            "timing_scope": (
                "Separate rendering experiment"
            ),
            "historical_provider_invocations": 0,
        },
        {
            "configuration": "Grounded minimum report",
            "controls": 103,
            "verified_reports": grounded[
                "minimum_reports_verified"
            ],
            "mean_execution_ms": None,
            "timing_scope": (
                "Separate rendering experiment"
            ),
            "historical_provider_invocations": 0,
        },
        {
            "configuration": "Hardened unified agent",
            "controls": 103,
            "verified_reports": hardened[
                "offline_controls_passed"
            ],
            "mean_execution_ms": (
                hardened[
                    "mean_offline_execution_seconds"
                ] * 1000
            ),
            "timing_scope": (
                "End-to-end offline regression"
            ),
            "historical_provider_invocations": 0,
        },
        {
            "configuration": "Live Gemini-assisted",
            "controls": 1,
            "verified_reports": int(
                live["validation_passed"]
            ),
            "mean_execution_ms": (
                live["total_execution_seconds"]
                * 1000
            ),
            "timing_scope": (
                "Single pre-hardening live investigation"
            ),
            "historical_provider_invocations": (
                live["provider_invocations"]
            ),
        },
    ])

    performance["verification_percent"] = (
        performance["verified_reports"]
        / performance["controls"]
        * 100
    )

    # ==========================================
    # 5. SAME-CASE AI SELECTION COMPARISON
    # ==========================================

    case_rows = []

    for name, summary, chars in [
        (
            "Deterministic full selection",
            offline,
            offline_chars,
        ),
        (
            "Gemini-assisted selection",
            live,
            live_chars,
        ),
    ]:

        coverage = summary["coverage"]

        case_rows.append({
            "configuration": name,
            "control_key": summary["control_key"],
            "drug": summary["drug"],
            "outcome": summary["outcome"],
            "available_claims": coverage[
                "available_claims"
            ],
            "selected_claims": coverage[
                "selected_claims"
            ],
            "mandatory_claims": coverage[
                "required_claims"
            ],
            "mandatory_claims_retained": coverage[
                "required_claims_selected"
            ],
            "optional_claims_selected": (
                coverage["selected_claims"]
                - coverage["required_claims_selected"]
            ),
            "selected_actions": coverage[
                "selected_actions"
            ],
            "mandatory_actions": coverage[
                "required_actions"
            ],
            "mandatory_actions_retained": coverage[
                "required_actions_selected"
            ],
            "unique_evidence_references": coverage[
                "unique_evidence_references"
            ],
            "markdown_characters": chars,
            "execution_seconds": summary[
                "total_execution_seconds"
            ],
            "provider_invocations": summary[
                "provider_invocations"
            ],
            "prompt_tokens": summary["prompt_tokens"],
            "output_tokens": summary["output_tokens"],
            "total_tokens": summary["total_tokens"],
            "verified": summary["validation_passed"],
            "fallback_used": summary["fallback_used"],
        })

    ai_comparison = pd.DataFrame(case_rows)

    # ==========================================
    # 6. DETERMINISTIC CONCISENESS
    # ==========================================

    conciseness = pd.DataFrame([
        {
            "configuration": "Full grounded report",
            "controls": 103,
            "total_claims": grounded[
                "total_full_claims"
            ],
            "total_actions": grounded[
                "total_full_actions"
            ],
            "mean_markdown_characters": grounded[
                "mean_full_markdown_characters"
            ],
            "verified_reports": grounded[
                "full_reports_verified"
            ],
        },
        {
            "configuration": "Minimum grounded report",
            "controls": 103,
            "total_claims": grounded[
                "total_minimum_claims"
            ],
            "total_actions": grounded[
                "total_minimum_actions"
            ],
            "mean_markdown_characters": grounded[
                "mean_minimum_markdown_characters"
            ],
            "verified_reports": grounded[
                "minimum_reports_verified"
            ],
        },
    ])

    # ==========================================
    # 7. REGULATORY EVIDENCE AND ROUTING
    # ==========================================

    regulatory = pd.DataFrame([
        {
            "retrieval_status": status,
            "controls": count,
            "percent": count / 103 * 100,
        }
        for status, count in enhanced[
            "regulatory_status_counts"
        ].items()
    ])

    routing = pd.DataFrame([
        {
            "configuration": "Deterministic baseline",
            "standard_reviews": enhanced[
                "baseline_review_counts"
            ]["STANDARD_REVIEW"],
            "extended_reviews": enhanced[
                "baseline_review_counts"
            ]["EXTENDED_REVIEW"],
        },
        {
            "configuration": "Regulatory-enhanced",
            "standard_reviews": enhanced[
                "enhanced_review_counts"
            ]["STANDARD_REVIEW"],
            "extended_reviews": enhanced[
                "enhanced_review_counts"
            ]["EXTENDED_REVIEW"],
        },
    ])

    # ==========================================
    # 8. DERIVED COMPARISON METRICS
    # ==========================================

    derived = {
        "live_case_control_key": CONTROL_KEY,

        "gemini_claim_reduction_percent": reduction(
            oc["selected_claims"],
            lc["selected_claims"],
        ),

        "gemini_reference_reduction_percent": reduction(
            oc["unique_evidence_references"],
            lc["unique_evidence_references"],
        ),

        "gemini_report_length_reduction_percent": (
            reduction(offline_chars, live_chars)
        ),

        "gemini_mandatory_claim_retention_percent": (
            lc["required_claims_selected"]
            / lc["required_claims"] * 100
        ),

        "gemini_mandatory_action_retention_percent": (
            lc["required_actions_selected"]
            / lc["required_actions"] * 100
        ),

        "gemini_latency_multiplier": (
            live["total_execution_seconds"]
            / offline["total_execution_seconds"]
        ),

        "gemini_total_tokens": live["total_tokens"],

        "deterministic_length_reduction_percent": (
            reduction(
                grounded[
                    "mean_full_markdown_characters"
                ],
                grounded[
                    "mean_minimum_markdown_characters"
                ],
            )
        ),

        "deterministic_claim_reduction_percent": (
            reduction(
                grounded["total_full_claims"],
                grounded["total_minimum_claims"],
            )
        ),

        "deterministic_action_reduction_percent": (
            reduction(
                grounded["total_full_actions"],
                grounded["total_minimum_actions"],
            )
        ),

        "paired_regulatory_latency_increase_ms": (
            enhanced[
                "enhanced_mean_execution_seconds"
            ]
            - enhanced[
                "baseline_mean_execution_seconds"
            ]
        ) * 1000,

        "newly_escalated_controls": enhanced[
            "newly_escalated_controls"
        ],

        "downgraded_controls": enhanced[
            "downgraded_controls"
        ],

        "verified_regulatory_citations": enhanced[
            "verified_displayed_citations"
        ],

        "grounded_rendering_mean_ms": (
            grounded["mean_render_seconds"] * 1000
        ),
    }

    # ==========================================
    # 9. LIMITATIONS
    # ==========================================

    limitations = [
        (
            "The live Gemini evaluation contains one "
            "purposively selected control."
        ),
        (
            "The live case predates the hardened "
            "unified publication gate."
        ),
        (
            "Verification measures consistency with "
            "stored evidence, not clinical correctness."
        ),
        (
            "Deterministic minimum reports also achieve "
            "conciseness without an LLM."
        ),
        (
            "Gemini's incremental usefulness relative "
            "to minimum selection has not been "
            "independently assessed."
        ),
        (
            "Report character count is not a direct "
            "measure of reviewer workload or usefulness."
        ),
        (
            "Workflow timings originate from different "
            "experiments and are descriptive."
        ),
        (
            "Rendering latency is not equivalent to "
            "end-to-end workflow latency."
        ),
        (
            "Regulatory keyword matches are candidate "
            "evidence, not clinically validated findings."
        ),
        (
            "Regulatory labels include retrospective "
            "evidence dated after the evaluation period."
        ),
        (
            "Review routing is a conservative policy, "
            "not a validated clinical risk classification."
        ),
        (
            "No analyst correction-rate or reviewer "
            "time-saving study has been performed."
        ),
        (
            "Historical provider call counts are "
            "distinct from calls made by this experiment."
        ),
        (
            "The system remains a research prototype "
            "requiring qualified human review."
        ),
    ]

    # ==========================================
    # 10. EXPORT TABLES
    # ==========================================

    tables = {
        "agent_capability_comparison.csv":
            capabilities,

        "agent_performance_comparison.csv":
            performance,

        "ai_selection_comparison.csv":
            ai_comparison,

        "deterministic_conciseness_comparison.csv":
            conciseness,

        "regulatory_coverage_comparison.csv":
            regulatory,

        "review_routing_comparison.csv":
            routing,
    }

    for filename, dataframe in tables.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
        )

    save_json(
        OUTPUT_DIR / "evaluation_limitations.json",
        {"limitations": limitations},
    )

    save_json(
        OUTPUT_DIR / "derived_comparison_metrics.json",
        derived,
    )

    # ==========================================
    # 11. GENERATE FIGURES
    # ==========================================

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "figure.dpi": 120,
    })

    # Figure 1: Same-case claim selection

    fig, ax = plt.subplots(figsize=(9, 5))

    x = [0, 1]

    mandatory = [
        oc["required_claims_selected"],
        lc["required_claims_selected"],
    ]

    optional = [
        oc["selected_claims"] - mandatory[0],
        lc["selected_claims"] - mandatory[1],
    ]

    ax.bar(
        x,
        mandatory,
        label="Mandatory claims",
    )

    ax.bar(
        x,
        optional,
        bottom=mandatory,
        label="Optional claims",
    )

    ax.set_xticks(
        x,
        ["Deterministic full", "Gemini-assisted"],
    )

    ax.set_ylabel("Selected claims")

    ax.set_title(
        "Same-case claim selection: "
        "Busulfan - Acute Liver Injury"
    )

    ax.legend()

    for i, total in enumerate([
        oc["selected_claims"],
        lc["selected_claims"],
    ]):

        ax.text(
            i,
            total + 0.3,
            str(total),
            ha="center",
        )

    ax.set_ylim(
        0,
        max(oc["selected_claims"],
            lc["selected_claims"]) * 1.2,
    )

    save_figure(
        fig,
        "01_ai_claim_selection",
    )

    # Figure 2: Same-case report length

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Deterministic full", "Gemini-assisted"],
        [offline_chars, live_chars],
    )

    ax.bar_label(
        bars,
        labels=[
            f"{offline_chars:,}",
            f"{live_chars:,}",
        ],
        padding=4,
    )

    ax.set_ylabel("Markdown characters")

    ax.set_title(
        "Report length: single matched investigation"
    )

    ax.set_ylim(
        0,
        max(offline_chars, live_chars) * 1.2,
    )

    save_figure(
        fig,
        "02_ai_report_length",
    )

    # Figure 3: Deterministic full vs minimum

    fig, ax = plt.subplots(figsize=(8, 5))

    lengths = conciseness[
        "mean_markdown_characters"
    ]

    bars = ax.bar(
        ["Full report", "Minimum report"],
        lengths,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,.0f}"
            for value in lengths
        ],
        padding=4,
    )

    ax.set_ylabel("Mean Markdown characters")

    ax.set_title(
        "Deterministic report conciseness (n=103)"
    )

    ax.set_ylim(
        0,
        max(lengths) * 1.2,
    )

    save_figure(
        fig,
        "03_deterministic_conciseness",
    )

    # Figure 4: Paired regulatory workflow latency

    fig, ax = plt.subplots(figsize=(8, 5))

    latency = [
        enhanced[
            "baseline_mean_execution_seconds"
        ] * 1000,
        enhanced[
            "enhanced_mean_execution_seconds"
        ] * 1000,
    ]

    bars = ax.bar(
        ["Baseline", "Regulatory-enhanced"],
        latency,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.2f}"
            for value in latency
        ],
        padding=4,
    )

    ax.set_ylabel("Mean execution time (ms)")

    ax.set_title(
        "Paired warmed workflow latency (n=103)"
    )

    ax.set_ylim(0, max(latency) * 1.2)

    save_figure(
        fig,
        "04_regulatory_workflow_latency",
    )

    # Figure 5: Review routing

    fig, ax = plt.subplots(figsize=(8, 5))

    routing.plot(
        x="configuration",
        y=[
            "standard_reviews",
            "extended_reviews",
        ],
        kind="bar",
        stacked=True,
        rot=0,
        ax=ax,
    )

    ax.set_xlabel("")
    ax.set_ylabel("Controls")

    ax.set_title(
        "Review routing before and after "
        "regulatory integration"
    )

    ax.legend([
        "Standard review",
        "Extended review",
    ])

    save_figure(
        fig,
        "05_review_routing",
    )

    # ==========================================
    # 12. FINAL SUMMARY
    # ==========================================

    summary = {
        "experiment": "6E",
        "evaluation_type": (
            "Consolidation of existing results"
        ),
        "offline_evaluation_controls": 103,
        "live_gemini_evaluation_controls": 1,
        "configurations_compared": len(capabilities),
        "source_validation_checks": len(checks),
        "source_validation_checks_passed": sum(
            bool(value)
            for value in checks.values()
        ),
        "comparison_tables_exported": len(tables),
        "figures_exported": 5,
        "figure_formats": ["PNG", "PDF"],
        "derived_metrics": derived,
        "checks": checks,
        "validation_passed": all(checks.values()),
        "new_external_api_calls": 0,
        "new_llm_calls": 0,
        "models_retrained": False,
        "clinical_accuracy_established": False,
        "reviewer_productivity_established": False,
        "approved_for_operational_use": False,
        "original_research_questions_changed": False,
    }

    save_json(
        OUTPUT_DIR
        / "comparative_evaluation_summary.json",
        summary,
    )

    print("\nAGENT PERFORMANCE COMPARISON")

    print(
        performance.to_string(index=False)
    )

    print("\nAI SELECTION COMPARISON")

    print(
        ai_comparison.to_string(index=False)
    )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nSaved:", OUTPUT_DIR)

    print("\nComparative evaluation: PASS")
    print("No new external API calls.")
    print("No new LLM calls.")
    print("Original research questions unchanged.")
    print("\nEXPERIMENT 6E FINISHED")


if __name__ == "__main__":
    main()