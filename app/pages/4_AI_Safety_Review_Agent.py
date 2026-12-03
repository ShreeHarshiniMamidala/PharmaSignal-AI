
"""
PharmaSignal AI
AI Safety Review Agent - Signal Spectrum Dashboard

Experiment 6F: Dashboard Integration

Research prototype.
Human review required.
No clinical or operational approval.
"""

from pathlib import Path
import sys
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"

for path in (ROOT, APP):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULTS = ROOT / "results" / "agent"

COMPARISON_DIR = (
    RESULTS / "comparative_evaluation"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PharmaSignal AI | Safety Review Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from signal_spectrum import (
    apply_signal_spectrum,
    spectrum_header,
    style_spectrum_figure,
    COLORS,
    MODEL_COLORS,
)

from src.agents.evidence_store import EvidenceStore

from src.agents.unified_graph import (
    run_unified_investigation,
)

apply_signal_spectrum()


# ============================================================
# ADDITIONAL PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>

    .agent-section {
        font-size: 21px;
        font-weight: 750;
        color: #EEF4FF;
        margin-top: 24px;
        margin-bottom: 5px;
    }

    .agent-subtitle {
        color: #A2B2D0;
        font-size: 13px;
        margin-bottom: 16px;
    }

    .agent-note {
        background: #142440;
        border: 1px solid #334469;
        border-left: 3px solid #A78BFA;
        padding: 16px 20px;
        border-radius: 12px;
        color: #C9D5EB;
        line-height: 1.7;
        font-size: 13px;
        margin-bottom: 18px;
    }

    .agent-brand {
        font-size: 20px;
        font-weight: 800;
        color: #EEF4FF;
    }

    .agent-brand span {
        color: #F472B6;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def section(title, subtitle=""):

    from html import escape

    st.markdown(
        f'<div class="agent-section">'
        f'{escape(title)}</div>'
        f'<div class="agent-subtitle">'
        f'{escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def fmt(value, digits=3):

    if value is None:
        return "N/A"

    try:
        return f"{float(value):,.{digits}f}"

    except (ValueError, TypeError):
        return str(value)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def as_frame(value):

    if isinstance(value, pd.DataFrame):
        return value.copy()

    if isinstance(value, list):
        return pd.DataFrame(value)

    if isinstance(value, dict):

        if all(
            isinstance(v, dict)
            for v in value.values()
        ):
            return (
                pd.DataFrame.from_dict(
                    value,
                    orient="index",
                )
                .reset_index()
                .rename(
                    columns={"index": "method"}
                )
            )

        return pd.DataFrame([value])

    return pd.DataFrame()


def show_evidence(value):

    if isinstance(value, (list, dict)):

        st.json(value, expanded=False)

    elif value is not None:

        st.write(value)

    else:

        st.info("Evidence unavailable.")


@st.cache_resource(show_spinner=False)
def get_evidence_store():

    return EvidenceStore()


@st.cache_data(show_spinner=False)
def load_comparison_summary():

    return read_json(
        COMPARISON_DIR
        / "comparative_evaluation_summary.json"
    )


@st.cache_data(show_spinner=False)

@st.cache_data(show_spinner=False)
def load_control_catalog():

    catalog_path = (
        ROOT
        / "results"
        / "round2"
        / "tables"
        / "outcome_level_scores_2026_Q1.csv"
    )

    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Control catalog not found: {catalog_path}"
        )

    controls = pd.read_csv(
        catalog_path,
        usecols=[
            "canonical_control_key",
            "drug",
            "outcome",
        ],
        dtype=str,
    )

    controls = controls.rename(
        columns={
            "canonical_control_key": "control_key"
        }
    )

    if controls.isna().any().any():
        raise ValueError(
            "Missing values in control catalog."
        )

    controls = controls.drop_duplicates()

    if controls["control_key"].duplicated().any():
        raise ValueError(
            "Duplicate control identifiers detected."
        )

    if len(controls) != 103:
        raise ValueError(
            f"Expected 103 controls, found {len(controls)}."
        )

    return controls.sort_values(
        ["drug", "outcome"]
    ).reset_index(drop=True)


# ============================================================
# LOAD VALIDATED RESULTS
# ============================================================

try:

    catalog = load_control_catalog()

    comparison = load_comparison_summary()

    if len(catalog) != 103:

        raise ValueError(
            "Expected 103 supported controls."
        )

    if not comparison.get(
        "validation_passed", False
    ):

        raise ValueError(
            "Comparative evaluation not verified."
        )

except Exception as exc:

    st.error(
        f"Unable to initialize the agent: {exc}"
    )

    st.stop()


derived = comparison["derived_metrics"]


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    '<div class="agent-brand">'
    '<span>◆</span> PharmaSignal AI'
    '</div>',
    unsafe_allow_html=True,
)

st.sidebar.caption(
    "SIGNAL SPECTRUM · Safety intelligence"
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Investigation workspace**"
)

st.sidebar.info(
    "2026 Q1 temporal evaluation\n\n"
    "103 supported OMOP reference controls"
)

st.sidebar.markdown(
    "**Agent safeguards**"
)

st.sidebar.write(
    "✓ Evidence-grounded claims\n\n"
    "✓ Independent publication verification\n\n"
    "✓ Offline execution by default\n\n"
    "✓ Mandatory human review"
)

st.sidebar.divider()

st.sidebar.caption(
    "Research use only. "
    "Not a clinical decision-support system."
)


# ============================================================
# HERO
# ============================================================

spectrum_header(
    title="AI Safety Review Agent",
    subtitle=(
        "Investigate drug–adverse outcome pairs "
        "using machine-learning evidence, "
        "statistical screening, regulatory labels "
        "and independently verified investigation "
        "reports."
    ),
    kicker=(
        "PHARMASIGNAL AI / "
        "EVIDENCE-GROUNDED INTELLIGENCE"
    ),
)


# ============================================================
# OVERVIEW METRICS
# ============================================================

a, b, c, d = st.columns(4)

a.metric(
    "Supported controls",
    len(catalog),
)

b.metric(
    "Verified regulatory citations",
    derived["verified_regulatory_citations"],
)

c.metric(
    "Publication checks",
    29,
)

d.metric(
    "Offline verified reports",
    "103 / 103",
)

st.markdown(
    """
    <div class="agent-note">
    This research prototype supports evidence
    investigation and review prioritization.
    Model scores, disproportionality statistics
    and regulatory keyword matches do not
    establish causality, clinical correctness
    or treatment recommendations.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MAIN WORKSPACE
# ============================================================

investigation_tab, evaluation_tab, methodology_tab = (
    st.tabs([
        "Safety investigation",
        "Agent evaluation",
        "Methodology & safeguards",
    ])
)


# ============================================================
# TAB 1 - SAFETY INVESTIGATION
# ============================================================

with investigation_tab:

    section(
        "Configure investigation",
        "Select a supported drug and adverse outcome.",
    )

    drugs = sorted(
        catalog["drug"].unique().tolist()
    )

    default_index = (
        drugs.index("Busulfan")
        if "Busulfan" in drugs
        else 0
    )

    left, right = st.columns(2)

    with left:

        drug = st.selectbox(
            "Suspect drug",
            drugs,
            index=default_index,
            key="agent_drug",
        )

    drug_controls = catalog[
        catalog["drug"] == drug
    ]

    outcomes = sorted(
        drug_controls["outcome"]
        .unique()
        .tolist()
    )

    default_outcome = (
        outcomes.index("Acute Liver Injury")
        if "Acute Liver Injury" in outcomes
        else 0
    )

    with right:

        outcome = st.selectbox(
            "Adverse outcome",
            outcomes,
            index=default_outcome,
            key=f"agent_outcome_{drug}",
        )

    selected = drug_controls[
        drug_controls["outcome"] == outcome
    ]

    if len(selected) != 1:

        st.error(
            "The selected pair does not resolve "
            "to one unique control."
        )

        st.stop()

    control_key = str(
        selected.iloc[0]["control_key"]
    )

    st.caption(
        f"Control ID: {control_key} · "
        "Evaluation period: 2026 Q1"
    )

    mode = st.radio(
        "Investigation mode",
        [
            "Deterministic offline",
            "Gemini-assisted selection",
        ],
        horizontal=True,
        key="agent_mode",
    )

    ai_requested = (
        mode == "Gemini-assisted selection"
    )

    authorized = False

    if ai_requested:

        st.warning(
            "Gemini-assisted mode sends the "
            "selected control's evidence context "
            "to an external provider. "
            "Provider availability, quotas and "
            "billing may apply."
        )

        authorized = st.checkbox(
            "I authorize external API usage "
            "for this investigation.",
            value=False,
            key=f"agent_authorization_{control_key}",
        )

    else:

        st.caption(
            "Offline mode uses validated local "
            "evidence and does not invoke Gemini."
        )

    run_clicked = st.button(
        "Run safety investigation",
        type="primary",
        use_container_width=True,
        disabled=(
            ai_requested and not authorized
        ),
    )

    current_request = (
        control_key,
        mode,
    )

    # Invalidate displayed results if the selected
    # drug, outcome or investigation mode changes.

    if (
        st.session_state.get("agent_request")
        != current_request
    ):

        st.session_state.pop(
            "agent_result", None
        )

        st.session_state.pop(
            "agent_evidence", None
        )

    if run_clicked:

        st.session_state.pop(
            "agent_result", None
        )

        st.session_state.pop(
            "agent_evidence", None
        )

        st.session_state["agent_request"] = (
            current_request
        )

        try:

            with st.spinner(
                "Retrieving evidence and verifying "
                "the investigation report..."
            ):

                result = run_unified_investigation(
                    control_key=control_key,
                    allow_external_api=bool(
                        ai_requested and authorized
                    ),
                )

                st.session_state[
                    "agent_result"
                ] = result

                # Retrieve display evidence only
                # after successful publication.

                if (
                    result.get("status")
                    == "VERIFIED_REPORT"
                ):

                    store = get_evidence_store()

                    st.session_state[
                        "agent_evidence"
                    ] = store.get_evidence_package(
                        control_key
                    )

        except Exception:

            st.error(
                "Investigation failed. "
                "Check the local terminal and "
                "agent configuration."
            )

    result = st.session_state.get(
        "agent_result"
    )

    evidence = st.session_state.get(
        "agent_evidence"
    )

    if result is None:

        st.info(
            "Choose a drug–outcome pair and run "
            "an investigation to view its evidence."
        )

    elif result.get("status") != "VERIFIED_REPORT":

        st.error(
            "The investigation did not pass "
            "publication verification."
        )

        st.write(
            "Status:",
            result.get("status", "UNKNOWN"),
        )

        with st.expander(
            "Verification diagnostics"
        ):

            show_evidence(
                result.get(
                    "publication_errors",
                    [],
                )
            )

        st.warning(
            "No unverified report will be displayed "
            "or offered for download."
        )

    else:

        report = result.get("report")

        markdown = result.get(
            "report_markdown"
        )

        if (
            not isinstance(report, dict)
            or not isinstance(markdown, str)
            or not markdown.strip()
        ):

            st.error(
                "Verified report payload unavailable."
            )

            st.stop()

        coverage = report.get(
            "coverage", {}
        )

        section(
            "Investigation results",
            f"{drug} — {outcome}",
        )

        st.success(
            "Report passed publication verification."
        )

        st.caption(
            "Verification establishes consistency "
            "with the stored evidence, not clinical "
            "correctness."
        )

        if result.get("fallback_used"):

            st.warning(
                "The external selection was not "
                "used. A verified deterministic "
                "fallback report was produced."
            )

        a, b, c, d = st.columns(4)

        a.metric(
            "Selected claims",
            (
                f'{coverage.get("selected_claims", 0)}'
                f' / '
                f'{coverage.get("available_claims", 0)}'
            ),
        )

        b.metric(
            "Mandatory claims",
            (
                f'{coverage.get("required_claims_selected", 0)}'
                f' / '
                f'{coverage.get("required_claims", 0)}'
            ),
        )

        c.metric(
            "Investigation actions",
            coverage.get(
                "selected_actions", 0
            ),
        )

        d.metric(
            "Evidence references",
            coverage.get(
                "unique_evidence_references", 0
            ),
        )

        st.markdown(
            "**Review routing:** "
            + str(
                report.get(
                    "review_type",
                    "Unavailable",
                )
            )
        )

        st.markdown(
            "**Selection source:** "
            + str(
                result.get(
                    "selection_source",
                    "Unavailable",
                )
            )
        )

        st.caption(
            "Human review required · "
            "Causality not established · "
            "Not approved for operational use"
        )

        (
            internal_tab,
            regulatory_tab,
            report_tab,
            audit_tab,
        ) = st.tabs([
            "Internal evidence",
            "Regulatory evidence",
            "Investigation report",
            "Verification & audit",
        ])


        # ----------------------------------------------------
        # INTERNAL EVIDENCE
        # ----------------------------------------------------

        with internal_tab:

            if not isinstance(evidence, dict):

                st.info(
                    "Internal evidence unavailable."
                )

            else:

                section(
                    "Machine-learning evidence",
                    "Model scores are not calibrated "
                    "clinical risk probabilities.",
                )

                model_data = as_frame(
                    evidence.get(
                        "model_evidence", []
                    )
                )

                if not model_data.empty:

                    # Support the score naming used
                    # by the existing evidence store.

                    score_column = next(
                        (
                            col for col in [
                                "model_score",
                                "predicted_probability",
                                "probability",
                                "score",
                            ]
                            if col
                            in model_data.columns
                        ),
                        None,
                    )

                    method_column = next(
                        (
                            col for col in [
                                "method",
                                "model",
                                "model_name",
                            ]
                            if col
                            in model_data.columns
                        ),
                        None,
                    )

                    if (
                        score_column is not None
                        and method_column is not None
                    ):

                        plot_data = (
                            model_data.copy()
                        )

                        plot_data[score_column] = (
                            pd.to_numeric(
                                plot_data[
                                    score_column
                                ],
                                errors="coerce",
                            )
                        )

                        plot_data = (
                            plot_data.dropna(
                                subset=[
                                    score_column
                                ]
                            )
                        )

                        if not plot_data.empty:

                            fig = go.Figure(
                                go.Bar(
                                    x=plot_data[
                                        method_column
                                    ],
                                    y=plot_data[
                                        score_column
                                    ],
                                    marker_color=[
                                        MODEL_COLORS.get(
                                            str(name),
                                            COLORS[
                                                "blue"
                                            ],
                                        )
                                        for name
                                        in plot_data[
                                            method_column
                                        ]
                                    ],
                                    text=[
                                        f"{v:.3f}"
                                        for v
                                        in plot_data[
                                            score_column
                                        ]
                                    ],
                                    textposition=(
                                        "outside"
                                    ),
                                )
                            )

                            fig.add_hline(
                                y=0.5,
                                line_dash="dash",
                                line_color=(
                                    COLORS["amber"]
                                ),
                                annotation_text=(
                                    "0.5 threshold"
                                ),
                            )

                            fig.update_layout(
                                title=(
                                    "Model score "
                                    "comparison"
                                ),
                                yaxis_title=(
                                    "Model score"
                                ),
                                yaxis_range=[
                                    0, 1.1
                                ],
                            )

                            st.plotly_chart(
                                style_spectrum_figure(
                                    fig,
                                    height=380,
                                ),
                                use_container_width=True,
                            )

                    # Remove reference labels from
                    # any displayed model table.

                    safe_columns = [
                        col
                        for col
                        in model_data.columns
                        if str(col).lower()
                        not in {
                            "groundtruth",
                            "ground_truth",
                            "true_label",
                        }
                    ]

                    st.dataframe(
                        model_data[safe_columns],
                        hide_index=True,
                        use_container_width=True,
                    )

                section(
                    "Statistical evidence",
                    "Outcome-level disproportionality "
                    "and reporting support.",
                )

                show_evidence(
                    evidence.get(
                        "statistical_evidence"
                    )
                )

                with st.expander(
                    "Reporting support"
                ):

                    show_evidence(
                        evidence.get(
                            "reporting_support"
                        )
                    )

                with st.expander(
                    "Model disagreement"
                ):

                    show_evidence(
                        evidence.get(
                            "model_disagreement"
                        )
                    )

                with st.expander(
                    "Ranking evidence"
                ):

                    show_evidence(
                        evidence.get(
                            "ranking_evidence"
                        )
                    )


        # ----------------------------------------------------
        # REGULATORY EVIDENCE
        # ----------------------------------------------------

        with regulatory_tab:

            section(
                "Regulatory label evidence",
                "Candidate evidence from the "
                "validated regulatory snapshot.",
            )

            st.write(
                "Retrieval status:",
                report.get(
                    "regulatory_evidence_status",
                    "Unavailable",
                ),
            )

            st.info(
                "Regulatory keyword matches are "
                "candidate evidence. Their clinical "
                "relevance has not been independently "
                "validated. Post-period evidence "
                "must not be treated as information "
                "available during the test period."
            )

            citations = report.get(
                "citations", []
            )

            if isinstance(citations, dict):

                citation_items = list(
                    citations.items()
                )

            elif isinstance(citations, list):

                citation_items = [
                    (
                        item.get(
                            "evidence_id",
                            item.get(
                                "citation_id",
                                "",
                            ),
                        ),
                        item,
                    )
                    for item in citations
                    if isinstance(item, dict)
                ]

            else:

                citation_items = []

            regulatory_items = [
                (key, item)
                for key, item
                in citation_items
                if str(key).startswith("REG-")
            ]

            if regulatory_items:

                for key, item in regulatory_items:

                    with st.expander(str(key)):

                        show_evidence(item)

            else:

                st.caption(
                    "Consult the verified report "
                    "and citation registry for "
                    "available regulatory evidence."
                )

            with st.expander(
                "Complete verified citation registry"
            ):

                show_evidence(citations)


        # ----------------------------------------------------
        # GROUNDED REPORT
        # ----------------------------------------------------

        with report_tab:

            section(
                "Verified investigation report",
                "Deterministically rendered from "
                "verified evidence claims.",
            )

            st.markdown(
                markdown,
                unsafe_allow_html=False,
            )

            with st.expander(
                "Recommended investigation actions"
            ):

                show_evidence(
                    report.get(
                        "investigation_actions",
                        [],
                    )
                )

            a, b = st.columns(2)

            with a:

                st.download_button(
                    "Download Markdown report",
                    data=markdown.encode("utf-8"),
                    file_name=(
                        f"pharmasignal_"
                        f"{control_key}.md"
                    ),
                    mime="text/markdown",
                    use_container_width=True,
                )

            with b:

                st.download_button(
                    "Download verified JSON report",
                    data=json.dumps(
                        report,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    ).encode("utf-8"),
                    file_name=(
                        f"pharmasignal_"
                        f"{control_key}.json"
                    ),
                    mime="application/json",
                    use_container_width=True,
                )


        # ----------------------------------------------------
        # PUBLICATION VERIFICATION
        # ----------------------------------------------------

        with audit_tab:

            section(
                "Publication verification",
                "Independent report reconstruction "
                "and publication-gate checks.",
            )

            checks = result.get(
                "publication_checks", {}
            )

            if isinstance(checks, dict):

                check_frame = pd.DataFrame([
                    {
                        "Validation check": name,
                        "Result": (
                            "PASS"
                            if passed is True
                            else "FAIL"
                        ),
                    }
                    for name, passed
                    in checks.items()
                ])

                passed_count = sum(
                    value is True
                    for value in checks.values()
                )

                a, b = st.columns(2)

                a.metric(
                    "Checks passed",
                    f"{passed_count}/{len(checks)}",
                )

                b.metric(
                    "Provider invocations",
                    result.get(
                        "provider_invocations",
                        0,
                    ),
                )

                st.dataframe(
                    check_frame,
                    hide_index=True,
                    use_container_width=True,
                )

            else:

                show_evidence(checks)

            with st.expander(
                "Execution trace"
            ):

                show_evidence(
                    result.get(
                        "execution_trace", []
                    )
                )

            with st.expander(
                "Report fingerprint"
            ):

                st.code(
                    str(
                        report.get(
                            "report_sha256",
                            "Unavailable",
                        )
                    )
                )

            st.warning(
                "Passing publication checks does "
                "not establish clinical accuracy "
                "or operational approval."
            )


# ============================================================
# TAB 2 - COMPARATIVE AGENT EVALUATION
# ============================================================

with evaluation_tab:

    spectrum_header(
        "Agent evaluation",
        (
            "Experiment 6E consolidates the "
            "validated deterministic, regulatory, "
            "grounded and Gemini-assisted "
            "investigation results."
        ),
        kicker="RESEARCH / EXPERIMENT 6E",
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Configurations compared",
        comparison["configurations_compared"],
    )

    b.metric(
        "Source checks passed",
        (
            f'{comparison["source_validation_checks_passed"]}'
            f'/'
            f'{comparison["source_validation_checks"]}'
        ),
    )

    c.metric(
        "Offline controls",
        comparison[
            "offline_evaluation_controls"
        ],
    )

    d.metric(
        "Live Gemini cases",
        comparison[
            "live_gemini_evaluation_controls"
        ],
    )

    try:

        performance = pd.read_csv(
            COMPARISON_DIR
            / "agent_performance_comparison.csv"
        )

        case = pd.read_csv(
            COMPARISON_DIR
            / "ai_selection_comparison.csv"
        )

        concise = pd.read_csv(
            COMPARISON_DIR
            / "deterministic_conciseness_comparison.csv"
        )

        routing = pd.read_csv(
            COMPARISON_DIR
            / "review_routing_comparison.csv"
        )

        regulatory = pd.read_csv(
            COMPARISON_DIR
            / "regulatory_coverage_comparison.csv"
        )

        capabilities = pd.read_csv(
            COMPARISON_DIR
            / "agent_capability_comparison.csv"
        )

    except Exception as exc:

        st.error(
            f"Unable to load evaluation tables: {exc}"
        )

        st.stop()

    section(
        "Comparative workflow performance",
        "Verification rates and historical "
        "execution measurements.",
    )

    st.dataframe(
        performance,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Timing scopes differ between experiments. "
        "The live Gemini result is a single "
        "pre-hardening investigation, not a "
        "population-level benchmark."
    )

    section(
        "Gemini-assisted evidence selection",
        "Matched case: Busulfan — Acute Liver Injury.",
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Claim reduction",
        f'{derived["gemini_claim_reduction_percent"]:.2f}%',
    )

    b.metric(
        "Report length reduction",
        f'{derived["gemini_report_length_reduction_percent"]:.2f}%',
    )

    c.metric(
        "Mandatory claims retained",
        f'{derived["gemini_mandatory_claim_retention_percent"]:.0f}%',
    )

    d.metric(
        "Mandatory actions retained",
        f'{derived["gemini_mandatory_action_retention_percent"]:.0f}%',
    )

    left, right = st.columns(2)

    with left:

        fig = go.Figure()

        fig.add_bar(
            x=case["configuration"],
            y=case[
                "mandatory_claims_retained"
            ],
            name="Mandatory claims",
            marker_color=COLORS["blue"],
        )

        fig.add_bar(
            x=case["configuration"],
            y=case[
                "optional_claims_selected"
            ],
            name="Optional claims",
            marker_color=COLORS["violet"],
        )

        fig.update_layout(
            barmode="stack",
            title="Evidence claim selection",
            yaxis_title="Claims",
        )

        st.plotly_chart(
            style_spectrum_figure(
                fig,
                height=390,
            ),
            use_container_width=True,
        )

    with right:

        fig = go.Figure(
            go.Bar(
                x=case["configuration"],
                y=case[
                    "markdown_characters"
                ],
                marker_color=[
                    COLORS["blue"],
                    COLORS["magenta"],
                ],
                text=[
                    f"{v:,}"
                    for v
                    in case[
                        "markdown_characters"
                    ]
                ],
                textposition="outside",
            )
        )

        fig.update_layout(
            title="Report conciseness",
            yaxis_title="Markdown characters",
            yaxis_range=[
                0,
                case[
                    "markdown_characters"
                ].max() * 1.2,
            ],
        )

        st.plotly_chart(
            style_spectrum_figure(
                fig,
                height=390,
            ),
            use_container_width=True,
        )

    st.warning(
        "The Gemini comparison uses one matched "
        "control. Analyst usefulness and reviewer "
        "time savings have not been established."
    )

    section(
        "Deterministic conciseness",
        "Full versus mandatory-only reports "
        "across 103 controls.",
    )

    a, b = st.columns([1, 2])

    with a:

        st.metric(
            "Report length reduction",
            f'{derived["deterministic_length_reduction_percent"]:.2f}%',
        )

        st.metric(
            "Verified minimum reports",
            "103 / 103",
        )

        st.caption(
            "No external provider was used."
        )

    with b:

        fig = go.Figure(
            go.Bar(
                x=concise[
                    "configuration"
                ],
                y=concise[
                    "mean_markdown_characters"
                ],
                marker_color=[
                    COLORS["blue"],
                    COLORS["green"],
                ],
                text=[
                    f"{v:,.0f}"
                    for v
                    in concise[
                        "mean_markdown_characters"
                    ]
                ],
                textposition="outside",
            )
        )

        fig.update_layout(
            title="Mean report length",
            yaxis_title="Characters",
            yaxis_range=[
                0,
                concise[
                    "mean_markdown_characters"
                ].max() * 1.2,
            ],
        )

        st.plotly_chart(
            style_spectrum_figure(
                fig,
                height=350,
            ),
            use_container_width=True,
        )

    st.info(
        "Deterministic minimum selection also "
        "reduces report length. Gemini's incremental "
        "analyst usefulness over this simpler "
        "alternative remains unvalidated."
    )

    section(
        "Regulatory evidence and review routing",
        "Coverage and conservative escalation policy.",
    )

    left, right = st.columns(2)

    with left:

        fig = go.Figure(
            go.Pie(
                labels=regulatory[
                    "retrieval_status"
                ].str.replace("_", " "),
                values=regulatory["controls"],
                hole=0.55,
                marker=dict(
                    colors=[
                        COLORS["green"],
                        COLORS["blue"],
                        COLORS["amber"],
                        COLORS["magenta"],
                    ]
                ),
            )
        )

        fig.update_layout(
            title="Regulatory retrieval coverage",
        )

        st.plotly_chart(
            style_spectrum_figure(
                fig,
                height=410,
            ),
            use_container_width=True,
        )

    with right:

        fig = go.Figure()

        fig.add_bar(
            x=routing["configuration"],
            y=routing["standard_reviews"],
            name="Standard review",
            marker_color=COLORS["blue"],
        )

        fig.add_bar(
            x=routing["configuration"],
            y=routing["extended_reviews"],
            name="Extended review",
            marker_color=COLORS["amber"],
        )

        fig.update_layout(
            barmode="stack",
            title="Review routing",
            yaxis_title="Controls",
        )

        st.plotly_chart(
            style_spectrum_figure(
                fig,
                height=410,
            ),
            use_container_width=True,
        )

    a, b, c = st.columns(3)

    a.metric(
        "Newly escalated",
        derived["newly_escalated_controls"],
    )

    b.metric(
        "Downgraded",
        derived["downgraded_controls"],
    )

    c.metric(
        "Verified citations",
        derived["verified_regulatory_citations"],
    )

    st.caption(
        "Additional escalation represents a "
        "conservative review policy and may "
        "increase analyst workload."
    )

    section(
        "Agent capabilities",
        "Comparison of implemented workflow features.",
    )

    st.dataframe(
        capabilities,
        hide_index=True,
        use_container_width=True,
    )

    with st.expander(
        "Evaluation limitations"
    ):

        limitations = read_json(
            COMPARISON_DIR
            / "evaluation_limitations.json"
        )

        for item in limitations.get(
            "limitations", []
        ):

            st.write("•", item)

    st.download_button(
        "Download comparative evaluation summary",
        data=json.dumps(
            comparison,
            indent=2,
        ).encode("utf-8"),
        file_name=(
            "comparative_evaluation_summary.json"
        ),
        mime="application/json",
    )


# ============================================================
# TAB 3 - METHODOLOGY AND SAFEGUARDS
# ============================================================

with methodology_tab:

    section(
        "Agent architecture",
        "Evidence retrieval, grounded selection "
        "and independent publication verification.",
    )

    st.graphviz_chart(
        """
        digraph PharmaSignal {

            graph [
                rankdir=TB,
                bgcolor="transparent",
                nodesep=0.4,
                ranksep=0.5
            ];

            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#162541",
                color="#A78BFA",
                fontcolor="#EEF4FF",
                fontname="Arial"
            ];

            edge [
                color="#94A3B8",
                fontcolor="#C4B5FD"
            ];

            Input [
                label="Drug–outcome selection"
            ];

            Validate [
                label="Validate supported control"
            ];

            Evidence [
                label="Retrieve internal and regulatory evidence"
            ];

            Registry [
                label="Build verified claim and action registries"
            ];

            Mode [
                label="Authorized execution mode",
                shape=diamond
            ];

            Offline [
                label="Deterministic selection"
            ];

            AI [
                label="Gemini claim-ID selection"
            ];

            Fallback [
                label="Deterministic fallback"
            ];

            Render [
                label="Deterministic report rendering"
            ];

            Gate [
                label="Independent publication gate",
                shape=diamond
            ];

            Publish [
                label="Verified report",
                color="#34D399"
            ];

            Reject [
                label="Abstain or reject report",
                color="#FBBF24"
            ];

            Human [
                label="Mandatory human review"
            ];

            Input -> Validate;
            Validate -> Evidence;
            Validate -> Reject;
            Evidence -> Registry;
            Registry -> Mode;
            Mode -> Offline;
            Mode -> AI;
            AI -> Fallback;
            Offline -> Render;
            AI -> Render;
            Fallback -> Render;
            Render -> Gate;
            Gate -> Publish;
            Gate -> Reject;
            Publish -> Human;
        }
        """
    )

    section(
        "Evidence and model boundaries",
        "The investigation agent does not replace "
        "the original ranking experiments.",
    )

    st.markdown(
        """
        - **Internal evidence:** Existing machine-learning
          predictions, traditional disproportionality
          scores, reporting support and ranking results.

        - **Regulatory evidence:** Validated offline
          retrieval snapshot with ingredient-identity
          checks and temporal annotations.

        - **AI contribution:** Optional selection of
          approved claim and action identifiers.
          Gemini does not generate the final report text.

        - **Deterministic rendering:** Claims and
          actions are reproduced from verified registries.

        - **Publication gate:** Independent reconstruction
          and verification before report publication.

        - **Human oversight:** All reports require
          qualified human review.
        """
    )

    section(
        "Research validation",
        "Completed offline and simulated tests.",
    )

    validation = pd.DataFrame([
        {
            "Evaluation": "Offline final regression",
            "Result": "103 / 103",
        },
        {
            "Evaluation": "Publication checks",
            "Result": "29 per valid report",
        },
        {
            "Evaluation": "Post-verification mutations rejected",
            "Result": "20 / 20",
        },
        {
            "Evaluation": "Simulated injection and authorization tests",
            "Result": "35 / 35",
        },
        {
            "Evaluation": "Comparative source validation",
            "Result": "20 / 20",
        },
    ])

    st.dataframe(
        validation,
        hide_index=True,
        use_container_width=True,
    )

    st.warning(
        "Simulated adversarial tests do not "
        "establish universal security or live "
        "provider resistance to prompt injection."
    )

    section(
        "Original research scope",
        "The original research questions remain unchanged.",
    )

    st.write(
        "The primary research evaluates machine "
        "learning against traditional "
        "disproportionality methods for identifying "
        "and prioritizing drug safety signals. "
        "The agent is an additional investigation "
        "and evidence-presentation capability."
    )

    st.error(
        "Research prototype only. Clinical accuracy "
        "has not been established. The system is "
        "not approved for operational use."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PharmaSignal AI · Signal Spectrum · "
    "AI Safety Review Agent · Experiment 6F · "
    "Research use only"
)
