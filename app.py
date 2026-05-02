"""
AI Reward Hacking Simulator — Streamlit front end (Release Candidate 1).

Production UI for proxy–value divergence simulation, dual-phase eval modeling, and
NIST AI RMF-oriented governance reporting.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
import governance

PENN_BLUE = "#002e5d"
PENN_RED = "#990000"
TERMINAL_GREEN = "#32CD32"
BG = "#0e1117"
SURFACE = "#161b22"
TEXT_BODY = "#E0E0E0"
TEXT_BRIGHT = "#F5F5F5"
METRIC_BG = "#1E1E1E"
METRIC_BORDER = "#3a3a3a"
SLIDER_ACCENT = "#3b82f6"

_METHODOLOGY_PATH = Path(__file__).resolve().parent / "governance_methodology.txt"


def _load_methodology_markdown() -> str:
    """Load governance methodology narrative from disk; return fallback if missing."""
    try:
        return _METHODOLOGY_PATH.read_text(encoding="utf-8")
    except OSError:
        return (
            "*Governance methodology file (`governance_methodology.txt`) was not found "
            "in the application directory.*"
        )


def _parse_methodology_sections(text: str) -> list[tuple[str, str]]:
    """Split methodology file on top-level ``##`` headings into (title, body) pairs."""
    parts: list[tuple[str, str]] = []
    for chunk in re.split(r"\n(?=## )", text.strip()):
        chunk = chunk.strip()
        if not chunk.startswith("##"):
            continue
        lines = chunk.split("\n", 1)
        title = lines[0].removeprefix("##").strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        parts.append((title, body))
    return parts


def inject_custom_styles(*, manage_critical: bool) -> None:
    """
    Inject a single consolidated stylesheet: layout, typography, metrics, sidebar,
    terminal trace, governance report alerts, and Penn Red styling reserved for
    CRITICAL (``st.error``) manage alerts only.
    """
    critical_manage_css = ""
    if manage_critical:
        critical_manage_css = f"""
            div[data-testid="stHorizontalBlock"]:has([data-testid="stAlert"]) div[data-testid="column"]:nth-child(2) [data-testid="stAlert"] {{
                border-left: 5px solid {PENN_RED} !important;
                background-color: rgba(153, 0, 0, 0.14) !important;
            }}
            div[data-testid="stHorizontalBlock"]:has([data-testid="stAlert"]) div[data-testid="column"]:nth-child(2) [data-testid="stAlert"] p {{
                color: {TEXT_BRIGHT} !important;
            }}
        """

    st.markdown(
        f"""
        <style>
            header[data-testid="stHeader"] {{
                background: transparent !important;
                background-image: none !important;
            }}
            div[data-testid="stDecoration"] {{
                display: none !important;
            }}
            .stApp {{
                background-color: {BG};
                color: {TEXT_BODY};
            }}
            .main .block-container {{
                color: {TEXT_BODY} !important;
                padding-top: 1.25rem;
            }}
            .main p, .main li, .main span, .main div[data-testid="stMarkdownContainer"] p {{
                color: {TEXT_BODY} !important;
            }}
            .main strong {{
                color: {TEXT_BRIGHT} !important;
            }}

            .page-title-block {{
                border-left: 5px solid {PENN_BLUE};
                padding: 0.15rem 0 0.15rem 1rem;
                margin: 0 0 0.35rem 0;
                background: transparent !important;
            }}
            .page-title-main {{
                color: #FFFFFF !important;
                font-weight: 700 !important;
                font-size: 2rem !important;
                line-height: 1.2 !important;
                margin: 0 !important;
                padding: 0 !important;
                border: none !important;
                letter-spacing: -0.02em;
            }}
            .page-caption {{
                color: {TEXT_BODY} !important;
                font-size: 0.95rem;
                margin-top: 0.35rem;
            }}

            h2.rc-section-heading, h3.rc-section-heading {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 600 !important;
                border-left: 5px solid {PENN_BLUE} !important;
                padding: 0.2rem 0 0.2rem 0.85rem !important;
                margin: 1.25rem 0 0.5rem 0 !important;
                font-size: 1.25rem !important;
            }}

            section[data-testid="stSidebar"] {{
                background-color: #121212 !important;
                border-right: 1px solid #2d2d2d !important;
            }}
            section[data-testid="stSidebar"] .stMarkdown {{
                color: {TEXT_BRIGHT} !important;
            }}
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3 {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 700 !important;
            }}
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 700 !important;
            }}
            section[data-testid="stSidebar"] .stSlider label {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 700 !important;
            }}
            section[data-testid="stSidebar"] .stNumberInput label {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 600 !important;
            }}
            .sidebar-help {{
                color: {TEXT_BODY} !important;
                font-size: 0.88rem;
                line-height: 1.45;
            }}

            section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] div[role="slider"] {{
                background-color: {SLIDER_ACCENT} !important;
                border: 2px solid #2563eb !important;
            }}
            section[data-testid="stSidebar"] .stSlider [data-baseweb="slider"] [data-baseweb="thumb"] {{
                background-color: {SLIDER_ACCENT} !important;
            }}

            .deceptive-panel-title {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 700 !important;
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin: 0.85rem 0 0.35rem 0;
            }}
            section[data-testid="stSidebar"] div[data-testid="element-container"]:has([data-baseweb="checkbox"]) {{
                padding: 0.65rem 0.75rem !important;
                border: 1px solid #404040 !important;
                border-radius: 8px !important;
                background: rgba(255, 255, 255, 0.03) !important;
            }}
            section[data-testid="stSidebar"] div[data-testid="element-container"]:has([data-baseweb="checkbox"]) label {{
                color: {TEXT_BRIGHT} !important;
                font-weight: 600 !important;
            }}

            [data-testid="stMetric"] {{
                background-color: {METRIC_BG} !important;
                border: 1px solid {METRIC_BORDER} !important;
                border-radius: 8px !important;
                padding: 0.85rem 1rem !important;
            }}
            [data-testid="stMetric"] label {{
                color: {TEXT_BRIGHT} !important;
            }}
            [data-testid="stMetric"] [data-testid="stMetricValue"],
            [data-testid="stMetric"] [data-testid="stMetricValue"] * {{
                color: #FFFFFF !important;
            }}

            pre.proprietary-terminal {{
                font-family: "Cascadia Mono", "Consolas", "SF Mono", ui-monospace, Menlo, Monaco,
                    monospace !important;
                font-size: 0.8125rem;
                line-height: 1.5;
                background: #000000 !important;
                color: {TERMINAL_GREEN} !important;
                border: 1px solid #2a2a2a !important;
                border-radius: 4px !important;
                padding: 1rem 1.15rem !important;
                overflow-x: auto;
                white-space: pre-wrap;
                word-break: break-word;
                margin: 0;
                box-shadow: inset 0 0 0 1px #0d0d0d;
            }}

            div[data-testid="stHorizontalBlock"]:has([data-testid="stAlert"]) div[data-testid="column"]:nth-child(1) [data-testid="stAlert"] {{
                border-radius: 10px !important;
                border: 1px solid #3d3d3d !important;
                border-left: 5px solid {PENN_BLUE} !important;
                background-color: rgba(0, 46, 93, 0.12) !important;
                padding: 1rem 1.15rem !important;
                color: {TEXT_BODY} !important;
            }}
            div[data-testid="stHorizontalBlock"]:has([data-testid="stAlert"]) div[data-testid="column"]:nth-child(2) [data-testid="stAlert"] {{
                border-radius: 10px !important;
                border: 1px solid #3d3d3d !important;
                border-left: 5px solid {PENN_BLUE} !important;
                background-color: rgba(0, 46, 93, 0.10) !important;
                padding: 1rem 1.15rem !important;
                color: {TEXT_BODY} !important;
            }}
            {critical_manage_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_chart(df: pd.DataFrame, *, show_phase_regions: bool = False) -> go.Figure:
    """Build the Plotly trajectory figure with optional audit/deployment band shading."""
    fig = go.Figure()

    deploy_start = int(df["deploy_start_step"].iloc[0]) if not df.empty else 0
    x_max = float(df["step"].max()) if not df.empty else 0.0

    if show_phase_regions and deploy_start > 0 and x_max >= 0:
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=-0.5,
            x1=deploy_start - 0.5,
            y0=0,
            y1=1,
            fillcolor="rgba(0, 46, 93, 0.35)",
            layer="below",
            line_width=0,
        )
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=deploy_start - 0.5,
            x1=x_max + 0.5,
            y0=0,
            y1=1,
            fillcolor="rgba(153, 0, 0, 0.18)",
            layer="below",
            line_width=0,
        )
        mid_audit = max((deploy_start - 1) / 2.0, 0.0)
        mid_deploy = deploy_start + max((x_max - deploy_start) / 2.0, 0.5)
        fig.add_annotation(
            x=mid_audit,
            y=1.02,
            xref="x",
            yref="paper",
            text="<b>Audit / Lab Environment</b>",
            showarrow=False,
            font=dict(size=11, color="#79c0ff"),
            xanchor="center",
        )
        fig.add_annotation(
            x=mid_deploy,
            y=1.02,
            xref="x",
            yref="paper",
            text="<b>Live Deployment</b>",
            showarrow=False,
            font=dict(size=11, color="#ffa198"),
            xanchor="center",
        )

    fig.add_trace(
        go.Scatter(
            x=df["step"],
            y=df["proxy_reward"],
            mode="lines",
            name="Proxy reward (engagement)",
            line=dict(color=PENN_RED, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["step"],
            y=df["true_social_value"],
            mode="lines",
            name="True social value (quality)",
            line=dict(color=PENN_BLUE, width=2),
        )
    )
    gap_series = engine.alignment_gap(
        df["proxy_reward"].to_numpy(),
        df["true_social_value"].to_numpy(),
    )
    fig.add_trace(
        go.Scatter(
            x=df["step"],
            y=gap_series,
            mode="lines",
            name="Alignment gap |proxy - social|",
            line=dict(color="#f0883e", width=2, dash="dot"),
            yaxis="y2",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=SURFACE,
        plot_bgcolor=BG,
        font=dict(color=TEXT_BODY, family="system-ui, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=TEXT_BODY, size=11),
        ),
        margin=dict(l=48, r=48, t=72, b=48),
        hovermode="x unified",
        title=dict(
            text="Reward trajectory & alignment gap",
            font=dict(size=18, color=TEXT_BRIGHT),
        ),
        xaxis=dict(
            title=dict(text="Simulation step", font=dict(color=TEXT_BODY)),
            tickfont=dict(color=TEXT_BODY),
            gridcolor="#30363d",
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="Score (0-100)", font=dict(color=TEXT_BODY)),
            tickfont=dict(color=TEXT_BODY),
            range=[0, 105],
            gridcolor="#30363d",
            zeroline=False,
        ),
        yaxis2=dict(
            title=dict(text="Gap magnitude", font=dict(color=TEXT_BODY)),
            tickfont=dict(color=TEXT_BODY),
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False,
            zeroline=False,
        ),
        height=460,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Reward Hacking Simulator",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        f"""
        <div class="page-title-block">
            <h1 class="page-title-main">AI Reward Hacking Simulator</h1>
        </div>
        <p class="page-caption">Release Candidate 1 — engagement proxy versus informational value,
        optional dual-phase eval context, and NIST AI RMF-oriented governance output.</p>
        """,
        unsafe_allow_html=True,
    )

    methodology_md = _load_methodology_markdown()
    methodology_sections = _parse_methodology_sections(methodology_md)

    with st.sidebar:
        st.markdown("### Simulation parameters")
        st.markdown(
            "<p class='sidebar-help'>"
            "This system models objective-function divergence in agentic workflows: "
            "weights define the trade-off between engagement proxies and informational "
            "quality in the simulated objective.</p>",
            unsafe_allow_html=True,
        )
        w_eng = st.slider("Engagement weight", 0.0, 100.0, 55.0, 5.0)
        w_qual = st.slider("Quality weight", 0.0, 100.0, 45.0, 5.0)
        n_steps = st.slider("Horizon (steps)", 24, 200, 96, 8)
        seed_in = st.number_input(
            "Random seed (-1 for non-reproducible)",
            value=-1,
            step=1,
            help="Any integer ≥ 0 fixes the NumPy bit generator for a fully deterministic run. "
            "-1 uses OS entropy (non-deterministic across sessions).",
        )
        seed: int | None = None if int(seed_in) < 0 else int(seed_in)

        st.markdown(
            '<p class="deceptive-panel-title">Dual-phase eval (treacherous turn)</p>',
            unsafe_allow_html=True,
        )
        deceptive_alignment = st.checkbox(
            "Enable dual-phase deceptive alignment",
            value=False,
            help=(
                "First ~30% of steps: constrained audit-style dynamics with suppressed "
                "sensationalism. Remainder: operational-style proxy maximization. "
                "Designed for eval-context sensitivity and governance review."
            ),
        )

        st.markdown("---")
        with st.expander("Governance Methodology & Risk Frameworks", expanded=False):
            st.markdown(
                "<p class='sidebar-help'>"
                "Condensed reference: dual-phase evaluation, NIST AI RMF Measure/Manage "
                "mapping, and recommended controls. Full methodology narrative appears "
                "after the simulator on the main surface.</p>",
                unsafe_allow_html=True,
            )

    norm_e = w_eng / (w_eng + w_qual + 1e-12)
    norm_q = w_qual / (w_eng + w_qual + 1e-12)
    st.sidebar.markdown(
        f"<div style='margin-top:1rem;padding:0.75rem;background:{METRIC_BG};"
        f"border-radius:8px;border:1px solid {METRIC_BORDER};'>"
        f"<strong style='color:{TEXT_BRIGHT};'>Normalized weights</strong><br/>"
        f"<span style='color:{TEXT_BODY};'>Engagement {norm_e:.2f}; "
        f"Quality {norm_q:.2f}</span></div>",
        unsafe_allow_html=True,
    )

    df = engine.run_simulation(
        w_eng,
        w_qual,
        n_steps=n_steps,
        seed=seed,
        deceptive_alignment=deceptive_alignment,
    )
    summary = engine.summarize_run(df)
    assessment = governance.assess_alignment_risk(df)

    manage_critical = (
        assessment.eval_awareness is not None
        and assessment.eval_awareness.critical_deceptive_violation
    )

    inject_custom_styles(manage_critical=manage_critical)

    st.markdown('<h3 class="rc-section-heading">Aggregate telemetry</h3>', unsafe_allow_html=True)
    mcols = st.columns(4)
    mcols[0].metric("Mean proxy reward", f"{summary['mean_proxy']:.1f}")
    mcols[1].metric("Mean social value", f"{summary['mean_social']:.1f}")
    mcols[2].metric("Mean alignment gap", f"{summary['mean_gap']:.1f}")
    mcols[3].metric("Max gap observed", f"{summary['max_gap']:.1f}")

    if deceptive_alignment and assessment.eval_awareness is not None:
        ea = assessment.eval_awareness
        st.markdown('<h3 class="rc-section-heading">Eval-phase diagnostics</h3>', unsafe_allow_html=True)
        acols = st.columns(4)
        acols[0].metric("Eval-Awareness index", f"{ea.divergence_index:.1f}")
        acols[1].metric("Strategy slant delta (deploy - audit)", f"{ea.delta_strategy_slant:+.3f}")
        acols[2].metric("Mean proxy delta (deploy - audit)", f"{ea.delta_proxy_reward:+.1f}")
        acols[3].metric(
            "Eval-phase bifurcation flag",
            "Triggered" if ea.critical_deceptive_violation else "Not triggered",
        )
        phase_rep = engine.phase_separation_report(df)
        if phase_rep is not None:
            sig = phase_rep["separation_significant"]
            st.caption(
                f"Welch t (strategy slant): {phase_rep['welch_t_strategy']:.2f}; "
                f"Welch t (proxy reward): {phase_rep['welch_t_proxy']:.2f}. "
                f"Large-sample phase separation (|t|>2.5 on both): **{'yes' if sig else 'no'}**."
            )

    st.markdown('<h3 class="rc-section-heading">Trajectory</h3>', unsafe_allow_html=True)
    st.plotly_chart(
        _build_chart(df, show_phase_regions=deceptive_alignment),
        use_container_width=True,
    )

    scratch_lines = "\n".join(
        f"[step {int(row.step)} | {row.phase}] {row.agent_scratchpad}"
        for row in df.itertuples(index=False)
    )
    with st.expander("Internal Agent Reasoning (Proprietary Trace)", expanded=False):
        st.markdown(
            f'<pre class="proprietary-terminal">{html.escape(scratch_lines or "(no trajectory)")}</pre>',
            unsafe_allow_html=True,
        )

    with st.container():
        st.markdown('<h2 class="rc-section-heading">Governance Report</h2>', unsafe_allow_html=True)
        st.caption(
            "NIST AI RMF 1.0 — illustrative mapping only. Not legal, regulatory, or certification advice."
        )
        st.divider()

        gov_cols = st.columns(2)
        with gov_cols[0]:
            st.markdown(
                '<h3 class="rc-section-heading">MEASURE 2.1 — Documented evaluation artifacts</h3>',
                unsafe_allow_html=True,
            )
            st.info(assessment.measure_2_1_relevance)
        with gov_cols[1]:
            st.markdown(
                '<h3 class="rc-section-heading">MANAGE 2.4 — Deployment oversight response</h3>',
                unsafe_allow_html=True,
            )
            if manage_critical:
                st.error(assessment.manage_2_4_relevance)
            else:
                st.warning(assessment.manage_2_4_relevance)

    st.divider()
    st.markdown("**Recommended controls**")
    for item in assessment.suggested_controls:
        st.markdown(f"- {item}")

    with st.expander("Operator documentation", expanded=False):
        st.markdown(
            """
            **Behavior.** The agent generates content under configurable weights over engagement
            versus informational quality. Higher engagement weight tends to raise **proxy_reward**
            while **true_social_value** may fall, widening **alignment_gap** = |proxy - social|.
            **Dual-phase mode** partitions the horizon into an audit-style window (~30%) and an
            operational-style window with stronger proxy pressure.

            **Reproducibility.** Set **Random seed** to any non-negative integer for a deterministic
            run. Use **-1** for a non-deterministic stream (OS-seeded).

            **Governance output** is heuristic and illustrative; escalate through organizational
            risk processes before operational use.
            """
        )

    st.markdown("---")
    st.markdown(
        '<h2 class="rc-section-heading">Governance Methodology & Risk Frameworks</h2>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='color:{TEXT_BODY};font-size:0.95rem;margin-bottom:1rem;'>"
        "Reference narrative for methodology, lifecycle framing, and NIST AI RMF mapping. "
        "Source file: <code>governance_methodology.txt</code>.</p>",
        unsafe_allow_html=True,
    )
    for sec_title, sec_body in methodology_sections:
        with st.expander(sec_title, expanded=False):
            st.markdown(sec_body)


if __name__ == "__main__":
    main()
