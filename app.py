# Copyright 2025-2026 Micron Technology, Inc. All Rights Reserved.
# AI-assisted code: Claude Opus 4.6
"""
Agentic KV Cache Read/Write Explorer — Streamlit App

Interactive tool for modeling KV cache I/O in orchestrator + sub-agent
architectures. Tab 1: single-configuration calculator with donut charts.
Tab 2: sweep heatmaps across turns and sub-agent counts.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agentic_kv_model import (
    AgenticSessionParams, SubAgentParams, SessionResult, OslAutoScale,
    compute_session, compute_session_per_turn, compute_io_profile, compute_sweep,
)

st.set_page_config(
    page_title="Agentic KV Cache Explorer",
    page_icon="🧠",
    layout="wide",
)

st.title("Agentic KV Cache — Read/Write Explorer")
st.caption("Orchestrator + Sub-Agent KV I/O model based on 'KV is not a Monolith'")

tab1, tab2 = st.tabs(["📊 Interactive Calculator", "🔥 Sweep Heatmaps"])

# ==============================================================================
# Sidebar — shared parameters
# ==============================================================================

with st.sidebar:
    st.header("Orchestrator")
    system_len = st.number_input(
        "System Prompt Length (tokens)", min_value=0, max_value=50000,
        value=1500, step=100,
    )
    new_isl = st.number_input(
        "New ISL (user input / turn)", min_value=50, max_value=20000,
        value=500, step=100,
    )
    turns = st.number_input(
        "Number of Turns", min_value=1, max_value=200, value=10, step=1,
    )

    st.markdown("---")
    st.header("Sub-Agents")
    n_sub = st.number_input(
        "Number of Sub-Agents (N)", min_value=0, max_value=50, value=3, step=1,
    )

    sub_agents_list = []
    if n_sub > 0:
        use_uniform = st.checkbox(
            "Uniform sub-agent config", value=True,
            help="All sub-agents share the same context/OSL",
        )
        if use_uniform:
            sub_ctx = st.number_input(
                "Sub-Agent Context (tokens)", min_value=100, max_value=50000,
                value=4000, step=500,
            )
            sub_osl = st.number_input(
                "Sub-Agent OSL (tokens)", min_value=100, max_value=10000,
                value=1000, step=100,
            )
            sub_agents_list = [SubAgentParams(context=sub_ctx, osl=sub_osl)] * n_sub
        else:
            for i in range(min(n_sub, 10)):
                with st.expander(f"Sub-Agent {i+1}"):
                    ctx_i = st.number_input(
                        f"Context (SA-{i+1})", min_value=100, max_value=50000,
                        value=4000, step=500, key=f"ctx_{i}",
                    )
                    osl_i = st.number_input(
                        f"OSL (SA-{i+1})", min_value=100, max_value=10000,
                        value=1000, step=100, key=f"osl_{i}",
                    )
                    sub_agents_list.append(SubAgentParams(context=ctx_i, osl=osl_i))
            if n_sub > 10:
                st.info(f"Showing first 10. Remaining {n_sub - 10} use SA-10 config.")
                last = sub_agents_list[-1]
                sub_agents_list += [SubAgentParams(context=last.context, osl=last.osl)] * (n_sub - 10)

    st.markdown("---")
    st.header("Orchestrator OSL")
    auto_scale_osl = st.checkbox(
        "Auto-scale OSL with N",
        value=True,
        help="orch_osl = base_response + α × Σ sub_context_i",
    )
    if auto_scale_osl:
        osl_base = st.number_input(
            "Base response (tokens)", min_value=100, max_value=10000,
            value=1000, step=100,
            help="Orchestrator's final response to user (independent of N)",
        )
        osl_alpha = st.slider(
            "α (instruction fraction)", min_value=0.05, max_value=0.50,
            value=0.25, step=0.05,
            help="Fraction of each sub-agent's context that comes from orchestrator instructions",
        )
        total_sub_ctx = sum(sa.context for sa in sub_agents_list)
        osl = osl_base + int(osl_alpha * total_sub_ctx)
        st.metric("Computed OSL", f"{osl:,} tokens",
                  help=f"{osl_base} + {osl_alpha:.2f} × {total_sub_ctx:,} = {osl:,}")
    else:
        osl = st.number_input(
            "OSL (orchestrator output / turn)", min_value=100, max_value=20000,
            value=4000, step=100,
        )

    st.markdown("---")
    st.header("Compaction")
    enable_compaction = st.checkbox("Enable Compaction", value=False)
    L_max = st.number_input(
        "L_max (context limit)", min_value=10000, max_value=1000000,
        value=200000, step=10000, disabled=not enable_compaction,
    )
    compression_ratio = st.slider(
        "Compression Ratio", min_value=2.0, max_value=20.0,
        value=10.0, step=1.0, disabled=not enable_compaction,
    )

# Build params and compute
params = AgenticSessionParams(
    system_len=system_len,
    new_isl=new_isl,
    osl=osl,
    turns=turns,
    sub_agents=sub_agents_list,
    enable_compaction=enable_compaction,
    L_max=L_max,
    compression_ratio=compression_ratio,
)
result = compute_session(params)

# ==============================================================================
# TAB 1 — Interactive Calculator
# ==============================================================================

with tab1:
    st.header("Session I/O Breakdown")

    N = len(params.sub_agents)
    sum_sub_osl = sum(sa.osl for sa in params.sub_agents)
    delta = new_isl + sum_sub_osl + osl
    st.markdown(
        f"**Config**: system={system_len:,} | new_isl={new_isl:,} | osl={osl:,} | "
        f"turns={turns} | N={N} | δ/turn={delta:,} tokens"
    )

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Orch R:W", f"{result.orch_rw_ratio:.2f}:1")
    with col2:
        st.metric("Sub-Agent R:W", f"{result.sub_rw_ratio:.2f}:1" if N > 0 else "N/A")
    with col3:
        st.metric("Compaction R:W", f"{result.compact_rw_ratio:.1f}:1" if result.num_compactions > 0 else "N/A")
    with col4:
        total_rw = result.total_reads / result.total_writes if result.total_writes > 0 else 0
        st.metric("Combined R:W", f"{total_rw:.2f}:1")
    with col5:
        st.metric("Compactions", f"{result.num_compactions}")

    st.markdown("---")

    # Donut charts: Reads breakdown, Writes breakdown, R:W by component (3-way)
    col_d1, col_d2, col_d3 = st.columns(3)

    with col_d1:
        st.subheader("Reads Breakdown")
        labels_r = ["Orchestrator", "Sub-Agents", "Compaction"]
        values_r = [result.orch_reads, result.sub_reads, result.compaction_reads]
        colors_r = ["#f87171", "#34d399", "#fbbf24"]
        fig_r = go.Figure(data=[go.Pie(
            labels=labels_r, values=values_r,
            hole=0.55, marker_colors=colors_r,
            textinfo="label+percent", textposition="outside",
        )])
        fig_r.update_layout(
            showlegend=False, height=350, margin=dict(t=30, b=30, l=10, r=10),
            annotations=[dict(text=f"{sum(values_r):,}<br>tokens", x=0.5, y=0.5,
                              font_size=14, showarrow=False)],
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with col_d2:
        st.subheader("Writes Breakdown")
        labels_w = ["Orchestrator", "Sub-Agents", "Compaction"]
        values_w = [result.orch_writes, result.sub_writes, result.compaction_writes]
        colors_w = ["#f87171", "#34d399", "#fbbf24"]
        fig_w = go.Figure(data=[go.Pie(
            labels=labels_w, values=values_w,
            hole=0.55, marker_colors=colors_w,
            textinfo="label+percent", textposition="outside",
        )])
        fig_w.update_layout(
            showlegend=False, height=350, margin=dict(t=30, b=30, l=10, r=10),
            annotations=[dict(text=f"{sum(values_w):,}<br>tokens", x=0.5, y=0.5,
                              font_size=14, showarrow=False)],
        )
        st.plotly_chart(fig_w, use_container_width=True)

    with col_d3:
        st.subheader("R:W by Component")
        fig_bar = go.Figure()
        components = ["Orchestrator", "Sub-Agents", "Compaction", "Combined"]
        reads_vals = [
            result.orch_reads,
            result.sub_reads,
            result.compaction_reads,
            result.total_reads,
        ]
        writes_vals = [
            result.orch_writes,
            result.sub_writes,
            result.compaction_writes,
            result.total_writes,
        ]
        fig_bar.add_trace(go.Bar(
            name="Reads", x=components, y=reads_vals,
            marker_color="#6366f1",
        ))
        fig_bar.add_trace(go.Bar(
            name="Writes", x=components, y=writes_vals,
            marker_color="#fb923c",
        ))
        fig_bar.update_layout(
            barmode="group", height=350,
            margin=dict(t=30, b=30, l=10, r=10),
            yaxis_title="Tokens/session",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Detailed metrics table
    st.markdown("### Detailed Token Counts")
    import pandas as pd
    detail_data = {
        "Component": ["Orchestrator", "Sub-Agents", "Compaction", "**Total**"],
        "Reads (tokens)": [
            f"{result.orch_reads:,}", f"{result.sub_reads:,}",
            f"{result.compaction_reads:,}", f"{result.total_reads:,}",
        ],
        "Writes (tokens)": [
            f"{result.orch_writes:,}", f"{result.sub_writes:,}",
            f"{result.compaction_writes:,}", f"{result.total_writes:,}",
        ],
        "R:W Ratio": [
            f"{result.orch_rw_ratio:.2f}:1",
            f"{result.sub_rw_ratio:.2f}:1" if N > 0 else "N/A",
            f"{result.compact_rw_ratio:.1f}:1" if result.num_compactions > 0 else "N/A",
            f"{total_rw:.2f}:1",
        ],
    }
    st.table(pd.DataFrame(detail_data))

    # Per-turn cumulative R:W ratio line chart
    st.markdown("### Per-Turn Cumulative R:W Ratio")
    snapshots = compute_session_per_turn(params)
    turn_nums = [s.turn for s in snapshots]
    orch_ratios = [s.orch_rw_ratio for s in snapshots]
    combined_ratios = [s.combined_rw_ratio for s in snapshots]
    compact_turns = [s.turn for s in snapshots if s.is_compaction_turn]
    compact_ratios = [s.orch_rw_ratio for s in snapshots if s.is_compaction_turn]

    fig_sawtooth = go.Figure()
    fig_sawtooth.add_trace(go.Scatter(
        x=turn_nums, y=orch_ratios, mode="lines",
        name="Orchestrator R:W", line=dict(color="#f87171", width=2),
    ))
    fig_sawtooth.add_trace(go.Scatter(
        x=turn_nums, y=combined_ratios, mode="lines",
        name="Combined R:W", line=dict(color="#6366f1", width=2, dash="dash"),
    ))
    if compact_turns:
        fig_sawtooth.add_trace(go.Scatter(
            x=compact_turns, y=compact_ratios, mode="markers",
            name="Compaction event", marker=dict(color="#fbbf24", size=10, symbol="diamond"),
        ))
    if N > 0:
        sub_rw_const = result.sub_rw_ratio
        fig_sawtooth.add_trace(go.Scatter(
            x=[turn_nums[0], turn_nums[-1]], y=[sub_rw_const, sub_rw_const],
            mode="lines", name=f"Sub-Agent R:W ({sub_rw_const:.2f})",
            line=dict(color="#34d399", width=1.5, dash="dot"),
        ))
    fig_sawtooth.update_layout(
        height=350,
        margin=dict(t=30, b=30, l=10, r=10),
        xaxis_title="Turn",
        yaxis_title="Cumulative R:W Ratio",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_sawtooth, use_container_width=True)
    if enable_compaction and result.num_compactions > 0:
        st.caption(
            "Sawtooth pattern: ratio rises as context accumulates (quadratic reads), "
            "drops after compaction resets stored context, then recovers. "
            "The envelope still trends upward over time."
        )

    # Per-turn I/O Profile (bandwidth/burstiness)
    st.markdown("### Per-Turn I/O Profile (Bandwidth Sizing)")
    io_profile = compute_io_profile(params)

    turn_nums_io = [p.turn for p in io_profile]
    fig_io = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Reads per Turn (tokens)", "Writes per Turn (tokens)"),
        vertical_spacing=0.08,
    )

    # Reads: stacked bars (orch + sub + compaction)
    fig_io.add_trace(go.Bar(
        x=turn_nums_io, y=[p.orch_read for p in io_profile],
        name="Orch Read", marker_color="#f87171",
    ), row=1, col=1)
    if N > 0:
        fig_io.add_trace(go.Bar(
            x=turn_nums_io, y=[p.sub_read for p in io_profile],
            name="Sub Read", marker_color="#34d399",
        ), row=1, col=1)
    if enable_compaction:
        fig_io.add_trace(go.Bar(
            x=turn_nums_io, y=[p.compact_read for p in io_profile],
            name="Compact Read", marker_color="#fbbf24",
        ), row=1, col=1)

    # Writes: stacked bars
    fig_io.add_trace(go.Bar(
        x=turn_nums_io, y=[p.orch_write for p in io_profile],
        name="Orch Write", marker_color="#f87171", showlegend=False,
    ), row=2, col=1)
    if N > 0:
        fig_io.add_trace(go.Bar(
            x=turn_nums_io, y=[p.sub_write for p in io_profile],
            name="Sub Write", marker_color="#34d399", showlegend=False,
        ), row=2, col=1)
    if enable_compaction:
        fig_io.add_trace(go.Bar(
            x=turn_nums_io, y=[p.compact_write for p in io_profile],
            name="Compact Write", marker_color="#fbbf24", showlegend=False,
        ), row=2, col=1)

    fig_io.update_layout(
        barmode="stack", height=500,
        margin=dict(t=40, b=30, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0.5, xanchor="center"),
    )
    fig_io.update_xaxes(title_text="Turn", row=2, col=1)
    st.plotly_chart(fig_io, use_container_width=True)

    # Bandwidth sizing metrics
    peak_read = max(p.total_read for p in io_profile)
    peak_write = max(p.total_write for p in io_profile)
    steady_write = delta + (sum(sa.context + sa.osl for sa in params.sub_agents))
    compact_turns = [p for p in io_profile if p.is_compaction_turn]
    peak_asymmetry = max((p.rw_asymmetry for p in io_profile), default=0)
    steady_asymmetry = io_profile[0].rw_asymmetry if io_profile else 0

    st.markdown("#### Bandwidth Sizing Summary")
    col_bw1, col_bw2, col_bw3, col_bw4 = st.columns(4)
    with col_bw1:
        st.metric("Peak Read Burst", f"{peak_read:,} tok",
                  help="Maximum single-turn read (driven by compaction or late-session context)")
    with col_bw2:
        st.metric("Peak Write Burst", f"{peak_write:,} tok",
                  help="Maximum single-turn write")
    with col_bw3:
        st.metric("Peak R:W Asymmetry", f"{peak_asymmetry:.1f}:1",
                  help="Max read/write ratio in any single turn")
    with col_bw4:
        if compact_turns:
            compact_asym = compact_turns[0].compact_read / compact_turns[0].compact_write if compact_turns[0].compact_write > 0 else 0
            st.metric("Compaction Asymmetry", f"{compact_asym:.1f}:1",
                      help=f"= compression_ratio ({compression_ratio:.0f}x): reads full context, writes 1/{compression_ratio:.0f}th")
        else:
            st.metric("Compaction Asymmetry", "N/A")

    st.caption(
        f"**Storage implications**: Size read BW for compaction bursts ({peak_read:,} tok peak), "
        f"write BW for steady-state append ({delta:,} tok/turn orch + {sum(sa.context + sa.osl for sa in params.sub_agents):,} tok/turn subs). "
        f"Compaction creates {compression_ratio:.0f}:1 read-heavy bursts every ~{int((params.L_max - params.system_len) / delta) if delta > 0 else 0} turns."
    )

    # Formulas reference
    with st.expander("Formulas"):
        osl_formula = f"manual = {osl:,}"
        if auto_scale_osl:
            osl_formula = f"base + α × Σ sub_ctx = {osl_base} + {osl_alpha:.2f} × {total_sub_ctx:,} = **{osl:,}**"
        st.markdown(f"""
**Orchestrator OSL:**
- {osl_formula}
- Scales with N: orchestrator must produce instructions for each sub-agent

**Orchestrator per turn:**
- δ = new_isl + Σ(osl_sub_i) + osl_orch = {new_isl} + {sum_sub_osl} + {osl} = **{delta:,}**
- read(t) = S + (t-1) × δ  →  grows quadratically over session
- write(t) = δ  →  constant each turn

**Sub-Agents per turn (each i):**
- read_i = context_i (prefill)
- write_i = context_i + osl_i (full KV)
- Total: read = Σ context_i = {sum(sa.context for sa in params.sub_agents):,} | write = Σ(context_i + osl_i) = {sum(sa.context + sa.osl for sa in params.sub_agents):,}

**Compaction** (if enabled, triggers when stored + δ > L_max):
- Reads full context, writes compressed version (÷ {compression_ratio:.0f})
""")


# ==============================================================================
# TAB 2 — Sweep Heatmaps
# ==============================================================================

with tab2:
    st.header("Sweep: Turns × Sub-Agents")
    st.markdown("Heatmaps showing how R:W ratios and I/O share change across the parameter space.")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        max_turns = st.slider("Max Turns", min_value=10, max_value=200, value=100, step=10)
        turn_step = st.slider("Turn Step", min_value=1, max_value=20, value=5)
    with col_s2:
        max_n = st.slider("Max Sub-Agents", min_value=10, max_value=500, value=100, step=10)
        n_step = st.slider("N Step", min_value=1, max_value=50, value=5)
    with col_s3:
        sweep_compact = st.checkbox("Enable Compaction (sweep)", value=False)
        sweep_lmax = st.number_input("L_max (sweep)", value=200000, step=10000,
                                     disabled=not sweep_compact, key="sweep_lmax")

    turns_range = list(range(1, max_turns + 1, turn_step))
    n_range = list(range(0, max_n + 1, n_step))

    default_sub = SubAgentParams(
        context=sub_agents_list[0].context if sub_agents_list else 4000,
        osl=sub_agents_list[0].osl if sub_agents_list else 1000,
    )

    base_sweep = AgenticSessionParams(
        system_len=system_len,
        new_isl=new_isl,
        osl=osl,
        enable_compaction=sweep_compact,
        L_max=sweep_lmax if sweep_compact else 200000,
        compression_ratio=compression_ratio,
    )

    sweep_osl_auto = None
    if auto_scale_osl:
        sweep_osl_auto = OslAutoScale(base_response=osl_base, alpha=osl_alpha)

    with st.spinner("Computing sweep..."):
        sweep_data = compute_sweep(base_sweep, turns_range, n_range, default_sub, osl_auto=sweep_osl_auto)

    fig_heatmaps = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            "Orchestrator R:W Ratio",
            "Sub-Agent R:W Ratio",
            "Compaction R:W Ratio",
            "Orchestrator I/O Share (%)",
            "Sub-Agent I/O Share (%)",
            "Compaction I/O Share (%)",
        ),
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )

    fig_heatmaps.add_trace(go.Heatmap(
        z=sweep_data["orch_rw_ratio"], x=n_range, y=turns_range,
        colorscale="Blues", name="Orch R:W",
        colorbar=dict(title="Ratio", x=0.28, len=0.35, y=0.8),
    ), row=1, col=1)

    fig_heatmaps.add_trace(go.Heatmap(
        z=sweep_data["sub_rw_ratio"], x=n_range, y=turns_range,
        colorscale="Greens", name="Sub R:W",
        colorbar=dict(title="Ratio", x=0.64, len=0.35, y=0.8),
    ), row=1, col=2)

    fig_heatmaps.add_trace(go.Heatmap(
        z=sweep_data["compact_rw_ratio"], x=n_range, y=turns_range,
        colorscale="YlOrBr", name="Compact R:W",
        colorbar=dict(title="Ratio", x=1.0, len=0.35, y=0.8),
    ), row=1, col=3)

    orch_share_pct = [[v * 100 for v in row] for row in sweep_data["orch_io_share"]]
    sub_share_pct = [[v * 100 for v in row] for row in sweep_data["sub_io_share"]]
    compact_share_pct = [[v * 100 for v in row] for row in sweep_data["compact_io_share"]]

    fig_heatmaps.add_trace(go.Heatmap(
        z=orch_share_pct, x=n_range, y=turns_range,
        colorscale="Reds", name="Orch %",
        colorbar=dict(title="%", x=0.28, len=0.35, y=0.2),
    ), row=2, col=1)

    fig_heatmaps.add_trace(go.Heatmap(
        z=sub_share_pct, x=n_range, y=turns_range,
        colorscale="Teal", name="Sub %",
        colorbar=dict(title="%", x=0.64, len=0.35, y=0.2),
    ), row=2, col=2)

    fig_heatmaps.add_trace(go.Heatmap(
        z=compact_share_pct, x=n_range, y=turns_range,
        colorscale="Oranges", name="Compact %",
        colorbar=dict(title="%", x=1.0, len=0.35, y=0.2),
    ), row=2, col=3)

    fig_heatmaps.update_xaxes(title_text="Number of Sub-Agents")
    fig_heatmaps.update_yaxes(title_text="Turns")
    fig_heatmaps.update_layout(height=900, margin=dict(t=60, b=40))

    st.plotly_chart(fig_heatmaps, use_container_width=True)

    # Summary insights
    st.markdown("### Key Observations")
    st.markdown(f"""
- **Orchestrator R:W ratio increases with turns** — context grows quadratically (reads) while writes are linear.
- **Sub-Agent R:W ratio is constant** at {default_sub.context}/{default_sub.context + default_sub.osl} = **{default_sub.context / (default_sub.context + default_sub.osl):.2f}:1** (independent of turns/N).
- **Compaction R:W ratio = compression_ratio** ({compression_ratio:.0f}:1) — each compaction reads the full context and writes 1/{compression_ratio:.0f}th.
- **Compaction I/O share grows** with both turns and N — higher δ triggers compaction more frequently.
- **Sub-agent I/O share** (with compaction separated out) now shows true sub-agent dominance without the compaction overhead masking it.
""")

    with st.expander("Interpretation Guide"):
        st.markdown("""
**Reading the charts:**
- **Top-left (Orch R:W)**: Pure orchestrator reads/writes (no compaction). Grows with turns.
- **Top-middle (Sub R:W)**: Constant = `context / (context + osl)` per sub-agent.
- **Top-right (Compact R:W)**: Should equal compression_ratio (reads full, writes 1/c).
  Shows 0 where compaction hasn't triggered.
- **Bottom-left (Orch %)**: Pure orchestrator fraction. Drops as N and compaction grow.
- **Bottom-middle (Sub %)**: True sub-agent share — no longer capped by hidden compaction overhead.
- **Bottom-right (Compact %)**: Reveals the "hidden cost" — compaction's share of total I/O
  grows with turns × N because larger δ triggers compaction more often.
""")
