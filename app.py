"""Incremento — AI-Powered Incrementality & Causal MMM B2B SaaS Dashboard."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import importlib
import engine
importlib.reload(engine)

NAVY = "#002060"
RED = "#C00000"
BLUE = "#42719B"
GREY = "#8C96A5"
GREEN = "#1B7F4B"

st.set_page_config(
    page_title="Incremento | Causal Marketing Measurement",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .saas-header {
        background: linear-gradient(90deg, #002060 0%, #163b82 100%);
        color: white;
        padding: 1.1rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    .saas-header h1 { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.3px; }
    .saas-header p { margin: 0.25rem 0 0 0; font-size: 0.92rem; opacity: 0.88; }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5e9f0;
        border-left: 4px solid #002060;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #5c667a; text-transform: uppercase; letter-spacing: 0.4px; font-weight: 600; }
    .kpi-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; margin-top: 0.2rem; }
    .kpi-sub { font-size: 0.8rem; color: #475569; margin-top: 0.15rem; }
    .novelty-badge {
        display: inline-block;
        background: #eef4ff;
        color: #002060;
        border: 1px solid #bfd3ff;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str, accent: str = NAVY) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _guess_index(cols: List[str], candidates: List[str], default: int = 0) -> int:
    lower_map = {c.lower(): i for i, c in enumerate(cols)}
    for cand in candidates:
        for col_lower, idx in lower_map.items():
            if cand in col_lower:
                return idx
    return default


def prepare_uploaded_dataframe(
    raw: pd.DataFrame,
    region_col: str,
    time_col: str,
    sales_col: str,
    spend_cols: List[str],
    test_col: str,
) -> Tuple[pd.DataFrame, List[str], bool]:
    """Normalize any uploaded CSV into Incremento's internal schema."""
    d = pd.DataFrame()
    d["region"] = "National" if region_col == "(None — National)" else raw[region_col].astype(str)

    # Convert time column to 0..N-1 integer week index
    t_series = raw[time_col]
    if pd.api.types.is_numeric_dtype(t_series):
        unique_t = sorted(t_series.unique())
        t_map = {v: i for i, v in enumerate(unique_t)}
        d["week"] = t_series.map(t_map).astype(int)
    else:
        parsed = pd.to_datetime(t_series, errors="coerce")
        if parsed.notna().all():
            unique_t = sorted(parsed.unique())
            t_map = {v: i for i, v in enumerate(unique_t)}
            d["week"] = parsed.map(t_map).astype(int)
        else:
            unique_t = list(dict.fromkeys(t_series.astype(str)))
            t_map = {v: i for i, v in enumerate(unique_t)}
            d["week"] = t_series.astype(str).map(t_map).astype(int)

    d["sales"] = pd.to_numeric(raw[sales_col], errors="coerce").fillna(0.0)

    active_channels: List[str] = []
    for col in spend_cols:
        key = col.lower().replace("spend_", "").strip().replace(" ", "_")
        active_channels.append(key)
        d[f"spend_{key}"] = pd.to_numeric(raw[col], errors="coerce").fillna(0.0)

    has_geo_exp = False
    if test_col != "(None — No Experiment)":
        vals = raw[test_col]
        if pd.api.types.is_bool_dtype(vals):
            d["is_test"] = vals.astype(bool)
        else:
            d["is_test"] = vals.astype(str).str.lower().isin(["1", "true", "yes", "test", "t"])
        has_geo_exp = d["is_test"].nunique() > 1 and d["region"].nunique() > 1
    else:
        regions = sorted(d["region"].unique())
        test_set = set(regions[: len(regions) // 2])
        d["is_test"] = d["region"].isin(test_set)

    # Aggregate if duplicate region-week rows exist
    agg_dict = {"sales": "sum", "is_test": "max"}
    for c in active_channels:
        agg_dict[f"spend_{c}"] = "sum"
    d = d.groupby(["region", "week"], as_index=False).agg(agg_dict).sort_values(["region", "week"])
    return d, active_channels, has_geo_exp


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 📊 Incremento")
    st.caption("Causal Incrementality & MMM SaaS • v1.0")
    st.divider()

    data_mode = st.radio(
        "Dataset Mode",
        [
            "Prototype Benchmark (SEED = 7)",
            "Custom Synthetic Simulation",
            "Upload Any Brand CSV",
        ],
        index=0,
    )

    active_channels: List[str] = list(engine.CHANNELS)
    pause_window: Tuple[int, int] = engine.PAUSE
    pre_window: Tuple[int, int] = (18, 29)
    sc_pre_window: Tuple[int, int] = (0, 29)
    anchor_channel: str = "meta"
    has_geo_exp: bool = True

    if data_mode == "Prototype Benchmark (SEED = 7)":
        seed = 7
        true_eff = dict(engine.TRUE_EFFECT)
        decay = engine.DECAY
        hmult = 1.2
        df = engine.make_data(seed=seed, true_effect=true_eff, decay=decay)
        has_truth = True
    elif data_mode == "Custom Synthetic Simulation":
        seed = int(st.number_input("Simulation Seed", min_value=0, max_value=999, value=7, step=1))
        meta_eff = st.slider("True Meta Effect", 0.00, 0.35, 0.20, 0.02)
        google_eff = st.slider("True Google Effect", 0.00, 0.25, 0.04, 0.02)
        mkt_eff = st.slider("True Marketplace Effect", 0.00, 0.25, 0.10, 0.02)
        decay = st.slider("Adstock Decay (λ)", 0.0, 0.8, 0.4, 0.05)
        hmult = st.slider("Saturation Scale Multiplier", 0.6, 2.0, 1.2, 0.1)
        true_eff = {"meta": meta_eff, "google": google_eff, "marketplace": mkt_eff}
        df = engine.make_data(seed=seed, true_effect=true_eff, decay=decay)
        has_truth = True
    else:
        decay = st.slider("Adstock Decay (λ)", 0.0, 0.8, 0.4, 0.05)
        hmult = st.slider("Saturation Scale Multiplier", 0.6, 2.0, 1.2, 0.1)
        uploaded = st.file_uploader("Upload Any Weekly/Daily CSV", type=["csv"])
        sample_csv = engine.make_data(seed=7)[
            ["region", "week", "sales", "spend_meta", "spend_google", "spend_marketplace", "is_test"]
        ].to_csv(index=False)
        st.download_button(
            "Download Sample CSV Template",
            data=sample_csv,
            file_name="incremento_sample_brand.csv",
            mime="text/csv",
        )

        if uploaded is not None:
            raw_df = pd.read_csv(uploaded)
            cols = list(raw_df.columns)
            numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(raw_df[c])]

            st.markdown("##### Column Mapping")
            region_opts = ["(None — National)"] + cols
            region_col = st.selectbox("Region / Geo Column", region_opts, index=_guess_index(region_opts, ["region", "geo", "city", "state"], 0))
            time_col = st.selectbox("Week / Date Column", cols, index=_guess_index(cols, ["week", "date", "period", "time"], 0))
            sales_col = st.selectbox("Sales / Revenue Column", numeric_cols or cols, index=_guess_index(numeric_cols or cols, ["sales", "rev", "gmv", "order"], 0))

            default_spends = [c for c in numeric_cols if c != sales_col and any(k in c.lower() for k in ["spend", "cost", "meta", "google", "fb", "mkt", "marketplace", "amazon", "tv", "ad"])]
            if not default_spends:
                default_spends = [c for c in numeric_cols if c not in {sales_col, time_col}][:3]
            spend_cols = st.multiselect("Ad Spend Channels", [c for c in numeric_cols if c != sales_col], default=default_spends)

            test_opts = ["(None — No Experiment)"] + cols
            test_col = st.selectbox("Test/Control Column (Optional)", test_opts, index=_guess_index(test_opts, ["is_test", "test_group", "holdout", "group"], 0))

            if len(spend_cols) < 1:
                st.error("Please select at least 1 ad spend channel column.")
                st.stop()

            df, active_channels, has_geo_exp = prepare_uploaded_dataframe(
                raw_df, region_col, time_col, sales_col, spend_cols, test_col
            )
            has_truth = False

            max_w = int(df["week"].max())
            if has_geo_exp and max_w >= 4:
                p_start = int(max(1, max_w // 2))
                p_end = int(min(max_w, p_start + max(1, max_w // 8)))
                pause_window = st.slider("Experiment Pause Window (Weeks)", 0, max_w, (p_start, p_end))
                anchor_channel = st.selectbox("Paused Channel", active_channels, index=0)
                pre_start = max(0, pause_window[0] - (pause_window[1] - pause_window[0] + 6))
                pre_window = (pre_start, max(0, pause_window[0] - 1))
                sc_pre_window = (0, max(0, pause_window[0] - 1))
        else:
            st.info("Showing Benchmark (SEED = 7) until a CSV is uploaded.")
            df = engine.make_data(seed=7)
            has_truth = True

    st.divider()
    st.markdown("#### Novelty & Optimizer Controls")
    cal_weight = st.slider(
        "Experiment Calibration Weight",
        min_value=0.0,
        max_value=40.0,
        value=15.0 if has_geo_exp else 0.0,
        step=2.5,
        help="0 = Uncalibrated baseline MMM. Higher values anchor the tested channel's MMM estimate to the geo-experiment causal lift.",
    )
    max_shift = st.slider(
        "Max Channel Budget Shift (±%)",
        min_value=10,
        max_value=60,
        value=40,
        step=5,
    ) / 100.0


# ---------------- Core Computations ----------------
claims = engine.compute_platform_claims(df, channels=active_channels)
did = engine.did_estimate(df, pre=pre_window, post=pause_window, test_channel=anchor_channel) if has_geo_exp else {"share": 0.0, "lost": 0.0, "iroas": 0.0}
sc = engine.synth_control(df, pre=sc_pre_window, post=pause_window, test_channel=anchor_channel) if has_geo_exp else {"share": 0.0, "actual": pd.Series(dtype=float), "pred": pd.Series(dtype=float), "weights": {}, "iroas": 0.0}
truth = engine.truth_experiment(df, post=pause_window) if has_truth else None

d_all = engine.mmm_prep(df, channels=active_channels, decay=decay, hmult=hmult)
b_uncal = engine.mmm_fit(d_all, channels=active_channels)
mmm_uncal = engine.mmm_iroas(d_all, b_uncal, channels=active_channels)

effective_cal_weight = cal_weight if has_geo_exp else 0.0
b_cal = engine.mmm_fit_calibrated(
    d_all,
    channels=active_channels,
    anchor_channel=anchor_channel,
    anchor_iroas=did["iroas"],
    cal_weight=effective_cal_weight,
)
mmm_cal = engine.mmm_iroas(d_all, b_cal, channels=active_channels)
naive = engine.naive_regression_roas(df, channels=active_channels)
bt = engine.run_backtest(df, channels=active_channels, decay=decay, hmult=hmult)

linear_advice = engine.budget_advice_linear(claims["spend_total"], mmm_cal, channels=active_channels)
opt_advice = engine.optimize_budget_nonlinear(d_all, b_cal, channels=active_channels, max_shift=max_shift, decay=decay)


# ---------------- Header ----------------
st.markdown(
    """
    <div class="saas-header">
        <h1>Incremento — Causal Marketing Measurement &amp; MMM</h1>
        <p>Telling real incremental sales from inflated platform credit • Experiment-Calibrated MMM + Non-Linear Budget Optimizer</p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card(
        "Total Brand Sales",
        f"₹{claims['total_sales'] / 1e4:.1f} Cr",
        f"{df['region'].nunique()} regions × {df['week'].nunique()} weeks",
        NAVY,
    )
with c2:
    if has_truth:
        kpi_card(
            "Platform Claim vs. Truth",
            f"{claims['claimed_pct_of_sales']:.0f}% vs {claims['true_ad_pct_of_sales']:.0f}%",
            "Platforms double-count overlapping sales",
            RED,
        )
    else:
        kpi_card(
            "Total Ad Spend",
            f"₹{sum(claims['spend_total'].values()) / 1e4:.2f} Cr",
            f"Across {len(active_channels)} mapped channels",
            BLUE,
        )
with c3:
    kpi_card(
        "MMM Backtest Error (MAPE)",
        f"{bt['mape']:.1f}%",
        f"Out-of-sample weeks {bt['split_week']}+ (Target < 15%)",
        GREEN if bt["mape"] < 15 else RED,
    )
with c4:
    kpi_card(
        "Optimizer Incremental Gain",
        f"+₹{opt_advice['expected_lift_cr']:.2f} Cr",
        "Zero extra budget • Saturation-aware",
        BLUE,
    )

st.write("")

tabs = st.tabs(
    [
        "1. Executive Overview",
        "2. Geo Experiment (Layer 1)",
        "3. MMM & Calibration (Layer 2 & 3)",
        "4. Budget Optimizer",
        "5. 25-Seed Validation & IPR",
    ]
)


# ---------------- TAB 1: EXECUTIVE OVERVIEW ----------------
with tabs[0]:
    col_l, col_r = st.columns([1.0, 1.35])

    with col_l:
        if has_truth:
            st.subheader("Credit Claimed vs. Real Sales")
            bar_df = pd.DataFrame(
                {
                    "Category": ["Claimed by Platforms", "Actual Total Sales", "Really Created by Ads"],
                    "₹ Crore": [
                        sum(claims["claimed"].values()) / 1e4,
                        claims["total_sales"] / 1e4,
                        sum(claims["true_extra"].values()) / 1e4,
                    ],
                }
            )
            fig_claim = px.bar(
                bar_df,
                x="Category",
                y="₹ Crore",
                color="Category",
                color_discrete_map={
                    "Claimed by Platforms": RED,
                    "Actual Total Sales": NAVY,
                    "Really Created by Ads": BLUE,
                },
                text=bar_df["₹ Crore"].map(lambda v: f"₹{v:.1f} Cr"),
            )
            fig_claim.update_traces(textposition="outside", showlegend=False)
            fig_claim.update_layout(height=360, margin=dict(t=20, b=20, l=10, r=10), yaxis_title="₹ Crore", xaxis_title="")
            st.plotly_chart(fig_claim, use_container_width=True)
        else:
            st.subheader("Incremental Sales by Channel (MMM)")
            contrib = engine.mmm_channel_contributions(d_all, b_cal, channels=active_channels)
            cdf = pd.DataFrame(
                {
                    "Channel": [engine.format_channel_label(c) for c in active_channels],
                    "Incremental Sales (₹ Cr)": [contrib[c] / 1e4 for c in active_channels],
                }
            )
            fig_c = px.bar(cdf, x="Channel", y="Incremental Sales (₹ Cr)", color="Channel", text_auto=".2f")
            fig_c.update_layout(height=360, showlegend=False, margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_c, use_container_width=True)

    with col_r:
        st.subheader("ROAS Reality Check by Channel")
        comp_rows = []
        for c in active_channels:
            label = engine.format_channel_label(c)
            if has_truth:
                comp_rows.append({"Channel": label, "Method": "Platform-Claimed ROAS", "ROAS": claims["claimed"][c] / max(claims["spend_total"][c], 1e-9)})
            comp_rows.append({"Channel": label, "Method": "Simple Regression", "ROAS": naive[c]})
            comp_rows.append({"Channel": label, "Method": "Incremento MMM (Baseline)", "ROAS": mmm_uncal[c]})
            if effective_cal_weight > 0:
                comp_rows.append({"Channel": label, "Method": "Calibrated MMM (Novelty)", "ROAS": mmm_cal[c]})
            if has_truth:
                comp_rows.append({"Channel": label, "Method": "True iROAS (Simulated)", "ROAS": claims["true_extra"][c] / max(claims["spend_total"][c], 1e-9)})

        comp_df = pd.DataFrame(comp_rows)
        fig_roas = px.bar(
            comp_df,
            x="Channel",
            y="ROAS",
            color="Method",
            barmode="group",
            color_discrete_map={
                "Platform-Claimed ROAS": RED,
                "Simple Regression": GREY,
                "Incremento MMM (Baseline)": BLUE,
                "Calibrated MMM (Novelty)": GREEN,
                "True iROAS (Simulated)": NAVY,
            },
        )
        fig_roas.update_layout(
            height=360,
            margin=dict(t=20, b=20, l=10, r=10),
            yaxis_title="Return per ₹1 Spent",
            xaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_roas, use_container_width=True)

    best_lbl = engine.format_channel_label(linear_advice["best"])
    worst_lbl = engine.format_channel_label(linear_advice["worst"])
    st.info(
        f"**Key Finding:** Strongest incremental channel is **{best_lbl}** (iROAS = **{mmm_cal[linear_advice['best']]:.2f}**), "
        f"while **{worst_lbl}** has the lowest return (iROAS = **{mmm_cal[linear_advice['worst']]:.2f}**; "
        f"naive regression over-credits it at **{naive[linear_advice['worst']]:.2f}**)."
    )


# ---------------- TAB 2: GEO EXPERIMENT ----------------
with tabs[1]:
    if not has_geo_exp:
        st.warning(
            "No multi-region Test/Control split detected in this dataset. "
            "Upload a CSV with a `region` column and a `is_test` column to run Layer 1 Geo-Holdout DiD & Synthetic Control. "
            "Layers 2 & 3 (MMM + Saturation Budget Optimizer) are still fully active!"
        )
    else:
        st.subheader(
            f"Layer 1: Geo-Holdout Experiment ({engine.format_channel_label(anchor_channel)} Paused Weeks {pause_window[0]}–{pause_window[1]})"
        )
        weekly = df.groupby(["week", "is_test"])["sales"].sum().unstack()
        pre_slice = weekly.loc[pre_window[0] : pre_window[1]]
        if pre_slice.empty:
            pre_slice = weekly.iloc[: max(1, len(weekly) // 2)]
        weekly_idx = weekly / pre_slice.mean()

        fig_exp = go.Figure()
        fig_exp.add_trace(go.Scatter(x=weekly_idx.index, y=weekly_idx[False], mode="lines", name="Control (Ads On)", line=dict(color=NAVY, width=2.5)))
        fig_exp.add_trace(go.Scatter(x=weekly_idx.index, y=weekly_idx[True], mode="lines", name="Test (Paused)", line=dict(color=RED, width=2.5)))
        fig_exp.add_vrect(x0=pause_window[0], x1=pause_window[1], fillcolor=GREY, opacity=0.18, line_width=0, annotation_text="Pause Window", annotation_position="top left")
        fig_exp.update_layout(
            height=370,
            xaxis_title="Week",
            yaxis_title="Sales Index (Pre-Pause = 1.0)",
            margin=dict(t=25, b=20, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_exp, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("DiD Lift Share", f"{100 * did['share']:.1f}%")
        m2.metric("Synthetic Control Lift", f"{100 * sc['share']:.1f}%")
        m3.metric(f"{engine.format_channel_label(anchor_channel)} Exp iROAS", f"{did['iroas']:.2f}")
        if truth is not None:
            m4.metric("True Pause Lift (Sim)", f"{100 * truth['share']:.1f}%", f"True iROAS: {truth['iroas']:.2f}")
        else:
            m4.metric("SC Experiment iROAS", f"{sc['iroas']:.2f}")

        st.divider()
        col_w, col_d = st.columns(2)
        with col_w:
            st.markdown("##### Synthetic Control Donor Weights")
            w_df = pd.DataFrame(
                {"Control Region": list(sc["weights"].keys()), "Weight": list(sc["weights"].values())}
            ).sort_values("Weight", ascending=False)
            fig_w = px.bar(w_df, x="Control Region", y="Weight", color_discrete_sequence=[BLUE])
            fig_w.update_layout(height=270, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_w, use_container_width=True)

        with col_d:
            st.markdown('<span class="novelty-badge">NOVELTY • AUTOMATED EXPERIMENT DESIGNER</span>', unsafe_allow_html=True)
            st.markdown("##### Pre-Test Geo-Split Matcher")
            split_info = engine.design_optimal_geosplit(df, pre_end=sc_pre_window[1])
            st.write("Evaluated **120 candidate region splits** on pre-period trajectory RMSE:")
            st.write(f"- **Current Split RMSE:** `{split_info['current_rmse']:.4f}`")
            st.write(f"- **Recommended Split RMSE:** `{split_info['best_rmse']:.4f}` (**{split_info['improvement_pct']:.1f}%** tighter balance)")
            st.caption(f"Recommended Test Regions: {', '.join(split_info['best_test'])}")


# ---------------- TAB 3: MMM & CALIBRATION ----------------
with tabs[2]:
    st.markdown('<span class="novelty-badge">NOVELTY • CLOSED-LOOP EXPERIMENT CALIBRATION</span>', unsafe_allow_html=True)
    st.subheader("Layer 2 & 3: Marketing Mix Model & Causal Calibration")

    cal_table = pd.DataFrame(
        {
            "Channel": [engine.format_channel_label(c) for c in active_channels],
            "Uncalibrated MMM iROAS": [round(mmm_uncal[c], 2) for c in active_channels],
            f"Calibrated MMM iROAS (λ={effective_cal_weight:g})": [round(mmm_cal[c], 2) for c in active_channels],
            "Geo-Experiment Anchor": [round(did["iroas"], 2) if (has_geo_exp and c == anchor_channel) else "—" for c in active_channels],
            **(
                {"True iROAS": [round(claims["true_extra"][c] / max(claims["spend_total"][c], 1e-9), 2) for c in active_channels]}
                if has_truth
                else {}
            ),
        }
    )
    st.dataframe(cal_table, use_container_width=True, hide_index=True)

    col_sat, col_bt = st.columns(2)
    with col_sat:
        st.markdown("##### Learned Saturation Curves (Diminishing Returns)")
        curves = engine.compute_saturation_curves(d_all, b_cal, channels=active_channels, decay=decay)
        fig_sat = px.line(curves, x="spend_cr", y="incremental_sales_cr", color="channel")
        contrib_now = engine.mmm_channel_contributions(d_all, b_cal, channels=active_channels)
        for c in active_channels:
            fig_sat.add_trace(
                go.Scatter(
                    x=[claims["spend_total"][c] / 1e4],
                    y=[contrib_now[c] / 1e4],
                    mode="markers",
                    marker=dict(size=10, symbol="diamond", color="black"),
                    name=f"{engine.format_channel_label(c)} Current",
                    showlegend=False,
                )
            )
        fig_sat.update_layout(
            height=340,
            xaxis_title="Channel Spend (₹ Crore)",
            yaxis_title="Incremental Sales (₹ Crore)",
            margin=dict(t=15, b=15, l=10, r=10),
        )
        st.plotly_chart(fig_sat, use_container_width=True)

    with col_bt:
        st.markdown(f"##### Out-of-Sample Backtest (MAPE = {bt['mape']:.1f}%)")
        tr = bt["test_rows"]
        agg_bt = tr.groupby("week")[["y", "pred_y"]].mean().reset_index()
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=agg_bt["week"], y=agg_bt["y"], mode="lines+markers", name="Actual Sales (Scaled)", line=dict(color=NAVY, width=2.5)))
        fig_bt.add_trace(go.Scatter(x=agg_bt["week"], y=agg_bt["pred_y"], mode="lines+markers", name="MMM Prediction", line=dict(color=RED, width=2.5, dash="dash")))
        fig_bt.update_layout(
            height=340,
            xaxis_title="Held-Out Week",
            yaxis_title="Mean Scaled Sales",
            margin=dict(t=15, b=15, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_bt, use_container_width=True)


# ---------------- TAB 4: BUDGET OPTIMIZER ----------------
with tabs[3]:
    st.subheader("Actionable Budget Advice & Saturation-Aware Reallocation")
    st.dataframe(linear_advice["table"].drop(columns=["channel_key"]), use_container_width=True, hide_index=True)

    col_lin, col_opt = st.columns(2)
    with col_lin:
        st.markdown("##### Baseline Rule (20% Linear Shift)")
        st.write(
            f"Move **₹{linear_advice['moved_cr']:.2f} Cr** (20% of **{engine.format_channel_label(linear_advice['worst'])}**) "
            f"to **{engine.format_channel_label(linear_advice['best'])}** → estimated **+₹{linear_advice['gain_cr']:.2f} Cr** extra sales."
        )
        st.caption("Upper-bound linear estimate; ignores diminishing returns as channels saturate.")

    with col_opt:
        st.markdown('<span class="novelty-badge">NOVELTY • NON-LINEAR SLSQP OPTIMIZER</span>', unsafe_allow_html=True)
        st.markdown(f"##### Saturation-Aware Optimal Split (±{int(max_shift * 100)}% Guardrail)")
        st.write(
            f"Reallocates the **same ₹{sum(opt_advice['current_spend_cr'].values()):.2f} Cr** budget along the "
            f"`1 - exp(-a/h)` curves to lift incremental sales from **₹{opt_advice['current_inc_sales_cr']:.2f} Cr** "
            f"to **₹{opt_advice['optimal_inc_sales_cr']:.2f} Cr** (**+₹{opt_advice['expected_lift_cr']:.2f} Cr**)."
        )

    alloc_rows = []
    for c in active_channels:
        alloc_rows.append({"Channel": engine.format_channel_label(c), "Plan": "Current Spend", "₹ Crore": opt_advice["current_spend_cr"][c]})
        alloc_rows.append({"Channel": engine.format_channel_label(c), "Plan": "Optimal Spend", "₹ Crore": opt_advice["optimal_spend_cr"][c]})
    alloc_df = pd.DataFrame(alloc_rows)
    fig_alloc = px.bar(
        alloc_df,
        x="Channel",
        y="₹ Crore",
        color="Plan",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={"Current Spend": GREY, "Optimal Spend": NAVY},
    )
    fig_alloc.update_layout(height=340, margin=dict(t=20, b=20, l=10, r=10), xaxis_title="")
    st.plotly_chart(fig_alloc, use_container_width=True)


# ---------------- TAB 5: VALIDATION & IPR ----------------
with tabs[4]:
    st.subheader("Monte Carlo Validation & No-Effect Honesty Check")
    col_ctrl, col_out = st.columns([0.9, 1.5])

    with col_ctrl:
        n_seeds = st.slider("Number of Simulated Brands", 10, 50, 25, 5)
        zero_ch = st.selectbox("No-Effect Channel Under Test", engine.CHANNELS, index=0)
        run_mc_btn = st.button("Run Live Validation Suite", type="primary", use_container_width=True)

    if run_mc_btn or "mc_result" not in st.session_state:
        with st.spinner(f"Running {n_seeds} synthetic brand simulations..."):
            st.session_state["mc_result"] = engine.run_monte_carlo(
                n_seeds=n_seeds, decay=decay, hmult=hmult, zero_channel=zero_ch
            )

    mc = st.session_state["mc_result"]
    with col_out:
        v1, v2, v3 = st.columns(3)
        v1.metric("Avg Experiment Lift Error", f"{mc['exp_rel_err_pct']:.0f}%", "Target ≤ 20%")
        v2.metric("No-Effect Mean Estimate", f"{mc['no_effect_mean_pct']:.2f}%", f"Spread: {mc['no_effect_std_pct']:.2f}%")
        v3.metric("Best/Worst Rank Accuracy", f"{mc['rank_accuracy_pct']:.0f}%", "Across all seeds")

    fig_hist = px.histogram(
        mc["df"],
        x=mc["df"]["no_effect"] * 100.0,
        nbins=12,
        color_discrete_sequence=[BLUE],
        labels={"x": f"Estimated Lift / iROAS (%) when True {engine.format_channel_label(zero_ch)} Effect = 0"},
    )
    fig_hist.add_vline(x=0.0, line_color=RED, line_width=2.5)
    fig_hist.update_layout(height=310, margin=dict(t=20, b=20, l=10, r=10), yaxis_title="Simulation Count")
    st.plotly_chart(fig_hist, use_container_width=True)

    with st.expander("IPR, Compliance & Viva Limitations Summary"):
        st.markdown(
            """
            - **Intellectual Property Plan:** Brand trademark (*Incremento*, Classes 9, 35, 42); trade secrets for calibration & test-design playbook; automatic copyright on codebase & dashboard; mathematical methods excluded under **Section 3(k)** of the Indian Patents Act.
            - **Data & Ethics:** Built strictly on synthetic data and open-source scientific Python libraries (`numpy`, `pandas`, `scipy`). No proprietary or internship client data used.
            - **Honest Limitations:** Real D2C data contains higher noise and confounders; geo-holdouts require 4–8 weeks of brand cooperation; budget recommendations should be re-validated after reallocation.
            """
        )
