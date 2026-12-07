"""Core causal inference, Marketing Mix Modeling, and optimization engine for Incremento.

Supports both the synthetic D2C benchmark (reproducing Incremento_Prototype.ipynb)
and arbitrary user-uploaded multi-channel, multi-region CSV datasets.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

CHANNELS: List[str] = ["meta", "google", "marketplace"]
CHANNEL_LABELS: Dict[str, str] = {
    "meta": "Meta",
    "google": "Google",
    "marketplace": "Marketplace",
}
TRUE_EFFECT: Dict[str, float] = {"meta": 0.20, "google": 0.04, "marketplace": 0.10}
SPEND_LEVEL: Dict[str, float] = {"meta": 0.08, "google": 0.08, "marketplace": 0.05}
HALF: Dict[str, float] = {"meta": 0.16, "google": 0.10, "marketplace": 0.10}
DECAY: float = 0.4
PAUSE: Tuple[int, int] = (30, 35)


def format_channel_label(channel: str) -> str:
    """Return a clean display name for any channel key."""
    if channel in CHANNEL_LABELS:
        return CHANNEL_LABELS[channel]
    return channel.replace("_", " ").strip().title()


def adstock(x: Iterable[float], decay: float = DECAY) -> np.ndarray:
    """Apply geometric adstock carry-over to a spend series."""
    arr = np.asarray(x, dtype=float)
    out = np.zeros(len(arr), dtype=float)
    carry = 0.0
    for t, v in enumerate(arr):
        carry = v + decay * carry
        out[t] = carry
    return out


def saturate(a: np.ndarray | float, h: float) -> np.ndarray | float:
    """Apply exponential saturation transform: 1 - exp(-a / h)."""
    return 1.0 - np.exp(-np.asarray(a, dtype=float) / max(h, 1e-9))


def make_data(
    seed: int = 7,
    true_effect: Optional[Dict[str, float]] = None,
    n_regions: int = 12,
    n_weeks: int = 52,
    pause: Tuple[int, int] = PAUSE,
    decay: float = DECAY,
) -> pd.DataFrame:
    """Generate synthetic multi-region, multi-channel D2C sales and spend data."""
    eff = dict(TRUE_EFFECT if true_effect is None else true_effect)
    rng = np.random.default_rng(seed)
    weeks = np.arange(n_weeks)
    season = (
        1.0
        + 0.15 * np.sin(2 * np.pi * weeks / 52 - 1)
        + 0.25 * ((weeks >= 40) & (weeks <= 44))
    )
    test_regions = set(rng.choice(n_regions, n_regions // 2, replace=False).tolist())
    frames: List[pd.DataFrame] = []

    for r in range(n_regions):
        base = rng.uniform(800, 1600)
        baseline = base * season * (1.0 + 0.002 * weeks)
        spend = {
            "meta": SPEND_LEVEL["meta"] * base * rng.uniform(0.5, 1.5, n_weeks),
            "google": SPEND_LEVEL["google"]
            * base
            * (season ** 3)
            * rng.uniform(0.8, 1.2, n_weeks),
            "marketplace": SPEND_LEVEL["marketplace"]
            * base
            * rng.uniform(0.5, 1.5, n_weeks),
        }
        planned_meta = spend["meta"].copy()
        is_test = r in test_regions
        paused = np.zeros(n_weeks, dtype=bool)
        if is_test:
            paused[pause[0] : pause[1] + 1] = True
            spend["meta"] = np.where(paused, 0.0, spend["meta"])

        extra = {
            c: eff[c] * base * saturate(adstock(spend[c] / base, decay), HALF[c])
            for c in CHANNELS
        }
        extra_meta_if_not_paused = (
            eff["meta"] * base * saturate(adstock(planned_meta / base, decay), HALF["meta"])
        )
        noise = np.exp(rng.normal(0, 0.03, n_weeks))
        sales = (baseline + sum(extra.values())) * noise
        sales_if_not_paused = (
            baseline
            + extra_meta_if_not_paused
            + extra["google"]
            + extra["marketplace"]
        ) * noise

        d = pd.DataFrame(
            {
                "region": f"R{r + 1:02d}",
                "week": weeks,
                "sales": sales,
                "sales_if_not_paused": sales_if_not_paused,
                "baseline": baseline,
                "is_test": is_test,
                "planned_meta": planned_meta,
            }
        )
        for c in CHANNELS:
            d[f"spend_{c}"] = spend[c]
            d[f"true_{c}"] = extra[c]
        frames.append(d)

    return pd.concat(frames, ignore_index=True)


def compute_platform_claims(
    df: pd.DataFrame,
    channels: Optional[List[str]] = None,
    claim_overlap_rate: float = 0.40,
) -> Dict[str, object]:
    """Compute spend totals, and (if synthetic truth exists) platform-claimed vs true iROAS."""
    chs = channels or CHANNELS
    spend_total = {c: float(df[f"spend_{c}"].sum()) for c in chs}
    total_sales = float(df["sales"].sum())

    has_truth = all(f"true_{c}" in df.columns and df[f"true_{c}"].notna().all() for c in chs)
    if has_truth and "baseline" in df.columns:
        true_extra = {c: float(df[f"true_{c}"].sum()) for c in chs}
        baseline_sum = float(df["baseline"].sum())
        claimed = {c: true_extra[c] + claim_overlap_rate * baseline_sum for c in chs}
        claimed_pct = 100.0 * sum(claimed.values()) / max(total_sales, 1e-9)
        true_ad_pct = 100.0 * sum(true_extra.values()) / max(total_sales, 1e-9)
    else:
        true_extra = {c: 0.0 for c in chs}
        claimed = {c: 0.0 for c in chs}
        claimed_pct = 0.0
        true_ad_pct = 0.0

    table = pd.DataFrame(
        {
            "spend (₹ cr)": {c: spend_total[c] / 1e4 for c in chs},
            "platform-claimed ROAS": {c: claimed[c] / max(spend_total[c], 1e-9) for c in chs},
            "true incremental ROAS": {c: true_extra[c] / max(spend_total[c], 1e-9) for c in chs},
        }
    )

    return {
        "spend_total": spend_total,
        "true_extra": true_extra,
        "claimed": claimed,
        "total_sales": total_sales,
        "claimed_pct_of_sales": claimed_pct,
        "true_ad_pct_of_sales": true_ad_pct,
        "table": table,
    }


def naive_regression_roas(
    df: pd.DataFrame, channels: Optional[List[str]] = None
) -> Dict[str, float]:
    """Run naive OLS regression (sales ~ spend_c1 + spend_c2 + ...)."""
    chs = channels or CHANNELS
    X = np.column_stack(
        [np.ones(len(df))] + [df[f"spend_{c}"].to_numpy(dtype=float) for c in chs]
    )
    y = df["sales"].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return {c: float(beta[1 + i]) for i, c in enumerate(chs)}


def did_estimate(
    df: pd.DataFrame,
    pre: Tuple[int, int] = (18, 29),
    post: Tuple[int, int] = PAUSE,
    test_channel: str = "meta",
) -> Dict[str, float]:
    """Estimate causal lift via proportional Difference-in-Differences on pre/post windows."""
    t, c = df[df["is_test"]], df[~df["is_test"]]
    if t.empty or c.empty:
        return {"share": 0.0, "lost": 0.0, "iroas": 0.0}

    def tot(d: pd.DataFrame, w: Tuple[int, int]) -> float:
        return float(d[(d["week"] >= w[0]) & (d["week"] <= w[1])]["sales"].sum())

    t_pre, t_post, c_pre, c_post = tot(t, pre), tot(t, post), tot(c, pre), tot(c, post)
    expected = t_pre * (c_post / max(c_pre, 1e-9))
    lost = expected - t_post

    t_post_df = t[(t["week"] >= post[0]) & (t["week"] <= post[1])]
    if "planned_meta" in t_post_df.columns and test_channel == "meta" and t_post_df["planned_meta"].sum() > 0:
        withheld = float(t_post_df["planned_meta"].sum())
    else:
        # Estimate expected spend from pre-period average weekly spend in test regions
        t_pre_df = t[(t["week"] >= pre[0]) & (t["week"] <= pre[1])]
        spend_col = f"spend_{test_channel}"
        n_post_weeks = max(len(t_post_df), 1)
        avg_pre_spend = float(t_pre_df[spend_col].mean()) if not t_pre_df.empty and spend_col in t_pre_df.columns else 0.0
        actual_post_spend = float(t_post_df[spend_col].sum()) if spend_col in t_post_df.columns else 0.0
        withheld = max(avg_pre_spend * n_post_weeks - actual_post_spend, 1e-9)

    return {
        "share": lost / max(expected, 1e-9),
        "lost": lost,
        "iroas": lost / max(withheld, 1e-9),
    }


def synth_control(
    df: pd.DataFrame,
    pre: Tuple[int, int] = (0, 29),
    post: Tuple[int, int] = PAUSE,
    test_channel: str = "meta",
) -> Dict[str, object]:
    """Estimate counterfactual sales via simplex-constrained Synthetic Control."""
    wide = df.pivot_table(index="week", columns="region", values="sales", aggfunc="sum")
    test_cols = [c for c in df[df["is_test"]]["region"].unique() if c in wide.columns]
    ctrl_cols = [c for c in df[~df["is_test"]]["region"].unique() if c in wide.columns]

    if not test_cols or not ctrl_cols:
        empty_s = pd.Series(dtype=float)
        return {"share": 0.0, "actual": empty_s, "pred": empty_s, "weights": {}, "iroas": 0.0}

    pre_means = wide.loc[pre[0] : pre[1]].mean().replace(0, 1.0)
    idx = wide / pre_means
    y = idx[test_cols].mean(axis=1)
    X = idx[ctrl_cols]
    n = X.shape[1]

    y_pre = y.loc[pre[0] : pre[1]].to_numpy(dtype=float)
    X_pre = X.loc[pre[0] : pre[1]].to_numpy(dtype=float)

    def loss(w: np.ndarray) -> float:
        diff = y_pre - X_pre @ w
        return float(np.dot(diff, diff))

    res = minimize(
        loss,
        np.ones(n) / n,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    pred = pd.Series(X.to_numpy(dtype=float) @ res.x, index=X.index)
    a = float(y.loc[post[0] : post[1]].sum())
    p = float(pred.loc[post[0] : post[1]].sum())

    t_post = df[df["is_test"] & (df["week"] >= post[0]) & (df["week"] <= post[1])]
    if "planned_meta" in t_post.columns and test_channel == "meta" and t_post["planned_meta"].sum() > 0:
        withheld = float(t_post["planned_meta"].sum())
    else:
        t_pre = df[df["is_test"] & (df["week"] >= pre[0]) & (df["week"] <= pre[1])]
        spend_col = f"spend_{test_channel}"
        avg_pre = float(t_pre[spend_col].mean()) if not t_pre.empty and spend_col in t_pre.columns else 0.0
        withheld = max(avg_pre * max(len(t_post), 1) - float(t_post[spend_col].sum()), 1e-9)

    test_pre_sum = float(pre_means[test_cols].sum())
    lost_value = (p - a) * (test_pre_sum / len(test_cols))

    return {
        "share": 1.0 - a / max(p, 1e-9),
        "actual": y,
        "pred": pred,
        "weights": {str(c): float(w) for c, w in zip(ctrl_cols, res.x)},
        "iroas": lost_value / max(withheld, 1e-9),
    }


def truth_experiment(df: pd.DataFrame, post: Tuple[int, int] = PAUSE) -> Dict[str, float]:
    """Compute ground-truth pause-window lift (available on synthetic data only)."""
    t = df[df["is_test"] & (df["week"] >= post[0]) & (df["week"] <= post[1])]
    lost = float((t["sales_if_not_paused"] - t["sales"]).sum())
    return {
        "share": lost / max(float(t["sales_if_not_paused"].sum()), 1e-9),
        "iroas": lost / max(float(t["planned_meta"].sum()), 1e-9),
    }


def mmm_prep(
    df: pd.DataFrame,
    channels: Optional[List[str]] = None,
    decay: float = DECAY,
    hmult: float = 1.2,
    fit_weeks: Optional[int] = None,
) -> pd.DataFrame:
    """Prepare scaled region-level MMM features (adstock + saturation + seasonality)."""
    chs = channels or CHANNELS
    d = df.copy()
    ref = d if fit_weeks is None else d[d["week"] < fit_weeks]
    if ref.empty:
        ref = d
    region_means = ref.groupby("region")["sales"].mean().replace(0, 1.0)
    d["scale"] = d["region"].map(region_means).fillna(float(d["sales"].mean() or 1.0))
    d["y"] = d["sales"] / d["scale"]
    for c in chs:
        x = d[f"spend_{c}"] / d["scale"]
        a = x.groupby(d["region"]).transform(lambda s: adstock(s.values, decay))
        h_ref = a if fit_weeks is None else a[d["week"] < fit_weeks]
        h = hmult * max(float(h_ref.mean()), 1e-6)
        d[f"sat_{c}"] = saturate(a.to_numpy(dtype=float), h)
        d[f"h_{c}"] = h
    d["festive"] = ((d["week"] >= 40) & (d["week"] <= 44)).astype(float)
    d["sin"] = np.sin(2 * np.pi * d["week"] / 52.0)
    d["cos"] = np.cos(2 * np.pi * d["week"] / 52.0)
    return d


def mmm_features(channels: Optional[List[str]] = None) -> List[str]:
    chs = channels or CHANNELS
    return [f"sat_{c}" for c in chs] + ["festive", "sin", "cos", "week"]


def mmm_design(d: pd.DataFrame, channels: Optional[List[str]] = None) -> np.ndarray:
    """Build MMM design matrix with intercept and feature columns."""
    feats = mmm_features(channels)
    return np.column_stack([np.ones(len(d))] + [d[c].to_numpy(dtype=float) for c in feats])


def mmm_fit(d: pd.DataFrame, channels: Optional[List[str]] = None) -> np.ndarray:
    """Fit non-negative constrained linear MMM using scipy.optimize.lsq_linear."""
    chs = channels or CHANNELS
    n_ch = len(chs)
    lower = [-np.inf] + [0.0] * n_ch + [-np.inf] * 4
    upper = [np.inf] * (1 + n_ch + 4)
    return lsq_linear(mmm_design(d, chs), d["y"].to_numpy(dtype=float), bounds=(lower, upper)).x


def mmm_fit_calibrated(
    d: pd.DataFrame,
    channels: Optional[List[str]] = None,
    anchor_channel: str = "meta",
    anchor_iroas: float = 1.08,
    cal_weight: float = 15.0,
) -> np.ndarray:
    """Novelty: Fit MMM anchored to a geo-experiment's causal iROAS estimate."""
    chs = channels or CHANNELS
    b_init = mmm_fit(d, chs)
    if cal_weight <= 0 or anchor_channel not in chs:
        return b_init

    X = mmm_design(d, chs)
    y = d["y"].to_numpy(dtype=float)
    idx = chs.index(anchor_channel)
    sat_scale = (d[f"sat_{anchor_channel}"] * d["scale"]).sum()
    spend_sum = max(float(d[f"spend_{anchor_channel}"].sum()), 1e-9)
    factor = float(sat_scale / spend_sum)

    bounds = [(None, None)] + [(0.0, None)] * len(chs) + [(None, None)] * 4

    def obj(b: np.ndarray) -> float:
        resid = y - X @ b
        mse = float(np.mean(resid ** 2))
        est_iroas = b[1 + idx] * factor
        cal_pen = cal_weight * ((est_iroas - anchor_iroas) ** 2)
        return mse + cal_pen

    res = minimize(obj, b_init, method="L-BFGS-B", bounds=bounds)
    return res.x if res.success else b_init


def mmm_iroas(
    d: pd.DataFrame, b: np.ndarray, channels: Optional[List[str]] = None
) -> Dict[str, float]:
    """Compute incremental ROAS per channel from fitted MMM coefficients."""
    chs = channels or CHANNELS
    return {
        c: float((b[1 + i] * d[f"sat_{c}"] * d["scale"]).sum() / max(float(d[f"spend_{c}"].sum()), 1e-9))
        for i, c in enumerate(chs)
    }


def mmm_channel_contributions(
    d: pd.DataFrame, b: np.ndarray, channels: Optional[List[str]] = None
) -> Dict[str, float]:
    """Compute total incremental revenue attributed to each channel."""
    chs = channels or CHANNELS
    return {
        c: float((b[1 + i] * d[f"sat_{c}"] * d["scale"]).sum())
        for i, c in enumerate(chs)
    }


def run_backtest(
    df: pd.DataFrame,
    channels: Optional[List[str]] = None,
    decay: float = DECAY,
    hmult: float = 1.2,
    split_week: Optional[int] = None,
) -> Dict[str, object]:
    """Train MMM on earlier weeks and evaluate MAPE on held-out later weeks."""
    chs = channels or CHANNELS
    max_w = int(df["week"].max())
    min_w = int(df["week"].min())
    if split_week is None:
        # Matches week 44 for a 0..51 (52-week) dataset, scales cleanly for any length
        split_week = min_w + max(2, int(round(0.846 * (max_w - min_w + 1))))

    d_bt = mmm_prep(df, channels=chs, decay=decay, hmult=hmult, fit_weeks=split_week)
    train_rows = d_bt[d_bt["week"] < split_week]
    test_rows = d_bt[d_bt["week"] >= split_week].copy()
    if train_rows.empty or test_rows.empty:
        return {"mape": 0.0, "test_rows": d_bt.tail(1).assign(pred_y=d_bt["y"].tail(1)), "beta": mmm_fit(d_bt, chs), "split_week": split_week}

    b_bt = mmm_fit(train_rows, chs)
    pred = mmm_design(test_rows, chs) @ b_bt
    actual = test_rows["y"].to_numpy(dtype=float)
    mape = float((np.abs(actual - pred) / np.maximum(actual, 1e-9)).mean() * 100.0)
    test_rows["pred_y"] = pred
    return {"mape": mape, "test_rows": test_rows, "beta": b_bt, "split_week": split_week}


def budget_advice_linear(
    spend_total: Dict[str, float],
    iroas: Dict[str, float],
    channels: Optional[List[str]] = None,
    shift_pct: float = 0.20,
) -> Dict[str, object]:
    """Build Cut/Hold/Grow table and linear shift heuristic."""
    chs = channels or CHANNELS
    rows = []
    for c in chs:
        r = iroas[c]
        action = "Cut" if r < 1.0 else ("Grow" if r > 1.5 else "Hold")
        rows.append(
            {
                "Channel": format_channel_label(c),
                "channel_key": c,
                "Spend (₹ cr)": round(spend_total[c] / 1e4, 2),
                "Incremental ROAS": round(r, 2),
                "Advice": action,
            }
        )
    advice_df = pd.DataFrame(rows)
    best = max(chs, key=lambda c: iroas[c])
    worst = min(chs, key=lambda c: iroas[c])
    moved = shift_pct * spend_total[worst]
    gain = moved * (iroas[best] - iroas[worst])
    return {
        "table": advice_df,
        "best": best,
        "worst": worst,
        "moved_cr": moved / 1e4,
        "gain_cr": gain / 1e4,
    }


def optimize_budget_nonlinear(
    d: pd.DataFrame,
    b: np.ndarray,
    channels: Optional[List[str]] = None,
    max_shift: float = 0.40,
    decay: float = DECAY,
) -> Dict[str, object]:
    """Novelty: Solve constrained non-linear budget allocation on learned saturation curves."""
    chs = channels or CHANNELS
    current_spend = np.array([float(d[f"spend_{c}"].sum()) for c in chs])
    total_budget = float(current_spend.sum())

    regions = d["region"].unique()
    region_data = []
    for r in regions:
        sub = d[d["region"] == r]
        scale = float(sub["scale"].iloc[0])
        shares = {
            c: (sub[f"spend_{c}"].to_numpy(dtype=float) / max(float(d[f"spend_{c}"].sum()), 1e-9))
            for c in chs
        }
        h_vals = {c: float(sub[f"h_{c}"].iloc[0]) for c in chs}
        region_data.append((scale, shares, h_vals))

    def total_incremental_sales(spends: np.ndarray) -> float:
        total = 0.0
        for scale, shares, h_vals in region_data:
            for i, c in enumerate(chs):
                weekly_x = (spends[i] * shares[c]) / scale
                a = adstock(weekly_x, decay)
                total += b[1 + i] * scale * float(saturate(a, h_vals[c]).sum())
        return float(total)

    bounds = [
        (max(0.0, s * (1.0 - max_shift)), s * (1.0 + max_shift))
        for s in current_spend
    ]
    res = minimize(
        lambda s: -total_incremental_sales(s),
        current_spend,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda s: np.sum(s) - total_budget}],
    )
    opt_spend = res.x if res.success else current_spend
    base_rev = total_incremental_sales(current_spend)
    opt_rev = total_incremental_sales(opt_spend)

    return {
        "current_spend_cr": {c: current_spend[i] / 1e4 for i, c in enumerate(chs)},
        "optimal_spend_cr": {c: opt_spend[i] / 1e4 for i, c in enumerate(chs)},
        "delta_cr": {c: (opt_spend[i] - current_spend[i]) / 1e4 for i, c in enumerate(chs)},
        "current_inc_sales_cr": base_rev / 1e4,
        "optimal_inc_sales_cr": opt_rev / 1e4,
        "expected_lift_cr": (opt_rev - base_rev) / 1e4,
    }


def compute_saturation_curves(
    d: pd.DataFrame,
    b: np.ndarray,
    channels: Optional[List[str]] = None,
    decay: float = DECAY,
    points: int = 30,
) -> pd.DataFrame:
    """Generate spend-vs-incremental-sales response curves (0x to 2x current spend)."""
    chs = channels or CHANNELS
    multipliers = np.linspace(0.0, 2.0, points)
    regions = d["region"].unique()
    rows = []

    for i, c in enumerate(chs):
        curr_total = float(d[f"spend_{c}"].sum())
        for m in multipliers:
            inc_sales = 0.0
            for r in regions:
                sub = d[d["region"] == r]
                scale = float(sub["scale"].iloc[0])
                h = float(sub[f"h_{c}"].iloc[0])
                weekly_x = (sub[f"spend_{c}"].to_numpy(dtype=float) * m) / scale
                a = adstock(weekly_x, decay)
                inc_sales += b[1 + i] * scale * float(saturate(a, h).sum())
            rows.append(
                {
                    "channel": format_channel_label(c),
                    "multiplier": m,
                    "spend_cr": (curr_total * m) / 1e4,
                    "incremental_sales_cr": inc_sales / 1e4,
                }
            )
    return pd.DataFrame(rows)


def design_optimal_geosplit(
    df: pd.DataFrame, pre_end: int = 29, n_candidates: int = 120, seed: int = 42
) -> Dict[str, object]:
    """Novelty: Score candidate Test/Control geo splits on pre-period trajectory RMSE."""
    wide = df.pivot_table(index="week", columns="region", values="sales", aggfunc="sum")
    pre_df = wide.loc[:pre_end] if pre_end in wide.index else wide.iloc[: max(2, len(wide) // 2)]
    norm = pre_df / pre_df.mean().replace(0, 1.0)
    regions = list(norm.columns)
    if len(regions) < 2:
        return {"current_test": regions, "current_rmse": 0.0, "best_test": regions, "best_ctrl": [], "best_rmse": 0.0, "improvement_pct": 0.0}

    n_test = len(regions) // 2
    rng = np.random.default_rng(seed)

    current_test = sorted([r for r in df[df["is_test"]]["region"].unique().tolist() if r in regions])
    current_ctrl = sorted([r for r in df[~df["is_test"]]["region"].unique().tolist() if r in regions])
    if not current_test or not current_ctrl:
        current_test = regions[:n_test]
        current_ctrl = regions[n_test:]

    current_rmse = float(
        np.sqrt(np.mean((norm[current_test].mean(axis=1) - norm[current_ctrl].mean(axis=1)) ** 2))
    )

    best_rmse = current_rmse
    best_test = current_test
    best_ctrl = current_ctrl

    for _ in range(n_candidates):
        cand_test = sorted(rng.choice(regions, n_test, replace=False).tolist())
        cand_ctrl = [r for r in regions if r not in cand_test]
        rmse = float(
            np.sqrt(np.mean((norm[cand_test].mean(axis=1) - norm[cand_ctrl].mean(axis=1)) ** 2))
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_test = cand_test
            best_ctrl = cand_ctrl

    return {
        "current_test": current_test,
        "current_rmse": current_rmse,
        "best_test": best_test,
        "best_ctrl": best_ctrl,
        "best_rmse": best_rmse,
        "improvement_pct": 100.0 * (current_rmse - best_rmse) / max(current_rmse, 1e-9),
    }


def run_monte_carlo(
    n_seeds: int = 25,
    decay: float = DECAY,
    hmult: float = 1.2,
    zero_channel: str = "meta",
) -> Dict[str, object]:
    """Run n_seeds synthetic brand simulations + No-Effect sanity check."""
    rows = []
    for s in range(n_seeds):
        d = make_data(s, decay=decay)
        exp_est = did_estimate(d)["share"]
        exp_true = truth_experiment(d)["share"]

        zero = dict(TRUE_EFFECT)
        zero[zero_channel] = 0.0
        d_zero = make_data(s, true_effect=zero, decay=decay)
        if zero_channel == "meta":
            no_effect_est = did_estimate(d_zero)["share"]
        else:
            dm_z = mmm_prep(d_zero, decay=decay, hmult=hmult)
            no_effect_est = mmm_iroas(dm_z, mmm_fit(dm_z))[zero_channel]

        dm = mmm_prep(d, decay=decay, hmult=hmult)
        est = mmm_iroas(dm, mmm_fit(dm))
        tru = {
            c: float(d[f"true_{c}"].sum() / max(float(d[f"spend_{c}"].sum()), 1e-9))
            for c in CHANNELS
        }
        rows.append(
            {
                "seed": s,
                "exp_est": exp_est,
                "exp_true": exp_true,
                "no_effect": no_effect_est,
                **{f"mmm_err_{c}": abs(est[c] - tru[c]) for c in CHANNELS},
                "rank_ok": (
                    max(est, key=est.get) == max(tru, key=tru.get)
                    and min(est, key=est.get) == min(tru, key=tru.get)
                ),
            }
        )

    val = pd.DataFrame(rows)
    rel_exp_err = float(
        100.0 * (np.abs(val["exp_est"] - val["exp_true"]) / np.maximum(val["exp_true"], 1e-9)).mean()
    )
    return {
        "df": val,
        "exp_rel_err_pct": rel_exp_err,
        "no_effect_mean_pct": float(100.0 * val["no_effect"].mean()),
        "no_effect_std_pct": float(100.0 * val["no_effect"].std()),
        "mmm_err": {c: float(val[f"mmm_err_{c}"].mean()) for c in CHANNELS},
        "rank_accuracy_pct": float(100.0 * val["rank_ok"].mean()),
    }
