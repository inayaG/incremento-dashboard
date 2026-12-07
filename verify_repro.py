"""Verification script confirming engine.py reproduces Incremento_Prototype.ipynb."""

import engine


def main() -> None:
    df = engine.make_data(seed=7)
    claims = engine.compute_platform_claims(df)
    print(f"Rows: {len(df)} | Total sales: ₹{claims['total_sales'] / 1e4:.1f} crore")
    print(
        f"Claimed: {claims['claimed_pct_of_sales']:.0f}% | "
        f"True ads: {claims['true_ad_pct_of_sales']:.0f}%"
    )
    print(claims["table"].round(2))

    did = engine.did_estimate(df)
    sc = engine.synth_control(df)
    truth = engine.truth_experiment(df)
    print(
        f"\nExperiment Share -> DiD: {100*did['share']:.1f}% | "
        f"SC: {100*sc['share']:.1f}% | Truth: {100*truth['share']:.1f}%"
    )
    print(f"Meta Experiment iROAS -> DiD: {did['iroas']:.2f} | Truth: {truth['iroas']:.2f}")

    bt = engine.run_backtest(df)
    print(f"\nBacktest MAPE: {bt['mape']:.1f}%")

    d_all = engine.mmm_prep(df)
    b_all = engine.mmm_fit(d_all)
    mmm_roas = engine.mmm_iroas(d_all, b_all)
    naive = engine.naive_regression_roas(df)
    print("Naive regression ROAS:", {k: round(v, 2) for k, v in naive.items()})
    print("Incremento MMM ROAS:  ", {k: round(v, 2) for k, v in mmm_roas.items()})

    b_cal = engine.mmm_fit_calibrated(d_all, anchor_channel="meta", anchor_iroas=did["iroas"])
    cal_roas = engine.mmm_iroas(d_all, b_cal)
    print("Calibrated MMM ROAS:  ", {k: round(v, 2) for k, v in cal_roas.items()})

    opt = engine.optimize_budget_nonlinear(d_all, b_cal)
    print(
        f"\nNon-linear optimizer expected lift: ₹{opt['expected_lift_cr']:.2f} cr "
        f"(current: ₹{opt['current_inc_sales_cr']:.2f} cr -> optimal: ₹{opt['optimal_inc_sales_cr']:.2f} cr)"
    )

    split = engine.design_optimal_geosplit(df)
    print(
        f"Geo-Split Designer -> current RMSE: {split['current_rmse']:.4f} | "
        f"optimal RMSE: {split['best_rmse']:.4f} ({split['improvement_pct']:.1f}% tighter)"
    )

    mc = engine.run_monte_carlo(n_seeds=25)
    print(
        f"\n25-Seed Validation -> Exp err: {mc['exp_rel_err_pct']:.0f}% | "
        f"No-effect mean: {mc['no_effect_mean_pct']:.1f}% (std {mc['no_effect_std_pct']:.1f}%) | "
        f"Rank acc: {mc['rank_accuracy_pct']:.0f}%"
    )


if __name__ == "__main__":
    main()
