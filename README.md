# Incremento — Causal Incrementality & Marketing Mix Modeling (MMM)

B2B SaaS prototype built for the **Entrepreneurship & Intellectual Property Rights (E&IPR)** project.

## Core Capabilities
- **Layer 1 (Geo-Holdout Experiment):** Difference-in-Differences (DiD), simplex-constrained Synthetic Control, and an **Automated Pre-Test Geo-Split Designer**.
- **Layer 2 & 3 (Causal MMM & Calibration):** Adstock + exponential saturation MMM (`scipy.optimize.lsq_linear`), 8-week out-of-sample backtest, and **Closed-Loop Experiment Calibration**.
- **Budget Optimizer:** Cut/Hold/Grow action table plus a **Non-Linear Saturation-Aware Budget Optimizer** (`SLSQP`).
- **Validation:** 25-seed Monte Carlo simulation and No-Effect sanity check.
- **Dataset-Agnostic:** Works with the built-in `SEED = 7` benchmark, custom synthetic simulations, or any uploaded brand CSV.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
