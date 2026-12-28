# -*- coding: utf-8 -*-
"""
governance_counterfactual_simulation.py

Standalone counterfactual governance audit and stylized Monte Carlo simulation,
informed by the reported 2024 CRSP-OptionMetrics holdout results.

The primary empirical pipeline (option_stock_return_prediction.py) is not
executed or modified by this script. The reported empirical inputs are kept
unchanged. The simulated policies illustrate assumed governance mechanisms;
they do not measure causal effects of actual human reviewers or trading profits.

Usage:
    python governance_counterfactual_simulation.py

Dependencies:
    numpy, pandas, matplotlib

Outputs (in the current working directory):
    table_c_counterfactual_governance.csv
    table_d_governance_simulation.csv
    figure1_governance_simulation.png
    table_p3_discount_sensitivity.csv
"""

import hashlib
from math import erfc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_governance_audit_and_simulation(
    seed: int = 20261210, n_sims: int = 10000
):
    rng = np.random.default_rng(seed)
    alpha = 0.05
    annualization_days = 251

    # 1. Reported frozen 2024 holdout inputs (unchanged).
    empirical_2024 = {
        "1d": {
            "n_obs": 721108,
            "n_days": 251,
            "stock_rmse": 0.03951602,
            "option_rmse": 0.03950671,
            "inc_r2": 0.00047120,
            "hac_p": 0.04274782,
            "holm_p": 0.11124754,
            "mean_rmse": 0.03946122,
            "option_oos_r2_vs_mean": -0.00230715,
        },
        "5d": {
            "n_obs": 709234,
            "n_days": 247,
            "stock_rmse": 0.09150786,
            "option_rmse": 0.09148209,
            "inc_r2": 0.00056301,
            "hac_p": 0.04123083,
            "holm_p": 0.11124754,
            "mean_rmse": 0.09125144,
            "option_oos_r2_vs_mean": -0.00506170,
        },
        "21d": {
            "n_obs": 662034,
            "n_days": 231,
            "stock_rmse": 0.25153847,
            "option_rmse": 0.25148276,
            "inc_r2": 0.00044292,
            "hac_p": 0.03708251,
            "holm_p": 0.11124754,
            "mean_rmse": 0.25114149,
            "option_oos_r2_vs_mean": -0.00271965,
        },
    }

    # 2. Counterfactual governance rules on existing reported test outputs.
    # Exploratory p-values from the corresponding standalone pipeline output CSVs (Tables 4 and 5).
    # They are inputs, not new statistical tests of the underlying stock data.
    feature_p = np.array([
        0.0241402230968, 0.0157394048849, 0.0170617938071,
        0.790986361747, 0.00390865731791, 0.000575418554864,
        0.133349047296, 0.00609784278797, 0.576962768791,
    ])
    subsample_p = np.array([
        0.22651597298, 0.0265756264091, 0.0206930049213,
        0.000605039609261, 0.163965689517, 0.259783230095,
        0.0428859740734, 0.0229940936841, 0.182833944907,
        0.382980315308, 0.160706968355, 0.0410215822293,
        0.878079853289, 0.0305333467765, 0.080918451598,
        0.358757226694, 0.0763419850317, 0.0557295300656,
        0.11705886267, 0.101888249365, 0.0969538506009,
    ])

    exploratory_p = np.concatenate([feature_p, subsample_p])
    n_g0 = int(np.count_nonzero(exploratory_p < alpha))
    total_g0 = exploratory_p.size
    hac_p = np.array([v["hac_p"] for v in empirical_2024.values()])
    holm_p = np.array([v["holm_p"] for v in empirical_2024.values()])
    option_oos_r2 = np.array([
        v["option_oos_r2_vs_mean"] for v in empirical_2024.values()
    ])
    total_primary = len(hac_p)
    n_g1 = int(np.count_nonzero(hac_p < alpha))
    n_g2 = int(np.count_nonzero(holm_p < alpha))
    n_g3 = int(np.count_nonzero(
        (holm_p < alpha) & (option_oos_r2 > 0)
    ))

    def admission_rate(n, total):
        return f"{100.0 * n / total:.1f}%"

    # Admission rates are descriptive proportions, not false-positive rates.
    # G0 examines 30 exploratory cells; G1-G3 examine three primary horizons.
    # G3 recommends human review when gates fail; it does not model reviewers.
    counterfactual_rows = [
        {
            "Regime": "G0: Unguarded Exploratory Search",
            "Active_Safeguards": (
                "Subsample / single-feature nominal p < 0.05 "
                "without multiplicity adjustment"
            ),
            "Signals_Admitted": (
                f"{n_g0} / {total_g0} exploratory cells "
                f"(e.g., 1d skew p={feature_p[1]:.6f})"
            ),
            "Signal_Admission_Rate": admission_rate(n_g0, total_g0),
            "Governance_Verdict": "Exploratory candidates flagged; not evidence of deployment",
        },
        {
            "Regime": "G1: Nominal Significance Gate",
            "Active_Safeguards": (
                "2019-2022 Train / 2023 Validation / 2024 Test; "
                "unadjusted HAC p < 0.05"
            ),
            "Signals_Admitted": (
                f"{n_g1} / {total_primary} horizons "
                "(p = 0.0427, 0.0412, 0.0371)"
            ),
            "Signal_Admission_Rate": admission_rate(n_g1, total_primary),
            "Governance_Verdict": "All horizons pass the nominal gate only",
        },
        {
            "Regime": "G2: Multiplicity-Controlled Gate",
            "Active_Safeguards": (
                "SHA-256 Freeze + Newey-West HAC + "
                "Holm-Bonferroni (alpha=0.05)"
            ),
            "Signals_Admitted": (
                f"{n_g2} / {total_primary} horizons "
                "(all adjusted p = 0.11124754)"
            ),
            "Signal_Admission_Rate": admission_rate(n_g2, total_primary),
            "Governance_Verdict": "Hold / Reject Deployment",
        },
        {
            "Regime": "G3: Multi-Gate Governance + Review",
            "Active_Safeguards": (
                "G2 + Historical-Mean Benchmark + Human Review Escalation"
            ),
            "Signals_Admitted": (
                f"{n_g3} / {total_primary} horizons "
                f"(Option-model OOS R2 vs. Mean: "
                f"{option_oos_r2.min():.2%} to {option_oos_r2.max():.2%})"
            ),
            "Signal_Admission_Rate": admission_rate(n_g3, total_primary),
            "Governance_Verdict": "Reject & Escalate to Human Review",
        },
    ]
    df_counterfactual = pd.DataFrame(counterfactual_rows)

    # 3. Stylized Monte Carlo simulation (original parameters preserved).
    # Use the 2024 one-day stock-only forecast RMSE as a proxy for the
    # simulated volatility scale, not as an observed return standard deviation.
    sigma_daily = empirical_2024["1d"]["stock_rmse"]
    true_inc_r2_grid = [0.0, 0.0005, 0.0025]
    friction_bps_list = [5.0, 15.0, 30.0]

    policy_a = "P1: Unguarded Autonomous (Nominal p<0.05)"
    policy_b = "P2: Statistical Gate (Holm-Bonferroni)"
    policy_c = "P3: Full Governance + HITL Scenario"

    sim_records = []
    ablation_records = []
    for inc_r2 in true_inc_r2_grid:
        # Stylized signal-correlation mapping, not an estimated structural law.
        rho = np.sqrt(inc_r2)

        for cost_bps in friction_bps_list:
            cost = cost_bps / 10000.0

            # Shared normal shock loading = 0.75 (pairwise correlation 0.75**2).
            common_shock = rng.normal(0, 1, size=n_sims)
            horizons_t = []
            for mult in [1.0, 1.03, 1.08]:
                drift = rho * np.sqrt(annualization_days) * mult
                z = (
                    drift
                    + 0.75 * common_shock
                    + np.sqrt(1 - 0.75**2)
                    * rng.normal(0, 1, size=n_sims)
                )
                horizons_t.append(z)
            t_mat = np.vstack(horizons_t)
            p_mat = 0.5 * np.vectorize(erfc)(t_mat / np.sqrt(2.0))

            # Policy P1: any horizon passes the nominal one-sided gate.
            deploy_a = p_mat.min(axis=0) < alpha

            # Policy P2: at least one Holm rejection.
            # Holm step-down stops if the smallest p-value fails alpha/m;
            # later ordered p-values cannot independently trigger deployment.
            p_sorted = np.sort(p_mat, axis=0)
            holm_pass = p_sorted[0] < alpha / p_mat.shape[0]
            deploy_b = holm_pass

            # Policy P3: stylized human-in-the-loop governance scenario.
            # The additional z threshold (2.35), 35% lower friction, and
            # 40% lower noise multiplier are assumptions, not measured
            # human-review effects or a dynamic regime-classification model.
            expected_gross_edge = rho * sigma_daily * np.sqrt(2.0 / np.pi)
            net_edge_if_deployed = expected_gross_edge - cost
            noise_realized = rng.normal(
                0, sigma_daily / np.sqrt(annualization_days), size=n_sims
            )
            deploy_c = holm_pass & (t_mat.max(axis=0) > 2.35)

            # Annualized stylized net utility in basis points; no daily
            # trading sequence, compounding, or portfolio backtest is modeled.
            util_a = np.where(
                deploy_a,
                (net_edge_if_deployed + 0.25 * noise_realized)
                * annualization_days * 10000,
                0.0,
            )
            util_b = np.where(
                deploy_b,
                (net_edge_if_deployed + 0.25 * noise_realized)
                * annualization_days * 10000,
                0.0,
            )
            util_c = np.where(
                deploy_c,
                (expected_gross_edge - 0.65 * cost + 0.15 * noise_realized)
                * annualization_days * 10000,
                0.0,
            )

            # Sensitivity check: same P3 admission rule, but without its assumed
            # friction and noise discounts. Reuses the same random draws.
            util_c_no_discount = np.where(
                deploy_c,
                (net_edge_if_deployed + 0.25 * noise_realized)
                * annualization_days * 10000,
                0.0,
            )
            ablation_records.append({
                "True_Inc_R2": inc_r2,
                "Friction_bps": cost_bps,
                "P3_Reported_bps": round(float(util_c.mean()), 2),
                "P3_No_Discount_bps": round(float(util_c_no_discount.mean()), 2),
            })

            # A zero fifth percentile does not establish absence of tail risk.
            for pol_name, dep_vec, util_vec in [
                (policy_a, deploy_a, util_a),
                (policy_b, deploy_b, util_b),
                (policy_c, deploy_c, util_c),
            ]:
                sim_records.append({
                    "True_Inc_R2": inc_r2,
                    "Friction_bps": cost_bps,
                    "Policy": pol_name,
                    "Deployment_Rate_Pct": round(float(dep_vec.mean() * 100), 2),
                    "Mean_Net_Utility_bps": round(float(util_vec.mean()), 2),
                    "Net_Utility_P05_bps": round(float(np.percentile(util_vec, 5)), 2),
                })

    df_sim = pd.DataFrame(sim_records)

    # 4. Save results using explicit UTF-8 and LF line endings so the
    # reported result hash is computed from the exact CSV bytes on disk.
    audit_bytes = df_counterfactual.to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8")
    sim_bytes = df_sim.to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8")
    Path("table_c_counterfactual_governance.csv").write_bytes(audit_bytes)
    sim_path = Path("table_d_governance_simulation.csv")
    sim_path.write_bytes(sim_bytes)

    pd.DataFrame(ablation_records).to_csv(
        "table_p3_discount_sensitivity.csv", index=False, lineterminator="\n"
    )

    # 5. Figure 1: original two-panel structure; P2 curve is recalculated.
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    horizons = ["1-Day", "5-Day", "21-Day"]
    x = np.arange(len(horizons))
    width = 0.34
    rects1 = axes[0].bar(
        x - width / 2, hac_p, width,
        label="Unadjusted One-Sided HAC p", color="#4A777A"
    )
    rects2 = axes[0].bar(
        x + width / 2, holm_p, width,
        label="Holm-Bonferroni Adjusted p", color="#1B365D"
    )
    axes[0].axhline(
        alpha, color="#B91C1C", linestyle="--", linewidth=1.2,
        label="5% Significance Threshold"
    )
    axes[0].set_ylabel("p-value", fontsize=9.5, fontweight="bold", color="#1F2933")
    axes[0].set_title(
        "A. Multiplicity Control on Frozen 2024 Holdout",
        fontsize=10.5, fontweight="bold", color="#1B365D", pad=10
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(horizons, fontsize=9.5)
    axes[0].set_ylim(0, 0.145)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8)
    for rect_group, weight in [(rects1, "normal"), (rects2, "bold")]:
        for rect in rect_group:
            height = rect.get_height()
            axes[0].annotate(
                f"{height:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, fontweight=weight
            )

    sub_emp = df_sim[df_sim["True_Inc_R2"] == 0.0005]
    policies = [
        (policy_a, "#B91C1C", "o-", "P1: Unguarded Autonomous"),
        (policy_b, "#D97706", "s--", "P2: Statistical Gate"),
        (policy_c, "#1B365D", "^-", "P3: Governance + HITL Scenario"),
    ]
    for pol_label, color, style, legend_label in policies:
        vals = [
            sub_emp.loc[
                (sub_emp["Policy"] == pol_label)
                & (sub_emp["Friction_bps"] == f),
                "Mean_Net_Utility_bps"
            ].iloc[0]
            for f in friction_bps_list
        ]
        axes[1].plot(
            friction_bps_list, vals, style, color=color, linewidth=2.0,
            markersize=6, label=legend_label
        )

    axes[1].axhline(0, color="#52606D", linestyle=":", linewidth=1.1)
    axes[1].set_xlabel(
        "Execution & Operational Friction (bps per round-trip)",
        fontsize=9.5, fontweight="bold", color="#1F2933"
    )
    axes[1].set_ylabel(
        "Expected Net Utility (Annualized bps)",
        fontsize=9.5, fontweight="bold", color="#1F2933"
    )
    axes[1].set_title(
        "B. Governance at Assumed Inc. R² = 0.0005",
        fontsize=10.5, fontweight="bold", color="#1B365D", pad=10
    )
    axes[1].set_xticks(friction_bps_list)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(
        frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=8, loc="lower left"
    )
    plt.tight_layout()
    plt.savefig("figure1_governance_simulation.png", dpi=300)
    plt.close(fig)

    # 6. Hash the actual simulation-result CSV, not the Python script.
    artifact_hash = hashlib.sha256(sim_path.read_bytes()).hexdigest()
    return df_counterfactual, df_sim, artifact_hash


if __name__ == "__main__":
    cf, sim, h = run_governance_audit_and_simulation()
    print("SHA-256 Simulation Result CSV:", h)
    print("\n--- Counterfactual Governance Audit ---")
    print(cf.to_string(index=False))
    print("\n--- Monte Carlo Governance Simulation ---")
    print(sim.to_string(index=False))
