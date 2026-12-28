
# Responsible AI and Human-Machine Coordination

**Author:** Yingying Zhang

## 1. Research Overview

This repository presents an empirical and computational
study of model reliability, algorithmic governance,
and human-machine coordination under uncertainty.

The research combines financial market prediction with
counterfactual governance auditing and Monte Carlo
simulation to investigate the distinction between
statistical evidence, predictive reliability, and
the justification for automated deployment.

The central research question is how computational
systems can support decision-making while maintaining
appropriate statistical safeguards, human oversight,
transparency, and accountability.

## 2. Research Objectives

- Evaluate the reliability of data-driven predictive
  models under uncertainty.
- Examine the distinction between statistical
  significance and practical decision value.
- Investigate alternative algorithmic governance
  and deployment policies.
- Explore human review escalation when automated
  decision criteria are not satisfied.
- Examine the sensitivity of governance outcomes
  to signal strength and operational friction.
- Establish a methodological foundation for future
  research on human-machine coordination.

## 3. Repository Structure

| File | Description |
| --- | --- |
| `governance_counterfactual_simulation.py` | Counterfactual governance audit, Monte Carlo simulation, HITL scenario, and sensitivity analysis. |
| `option_stock_return_prediction.py` | Empirical research pipeline, predictive modeling, statistical inference, and model reliability evaluation. |
| Research report | Research motivation, methodology, empirical findings, governance analysis, and limitations. |
| `requirements.txt` | Python package dependencies. |
| `.gitignore` | Git repository exclusion configuration. |
| `README.md` | Research overview and reproduction instructions. |

## 4. Counterfactual Governance and Simulation

**Source file:** `governance_counterfactual_simulation.py`

This standalone script conducts a counterfactual
governance audit and a stylized Monte Carlo simulation
informed by the reported 2024 CRSP-OptionMetrics
holdout results.

The script preserves the reported empirical inputs
and does not execute, modify, or refit the primary
empirical research pipeline.

### 4.1 Counterfactual Governance Audit

Four governance regimes are examined:

| Regime | Governance Mechanism |
| --- | --- |
| G0 | Unguarded Exploratory Search |
| G1 | Nominal Significance Gate |
| G2 | Multiplicity-Controlled Gate |
| G3 | Multi-Gate Governance + Review |

The governance audit examines how alternative
statistical safeguards and benchmark requirements
affect signal admission and deployment decisions.

G3 incorporates human review escalation when
the required deployment criteria are not satisfied.

Signal admission rates are descriptive proportions,
not estimates of false-positive rates.

### 4.2 Monte Carlo Simulation

The simulation compares three decision policies:

| Policy | Description |
| --- | --- |
| P1 | Unguarded Autonomous |
| P2 | Statistical Gate |
| P3 | Full Governance + HITL Scenario |

The simulation uses 10,000 Monte Carlo draws per
signal-strength and friction configuration, with
a fixed random seed of 20261210.

The experimental configurations include:

- Assumed incremental R-squared:
  0, 0.0005, and 0.0025.
- Operational friction:
  5, 15, and 30 basis points.
- Correlated statistical evidence across three
  prediction horizons.
- Alternative statistical deployment thresholds.
- Assumed friction and noise reductions under
  the P3 governance scenario.

The evaluation metrics include:

- Deployment rate.
- Mean annualized stylized net utility.
- Fifth percentile of net utility.
- Sensitivity to assumed P3 friction and noise
  reductions.

The P3 sensitivity analysis retains the same
admission rule and random draws while removing
the assumed friction and noise discounts.

### 4.3 Human-in-the-Loop Governance

The human-in-the-loop perspective is represented
through two distinct mechanisms:

- Human review escalation in the counterfactual
  governance audit.
- A stylized governance scenario in the Monte
  Carlo simulation.

These mechanisms illustrate potential governance
arrangements rather than measuring the behavior
or causal effects of actual human reviewers.

## 5. Empirical Research: Model Reliability

**Source file:** `option_stock_return_prediction.py`

The empirical study investigates whether lagged
option-market information provides incremental
out-of-sample predictive value for stock returns.

### 5.1 Data Sources

- CRSP daily stock market data.
- OptionMetrics option market data.
- Wharton Research Data Services (WRDS).
- Research period: 2019-2024.

### 5.2 Research Design

| Dataset | Period |
| --- | --- |
| Training | 2019-2022 |
| Validation | 2023 |
| Final holdout test | 2024 |

The prediction horizons are 1, 5, and 21
trading days.

The empirical pipeline compares seven stock
features with an augmented specification
containing seven stock features and three
lagged option-market features.

The three option-market features are:

- Implied volatility level.
- Implied volatility skew.
- Log option trading volume.

### 5.3 Statistical and Computational Methods

- Data quality diagnostics and validation.
- Date-valid CRSP-OptionMetrics linkage.
- Previous-trading-day option feature alignment.
- Forward-label purging across sample boundaries.
- Ordinary Least Squares (OLS).
- Ridge regression robustness analysis.
- Histogram-based Gradient Boosting.
- Feature contribution and ablation analysis.
- Newey-West HAC inference.
- Clark-West predictive ability testing.
- Holm-Bonferroni multiple-testing adjustment.
- Benjamini-Hochberg FDR adjustment.
- Historical-mean benchmark comparison.

### 5.4 Empirical Findings and Governance Implications

The reported 2024 holdout results indicate small
incremental predictive improvements from lagged
option-market information relative to the
stock-only specification.

However, none of the three primary prediction
horizons remains statistically significant
after Holm-Bonferroni adjustment at the 5%
significance level.

The option-augmented models also fail to
outperform the historical-mean benchmark
in the reported holdout evaluation.

These findings motivate the governance analysis
by illustrating why nominal statistical evidence
alone may be insufficient to justify automated
deployment.

## 6. Installation and Reproduction

### 6.1 Python Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 6.2 Run the Governance Simulation

```bash
python governance_counterfactual_simulation.py
```

The governance simulation uses embedded reported
empirical inputs and can be executed independently
of the primary empirical pipeline.

No WRDS connection is required for this script.

The script generates the following files in
the current working directory:

- `table_c_counterfactual_governance.csv`
- `table_d_governance_simulation.csv`
- `table_p3_discount_sensitivity.csv`
- `figure1_governance_simulation.png`

A SHA-256 checksum of the simulation-result CSV
is also calculated and printed.

### 6.3 Run the Empirical Research Pipeline

```bash
python option_stock_return_prediction.py --stage all --root /path/to/research_root
```

The empirical pipeline supports stage-specific
execution, local checkpoints, and centralized
research configuration.

Full reproduction requires appropriate access
to CRSP and OptionMetrics through WRDS, or
the necessary authorized local data artifacts.

Full model reproduction requires a new or
unfrozen research root.

The primary predictive models are frozen using
SHA-256 before the final 2024 predictive evaluation.

### 6.4 Data Availability

CRSP and OptionMetrics are licensed databases.

Access to the underlying proprietary datasets
is subject to the applicable data-provider
licensing conditions.

The governance simulation can be reproduced
separately using its embedded empirical inputs.

## 7. Relevance to Human-Machine Coordination
## in Intelligent Buildings

Although the empirical application is based on
financial markets, the research addresses broader
questions concerning computational reliability,
decision authority, human oversight, and
governance under uncertainty.

These questions are relevant to intelligent
buildings, where occupants, facility managers,
and autonomous building agents may have
different preferences, objectives, and
decision-making responsibilities.

Potential research extensions include:

- Decentralized allocation of decision authority
  between humans and autonomous building agents.
- Negotiation between occupant comfort and
  building energy efficiency.
- Collective decision-making under competing
  preferences and operational constraints.
- Fairness-aware coordination mechanisms.
- Human approval, intervention, and escalation
  in automated building decisions.
- Transparent and accountable governance rules.
- Computational evaluation of alternative
  human-machine coordination arrangements.

These directions represent potential future
research extensions rather than completed
intelligent-building experiments.

## 8. Research Limitations

The counterfactual governance audit applies
alternative governance rules to existing
reported empirical results.

The Monte Carlo simulation is stylized and
depends on assumed signal strengths, statistical
thresholds, friction levels, and noise parameters.

The assumed P3 friction and noise reductions
are not empirically estimated effects of
human intervention.

The simulated net utility is not realized
trading profit, and the simulation is not
a portfolio backtest.

The research does not include experiments
with actual human participants or autonomous
building systems.

Applications to intelligent buildings would
require domain-specific modeling, occupant
preference data, and experimental validation.

## 9. Research Interests

- Human-Machine Coordination
- Responsible Artificial Intelligence
- Algorithmic Governance
- Human-in-the-Loop Decision-Making
- Decentralized Decision-Making
- Computational Modeling and Simulation
- Decision-Making under Uncertainty
- Data-Driven Decision Systems

## 10. Author

Yingying Zhang
