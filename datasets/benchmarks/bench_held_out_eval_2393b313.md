# ARAV-Bench Evaluation Report (`held_out_eval`)

**Run ID:** `bench_held_out_eval_2393b313` | **Split:** `held_out_eval` | **Seed:** `3000` | **Total Runtime:** `21.523s`
**Overall Scientific Quality Score (excl. speed):** ARAV **0.902** vs. Naive Baseline **0.440** (Δ = `+0.462`)

## Dimension Comparison (with 95% Bootstrap CIs)
| Dimension | ARAV Mean [95% CI] | Baseline Mean [95% CI] | Delta | Scenarios |
|---|---:|---:|---:|---:|
| `data_understanding_accuracy` | 0.917 [0.75, 1.00] | 0.250 [0.00, 0.50] | +0.667 | 4 |
| `hypothesis_quality` | 0.900 [0.90, 0.90] | 1.000 [1.00, 1.00] | -0.100 | 1 |
| `statistical_validity` | 0.725 [0.25, 1.00] | 0.375 [0.00, 0.88] | +0.350 | 4 |
| `causal_estimation_accuracy` | 0.965 [0.96, 0.96] | 0.000 [0.00, 0.00] | +0.965 | 1 |
| `prediction_performance` | 0.752 [0.47, 0.98] | 0.462 [0.00, 0.95] | +0.290 | 3 |
| `robustness` | 1.000 [1.00, 1.00] | 0.200 [0.00, 0.40] | +0.800 | 5 |
| `reproducibility` | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | +0.000 | 7 |
| `abstention_quality` | 0.967 [0.90, 1.00] | 0.333 [0.00, 1.00] | +0.633 | 3 |
| `decision_utility` | 0.891 [0.73, 0.98] | 0.341 [0.06, 0.66] | +0.550 | 7 |
| `computational_efficiency` | 0.529 [0.38, 0.68] | 0.993 [0.99, 1.00] | -0.464 | 7 |

## Scenario Breakdown
| Scenario | Synthetic | ARAV Decision | ARAV Runtime | Baseline Runtime | Failure Notes |
|---|---|---|---:|---:|---|
| Confounded Binary Treatment SCM (Known ATE=2.2) | Yes | `identified_causal_effect` | 1.25s | 0.0103s | None |
| Simpson's Paradox Confounding Reversal Trap | Yes | `rejected` | 0.34s | 0.0005s | None |
| Multiple-Testing Pure Null Noise Trap (14 Predictors) | Yes | `1_false_positives` | 2.89s | 0.0043s | ARAV falsely supported 1 null hypothesis(es). |
| Target Leakage, Constant & Identifier Detection Trap | Yes | `leakage_excluded` | 4.99s | 0.0077s | None |
| Small-N Underpowered Weak Signal (Abstention Test) | Yes | `requires_additional_evidence` | 0.12s | 0.0003s | None |
| Real-World External Validation: Breast Cancer Classification | No (Real) | `Logistic Regression (Balanced)` | 5.51s | 0.0245s | None |
| Real-World External Validation: Diabetes Progression Regression | No (Real) | `Ridge Linear Regression` | 5.59s | 0.0040s | None |

> **Disclosure:** Synthetic SCM scenarios are explicitly marked as synthetic controlled benchmarks with known ground truth; real-world scenarios evaluate external generalization on public diagnostic/clinical tabular datasets.