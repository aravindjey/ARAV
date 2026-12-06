"""Generate reproducible sample datasets for ARAV local exploration and end-to-end tests.

Clearly labelled as synthetic demonstration data with documented Data-Generating Processes (DGPs)
so results can be checked against ground truth without fabricating real-world evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_ecommerce_customer_behavior(
    output_path: Path, n_rows: int = 1200, seed: int = 42
) -> Path:
    """Create a realistic e-commerce customer behavior dataset with known DGP.

    Ground-truth structural equations:
      - customer_age ~ Normal(38, 11), clipped [18, 78]
      - segment ~ Categorical(["Budget", "Standard", "Premium"], p=[0.35, 0.45, 0.20])
      - product_category ~ Categorical(["Electronics", "Apparel", "Home", "Beauty"])
      - purchase_frequency ~ Poisson(3 + 2*(segment=="Premium") + 1*(segment=="Standard"))
      - discount_pct ~ clip(18 - 6*(segment=="Premium") + 4*(segment=="Budget") + Normal(0, 5), 0, 50)
      - delivery_days ~ clip(5.0 - 1.2*(segment=="Premium") + 1.5*(product_category=="Home") + Normal(0, 1.8), 1, 18)
      - customer_satisfaction ~ clip(4.4 - 0.18*delivery_days + 0.02*discount_pct + 0.25*(segment=="Premium") + Normal(0, 0.45), 1, 5)
      - repeat_purchase_logit = -0.4 - 0.32*delivery_days + 0.03*discount_pct*(1 + 0.8*(segment=="Budget"))
                                + 0.28*purchase_frequency + 0.45*customer_satisfaction + 0.35*(segment=="Premium")
      - repeat_purchase ~ Bernoulli(sigmoid(repeat_purchase_logit))
      - order_value ~ exp(3.8 + 0.35*(segment=="Premium") + 0.25*(product_category=="Electronics") - 0.008*discount_pct + Normal(0, 0.35))
      - post_order_retention_score = repeat_purchase * 0.92 + Normal(0, 0.04)  # deliberate leakage test column
      - spurious_noise_index ~ Normal(0, 1)  # pure noise
    """
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{100000 + i}" for i in range(n_rows)]
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    order_dates = rng.choice(dates, size=n_rows)
    order_dates = np.sort(order_dates)

    # Introduce a deliberate regime shift in delivery_days after day 220 (logistics disruption)
    day_index = (pd.to_datetime(order_dates) - pd.Timestamp("2025-01-01")).days.to_numpy()
    regime_shift = (day_index >= 220).astype(float)

    segments = rng.choice(["Budget", "Standard", "Premium"], size=n_rows, p=[0.35, 0.45, 0.20])
    categories = rng.choice(
        ["Electronics", "Apparel", "Home", "Beauty"], size=n_rows, p=[0.30, 0.28, 0.24, 0.18]
    )
    customer_age = np.clip(rng.normal(38, 11, size=n_rows), 18, 78).round(1)

    seg_premium = (segments == "Premium").astype(float)
    seg_standard = (segments == "Standard").astype(float)
    seg_budget = (segments == "Budget").astype(float)
    cat_home = (categories == "Home").astype(float)
    cat_elec = (categories == "Electronics").astype(float)

    purchase_frequency = np.maximum(
        1, rng.poisson(lam=2.5 + 2.2 * seg_premium + 0.9 * seg_standard)
    )
    discount_pct = np.clip(
        14.0 - 5.0 * seg_premium + 4.5 * seg_budget + rng.normal(0, 5.0, size=n_rows),
        0.0,
        50.0,
    ).round(2)

    delivery_days = np.clip(
        4.6
        - 1.1 * seg_premium
        + 1.6 * cat_home
        + 2.1 * regime_shift
        + rng.normal(0, 1.5, size=n_rows),
        1.0,
        18.0,
    ).round(2)

    # Inject a small number of realistic delivery outliers
    outlier_idx = rng.choice(n_rows, size=10, replace=False)
    delivery_days[outlier_idx] = rng.uniform(22.0, 35.0, size=10).round(2)

    customer_satisfaction = np.clip(
        4.5
        - 0.17 * delivery_days
        + 0.015 * discount_pct
        + 0.25 * seg_premium
        + rng.normal(0, 0.42, size=n_rows),
        1.0,
        5.0,
    ).round(2)

    # Heterogeneous effect of discount on repeat purchase (stronger for Budget segment)
    logits = (
        -1.2
        - 0.34 * delivery_days
        + 0.025 * discount_pct * (1.0 + 1.2 * seg_budget)
        + 0.26 * purchase_frequency
        + 0.55 * customer_satisfaction
        + 0.40 * seg_premium
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    repeat_purchase = rng.binomial(1, probs)

    order_value = np.exp(
        3.85
        + 0.38 * seg_premium
        + 0.28 * cat_elec
        - 0.008 * discount_pct
        + rng.normal(0, 0.32, size=n_rows)
    ).round(2)

    # Deliberate leakage feature and pure noise feature
    post_order_retention_score = np.clip(
        repeat_purchase * 0.96 + rng.normal(0, 0.025, size=n_rows), 0.0, 1.0
    ).round(4)
    spurious_noise_index = rng.normal(0, 1, size=n_rows).round(4)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
            "customer_age": customer_age,
            "customer_segment": segments,
            "product_category": categories,
            "purchase_frequency": purchase_frequency,
            "discount_pct": discount_pct,
            "delivery_days": delivery_days,
            "order_value": order_value,
            "customer_satisfaction": customer_satisfaction,
            "repeat_purchase": repeat_purchase,
            "post_order_retention_score": post_order_retention_score,
            "spurious_noise_index": spurious_noise_index,
            "currency": "USD",
        }
    )

    # Inject ~3.5% missing values in selected columns
    for col in ["customer_age", "discount_pct", "customer_satisfaction"]:
        miss_idx = rng.choice(n_rows, size=int(0.035 * n_rows), replace=False)
        df.loc[miss_idx, col] = np.nan

    # Inject 8 exact duplicate rows to test duplicate detection
    df = pd.concat([df, df.iloc[:8]], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = generate_ecommerce_customer_behavior(
        root / "datasets" / "samples" / "ecommerce_customer_behavior.csv"
    )
    print(f"Generated sample dataset: {out}")


if __name__ == "__main__":
    main()
