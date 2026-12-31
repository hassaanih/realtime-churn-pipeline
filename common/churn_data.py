"""Synthetic telecom customers whose churn depends on their features.

The same generator feeds both the training set (spark_app/train_model.py) and the
live Kafka producer (producer/producer.py), so the model is trained on the same
distribution it later scores. Churn is *not* a coin flip: it follows a logistic
formula, so a model has a real signal to learn and a known upper bound on AUC.
"""

import math
import random
from typing import Dict, Optional

CONTRACTS = ["month-to-month", "one-year", "two-year"]
INTERNET = ["dsl", "fiber", "none"]

NUMERIC_FEATURES = ["monthly_charges", "tenure_months", "support_calls_last_30d"]
CATEGORICAL_FEATURES = ["contract_type", "internet_service"]

# Effect on the log-odds of churning. Positive = more likely to churn.
_INTERCEPT = -1.35
_CONTRACT = {"month-to-month": 1.25, "one-year": 0.0, "two-year": -1.0}
_INTERNET = {"dsl": 0.0, "fiber": 0.7, "none": -0.6}
_PER_SUPPORT_CALL = 0.40
_PER_TENURE_MONTH = -0.035
_PER_DOLLAR_ABOVE_70 = 0.015


def churn_probability(customer: Dict) -> float:
    """True probability that this customer churns (the data's ground truth)."""
    logit = (
        _INTERCEPT
        + _CONTRACT[customer["contract_type"]]
        + _INTERNET[customer["internet_service"]]
        + _PER_SUPPORT_CALL * customer["support_calls_last_30d"]
        + _PER_TENURE_MONTH * customer["tenure_months"]
        + _PER_DOLLAR_ABOVE_70 * (customer["monthly_charges"] - 70.0)
    )
    return 1.0 / (1.0 + math.exp(-logit))


def random_customer(rng: Optional[random.Random] = None) -> Dict:
    """One random customer (features only, no label)."""
    rng = rng or random
    return {
        "monthly_charges": round(rng.uniform(20, 120), 2),
        "tenure_months": rng.randint(1, 60),
        "support_calls_last_30d": rng.randint(0, 5),
        "contract_type": rng.choices(CONTRACTS, weights=[0.5, 0.3, 0.2])[0],
        "internet_service": rng.choice(INTERNET),
    }


def labelled_customer(rng: random.Random) -> Dict:
    """A customer plus a churn label drawn from the true probability."""
    c = random_customer(rng)
    p = churn_probability(c)
    c["true_churn_probability"] = p
    c["churned"] = 1 if rng.random() < p else 0
    return c
