import random

from churn_data import CONTRACTS, INTERNET, churn_probability, labelled_customer, random_customer


def test_random_customer_has_features_only():
    c = random_customer(random.Random(1))
    assert set(c) == {"monthly_charges", "tenure_months", "support_calls_last_30d",
                      "contract_type", "internet_service"}
    assert c["contract_type"] in CONTRACTS and c["internet_service"] in INTERNET


def test_churn_depends_on_features():
    base = {"monthly_charges": 70.0, "tenure_months": 24, "support_calls_last_30d": 1,
            "contract_type": "one-year", "internet_service": "dsl"}
    risky = dict(base, contract_type="month-to-month", support_calls_last_30d=5, tenure_months=2)
    safe = dict(base, contract_type="two-year", support_calls_last_30d=0, tenure_months=58)
    assert churn_probability(risky) > churn_probability(base) > churn_probability(safe)


def test_labels_follow_the_probability():
    rng = random.Random(7)
    rows = [labelled_customer(rng) for _ in range(5000)]
    observed = sum(r["churned"] for r in rows) / len(rows)
    expected = sum(r["true_churn_probability"] for r in rows) / len(rows)
    assert abs(observed - expected) < 0.03
    assert 0.2 < observed < 0.5  # a realistic minority class, not a coin flip
