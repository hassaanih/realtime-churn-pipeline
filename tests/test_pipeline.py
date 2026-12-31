"""End-to-end check of training and scoring on a local Spark session (no Kafka needed)."""

import json
import random

import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.ml.evaluation import BinaryClassificationEvaluator  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

from churn_data import labelled_customer  # noqa: E402
from churn_stream import parse_events, score_events  # noqa: E402
from pipeline import build_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = (SparkSession.builder.master("local[2]").appName("tests")
         .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2").getOrCreate())
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


@pytest.fixture(scope="module")
def model_and_test(spark):
    rng = random.Random(3)
    df = spark.createDataFrame([labelled_customer(rng) for _ in range(6000)])
    train, test = df.randomSplit([0.8, 0.2], seed=3)
    return build_pipeline().fit(train), test


def test_model_beats_a_coin_flip_on_unseen_data(model_and_test):
    model, test = model_and_test
    auc = BinaryClassificationEvaluator(labelCol="churned", metricName="areaUnderROC").evaluate(
        model.transform(test))
    assert auc > 0.75


def test_stream_parsing_and_scoring(spark, model_and_test):
    model, _ = model_and_test
    risky = {"customer_id": "C1", "event_time": "2026-01-01T10:00:00", "monthly_charges": 110.0,
             "tenure_months": 2, "contract_type": "month-to-month", "support_calls_last_30d": 5,
             "internet_service": "fiber"}
    safe = dict(risky, customer_id="C2", monthly_charges=30.0, tenure_months=58,
                contract_type="two-year", support_calls_last_30d=0, internet_service="none")
    # Kafka delivers the JSON as bytes in a column called `value`.
    raw = spark.createDataFrame([(json.dumps(e).encode(),) for e in (risky, safe)], ["value"])

    out = {r["customer_id"]: r for r in score_events(parse_events(raw), model).collect()}

    assert set(out) == {"C1", "C2"}
    assert out["C1"]["churn_probability"] > out["C2"]["churn_probability"] + 0.4
    assert out["C1"]["predicted_churn"] == 1 and out["C2"]["predicted_churn"] == 0
    assert 0.0 <= out["C2"]["churn_probability"] <= 1.0
