"""Train the churn model on synthetic data and report how good it really is.

Run inside the Spark container:
  spark-submit /opt/spark_app/train_model.py

Environment variables (defaults match the Docker setup):
  MODEL_DIR   where the model is saved        (default /opt/models)
  OUTPUT_DIR  where metrics.json is written   (default /opt/output)
  N_TRAIN     number of synthetic customers   (default 20000)
"""

import json
import os
import random

from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from churn_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, labelled_customer
from pipeline import build_pipeline

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/models")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/opt/output")
N_TRAIN = int(os.environ.get("N_TRAIN", "20000"))
SEED = 42


def main() -> None:
    spark = (SparkSession.builder.appName("ChurnModelTraining")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    rng = random.Random(SEED)
    rows = [labelled_customer(rng) for _ in range(N_TRAIN)]
    df = spark.createDataFrame(rows)

    # 80/20 split: the model never sees the test rows while training.
    train, test = df.randomSplit([0.8, 0.2], seed=SEED)
    train.cache()
    test.cache()

    model = build_pipeline().fit(train)
    scored = model.transform(test)

    auc = BinaryClassificationEvaluator(labelCol="churned", rawPredictionCol="rawPrediction",
                                        metricName="areaUnderROC").evaluate(scored)
    accuracy = MulticlassClassificationEvaluator(labelCol="churned", predictionCol="prediction",
                                                 metricName="accuracy").evaluate(scored)
    f1 = MulticlassClassificationEvaluator(labelCol="churned", predictionCol="prediction",
                                           metricName="f1").evaluate(scored)

    # Context for the numbers: always guessing the majority class, and the best any
    # model could do because the labels are random draws from the true probability.
    churn_rate = test.agg(F.avg("churned")).first()[0]
    majority_accuracy = max(churn_rate, 1 - churn_rate)
    oracle_auc = BinaryClassificationEvaluator(labelCol="churned", rawPredictionCol="true_churn_probability",
                                               metricName="areaUnderROC").evaluate(test)

    lr = model.stages[-1]
    metrics = {
        "train_rows": train.count(),
        "test_rows": test.count(),
        "test_churn_rate": round(churn_rate, 4),
        "auc": round(auc, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "baseline_majority_accuracy": round(majority_accuracy, 4),
        "oracle_auc": round(oracle_auc, 4),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "iterations": lr.summary.totalIterations,
    }

    model.write().overwrite().save(os.path.join(MODEL_DIR, "churn_model"))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 60)
    print(f"Trained on {metrics['train_rows']} rows, tested on {metrics['test_rows']} unseen rows")
    print(f"AUC            : {auc:.3f}   (best possible on this data: {oracle_auc:.3f}, coin flip: 0.500)")
    print(f"Accuracy       : {accuracy:.3f}   (always guessing 'stays': {majority_accuracy:.3f})")
    print(f"F1             : {f1:.3f}")
    print(f"Model saved to {os.path.join(MODEL_DIR, 'churn_model')}")
    print("=" * 60)
    spark.stop()


if __name__ == "__main__":
    main()
